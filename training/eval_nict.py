from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import logging
import math
import os
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.gnn_maml import (
    FEATURE_DIM,
    NUM_DYNAMIC_FEATURES,
    NUM_FAILURE_CLASSES,
    TemporalGNNMAML,
    _expand_legacy_stat_vec,
    compute_multitask_loss,
)
from training.eval_config import CANONICAL_EVAL
from training.train_maml import DEFAULT_CLASS_WEIGHTS, _group_samples_by_graph

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger("eval_nict_real_world")

EVENT_DISPLAY_NAMES = [
    "Span Attenuation",
    "WSS Passband Narrowing",
    "EDFA Degradation",
    "Cascaded Saturation",
]

TOPOLOGY_SPANS_KM = {
    "888": [80.0, 80.0, 80.0],
    "888_10G": [80.0, 80.0, 80.0],
    "585": [50.0, 80.0, 50.0],
    "555": [50.0, 50.0, 50.0],
    "888_F": [80.0, 80.0, 80.0],
    "0888": [80.0, 80.0, 80.0],
    "8888": [80.0, 80.0, 80.0, 80.0],
    "888_old": [80.0, 80.0, 80.0],
}

TOPOLOGY_ROADM_NODES = {
    "888": ["NodeA", "NodeB", "NodeC", "NodeD"],
    "888_10G": ["NodeA", "NodeB", "NodeC", "NodeD"],
    "585": ["NodeA", "NodeB", "NodeC", "NodeD"],
    "555": ["NodeA", "NodeB", "NodeC", "NodeD"],
    "888_F": ["NodeA", "NodeB", "NodeC", "NodeD"],
    "0888": ["NodeB", "NodeC", "NodeD", "NodeE"],
    "8888": ["NodeA", "NodeB", "NodeC", "NodeD", "NodeE"],
    "888_old": ["NodeA", "NodeB", "NodeC", "NodeD"],
}

CALIBRATION_SPLIT_FRAC = 0.15


def compute_single_fault_metrics(y_true: List[Any], y_pred: List[Any]) -> Dict[str, Any]:
    if len(y_true) == 0:
        return {"accuracy": 0.0, "balanced_accuracy": 0.0, "macro_f1": 0.0, "per_class": {}}

    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)

    exact_matches = np.all(y_t == y_p, axis=1)
    acc = float(np.mean(exact_matches)) * 100.0

    per_event: Dict[str, Any] = {}
    f1_present: List[float] = []
    recall_present: List[float] = []

    for e in range(y_t.shape[1]):
        t_col = y_t[:, e]
        p_col = y_p[:, e]
        support_e = int(np.sum(t_col == 1))
        tp = int(np.sum((t_col == 1) & (p_col == 1)))
        fp = int(np.sum((t_col == 0) & (p_col == 1)))
        fn = int(np.sum((t_col == 1) & (p_col == 0)))
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = (2.0 * precision * recall) / max(1e-6, precision + recall)
        if support_e > 0:
            f1_present.append(f1)
            recall_present.append(recall)
        e_name = EVENT_DISPLAY_NAMES[e] if e < len(EVENT_DISPLAY_NAMES) else f"Event_{e}"
        per_event[e_name] = {
            "precision": float(round(precision, 4)),
            "recall": float(round(recall, 4)),
            "f1_score": float(round(f1, 4)),
            "support": support_e,
            "false_positives": fp,
        }

    t_nom = np.all(y_t == 0, axis=1)
    p_nom = np.all(y_p == 0, axis=1)
    support_nom = int(np.sum(t_nom))
    tp_nom = int(np.sum(t_nom & p_nom))
    fp_nom = int(np.sum((~t_nom) & p_nom))
    fn_nom = int(np.sum(t_nom & (~p_nom)))
    prec_nom = tp_nom / max(1, tp_nom + fp_nom)
    rec_nom = tp_nom / max(1, tp_nom + fn_nom)
    f1_nom = (2.0 * prec_nom * rec_nom) / max(1e-6, prec_nom + rec_nom)
    if support_nom > 0:
        f1_present.append(f1_nom)
        recall_present.append(rec_nom)

    per_event["Nominal"] = {
        "precision": float(round(prec_nom, 4)),
        "recall": float(round(rec_nom, 4)),
        "f1_score": float(round(f1_nom, 4)),
        "support": support_nom,
        "false_positives": fp_nom,
    }

    macro_f1 = float(np.mean(f1_present)) if f1_present else 0.0
    balanced_acc = float(np.mean(recall_present)) * 100.0 if recall_present else acc

    return {
        "accuracy": round(acc, 2),
        "balanced_accuracy": round(balanced_acc, 2),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_event,
    }


def find_nict_root_dir(custom_path: Optional[str] = None) -> str:
    candidates = [
        custom_path,
        os.environ.get("NICT_DIR"),
        "data/NICT_dataset_organized",
        os.path.expanduser("~/Documents/NICT_dataset_organized"),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            logger.info(f"Located NICT dataset at: {c}")
            return c
    raise FileNotFoundError("Could not locate NICT_dataset_organized; pass --nict_dir or set NICT_DIR.")


def parse_osa_csv(file_path: str) -> pd.DataFrame:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    header_line_idx = -1
    for idx, line in enumerate(lines[:30]):
        if "PK_WL" in line and "LEVEL" in line:
            header_line_idx = idx
            break

    if header_line_idx == -1:
        return pd.read_csv(file_path)

    clean_csv_str = "".join(lines[header_line_idx:])
    df = pd.read_csv(io.StringIO(clean_csv_str), skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    return df


def parse_transponder_csv(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    return df


def build_lightpath_graph(path_name: str) -> Tuple[List[str], torch.Tensor]:
    roadms = TOPOLOGY_ROADM_NODES.get(path_name, ["NodeA", "NodeB", "NodeC", "NodeD"])
    r0 = roadms[0]
    r_end = roadms[-1]

    nodes = [f"{r0}_Tx", f"{r0}_Booster"]
    for rk in roadms[1:-1]:
        nodes.extend([f"{rk}_Preamp", f"{rk}_WSS", f"{rk}_Booster"])
    nodes.extend([f"{r_end}_Preamp", f"{r_end}_WSS", f"{r_end}_Rx"])

    N = len(nodes)
    srcs, dsts = [], []
    for i in range(N - 1):
        srcs.extend([i, i + 1])
        dsts.extend([i + 1, i])
    for i in range(N):
        srcs.append(i)
        dsts.append(i)
    return nodes, torch.tensor([srcs, dsts], dtype=torch.long)


def resolve_culprit_node_index(path_name: str, exp_tag: str, nodes: List[str]) -> int:
    if "WSS" in exp_tag and "WSS0" not in exp_tag:
        return len(nodes) - 2
    loc_matches = re.findall(r"G(\d)", exp_tag)
    g_num = int(loc_matches[0]) if loc_matches else 4
    g_to_node = {
        2: "NodeB_Preamp",
        3: "NodeC_Preamp",
        4: "NodeD_Preamp",
        5: "NodeE_Preamp",
    }
    target_name = g_to_node.get(g_num, nodes[-3])
    return nodes.index(target_name) if target_name in nodes else (len(nodes) - 3)


def get_observable_stage_group(node_idx: int, nodes: List[str]) -> int:
    N = len(nodes)
    if node_idx == N - 3:
        return 1
    if node_idx == N - 2:
        return 2
    if 2 <= node_idx < N - 3:
        return 0
    return -1


def scan_and_group_nict_experiments(
    nict_dir: str,
    fuse_888_old_multimonitor: bool = False,
    require_q_for_wss: bool = False,
    require_complete_telemetry: bool = False,
    enforce_888_osa_only: bool = True,
) -> Dict[Tuple[str, str, str], Dict[str, str]]:
    csv_files = sorted(glob.glob(os.path.join(nict_dir, "**", "*.csv"), recursive=True))
    logger.info(f"Discovered {len(csv_files)} total CSV files in {nict_dir}")

    experiments: Dict[Tuple[str, str, str], Dict[str, str]] = {}
    for f in csv_files:
        rel = os.path.relpath(f, nict_dir)
        parts = rel.split(os.sep)
        if len(parts) >= 4:
            folder, path_name, metric, fname = parts[0], parts[1], parts[2], parts[-1]
            if enforce_888_osa_only and path_name == "888" and metric in ("Q", "BER") and not require_complete_telemetry:
                continue
            match = re.match(r"(?:OSNR|Q|BER)_(.+)\.csv", fname)
            if match:
                tag = match.group(1)
                if path_name == "888_old":
                    tag = tag.replace("888_old_", "888_")
                    g_pair = re.findall(r"G(\d)", tag)
                    if "Only last monitor" in parts and "ATT0" not in tag:
                        continue
                    if fuse_888_old_multimonitor and len(g_pair) >= 2:
                        fault_g, mon_g = int(g_pair[0]), int(g_pair[1])
                        key = (folder, path_name, f"ATT11_G{fault_g}_MULTI")
                        experiments.setdefault(key, {})[f"OSNR_G{mon_g}"] = f
                        continue
                    elif len(g_pair) >= 2:
                        fault_g, mon_g = int(g_pair[0]), int(g_pair[1])
                        if mon_g < fault_g:
                            continue
                key = (folder, path_name, tag)
                experiments.setdefault(key, {})[metric] = f

    if require_complete_telemetry:
        before_n = len(experiments)
        experiments = {
            k: v for k, v in experiments.items()
            if ("OSNR" in v and "Q" in v and "BER" in v)
        }
        logger.info("Filtered to complete OSNR+Q+BER hardware runs (--require_complete_telemetry): %d -> %d", before_n, len(experiments))
    elif require_q_for_wss:
        before_n = len(experiments)
        experiments = {
            k: v for k, v in experiments.items()
            if not (k[0] == "A2" and "Q" not in v)
        }
        logger.info("Filtered Folder A2 runs without transponder Q/ CSVs (--require_q_for_wss): %d -> %d", before_n, len(experiments))

    logger.info(f"Grouped into {len(experiments)} distinct physical experiment runs.")
    return experiments


def _calib_slice(
    df: Optional[pd.DataFrame],
    col: str,
    min_valid: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    if df is not None and col in df.columns and len(df) > 10:
        n_cal = max(10, int(len(df) * CALIBRATION_SPLIT_FRAC))
        s_cal = pd.to_numeric(df[col].iloc[:n_cal], errors="coerce").dropna()
        if min_valid is not None:
            s_cal = s_cal[s_cal > min_valid]
        if len(s_cal) > 0:
            return float(s_cal.mean()), max(0.05, float(s_cal.std()))
    return None


def _compute_baseline_entry_from_dfs(
    osa_df: Optional[pd.DataFrame],
    q_df: Optional[pd.DataFrame] = None,
    ber_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Optional[Tuple[float, float]]]:
    return {
        "osnr": _calib_slice(osa_df, "OSNR[dB]", min_valid=5.0),
        "psig": _calib_slice(osa_df, "LEVEL[dBm]"),
        "pb": _calib_slice(osa_df, "3.0dB PB[nm]", min_valid=1e8),
        "wd": _calib_slice(osa_df, "3.0dB WD[nm]", min_valid=1e8),
        "q": _calib_slice(q_df, "QFACTOR", min_valid=3.0),
        "trx_osnr": _calib_slice(q_df, "OSNR", min_valid=5.0),
        "ber": _calib_slice(ber_df, "BER-CV-OCH", min_valid=0.0),
    }


def compute_split_nominal_baselines(
    experiments: Dict[Tuple[str, str, str], Dict[str, str]]
) -> Dict[Tuple[str, str], Dict[str, Optional[Tuple[float, float]]]]:
    baselines: Dict[Tuple[str, str], Dict[str, Optional[Tuple[float, float]]]] = {}
    path_fallbacks: Dict[str, Dict[str, Optional[Tuple[float, float]]]] = {}

    for (folder, path_name, exp_tag), f_dict in sorted(experiments.items()):
        if ("ATT0" in exp_tag) or ("WSS0" in exp_tag):
            osa_df = parse_osa_csv(f_dict["OSNR"]) if "OSNR" in f_dict else None
            q_df = parse_transponder_csv(f_dict["Q"]) if "Q" in f_dict else None
            ber_df = parse_transponder_csv(f_dict["BER"]) if "BER" in f_dict else None
            b_entry = _compute_baseline_entry_from_dfs(osa_df, q_df, ber_df)
            baselines[(folder, path_name)] = b_entry
            if path_name not in path_fallbacks:
                path_fallbacks[path_name] = b_entry

            osnr_s = f"{b_entry['osnr'][0]:.2f}dB" if b_entry["osnr"] else "N/A"
            q_s = f"{b_entry['q'][0]:.2f}dB" if b_entry["q"] else "N/A"
            ber_s = f"{b_entry['ber'][0]:.2e}" if b_entry["ber"] else "N/A"
            pb_s = f"{b_entry['pb'][0]/1e9:.2f}GHz" if b_entry["pb"] else "N/A"
            logger.info(
                f"Calibrated [{folder}/{path_name:<8}] first-15%% baseline: "
                f"OSA_OSNR={osnr_s}, PB_3dB={pb_s}, Q={q_s}, BER={ber_s}"
            )

    for (folder, path_name, _), _ in experiments.items():
        if (folder, path_name) not in baselines and path_name in path_fallbacks:
            baselines[(folder, path_name)] = path_fallbacks[path_name]

    return baselines


def compute_888_old_per_node_baselines(
    experiments: Dict[Tuple[str, str, str], Dict[str, str]],
    nominal_baselines: Dict[Tuple[str, str], Dict[str, Optional[Tuple[float, float]]]],
) -> Dict[int, Dict[str, Optional[Tuple[float, float]]]]:
    per_node: Dict[int, Dict[str, Optional[Tuple[float, float]]]] = {}
    g4_files = experiments.get(("A1", "888_old", "ATT11_G4_MULTI"), {})
    if "OSNR_G2" in g4_files:
        per_node[2] = _compute_baseline_entry_from_dfs(parse_osa_csv(g4_files["OSNR_G2"]))
    if "OSNR_G3" in g4_files:
        per_node[3] = _compute_baseline_entry_from_dfs(parse_osa_csv(g4_files["OSNR_G3"]))
    if ("A1", "888_old") in nominal_baselines:
        per_node[4] = nominal_baselines[("A1", "888_old")]
    return per_node


def _raw_step_to_phys_and_norm(
    osnr_val: Optional[float],
    psig_val: Optional[float],
    pb_val: Optional[float],
    wd_val: Optional[float],
    q_val: Optional[float],
    trx_osnr_val: Optional[float],
    ber_val: Optional[float],
    base_stats: Dict[str, Optional[Tuple[float, float]]],
    gs_9: Optional[torch.Tensor],
) -> Tuple[List[float], List[float]]:
    phys = [0.0] * NUM_DYNAMIC_FEATURES

    if psig_val is not None and base_stats.get("psig") is not None:
        psig_mu = base_stats["psig"][0]
        phys[0] = (psig_val - psig_mu) / 20.0
    if osnr_val is not None and base_stats.get("osnr") is not None:
        osnr_mu = base_stats["osnr"][0]
        phys[2] = (osnr_val - osnr_mu) / 40.0
        if psig_val is not None and base_stats.get("psig") is not None:
            psig_mu = base_stats["psig"][0]
            phys[1] = ((psig_val - osnr_val) - (psig_mu - osnr_mu)) / 50.0

    if trx_osnr_val is not None and trx_osnr_val > 5.0 and base_stats.get("trx_osnr") is not None:
        trx_mu = base_stats["trx_osnr"][0]
        phys[3] = (trx_osnr_val - trx_mu) / 40.0
        if osnr_val is not None and base_stats.get("osnr") is not None:
            osnr_mu = base_stats["osnr"][0]
            phys[4] = ((trx_osnr_val - trx_mu) - (osnr_val - osnr_mu)) / 10.0

    if q_val is not None and q_val > 3.0 and base_stats.get("q") is not None:
        q_mu = base_stats["q"][0]
        phys[5] = (q_val - q_mu) / 20.0
        evm_now = min(65.0, 100.0 / max(1e-2, 10.0 ** (q_val / 20.0)))
        evm_mu = min(65.0, 100.0 / max(1e-2, 10.0 ** (q_mu / 20.0)))
        phys[7] = (evm_now - evm_mu) / 50.0

    if ber_val is not None and ber_val >= 0.0 and base_stats.get("ber") is not None:
        ber_mu = base_stats["ber"][0]
        log_ber_now = math.log10(max(ber_val, 1e-14)) / 14.0
        log_ber_mu = math.log10(max(ber_mu, 1e-14)) / 14.0
        phys[6] = log_ber_now - log_ber_mu

    if pb_val is not None and base_stats.get("pb") is not None:
        pb_mu = base_stats["pb"][0]
        phys[8] = ((pb_val - pb_mu) / 1e9) / 40.0
    elif wd_val is not None and base_stats.get("wd") is not None:
        wd_mu = base_stats["wd"][0]
        phys[8] = ((wd_val - wd_mu) / 1e9) / 40.0

    if gs_9 is not None:
        norm = [phys[j] / max(float(gs_9[j].item()), 0.05) for j in range(NUM_DYNAMIC_FEATURES)]
    else:
        norm = list(phys)

    return norm, phys


def _safe_arr(df: Optional[pd.DataFrame], col: str) -> Optional[np.ndarray]:
    if df is not None and col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").values
    return None


def _safe_val(arr: Optional[np.ndarray], idx: int) -> Optional[float]:
    if arr is not None and idx < len(arr) and not np.isnan(arr[idx]):
        return float(arr[idx])
    return None


def extract_888_old_multimonitor_samples(
    exp_key: Tuple[str, str, str],
    file_dict: Dict[str, str],
    per_node_baselines: Dict[int, Dict[str, Optional[Tuple[float, float]]]],
    window_t: int = 10,
    stride: int = 30,
    global_std: Optional[torch.Tensor] = None,
) -> List[Dict[str, Any]]:
    _, path_name, exp_tag = exp_key
    nodes, edge_index = build_lightpath_graph(path_name)
    N = len(nodes)

    mon_dfs: Dict[int, pd.DataFrame] = {}
    for g_id in (2, 3, 4):
        k_file = f"OSNR_G{g_id}"
        if k_file in file_dict:
            mon_dfs[g_id] = parse_osa_csv(file_dict[k_file])
    if not mon_dfs:
        return []

    total_T = min(len(df) for df in mon_dfs.values() if len(df) > 0)
    sub_step = 3
    phys_window = window_t * sub_step
    if total_T < phys_window:
        sub_step = 1
        phys_window = window_t
    if total_T < phys_window:
        return []

    mon_series = {
        g_id: {
            "osnr": _safe_arr(df, "OSNR[dB]"),
            "psig": _safe_arr(df, "LEVEL[dBm]"),
            "pb": _safe_arr(df, "3.0dB PB[nm]"),
            "wd": _safe_arr(df, "3.0dB WD[nm]"),
        }
        for g_id, df in mon_dfs.items()
    }

    g_match = re.findall(r"G(\d)", exp_tag)
    fault_g = int(g_match[0]) if g_match else 4
    start_offset = int(total_T * CALIBRATION_SPLIT_FRAC) if fault_g == 4 else 0
    chronological_split_idx = start_offset + int((total_T - start_offset) * 0.20)

    event_labels = torch.zeros(NUM_FAILURE_CLASSES, dtype=torch.float32)
    event_labels[0] = 1.0
    culprit_idx = resolve_culprit_node_index(path_name, f"ATT11_G{fault_g}", nodes)
    loc_target = torch.zeros(N, dtype=torch.float32)
    loc_target[culprit_idx] = 1.0

    roadm_node_groups = {2: [2, 3, 4], 3: [5, 6, 7], 4: [8, 9, 10]}
    role_vals = {0: 0.0, 1: 0.2, 2: 0.8, 3: 0.6, 4: 0.2, 5: 0.8, 6: 0.6, 7: 0.2, 8: 0.8, 9: 0.6, 10: 1.0}
    gs_9 = _expand_legacy_stat_vec(global_std.cpu(), is_mean=False) if global_std is not None else None

    samples = []
    for start in range(start_offset, total_T - phys_window + 1, stride):
        base_matrix = torch.zeros((window_t, N, NUM_DYNAMIC_FEATURES + 2), dtype=torch.float32)
        phys_matrix = torch.zeros((window_t, N, NUM_DYNAMIC_FEATURES), dtype=torch.float32)

        for t in range(window_t):
            t_idx = start + (t * sub_step)
            base_matrix[t, 0] = torch.tensor([0.0] * NUM_DYNAMIC_FEATURES + [0.0, 0.0])
            base_matrix[t, 1] = torch.tensor([0.0] * NUM_DYNAMIC_FEATURES + [0.2, 0.15 + 0.70 * (1.0 / max(1, N - 1))])

            for g_id, n_indices in roadm_node_groups.items():
                b_stats = per_node_baselines.get(g_id, per_node_baselines.get(4, {}))
                s_dict = mon_series.get(g_id, mon_series[4])
                norm_9, phys_9 = _raw_step_to_phys_and_norm(
                    osnr_val=_safe_val(s_dict["osnr"], t_idx),
                    psig_val=_safe_val(s_dict["psig"], t_idx),
                    pb_val=_safe_val(s_dict["pb"], t_idx),
                    wd_val=_safe_val(s_dict["wd"], t_idx),
                    q_val=None,
                    trx_osnr_val=None,
                    ber_val=None,
                    base_stats=b_stats,
                    gs_9=gs_9,
                )
                for n_idx in n_indices:
                    pos_coord = 1.0 if n_idx == N - 1 else (0.15 + 0.70 * (float(n_idx) / max(1, N - 1)))
                    base_matrix[t, n_idx] = torch.tensor(norm_9 + [role_vals[n_idx], pos_coord], dtype=torch.float32)
                    phys_matrix[t, n_idx] = torch.tensor(phys_9, dtype=torch.float32)

        within_delta = (phys_matrix - phys_matrix[0:1]) * 5.0
        delta_matrix = within_delta + (0.35 * phys_matrix)
        x_matrix = torch.cat([base_matrix, delta_matrix], dim=-1)

        samples.append({
            "x": x_matrix,
            "edge_index": edge_index,
            "class_id": torch.tensor(1, dtype=torch.long),
            "event_labels": event_labels,
            "loc_target": loc_target,
            "path_name": path_name,
            "exp_tag": exp_tag,
            "culprit_idx": culprit_idx,
            "is_support_candidate": (start < chronological_split_idx),
        })

    return samples


def extract_experiment_samples(
    exp_key: Tuple[str, str, str],
    file_dict: Dict[str, str],
    nominal_baselines: Dict[Tuple[str, str], Dict[str, Optional[Tuple[float, float]]]],
    window_t: int = 10,
    stride: int = 30,
    global_std: Optional[torch.Tensor] = None,
) -> List[Dict[str, Any]]:
    folder, path_name, exp_tag = exp_key
    nodes, edge_index = build_lightpath_graph(path_name)
    N = len(nodes)

    osa_df = parse_osa_csv(file_dict["OSNR"]) if "OSNR" in file_dict else None
    q_df = parse_transponder_csv(file_dict["Q"]) if "Q" in file_dict else None
    ber_df = parse_transponder_csv(file_dict["BER"]) if "BER" in file_dict else None

    lengths = [len(df) for df in (osa_df, q_df, ber_df) if df is not None and len(df) > 0]
    if not lengths:
        return []

    total_T = min(lengths) if len(lengths) > 1 else lengths[0]
    sub_step = 3
    phys_window = window_t * sub_step
    if total_T < phys_window:
        sub_step = 1
        phys_window = window_t
    if total_T < phys_window:
        return []

    base_stats = nominal_baselines.get((folder, path_name), {})
    osnr_arr = _safe_arr(osa_df, "OSNR[dB]")
    psig_arr = _safe_arr(osa_df, "LEVEL[dBm]")
    pb_arr = _safe_arr(osa_df, "3.0dB PB[nm]")
    wd_arr = _safe_arr(osa_df, "3.0dB WD[nm]")
    q_arr = _safe_arr(q_df, "QFACTOR")
    trx_osnr_arr = _safe_arr(q_df, "OSNR")
    ber_arr = _safe_arr(ber_df, "BER-CV-OCH")

    is_nominal = ("ATT0" in exp_tag) or ("WSS0" in exp_tag)
    is_span_loss = (folder == "A1") and (not is_nominal)
    is_wss_fault = (folder == "A2") and (not is_nominal)

    event_labels = torch.zeros(NUM_FAILURE_CLASSES, dtype=torch.float32)
    loc_target = torch.zeros(N, dtype=torch.float32)
    culprit_idx = -1
    if is_span_loss:
        event_labels[0] = 1.0
        culprit_idx = resolve_culprit_node_index(path_name, exp_tag, nodes)
        loc_target[culprit_idx] = 1.0
    elif is_wss_fault:
        event_labels[1] = 1.0
        culprit_idx = resolve_culprit_node_index(path_name, exp_tag, nodes)
        loc_target[culprit_idx] = 1.0

    start_offset = int(total_T * CALIBRATION_SPLIT_FRAC) if is_nominal else 0
    chronological_split_idx = start_offset + int((total_T - start_offset) * 0.20)

    gs_9 = _expand_legacy_stat_vec(global_std.cpu(), is_mean=False) if global_std is not None else None
    idx_preamp, idx_wss, idx_rx = N - 3, N - 2, N - 1

    samples = []
    for start in range(start_offset, total_T - phys_window + 1, stride):
        base_matrix = torch.zeros((window_t, N, NUM_DYNAMIC_FEATURES + 2), dtype=torch.float32)
        phys_matrix = torch.zeros((window_t, N, NUM_DYNAMIC_FEATURES), dtype=torch.float32)

        for t in range(window_t):
            t_idx = start + (t * sub_step)
            norm_9, phys_9 = _raw_step_to_phys_and_norm(
                osnr_val=_safe_val(osnr_arr, t_idx),
                psig_val=_safe_val(psig_arr, t_idx),
                pb_val=_safe_val(pb_arr, t_idx),
                wd_val=_safe_val(wd_arr, t_idx),
                q_val=_safe_val(q_arr, t_idx),
                trx_osnr_val=_safe_val(trx_osnr_arr, t_idx),
                ber_val=_safe_val(ber_arr, t_idx),
                base_stats=base_stats,
                gs_9=gs_9,
            )

            base_matrix[t, 0] = torch.tensor([0.0] * NUM_DYNAMIC_FEATURES + [0.0, 0.0])
            base_matrix[t, 1] = torch.tensor([0.0] * NUM_DYNAMIC_FEATURES + [0.2, 0.15 + 0.70 * (1.0 / max(1, N - 1))])
            for n_idx in range(2, idx_preamp):
                n_name = nodes[n_idx]
                role_val = 0.8 if n_name.endswith("_Preamp") else (0.6 if n_name.endswith("_WSS") else 0.2)
                pos_coord = 0.15 + 0.70 * (float(n_idx) / max(1, N - 1))
                base_matrix[t, n_idx] = torch.tensor([0.0] * NUM_DYNAMIC_FEATURES + [role_val, pos_coord])

            pos_preamp = 0.15 + 0.70 * (float(idx_preamp) / max(1, N - 1))
            pos_wss = 0.15 + 0.70 * (float(idx_wss) / max(1, N - 1))
            for n_idx, r_val, p_val in (
                (idx_preamp, 0.8, pos_preamp),
                (idx_wss, 0.6, pos_wss),
                (idx_rx, 1.0, 1.0),
            ):
                base_matrix[t, n_idx] = torch.tensor(norm_9 + [r_val, p_val], dtype=torch.float32)
                phys_matrix[t, n_idx] = torch.tensor(phys_9, dtype=torch.float32)

        within_delta = (phys_matrix - phys_matrix[0:1]) * 5.0
        delta_matrix = within_delta + (0.35 * phys_matrix)
        x_matrix = torch.cat([base_matrix, delta_matrix], dim=-1)

        class_id_val = 0 if is_nominal else (1 if is_span_loss else 2)
        samples.append({
            "x": x_matrix,
            "edge_index": edge_index,
            "class_id": torch.tensor(class_id_val, dtype=torch.long),
            "event_labels": event_labels,
            "loc_target": loc_target,
            "path_name": path_name,
            "exp_tag": exp_tag,
            "culprit_idx": culprit_idx,
            "is_support_candidate": (start < chronological_split_idx),
        })

    return samples


def get_domain_masks(path_samples: List[Dict[str, Any]], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inactive_cls_mask = torch.tensor([False, False, True, True], dtype=torch.bool, device=device)
    path_name = path_samples[0].get("path_name", "888")
    nodes, _ = build_lightpath_graph(path_name)
    N = len(nodes)
    inactive_loc_mask = torch.ones(N, dtype=torch.bool, device=device)
    for idx, n_name in enumerate(nodes):
        if n_name.endswith("_Preamp") or idx == (N - 2):
            inactive_loc_mask[idx] = False
    return inactive_cls_mask, inactive_loc_mask


def adapt_inner_loop_masked(
    model: TemporalGNNMAML,
    support_samples: List[Dict[str, Any]],
    inactive_cls_mask: Optional[torch.Tensor] = None,
    inactive_loc_mask: Optional[torch.Tensor] = None,
    inner_lr: float = CANONICAL_EVAL["inner_lr"],
    inner_steps: int = CANONICAL_EVAL["inner_steps"],
    device: torch.device = torch.device("cpu"),
    loc_weight: float = CANONICAL_EVAL["loc_weight"],
) -> Dict[str, torch.Tensor]:
    adapted_params = {
        name: param.clone() for name, param in model.named_parameters() if param.requires_grad
    }
    if not support_samples or inner_steps <= 0:
        return adapted_params

    batched_support = _group_samples_by_graph(support_samples, device=device)
    total_samples = max(1, len(support_samples))
    use_cudnn = model.training or device.type != "cuda"
    class_weights = DEFAULT_CLASS_WEIGHTS.to(device)

    for _ in range(inner_steps):
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            total_supp_loss = torch.tensor(0.0, device=device)
            for x_b, edge_index, target_cls_b, target_loc_b, B in batched_support:
                logits_cls, logits_loc = model.forward(x_b, edge_index, params=adapted_params)
                if inactive_cls_mask is not None:
                    logits_cls = logits_cls.masked_fill(inactive_cls_mask.unsqueeze(0), -1e9)
                if inactive_loc_mask is not None:
                    logits_loc = logits_loc.masked_fill(inactive_loc_mask.unsqueeze(0), -1e9)
                loss, _, _ = compute_multitask_loss(
                    logits_cls,
                    logits_loc,
                    target_cls_b,
                    target_loc_b,
                    loc_weight=loc_weight,
                    class_weights=class_weights,
                )
                total_supp_loss = total_supp_loss + (loss * B)

            total_supp_loss = total_supp_loss / total_samples
            grads = torch.autograd.grad(
                total_supp_loss,
                adapted_params.values(),
                create_graph=False,
                allow_unused=True,
            )

        adapted_params = {
            name: (param - inner_lr * torch.clamp(grad, -5.0, 5.0)) if grad is not None else param
            for (name, param), grad in zip(adapted_params.items(), grads)
        }

    return adapted_params


def evaluate_query_in_minibatches(
    model: TemporalGNNMAML,
    query_pool: List[Dict[str, Any]],
    adapted_params: Optional[Dict[str, torch.Tensor]],
    inactive_cls_mask: Optional[torch.Tensor],
    inactive_loc_mask: Optional[torch.Tensor],
    nodes: List[str],
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[List[Any], List[Any], int, int, int, List[float]]:
    y_true, y_pred = [], []
    loc_correct, stage_correct, loc_total = 0, 0, 0
    latencies = []

    for i in range(0, len(query_pool), batch_size):
        chunk = query_pool[i : i + batch_size]
        batched_query = _group_samples_by_graph(chunk, device=device)

        with torch.no_grad():
            for x_b, edge_index, target_cls_b, target_loc_b, B in batched_query:
                t_start = time.perf_counter()
                logits_cls, logits_loc = model.forward(x_b, edge_index, params=adapted_params)
                if inactive_cls_mask is not None:
                    logits_cls = logits_cls.masked_fill(inactive_cls_mask.unsqueeze(0), float("-inf"))
                if inactive_loc_mask is not None:
                    logits_loc = logits_loc.masked_fill(inactive_loc_mask.unsqueeze(0), float("-inf"))
                t_elapsed = (time.perf_counter() - t_start) * 1000.0
                latencies.extend([t_elapsed / max(1, B)] * B)

                probs_np = torch.sigmoid(logits_cls).cpu().numpy()
                preds = (probs_np >= 0.50).astype(int)
                trues = target_cls_b.int().cpu().numpy()

                for b in range(B):
                    y_true.append(trues[b])
                    y_pred.append(preds[b])
                    if trues[b].sum() > 0 and target_loc_b[b].sum() > 0:
                        loc_total += 1
                        pred_top1 = int(torch.argmax(logits_loc[b]).item())
                        true_top1 = int(torch.argmax(target_loc_b[b]).item())
                        if target_loc_b[b, pred_top1].item() > 0.5:
                            loc_correct += 1
                        if get_observable_stage_group(pred_top1, nodes) == get_observable_stage_group(true_top1, nodes):
                            stage_correct += 1

    return y_true, y_pred, loc_correct, stage_correct, loc_total, latencies


def partition_path_support_query(
    path_samples: List[Dict[str, Any]],
    k_shot: int,
    run_idx: int = 0,
    support_sampling: str = "balanced",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    unseen_query_pool = [s for s in path_samples if not s.get("is_support_candidate", False)]
    if not unseen_query_pool:
        unseen_query_pool = path_samples
    if k_shot <= 0:
        return [], unseen_query_pool

    cand_pool = [s for s in path_samples if s.get("is_support_candidate", True)]
    if not cand_pool:
        cand_pool = path_samples

    by_class: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for s in cand_pool:
        by_class[int(s["class_id"].item())].append(s)

    rng = np.random.default_rng(42 + run_idx * 997)
    supp_pool: List[Dict[str, Any]] = []
    supp_ids = set()

    if support_sampling == "natural":
        total_budget = min(len(cand_pool), k_shot * max(1, len(by_class)))
        chosen_indices = rng.choice(len(cand_pool), size=total_budget, replace=False)
        for idx_pick in chosen_indices:
            chosen = cand_pool[int(idx_pick)]
            if id(chosen) not in supp_ids:
                supp_pool.append(chosen)
                supp_ids.add(id(chosen))
        query_pool = [s for s in unseen_query_pool if id(s) not in supp_ids]
        return supp_pool, query_pool

    for cid, pool in sorted(by_class.items()):
        if cid == 1:
            att_by_loc: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for s in pool:
                att_by_loc[int(s.get("culprit_idx", -1))].append(s)
            loc_keys = sorted(att_by_loc.keys())
            picked = 0
            round_idx = 0
            while picked < k_shot and round_idx < max(len(v) for v in att_by_loc.values()):
                for lk in loc_keys:
                    if picked >= k_shot:
                        break
                    l_pool = att_by_loc[lk]
                    idx_pick = int(rng.integers(0, len(l_pool)))
                    chosen = l_pool[idx_pick]
                    if id(chosen) not in supp_ids:
                        supp_pool.append(chosen)
                        supp_ids.add(id(chosen))
                        picked += 1
                round_idx += 1
        else:
            k_actual = min(k_shot, len(pool))
            chosen_indices = rng.choice(len(pool), size=k_actual, replace=False)
            for idx_pick in chosen_indices:
                chosen = pool[int(idx_pick)]
                if id(chosen) not in supp_ids:
                    supp_pool.append(chosen)
                    supp_ids.add(id(chosen))

    query_pool = [s for s in unseen_query_pool if id(s) not in supp_ids]
    return supp_pool, query_pool


def _aggregate_protocol_runs(
    run_records: List[Tuple[List[Any], List[Any], int, int, int, List[float]]],
    k: int,
) -> Dict[str, Any]:
    run_accs, run_bals, run_f1s, run_locs, run_stages, run_lats = [], [], [], [], [], []
    pooled_yt, pooled_yp = [], []
    for yt, yp, lc, sc, lt, lats in run_records:
        gm = compute_single_fault_metrics(yt, yp)
        run_accs.append(float(gm["accuracy"]))
        run_bals.append(float(gm["balanced_accuracy"]))
        run_f1s.append(float(gm["macro_f1"]))
        run_locs.append((lc / max(1, lt)) * 100.0 if lt > 0 else 100.0)
        run_stages.append((sc / max(1, lt)) * 100.0 if lt > 0 else 100.0)
        run_lats.append(float(np.mean(lats)) if lats else 0.0)
        pooled_yt.extend(yt)
        pooled_yp.extend(yp)

    pooled = compute_single_fault_metrics(pooled_yt, pooled_yp)
    return {
        "k_shot": k,
        "num_runs": len(run_records),
        "accuracy": round(float(np.mean(run_accs)), 2) if run_accs else 0.0,
        "accuracy_std": round(float(np.std(run_accs)), 2) if run_accs else 0.0,
        "balanced_accuracy": round(float(np.mean(run_bals)), 2) if run_bals else 0.0,
        "balanced_accuracy_std": round(float(np.std(run_bals)), 2) if run_bals else 0.0,
        "macro_f1": round(float(np.mean(run_f1s)), 4) if run_f1s else 0.0,
        "macro_f1_std": round(float(np.std(run_f1s)), 4) if run_f1s else 0.0,
        "top1_localization_accuracy": round(float(np.mean(run_locs)), 2) if run_locs else 0.0,
        "top1_localization_accuracy_std": round(float(np.std(run_locs)), 2) if run_locs else 0.0,
        "stage_localization_accuracy": round(float(np.mean(run_stages)), 2) if run_stages else 0.0,
        "stage_localization_accuracy_std": round(float(np.std(run_stages)), 2) if run_stages else 0.0,
        "mean_latency_ms": round(float(np.mean(run_lats)), 2) if run_lats else 0.0,
        "per_class_pooled": pooled["per_class"],
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate MAML strictly on untouched real-world NICT hardware logs.")
    parser.add_argument("--nict_dir", "--data_dir", dest="nict_dir", type=str, default=None)
    parser.add_argument("--weights_path", "--checkpoint", dest="weights_path", type=str, default="data/weights/maml_best_model.pth")
    parser.add_argument("--k_shots", "--k_shot", dest="k_shots", type=int, nargs="+", default=[0, 1, 3, 5])
    parser.add_argument("--num_runs", type=int, default=10)
    parser.add_argument("--inner_lr", type=float, default=CANONICAL_EVAL["inner_lr"])
    parser.add_argument("--inner_steps", type=int, default=CANONICAL_EVAL["inner_steps"])
    parser.add_argument("--loc_weight", type=float, default=CANONICAL_EVAL["loc_weight"])
    parser.add_argument("--telemetry_mask_mode", type=str, default="receiver_only", choices=["receiver_only", "sparse_opm_3link", "sparse_opm_2link", "full", "full_monitoring"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_report", type=str, default="data/nict_full_real_world_evaluation_report.json")
    parser.add_argument("--output_csv", type=str, default=None)
    parser.add_argument("--fuse_888_old_multimonitor", action="store_true", default=False)
    parser.add_argument("--require_q_for_wss", action="store_true", default=False)
    parser.add_argument("--require_complete_telemetry", action="store_true", default=False)
    parser.add_argument("--support_sampling", type=str, default="balanced", choices=["balanced", "natural"])
    args = parser.parse_args()

    device = torch.device(args.device if (torch.cuda.is_available() and args.device == "cuda") else "cpu")
    try:
        nict_dir = find_nict_root_dir(args.nict_dir)
    except FileNotFoundError:
        logger.warning(
            "NICT dataset not found (third-party dataset; place at data/NICT_dataset_organized or pass --nict_dir). Skipping."
        )
        return

    if not os.path.exists(args.weights_path):
        raise FileNotFoundError(f"Model checkpoint not found: {args.weights_path}")

    ckpt = torch.load(args.weights_path, map_location=device)
    model = TemporalGNNMAML.from_checkpoint_dict(ckpt, device=device, dropout=0.0)
    ckpt_std = ckpt.get("baseline_std")
    model.eval()

    logger.info("PURE UNTOUCHED NICT HARDWARE EVALUATION (ZERO RAMP, ZERO WANDER, ZERO OVERRIDES, CANONICAL MAML)")
    logger.info(f"Weights: {args.weights_path} | K-shots: {args.k_shots} | inner_lr={args.inner_lr}, inner_steps={args.inner_steps}")

    experiments = scan_and_group_nict_experiments(
        nict_dir,
        fuse_888_old_multimonitor=args.fuse_888_old_multimonitor,
        require_q_for_wss=args.require_q_for_wss,
        require_complete_telemetry=args.require_complete_telemetry,
    )
    nominal_baselines = compute_split_nominal_baselines(experiments)
    per_node_888_old = compute_888_old_per_node_baselines(experiments, nominal_baselines) if args.fuse_888_old_multimonitor else {}

    samples_by_path: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    total_samples_count = 0
    for exp_key, file_dict in experiments.items():
        if args.fuse_888_old_multimonitor and exp_key[1] == "888_old" and exp_key[2].endswith("_MULTI"):
            samples = extract_888_old_multimonitor_samples(exp_key, file_dict, per_node_888_old, window_t=10, stride=30, global_std=ckpt_std)
        else:
            samples = extract_experiment_samples(exp_key, file_dict, nominal_baselines, window_t=10, stride=30, global_std=ckpt_std)
        if samples:
            samples_by_path[exp_key[1]].extend(samples)
            total_samples_count += len(samples)

    per_path_reports: Dict[str, Dict[str, Any]] = {}
    global_runs_scoped: Dict[Tuple[int, int], List[Any]] = defaultdict(lambda: [[], [], 0, 0, 0, []])
    global_runs_open: Dict[Tuple[int, int], List[Any]] = defaultdict(lambda: [[], [], 0, 0, 0, []])

    for path_name in sorted(samples_by_path.keys()):
        path_samples = samples_by_path[path_name]
        inactive_cls_mask, inactive_loc_mask = get_domain_masks(path_samples, device=device)
        nodes_list, _ = build_lightpath_graph(path_name)

        per_path_reports[path_name] = {
            "nodes": nodes_list,
            "total_windows": len(path_samples),
            "nominal_windows": sum(1 for s in path_samples if s["event_labels"].sum() == 0),
            "span_attenuation_windows": sum(1 for s in path_samples if s["event_labels"][0] == 1.0),
            "wss_detuning_windows": sum(1 for s in path_samples if s["event_labels"][1] == 1.0),
            "domain_scoped": {},
            "open_world": {},
        }

        for k in args.k_shots:
            n_runs = 1 if k == 0 else max(1, args.num_runs)
            scoped_recs, open_recs = [], []
            for r_idx in range(n_runs):
                supp_pool, query_pool = partition_path_support_query(
                    path_samples, k_shot=k, run_idx=r_idx, support_sampling=args.support_sampling
                )
                adapted_scoped = (
                    adapt_inner_loop_masked(model, supp_pool, inactive_cls_mask, inactive_loc_mask, args.inner_lr, args.inner_steps, device, args.loc_weight)
                    if (k > 0 and supp_pool) else None
                )
                adapted_open = (
                    adapt_inner_loop_masked(model, supp_pool, None, None, args.inner_lr, args.inner_steps, device, args.loc_weight)
                    if (k > 0 and supp_pool) else None
                )

                rec_s = evaluate_query_in_minibatches(model, query_pool, adapted_scoped, inactive_cls_mask, inactive_loc_mask, nodes_list, device)
                rec_o = evaluate_query_in_minibatches(model, query_pool, adapted_open, None, None, nodes_list, device)
                scoped_recs.append(rec_s)
                open_recs.append(rec_o)

                for slot, rec in ((global_runs_scoped[(k, r_idx)], rec_s), (global_runs_open[(k, r_idx)], rec_o)):
                    slot[0].extend(rec[0])
                    slot[1].extend(rec[1])
                    slot[2] += rec[2]
                    slot[3] += rec[3]
                    slot[4] += rec[4]
                    slot[5].extend(rec[5])

            m_s = _aggregate_protocol_runs(scoped_recs, k)
            m_o = _aggregate_protocol_runs(open_recs, k)
            per_path_reports[path_name]["domain_scoped"][f"{k}_shot"] = m_s
            per_path_reports[path_name]["open_world"][f"{k}_shot"] = m_o
            logger.info(
                f"  [{path_name:<8}] K={k} | Domain-Scoped: Acc={m_s['accuracy']:>5.2f}±{m_s['accuracy_std']:>4.2f}% F1={m_s['macro_f1']:.4f} Loc={m_s['top1_localization_accuracy']:>5.2f}% "
                f"| Open-World (Unmasked): Acc={m_o['accuracy']:>5.2f}±{m_o['accuracy_std']:>4.2f}% F1={m_o['macro_f1']:.4f} Loc={m_o['top1_localization_accuracy']:>5.2f}%"
            )

    overall_scoped, overall_open = {}, {}
    for k in args.k_shots:
        n_runs = 1 if k == 0 else max(1, args.num_runs)
        overall_scoped[f"{k}_shot"] = _aggregate_protocol_runs([tuple(global_runs_scoped[(k, r)]) for r in range(n_runs)], k)
        overall_open[f"{k}_shot"] = _aggregate_protocol_runs([tuple(global_runs_open[(k, r)]) for r in range(n_runs)], k)
        ms, mo = overall_scoped[f"{k}_shot"], overall_open[f"{k}_shot"]
        logger.info(
            f"OVERALL K={k} | Domain-Scoped: Acc={ms['accuracy']:.2f}±{ms['accuracy_std']:.2f}% BalAcc={ms['balanced_accuracy']:.2f}% F1={ms['macro_f1']:.4f} Loc={ms['top1_localization_accuracy']:.2f}% "
            f"| Open-World: Acc={mo['accuracy']:.2f}±{mo['accuracy_std']:.2f}% BalAcc={mo['balanced_accuracy']:.2f}% F1={mo['macro_f1']:.4f} Loc={mo['top1_localization_accuracy']:.2f}%"
        )

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "pure_untouched_nict_canonical_maml",
        "weights_path": args.weights_path,
        "telemetry_mask_mode": args.telemetry_mask_mode,
        "require_complete_telemetry": args.require_complete_telemetry,
        "require_q_for_wss": args.require_q_for_wss,
        "fuse_888_old_multimonitor": args.fuse_888_old_multimonitor,
        "support_sampling": args.support_sampling,
        "adaptation_config": {"inner_lr": args.inner_lr, "inner_steps": args.inner_steps, "loc_weight": args.loc_weight},
        "total_experiments_evaluated": len(experiments),
        "total_physical_samples": total_samples_count,
        "overall_domain_scoped": overall_scoped,
        "overall_open_world": overall_open,
        "per_topology_benchmarks": per_path_reports,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_report)), exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if args.output_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
        with open(args.output_csv, "w", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            writer.writerow([
                "path_name", "k_shot", "protocol", "accuracy", "accuracy_std",
                "balanced_accuracy", "macro_f1", "exact_loc_acc", "stage_loc_acc", "mean_latency_ms",
            ])
            for p_name, p_rep in per_path_reports.items():
                for proto in ("domain_scoped", "open_world"):
                    for k in args.k_shots:
                        mk = p_rep[proto].get(f"{k}_shot", {})
                        writer.writerow([
                            p_name, k, proto, mk.get("accuracy", 0.0), mk.get("accuracy_std", 0.0),
                            mk.get("balanced_accuracy", 0.0), mk.get("macro_f1", 0.0),
                            mk.get("top1_localization_accuracy", 0.0), mk.get("stage_localization_accuracy", 0.0),
                            mk.get("mean_latency_ms", 0.0),
                        ])

    logger.info(f"Saved pure NICT evaluation report to: {args.output_report}")


if __name__ == "__main__":
    main()
