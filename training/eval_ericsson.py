from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.gnn_maml import (
    FEATURE_DIM,
    NUM_DYNAMIC_FEATURES,
    NUM_FAILURE_CLASSES,
    TemporalGNNMAML,
    _expand_legacy_stat_vec,
)
from training.eval_config import CANONICAL_EVAL
from training.train_maml import (
    _group_samples_by_graph,
)
from training.eval_nict import (
    CALIBRATION_SPLIT_FRAC,
    adapt_inner_loop_masked,
    compute_single_fault_metrics,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger("eval_external_softfailure")


def q_from_ber(ber: float) -> float:
    ber_safe = max(float(ber), 1e-14)
    t = math.sqrt(-2.0 * math.log(2.0 * ber_safe))
    q_lin = t - ((0.010328 * t + 0.802853) * t + 2.515517) / (
        ((0.001308 * t + 0.189269) * t + 1.432788) * t + 1.0
    )
    q_lin = max(1.0, min(20.0, q_lin))
    return float(20.0 * math.log10(q_lin))


def parse_softfailure_to_samples(
    csv_path: str,
    window_t: int = 10,
    stride: int = 10,
    norm_mode: str = "task_relative",
    global_std: Optional[torch.Tensor] = None,
) -> List[Dict[str, Any]]:
    logger.info(f"Loading external dataset from {csv_path} ...")
    df = pd.read_csv(csv_path)

    node_order = ["SPO1/18/11", "Ampli1", "Ampli2", "Ampli3", "Ampli4", "SPO2/18/11"]
    N = len(node_order)

    timestamps = sorted(df["Timestamp"].unique())
    logger.info(f"Loaded {len(df)} rows across {len(timestamps)} unique timesteps.")

    grouped = {t: sub_df.set_index("ID") for t, sub_df in df.groupby("Timestamp")}

    time_matrices = []
    has_fault_step = []

    for ts in timestamps:
        sub = grouped[ts]
        feat_rows = []
        is_fault = False

        for n_name in node_order:
            if n_name in sub.index:
                row = sub.loc[n_name]
                if n_name.startswith("Ampli"):
                    p_in = float(row.get("InputPower", 0.0)) if pd.notna(row.get("InputPower")) else 0.0
                    p_sig = p_in
                    p_noise = 0.0
                    osnr = 0.0
                    q_val = 0.0
                    log_ber = 0.0
                    evm_val = 0.0
                    role_idx = 2.0 / 5.0
                    mask_flag = 1.0
                elif n_name == "SPO1/18/11":
                    p_sig = 0.0
                    p_noise = 0.0
                    osnr = 0.0
                    q_val = 0.0
                    log_ber = 0.0
                    evm_val = 0.0
                    role_idx = 0.0 / 5.0
                    mask_flag = 0.0
                else:
                    ber_raw = float(row.get("BER", 2.2e-7)) if pd.notna(row.get("BER")) else 2.2e-7
                    osnr_raw = float(row.get("OSNR", 25.4)) if pd.notna(row.get("OSNR")) else 25.4
                    p_sig = 0.0
                    p_noise = -osnr_raw
                    osnr = osnr_raw
                    q_val = q_from_ber(ber_raw)
                    log_ber = math.log10(max(ber_raw, 1e-14)) / 14.0
                    evm_val = min(65.0, 100.0 / max(1e-2, 10.0 ** (q_val / 20.0)))
                    role_idx = 5.0 / 5.0
                    mask_flag = 0.0

                if pd.notna(row.get("Failure")) and float(row.get("Failure")) == 1.0:
                    is_fault = True
            else:
                p_sig, p_noise, osnr, q_val, log_ber, evm_val = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                role_idx, mask_flag = 2.0 / 5.0, 1.0

            feat_rows.append([
                p_sig / 20.0,
                p_noise / 50.0,
                osnr / 40.0,
                osnr / 40.0,
                0.0,
                q_val / 20.0,
                log_ber,
                evm_val / 50.0,
                0.0,
                role_idx,
                mask_flag,
            ])

        time_matrices.append(feat_rows)
        has_fault_step.append(is_fault)

    time_matrices_np = np.array(time_matrices, dtype=np.float32)
    total_T = len(time_matrices_np)
    has_fault_arr = np.array(has_fault_step, dtype=bool)

    nom_indices = np.where(~has_fault_arr)[0]
    n_cal = max(10, int(len(nom_indices) * CALIBRATION_SPLIT_FRAC))
    cal_indices = nom_indices[:n_cal]
    cal_max_step = int(cal_indices[-1]) if len(cal_indices) > 0 else 0
    nom_base = time_matrices_np[cal_indices].mean(axis=0)

    gs_np = None
    if norm_mode == "global_nominal" and global_std is not None:
        gs_8 = _expand_legacy_stat_vec(global_std.cpu(), is_mean=False)
        gs_np = np.maximum(gs_8.numpy(), 0.05).reshape(1, 1, NUM_DYNAMIC_FEATURES)

    srcs, dsts = [], []
    for i in range(N - 1):
        srcs.extend([i, i + 1])
        dsts.extend([i + 1, i])
    for i in range(N):
        srcs.append(i)
        dsts.append(i)
    edge_index = torch.tensor([srcs, dsts], dtype=torch.long)

    samples = []
    for start in range(cal_max_step + 1, total_T - window_t + 1, stride):
        w_slice = time_matrices_np[start : start + window_t].copy()
        fault_in_window = any(has_fault_step[start : start + window_t])

        w_slice[:, :, :NUM_DYNAMIC_FEATURES] = w_slice[:, :, :NUM_DYNAMIC_FEATURES] - nom_base[:, :NUM_DYNAMIC_FEATURES]
        phys_t = torch.tensor(w_slice[:, :, :NUM_DYNAMIC_FEATURES].copy(), dtype=torch.float32)
        if gs_np is not None:
            w_slice[:, :, :NUM_DYNAMIC_FEATURES] = w_slice[:, :, :NUM_DYNAMIC_FEATURES] / gs_np

        pos_idx = NUM_DYNAMIC_FEATURES + 1
        for i in range(N):
            if i == 0:
                w_slice[:, i, pos_idx] = 0.0
            elif i == N - 1:
                w_slice[:, i, pos_idx] = 1.0
            else:
                w_slice[:, i, pos_idx] = 0.15 + 0.70 * (float(i) / max(1, N - 1))

        base_t = torch.tensor(w_slice, dtype=torch.float32)
        within_delta = (phys_t - phys_t[0:1]) * 5.0
        delta_t = (phys_t * 0.35) + within_delta
        x_matrix = torch.cat([base_t, delta_t], dim=-1)

        event_labels = torch.zeros(NUM_FAILURE_CLASSES, dtype=torch.float32)
        loc_target = torch.zeros(N, dtype=torch.float32)

        if fault_in_window:
            event_labels[0] = 1.0
            loc_target[1] = 1.0

        samples.append({
            "x": x_matrix,
            "edge_index": edge_index,
            "class_id": torch.tensor(1 if fault_in_window else 0, dtype=torch.long),
            "event_labels": event_labels,
            "loc_target": loc_target,
            "node_names": node_order,
        })

    logger.info(
        f"Extracted {len(samples)} unseen temporal task windows after split calibration "
        f"(stride={stride}, window={window_t})."
    )
    return samples


def main():
    parser = argparse.ArgumentParser(description="Evaluate MAML model on external SoftFailure_dataset.csv.")
    parser.add_argument("--csv_path", type=str, default="data/SoftFailure_dataset.csv")
    parser.add_argument("--weights_path", type=str, default="data/weights/maml_best_model.pth")
    parser.add_argument("--norm_mode", type=str, default="auto", choices=["auto", "task_relative", "global_nominal"])
    parser.add_argument("--k_shots", type=int, nargs="+", default=[0, 1, 3, 5])
    parser.add_argument("--num_runs", type=int, default=10, help="Number of independent K-shot support-set evaluation runs (default: 10)")
    parser.add_argument("--inner_lr", type=float, default=CANONICAL_EVAL["inner_lr"])
    parser.add_argument("--inner_steps", type=int, default=CANONICAL_EVAL["inner_steps"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_report", type=str, default="data/external_softfailure_evaluation_report.json")
    parser.add_argument("--support_sampling", type=str, default="balanced", choices=["balanced", "natural"])
    args = parser.parse_args()

    device = torch.device(args.device if (torch.cuda.is_available() and args.device == "cuda") else "cpu")

    logger.info(f"Evaluating Ericsson SPO 1400 | csv={args.csv_path}, weights={args.weights_path}, device={device}")

    if not os.path.exists(args.weights_path):
        raise FileNotFoundError(f"Model weights not found: {args.weights_path} (refusing random-weights fallback).")

    active_norm_mode = args.norm_mode
    ckpt = torch.load(args.weights_path, map_location=device)
    model = TemporalGNNMAML.from_checkpoint_dict(ckpt, device=device, dropout=0.0)
    ckpt_norm = ckpt.get("norm_mode", "global_nominal")
    if ckpt_norm == "task_relative":
        ckpt_norm = "global_nominal"
    if active_norm_mode == "auto":
        active_norm_mode = ckpt_norm
    ckpt_std = ckpt.get("baseline_std")
    logger.info(
        f"Loaded model weights from {args.weights_path} "
        f"(InDim: {getattr(model, 'in_dim', '?')}, GAT: {getattr(model, 'num_gat_layers', '?')}, Norm: {active_norm_mode})"
    )

    model.eval()

    all_samples = parse_softfailure_to_samples(
        args.csv_path, window_t=10, stride=10, norm_mode=active_norm_mode, global_std=ckpt_std
    )

    nominal_pool = [s for s in all_samples if s["event_labels"].sum() == 0]
    fault_pool = [s for s in all_samples if s["event_labels"].sum() > 0]
    logger.info(f"Unseen Query/Support Pool: {len(nominal_pool)} Nominal windows, {len(fault_pool)} Fault windows.")

    inactive_cls_mask = torch.tensor([False, False, True, True], dtype=torch.bool, device=device)
    inactive_loc_mask = torch.tensor([True, False, False, False, False, True], dtype=torch.bool, device=device)

    nom_cut = max(1, int(len(nominal_pool) * 0.35))
    flt_cut = max(1, int(len(fault_pool) * 0.35))
    nom_cand, nom_query = nominal_pool[:nom_cut], nominal_pool[nom_cut:]
    flt_cand, flt_query = fault_pool[:flt_cut], fault_pool[flt_cut:]
    if not nom_query:
        nom_query = nominal_pool
    if not flt_query:
        flt_query = fault_pool

    results_by_shot = {}
    results_open_world = {}

    for k in args.k_shots:
        n_runs = 1 if k == 0 else max(1, args.num_runs)
        for proto_name, cls_m, loc_m, out_dict in (
            ("domain_scoped", inactive_cls_mask, inactive_loc_mask, results_by_shot),
            ("open_world", None, None, results_open_world),
        ):
            run_accs: List[float] = []
            run_bals: List[float] = []
            run_f1s: List[float] = []
            run_locs: List[float] = []
            pooled_y_true: List[np.ndarray] = []
            pooled_y_pred: List[np.ndarray] = []
            per_class_f1_runs: Dict[str, List[float]] = {}

            for r_idx in range(n_runs):
                if k > 0:
                    if args.support_sampling == "natural":
                        nat_cand = nom_cand + flt_cand
                        rng = np.random.default_rng(42 + r_idx * 997)
                        total_budget = min(len(nat_cand), 2 * k)
                        idx_nat = rng.choice(len(nat_cand), size=total_budget, replace=False)
                        supp_samples = [nat_cand[int(idx)] for idx in idx_nat]
                    elif r_idx == 0:
                        s_nom = [nom_cand[min(i * max(1, len(nom_cand) // k), len(nom_cand) - 1)] for i in range(k)] if nom_cand else []
                        s_flt = [flt_cand[min(i * max(1, len(flt_cand) // k), len(flt_cand) - 1)] for i in range(k)] if flt_cand else []
                        supp_samples = s_nom + s_flt
                    else:
                        rng = np.random.default_rng(42 + r_idx * 997)
                        idx_nom = rng.choice(len(nom_cand), size=min(k, len(nom_cand)), replace=len(nom_cand) < k)
                        idx_flt = rng.choice(len(flt_cand), size=min(k, len(flt_cand)), replace=len(flt_cand) < k)
                        s_nom = [nom_cand[int(idx)] for idx in idx_nom]
                        s_flt = [flt_cand[int(idx)] for idx in idx_flt]
                        supp_samples = s_nom + s_flt
                    query_samples = nom_query + flt_query
                    adapted_params = adapt_inner_loop_masked(
                        model=model,
                        support_samples=supp_samples,
                        inactive_cls_mask=cls_m,
                        inactive_loc_mask=loc_m,
                        inner_lr=args.inner_lr,
                        inner_steps=args.inner_steps,
                        device=device,
                        loc_weight=CANONICAL_EVAL["loc_weight"],
                    )
                else:
                    adapted_params = None
                    query_samples = nom_query + flt_query

                y_true, y_pred = [], []
                loc_correct, loc_total = 0, 0
                batch_size = 128

                with torch.no_grad():
                    for i in range(0, len(query_samples), batch_size):
                        chunk = query_samples[i : i + batch_size]
                        batched_query = _group_samples_by_graph(chunk, device=device)
                        for x_b, edge_index, target_cls_b, target_loc_b, B in batched_query:
                            logits_cls, logits_loc = model.forward(x_b, edge_index, params=adapted_params)
                            if cls_m is not None:
                                logits_cls = logits_cls.masked_fill(cls_m.unsqueeze(0), float("-inf"))
                            if loc_m is not None:
                                logits_loc = logits_loc.masked_fill(loc_m.unsqueeze(0), float("-inf"))
                            probs_np = torch.sigmoid(logits_cls).cpu().numpy()
                            preds = (probs_np >= 0.50).astype(int)
                            trues = target_cls_b.int().cpu().numpy()

                            for b in range(B):
                                y_true.append(trues[b])
                                y_pred.append(preds[b])
                                if trues[b].sum() > 0 and target_loc_b[b].sum() > 0:
                                    loc_total += 1
                                    pred_top1 = int(torch.argmax(logits_loc[b]).item())
                                    if target_loc_b[b, pred_top1].item() > 0.5:
                                        loc_correct += 1

                pooled_y_true.extend(y_true)
                pooled_y_pred.extend(y_pred)
                r_metrics = compute_single_fault_metrics(y_true, y_pred)
                loc_acc = (loc_correct / max(1, loc_total)) * 100.0 if loc_total > 0 else 100.0
                run_accs.append(float(r_metrics["accuracy"]))
                run_bals.append(float(r_metrics.get("balanced_accuracy", r_metrics["accuracy"])))
                run_f1s.append(float(r_metrics["macro_f1"]))
                run_locs.append(float(loc_acc))
                for cname, cvals in r_metrics.get("per_class", {}).items():
                    per_class_f1_runs.setdefault(cname, []).append(float(cvals.get("f1_score", 0.0)))

            pooled_metrics = compute_single_fault_metrics(pooled_y_true, pooled_y_pred)
            pooled_per_class = pooled_metrics.get("per_class", {})
            for cname, cvals in pooled_per_class.items():
                f1_list = per_class_f1_runs.get(cname, [])
                cvals["f1_run_mean"] = round(float(np.mean(f1_list)), 4) if f1_list else 0.0
                cvals["f1_run_std"] = round(float(np.std(f1_list)), 4) if f1_list else 0.0

            metrics = dict(pooled_metrics)
            metrics["per_class"] = pooled_per_class
            metrics["per_class_aggregation"] = "pooled_over_all_runs"
            metrics["k_shot"] = k
            metrics["num_runs"] = n_runs
            metrics["accuracy"] = round(float(np.mean(run_accs)), 2)
            metrics["accuracy_std"] = round(float(np.std(run_accs)), 2)
            metrics["balanced_accuracy"] = round(float(np.mean(run_bals)), 2)
            metrics["balanced_accuracy_std"] = round(float(np.std(run_bals)), 2)
            metrics["macro_f1"] = round(float(np.mean(run_f1s)), 4)
            metrics["macro_f1_std"] = round(float(np.std(run_f1s)), 4)
            metrics["top1_localization_accuracy"] = round(float(np.mean(run_locs)), 2)
            metrics["top1_localization_accuracy_std"] = round(float(np.std(run_locs)), 2)
            out_dict[f"{k}_shot"] = metrics

            logger.info(
                f"[{proto_name:<13}] K = {k:02d}-Shot ({n_runs:2d} runs) | Acc: {metrics['accuracy']:>6.2f}+/-{metrics['accuracy_std']:>4.2f}% | "
                f"Bal-Acc: {metrics['balanced_accuracy']:>6.2f}+/-{metrics['balanced_accuracy_std']:>4.2f}% | "
                f"Macro-F1: {metrics['macro_f1']:>6.4f}+/-{metrics['macro_f1_std']:>5.4f} | "
                f"Exact Loc (Ampli1): {metrics['top1_localization_accuracy']:>6.2f}+/-{metrics['top1_localization_accuracy_std']:>4.2f}%"
            )

    out_dir = os.path.dirname(os.path.abspath(args.output_report))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": args.csv_path,
                "weights_path": args.weights_path,
                "support_sampling": args.support_sampling,
                "protocol": "pure_untouched_ericsson_canonical_maml",
                "benchmarks": results_by_shot,
                "benchmarks_open_world": results_open_world,
            },
            f,
            indent=2,
        )

    logger.info(f"Results exported to {args.output_report}")


if __name__ == "__main__":
    main()
