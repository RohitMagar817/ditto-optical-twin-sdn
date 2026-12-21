#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import logging
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.gnn_maml import (
    FEATURE_DIM,
    NUM_FAILURE_CLASSES,
    TemporalGNNMAML,
    compute_multitask_loss,
)
from training.eval_config import CANONICAL_EVAL
from training.eval_maml import (
    compute_classification_metrics,
    evaluate_k_shot_adaptation_parallel,
)
from training.train_maml import (
    DEFAULT_CLASS_WEIGHTS,
    _ensure_task_tensors,
    _group_samples_by_graph,
    compute_nominal_baseline_stats,
    compute_nominal_baseline_stats_streaming,
    partition_task_support_query,
    stream_and_preconvert_tasks,
    stream_tasks_from_jsonl,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
)
logger = logging.getLogger("baselines_and_ablations")


def _extract_tabular_feature(sample_tensor: Dict[str, torch.Tensor]) -> np.ndarray:
    x = sample_tensor["x"].detach().cpu().numpy()
    rx_seq = x[:, -1, :]
    rx_last = rx_seq[-1]
    rx_mean = rx_seq.mean(axis=0)
    rx_delta = rx_seq[-1] - rx_seq[0]
    graph_last = x[-1]
    return np.concatenate(
        [rx_last, rx_mean, rx_delta, graph_last.mean(axis=0), graph_last.max(axis=0), graph_last.min(axis=0)],
        axis=0,
    ).astype(np.float32)


def _extract_multilabel_target(sample_tensor: Dict[str, torch.Tensor]) -> np.ndarray:
    return (sample_tensor["event_labels"].detach().cpu().numpy() >= 0.5).astype(np.int32)


def _evaluate_rule_based_nms(test_tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    y_true_all, y_pred_all = [], []
    loc_correct, loc_total = 0, 0
    for t in test_tasks:
        for s in t["tensor_samples"]:
            y_true = _extract_multilabel_target(s)
            x_np = s["x"].detach().cpu().numpy()
            rx = x_np[-1, -1, :]
            p_sig, p_noise, osa_osnr, _, _, q_val, log_ber, evm = rx[:8]
            bw_3db = rx[8] if len(rx) > 8 else 0.0
            pred = np.zeros(NUM_FAILURE_CLASSES, dtype=np.int32)
            if (osa_osnr < -1.5) or (p_sig < -1.5):
                pred[0] = 1
            if (q_val < -1.5 or evm > 1.5 or bw_3db < -1.5) and (osa_osnr > -1.0):
                pred[1] = 1
            if (p_noise > 1.5) and (p_sig > -1.5):
                pred[2] = 1
            if (q_val < -3.0) and (log_ber > 2.5):
                pred[3] = 1
            y_true_all.append(y_true.tolist())
            y_pred_all.append(pred.tolist())
            loc_t = s["loc_target"].detach().cpu().numpy()
            if y_true.sum() > 0 and loc_t.sum() > 0:
                loc_total += 1
                n_dyn = min(9, x_np.shape[-1])
                is_obs = np.any(np.abs(x_np[-1, :, :n_dyn]) > 1e-6, axis=-1)
                scores = np.where(is_obs, -x_np[-1, :, 0] - x_np[-1, :, 2], -1e9)
                if int(np.argmax(scores)) == int(np.argmax(loc_t)):
                    loc_correct += 1
    metrics = compute_classification_metrics(y_true_all, y_pred_all)
    loc_acc = (100.0 * loc_correct / max(1, loc_total)) if loc_total > 0 else 0.0
    return {
        "accuracy": float(metrics["accuracy"]),
        "hamming_accuracy": float(metrics.get("hamming_accuracy", metrics["accuracy"])),
        "macro_f1": float(metrics["macro_f1"]),
        "top1_localization_accuracy": float(loc_acc),
    }


def _evaluate_random_forest(
    train_tasks: List[Dict[str, Any]],
    test_tasks: List[Dict[str, Any]],
    seed: int,
) -> Optional[Dict[str, Any]]:
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.multioutput import MultiOutputClassifier
    except ImportError:
        return None
    X_tr = np.asarray([_extract_tabular_feature(s) for t in train_tasks for s in t["tensor_samples"]], dtype=np.float32)
    Y_tr = np.asarray([_extract_multilabel_target(s) for t in train_tasks for s in t["tensor_samples"]], dtype=np.int32)
    X_te = np.asarray([_extract_tabular_feature(s) for t in test_tasks for s in t["tensor_samples"]], dtype=np.float32)
    Y_te = np.asarray([_extract_multilabel_target(s) for t in test_tasks for s in t["tensor_samples"]], dtype=np.int32)
    clf = MultiOutputClassifier(
        RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    )
    clf.fit(X_tr, Y_tr)
    preds = clf.predict(X_te)
    metrics = compute_classification_metrics(Y_te.tolist(), preds.tolist())
    return {
        "accuracy": float(metrics["accuracy"]),
        "hamming_accuracy": float(metrics.get("hamming_accuracy", metrics["accuracy"])),
        "macro_f1": float(metrics["macro_f1"]),
        "top1_localization_accuracy": None,
    }


class StandardANN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = NUM_FAILURE_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _evaluate_standard_ann(
    train_tasks: List[Dict[str, Any]],
    test_tasks: List[Dict[str, Any]],
    device: torch.device,
    epochs: int,
    seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    X_tr = torch.tensor(np.asarray([_extract_tabular_feature(s) for t in train_tasks for s in t["tensor_samples"]]), dtype=torch.float32)
    Y_tr = torch.tensor(np.asarray([_extract_multilabel_target(s) for t in train_tasks for s in t["tensor_samples"]]), dtype=torch.float32)
    ann = StandardANN(in_dim=X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(ann.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_w = DEFAULT_CLASS_WEIGHTS.to(device)
    ann.train()
    for _ in range(epochs):
        perm = torch.randperm(X_tr.shape[0])
        for i in range(0, X_tr.shape[0], 256):
            idx = perm[i : i + 256]
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(ann(X_tr[idx].to(device)), Y_tr[idx].to(device), pos_weight=pos_w)
            loss.backward()
            opt.step()

    y_true_all, y_pred_all = [], []
    for t in test_tasks:
        supp, qry = partition_task_support_query(t["tensor_samples"], k_shot=5, q_query=10)
        if not supp or not qry:
            continue
        local_ann = copy.deepcopy(ann)
        local_opt = torch.optim.SGD(local_ann.parameters(), lr=0.02)
        xs = torch.tensor(np.asarray([_extract_tabular_feature(s) for s in supp]), dtype=torch.float32, device=device)
        ys = torch.tensor(np.asarray([_extract_multilabel_target(s) for s in supp]), dtype=torch.float32, device=device)
        local_ann.train()
        for _ in range(5):
            local_opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(local_ann(xs), ys, pos_weight=pos_w)
            loss.backward()
            local_opt.step()
        local_ann.eval()
        xq = torch.tensor(np.asarray([_extract_tabular_feature(s) for s in qry]), dtype=torch.float32, device=device)
        yq = np.asarray([_extract_multilabel_target(s) for s in qry], dtype=np.int32)
        with torch.no_grad():
            preds = (torch.sigmoid(local_ann(xq)).cpu().numpy() >= 0.5).astype(np.int32)
        y_true_all.extend(yq.tolist())
        y_pred_all.extend(preds.tolist())
    metrics = compute_classification_metrics(y_true_all, y_pred_all)
    return {
        "accuracy": float(metrics["accuracy"]),
        "hamming_accuracy": float(metrics.get("hamming_accuracy", metrics["accuracy"])),
        "macro_f1": float(metrics["macro_f1"]),
        "top1_localization_accuracy": None,
    }


class TemporalBiGRUOnly(nn.Module):
    def __init__(self, in_dim: int = FEATURE_DIM, hidden_dim: int = 64, num_classes: int = NUM_FAILURE_CLASSES):
        super().__init__()
        self.node_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.cls_head = nn.Linear(hidden_dim * 2, num_classes)
        self.loc_head = nn.Linear(hidden_dim * 4, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, N, _ = x.shape
        h = self.node_proj(x)
        h_seq = h.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        out, _ = self.gru(h_seq)
        z_nodes = out[:, -1, :].reshape(B, N, -1)
        z_rx = z_nodes[:, -1, :]
        z_pool = z_nodes.mean(dim=1)
        logits_cls = self.cls_head(0.5 * (z_rx + z_pool))
        z_loc_in = torch.cat([z_nodes, z_rx.unsqueeze(1).expand(-1, N, -1)], dim=-1)
        logits_loc = self.loc_head(z_loc_in).squeeze(-1)
        return logits_cls, logits_loc


def _train_and_eval_graph_model(
    model: nn.Module,
    train_tasks: List[Dict[str, Any]],
    test_tasks: List[Dict[str, Any]],
    device: torch.device,
    epochs: int,
    static_last_step: bool = False,
) -> Dict[str, Any]:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    class_w = DEFAULT_CLASS_WEIGHTS.to(device)
    all_train = [s for t in train_tasks for s in t["tensor_samples"]]
    batched_groups = _group_samples_by_graph(all_train, device=device)

    model.train()
    for _ in range(epochs):
        for x_b, edge_index, y_cls_b, y_loc_b, _ in batched_groups:
            if static_last_step:
                x_b = x_b[:, -1:, :, :].expand_as(x_b)
            B = x_b.shape[0]
            perm = torch.randperm(B, device=device)
            for i in range(0, B, 256):
                idx = perm[i : i + 256]
                opt.zero_grad()
                l_cls, l_loc = model(x_b[idx], edge_index)
                loss, _, _ = compute_multitask_loss(l_cls, l_loc, y_cls_b[idx], y_loc_b[idx], loc_weight=0.35, class_weights=class_w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

    y_true_all, y_pred_all = [], []
    loc_ok, loc_tot = 0, 0
    for t in test_tasks:
        supp, qry = partition_task_support_query(t["tensor_samples"], k_shot=5, q_query=10)
        if not supp or not qry:
            continue
        local_m = copy.deepcopy(model)
        local_opt = torch.optim.SGD(local_m.parameters(), lr=0.015)
        local_m.train()
        s_groups = _group_samples_by_graph(supp, device=device)
        for _ in range(5):
            local_opt.zero_grad()
            tot_l = 0.0
            for xs, ei, ycs, yls, _ in s_groups:
                if static_last_step:
                    xs = xs[:, -1:, :, :].expand_as(xs)
                lc, ll = local_m(xs, ei)
                l_step, _, _ = compute_multitask_loss(lc, ll, ycs, yls, loc_weight=0.35, class_weights=class_w)
                tot_l = tot_l + l_step
            (tot_l / max(1, len(s_groups))).backward()
            local_opt.step()

        local_m.eval()
        q_groups = _group_samples_by_graph(qry, device=device)
        with torch.no_grad():
            for xq, ei, ycq, ylq, _ in q_groups:
                if static_last_step:
                    xq = xq[:, -1:, :, :].expand_as(xq)
                lc, ll = local_m(xq, ei)
                preds = (torch.sigmoid(lc) >= 0.5).int().cpu().numpy()
                trues = (ycq >= 0.5).int().cpu().numpy()
                y_true_all.extend(trues.tolist())
                y_pred_all.extend(preds.tolist())
                f_mask = (ycq.sum(dim=-1) > 0) & (ylq.sum(dim=-1) > 0)
                if f_mask.any():
                    loc_ok += int((ll[f_mask].argmax(dim=-1) == ylq[f_mask].argmax(dim=-1)).sum().item())
                    loc_tot += int(f_mask.sum().item())

    metrics = compute_classification_metrics(y_true_all, y_pred_all)
    loc_acc = (100.0 * loc_ok / max(1, loc_tot)) if loc_tot > 0 else 0.0
    return {
        "accuracy": float(metrics["accuracy"]),
        "hamming_accuracy": float(metrics.get("hamming_accuracy", metrics["accuracy"])),
        "macro_f1": float(metrics["macro_f1"]),
        "top1_localization_accuracy": float(loc_acc),
    }


def _evaluate_maml_checkpoint_run(
    mode: str,
    run_idx: int,
    weights_root: str,
    raw_test: List[Dict[str, Any]],
    device: torch.device,
) -> Optional[Dict[str, Any]]:
    cand_run = os.path.join(weights_root, mode, f"maml_model_weights_run_{run_idx}.pth")
    cand_best = os.path.join(weights_root, mode, "best_meta_model.pt")
    w_path = cand_run if os.path.isfile(cand_run) else (cand_best if os.path.isfile(cand_best) else None)
    if w_path is None:
        return None
    ckpt = torch.load(w_path, map_location=device)
    model = TemporalGNNMAML.from_checkpoint_dict(ckpt, device=device, dropout=0.0)
    model.eval()
    b_mean = ckpt.get("baseline_mean")
    b_std = ckpt.get("baseline_std")
    te_copy = copy.deepcopy(raw_test)
    for t in te_copy:
        _ensure_task_tensors(
            t,
            baseline_mean=b_mean.cpu() if b_mean is not None else None,
            baseline_std=b_std.cpu() if b_std is not None else None,
            telemetry_mask_mode=mode,
        )
    bench = evaluate_k_shot_adaptation_parallel(
        model=model,
        tasks_list=te_copy,
        k_shots=[5],
        q_query=CANONICAL_EVAL["q_query"],
        inner_lr=CANONICAL_EVAL["inner_lr"],
        inner_steps=CANONICAL_EVAL["inner_steps"],
        device=device,
        workers=1,
        norm_mode=CANONICAL_EVAL["norm_mode"],
        baseline_mean=b_mean.to(device) if b_mean is not None else None,
        baseline_std=b_std.to(device) if b_std is not None else None,
        class_weights=DEFAULT_CLASS_WEIGHTS.to(device),
        loc_weight=CANONICAL_EVAL["loc_weight"],
    )
    mk = bench["5_shot"]
    return {
        "accuracy": float(mk["accuracy"]),
        "hamming_accuracy": float(mk.get("hamming_accuracy", mk["accuracy"])),
        "macro_f1": float(mk["macro_f1"]),
        "top1_localization_accuracy": float(mk["top1_localization_accuracy"]),
    }


def _aggregate_runs(runs_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    accs = [r["accuracy"] for r in runs_list]
    hams = [r["hamming_accuracy"] for r in runs_list]
    f1s = [r["macro_f1"] for r in runs_list]
    locs = [r["top1_localization_accuracy"] for r in runs_list if r["top1_localization_accuracy"] is not None]
    return {
        "num_runs": len(runs_list),
        "accuracy_mean": round(float(np.mean(accs)), 2),
        "accuracy_std": round(float(np.std(accs)), 2),
        "hamming_mean": round(float(np.mean(hams)), 2),
        "hamming_std": round(float(np.std(hams)), 2),
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "macro_f1_std": round(float(np.std(f1s)), 4),
        "loc_mean": round(float(np.mean(locs)), 2) if locs else None,
        "loc_std": round(float(np.std(locs)), 2) if locs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Seed Apples-to-Apples Baselines & Ablation Study.")
    parser.add_argument("--train_file", type=str, default="data/generated_tasks/tasks_train.jsonl")
    parser.add_argument("--test_file", type=str, default="data/generated_tasks/tasks_test.jsonl")
    parser.add_argument("--weights_root", type=str, default="weights")
    parser.add_argument("--modes", nargs="+", default=["receiver_only", "sparse_opm_3link", "full"])
    parser.add_argument("--num_runs", type=int, default=10, help="Number of matched random seeds (default: 10; use 30 for full 30-seed parity)")
    parser.add_argument("--max_train_tasks", type=int, default=1000, help="Training tasks for non-MAML baselines (default: 1000, matched to MAML)")
    parser.add_argument("--max_test_tasks", type=int, default=CANONICAL_EVAL["max_test_tasks"])
    parser.add_argument("--erm_epochs", type=int, default=8, help="Training epochs for ERM baselines across all 1,000 tasks (default: 8 = ~784k sample passes vs MAML 32k)")
    parser.add_argument("--output_dir", type=str, default="results/baselines")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_test = list(itertools.islice(stream_tasks_from_jsonl(args.test_file), args.max_test_tasks))
    logger.info(
        "Streaming up to %d train tasks per mode + %d cached test tasks | num_runs=%d | device=%s",
        args.max_train_tasks, len(raw_test), args.num_runs, device,
    )

    all_rows: List[Dict[str, Any]] = []
    for mode in args.modes:
        logger.info("MATCHED %d-SEED BASELINES & ABLATION SUITE | MODE: %s", args.num_runs, mode)

        b_mean, b_std = compute_nominal_baseline_stats_streaming(
            args.train_file, device=torch.device("cpu"), telemetry_mask_mode=mode
        )
        tr_norm = stream_and_preconvert_tasks(
            args.train_file, baseline_mean=b_mean, baseline_std=b_std,
            norm_mode="global_nominal", telemetry_mask_mode=mode,
            max_tasks=args.max_train_tasks, split_name=f"{mode} train (norm)",
        )
        te_norm = stream_and_preconvert_tasks(
            args.test_file, baseline_mean=b_mean, baseline_std=b_std,
            norm_mode="global_nominal", telemetry_mask_mode=mode,
            max_tasks=args.max_test_tasks, split_name=f"{mode} test (norm)",
        )
        tr_raw = stream_and_preconvert_tasks(
            args.train_file, baseline_mean=None, baseline_std=None,
            norm_mode="none", telemetry_mask_mode=mode,
            max_tasks=args.max_train_tasks, split_name=f"{mode} train (raw)",
        )
        te_raw = stream_and_preconvert_tasks(
            args.test_file, baseline_mean=None, baseline_std=None,
            norm_mode="none", telemetry_mask_mode=mode,
            max_tasks=args.max_test_tasks, split_name=f"{mode} test (raw)",
        )

        variant_runs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        variant_meta = {
            "Rule-Based NMS (Thresholds)": ("baseline", "0-Shot (Rules)"),
            "Random Forest (Tabular)": ("baseline", "0-Shot"),
            "Standard ANN (MLP)": ("baseline", "5-Shot (Transfer)"),
            "Transfer Learning GNN (w/o MAML)": ("baseline+ablation", "5-Shot (Transfer)"),
            "Ablation: w/o GNN (BiGRU Only)": ("ablation", "5-Shot (Transfer)"),
            "Ablation: w/o BiGRU (Static GNN)": ("ablation", "5-Shot (Transfer)"),
            "Ablation: w/o Global Z-Score Norm": ("ablation", "5-Shot (Transfer)"),
            "Proposed TemporalGNN-MAML": ("proposed", "5-Shot (MAML)"),
        }

        nms_res = _evaluate_rule_based_nms(te_norm)
        variant_runs["Rule-Based NMS (Thresholds)"].append(nms_res)

        for r_idx in range(args.num_runs):
            seed = 42 + r_idx
            np.random.seed(seed)
            torch.manual_seed(seed)

            rf_res = _evaluate_random_forest(tr_norm, te_norm, seed=seed)
            if rf_res is not None:
                variant_runs["Random Forest (Tabular)"].append(rf_res)

            variant_runs["Standard ANN (MLP)"].append(
                _evaluate_standard_ann(tr_norm, te_norm, device=device, epochs=args.erm_epochs, seed=seed)
            )

            torch.manual_seed(seed)
            gnn_erm = TemporalGNNMAML(in_dim=FEATURE_DIM, hidden_dim=64, dropout=0.1).to(device)
            variant_runs["Transfer Learning GNN (w/o MAML)"].append(
                _train_and_eval_graph_model(gnn_erm, tr_norm, te_norm, device=device, epochs=args.erm_epochs)
            )

            torch.manual_seed(seed)
            bigru_only = TemporalBiGRUOnly(in_dim=FEATURE_DIM, hidden_dim=64).to(device)
            variant_runs["Ablation: w/o GNN (BiGRU Only)"].append(
                _train_and_eval_graph_model(bigru_only, tr_norm, te_norm, device=device, epochs=args.erm_epochs)
            )

            torch.manual_seed(seed)
            gnn_static = TemporalGNNMAML(in_dim=FEATURE_DIM, hidden_dim=64, dropout=0.1).to(device)
            variant_runs["Ablation: w/o BiGRU (Static GNN)"].append(
                _train_and_eval_graph_model(gnn_static, tr_norm, te_norm, device=device, epochs=args.erm_epochs, static_last_step=True)
            )

            torch.manual_seed(seed)
            gnn_nonorm = TemporalGNNMAML(in_dim=FEATURE_DIM, hidden_dim=64, dropout=0.1).to(device)
            variant_runs["Ablation: w/o Global Z-Score Norm"].append(
                _train_and_eval_graph_model(gnn_nonorm, tr_raw, te_raw, device=device, epochs=args.erm_epochs)
            )

            maml_res = _evaluate_maml_checkpoint_run(mode, r_idx, args.weights_root, raw_test, device)
            if maml_res is not None:
                variant_runs["Proposed TemporalGNN-MAML"].append(maml_res)

            if (r_idx + 1) % max(1, args.num_runs // 5) == 0 or (r_idx + 1) == args.num_runs:
                logger.info("  [%s] Completed matched seed %d/%d", mode, r_idx + 1, args.num_runs)

        for v_name, (grp, adapt_lbl) in variant_meta.items():
            if not variant_runs[v_name]:
                continue
            agg = _aggregate_runs(variant_runs[v_name])
            row = {
                "observability_mode": mode,
                "group": grp,
                "model": v_name,
                "adaptation": adapt_lbl,
                **agg,
            }
            all_rows.append(row)
            loc_str = f"{row['loc_mean']:.2f}±{row['loc_std']:.2f}%" if row["loc_mean"] is not None else "N/A"
            logger.info(
                "  [%-16s | %-34s | n=%2d] Acc=%5.2f±%4.2f%% | Ham=%5.2f±%4.2f%% | F1=%.4f±%.4f | ExactLoc=%s",
                mode, v_name, row["num_runs"],
                row["accuracy_mean"], row["accuracy_std"],
                row["hamming_mean"], row["hamming_std"],
                row["macro_f1_mean"], row["macro_f1_std"],
                loc_str,
            )

    with open(os.path.join(args.output_dir, "non_maml_baselines_summary.json"), "w", encoding="utf-8") as jf:
        json.dump({"num_runs": args.num_runs, "results": all_rows}, jf, indent=2)

    csv_path = os.path.join(args.output_dir, "non_maml_baselines_table.csv")
    fieldnames = [
        "observability_mode", "group", "model", "adaptation", "num_runs",
        "accuracy_mean", "accuracy_std", "hamming_mean", "hamming_std",
        "macro_f1_mean", "macro_f1_std", "loc_mean", "loc_std",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    logger.info("Saved matched %d-seed baselines & ablation results to %s", args.num_runs, args.output_dir)


if __name__ == "__main__":
    main()
