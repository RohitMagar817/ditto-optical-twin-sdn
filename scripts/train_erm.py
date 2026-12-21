#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.gnn_maml import (
    FEATURE_DIM,
    NUM_FAILURE_CLASSES,
    TemporalGNNMAML,
    compute_multitask_loss,
)
from training.eval_maml import compute_classification_metrics
from training.train_maml import (
    DEFAULT_CLASS_WEIGHTS,
    _group_samples_by_graph,
    compute_nominal_baseline_stats_streaming,
    partition_task_support_query,
    stream_and_preconvert_tasks,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_erm_hardware")


def evaluate_erm_on_tasks(
    model: TemporalGNNMAML,
    tasks: List[Dict[str, Any]],
    device: torch.device,
    inner_lr: float = 0.015,
    inner_steps: int = 5,
    loc_weight: float = 0.85,
) -> Dict[str, float]:
    class_w = DEFAULT_CLASS_WEIGHTS.to(device)
    y_true_all, y_pred_all = [], []
    loc_ok, loc_tot = 0, 0

    for t in tasks:
        supp, qry = partition_task_support_query(t["tensor_samples"], k_shot=5, q_query=10)
        if not supp or not qry:
            continue
        local_m = copy.deepcopy(model)
        local_opt = torch.optim.SGD(local_m.parameters(), lr=inner_lr)
        local_m.train()
        s_groups = _group_samples_by_graph(supp, device=device)
        for _ in range(inner_steps):
            local_opt.zero_grad()
            tot_l = 0.0
            for xs, ei, ycs, yls, _ in s_groups:
                lc, ll = local_m(xs, ei)
                l_step, _, _ = compute_multitask_loss(
                    lc, ll, ycs, yls, loc_weight=loc_weight, class_weights=class_w
                )
                tot_l = tot_l + l_step
            (tot_l / max(1, len(s_groups))).backward()
            torch.nn.utils.clip_grad_norm_(local_m.parameters(), 2.0)
            local_opt.step()

        local_m.eval()
        q_groups = _group_samples_by_graph(qry, device=device)
        with torch.no_grad():
            for xq, ei, ycq, ylq, _ in q_groups:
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
        "macro_f1": float(metrics["macro_f1"]),
        "top1_localization_accuracy": float(loc_acc),
    }


def train_erm_mode(
    mode: str,
    train_file: str,
    val_file: str,
    output_dir: str,
    device: torch.device,
    epochs: int = 8,
    num_runs: int = 3,
    loc_weight: float = 0.85,
    max_train_tasks: int = 1000,
    max_val_tasks: int = 200,
) -> Dict[str, Any]:
    logger.info(f"Training ERM (TemporalGNN w/o MAML) | mode={mode} | epochs={epochs} | runs={num_runs} | loc_weight={loc_weight}")

    baseline_mean, baseline_std = compute_nominal_baseline_stats_streaming(
        train_file, device=torch.device("cpu"), telemetry_mask_mode=mode
    )
    train_tasks = stream_and_preconvert_tasks(
        train_file,
        baseline_mean=baseline_mean,
        baseline_std=baseline_std,
        norm_mode="global_nominal",
        telemetry_mask_mode=mode,
        max_tasks=max_train_tasks,
        split_name=f"{mode} train (ERM)",
    )
    val_tasks = stream_and_preconvert_tasks(
        val_file,
        baseline_mean=baseline_mean,
        baseline_std=baseline_std,
        norm_mode="global_nominal",
        telemetry_mask_mode=mode,
        max_tasks=max_val_tasks,
        split_name=f"{mode} val (ERM)",
    )

    all_train = [s for t in train_tasks for s in t["tensor_samples"]]
    batched_groups = _group_samples_by_graph(all_train, device=device)
    class_w = DEFAULT_CLASS_WEIGHTS.to(device)

    mode_out = os.path.join(output_dir, mode)
    os.makedirs(mode_out, exist_ok=True)

    best_score = -1.0
    best_ckpt = None
    run_summaries = []

    for r in range(num_runs):
        t0 = time.time()
        seed = 42 + r * 101
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = TemporalGNNMAML(
            in_dim=FEATURE_DIM,
            hidden_dim=64,
            num_classes=NUM_FAILURE_CLASSES,
            num_gat_layers=4,
            heads=4,
            dropout=0.1,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        model.train()
        for ep in range(epochs):
            for x_b, edge_index, y_cls_b, y_loc_b, _ in batched_groups:
                B = x_b.shape[0]
                perm = torch.randperm(B, device=device)
                for i in range(0, B, 256):
                    idx = perm[i : i + 256]
                    opt.zero_grad()
                    l_cls, l_loc = model(x_b[idx], edge_index)
                    loss, _, _ = compute_multitask_loss(
                        l_cls, l_loc, y_cls_b[idx], y_loc_b[idx],
                        loc_weight=loc_weight, class_weights=class_w
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()

        val_metrics = evaluate_erm_on_tasks(
            model, val_tasks, device=device, inner_lr=0.015, inner_steps=5, loc_weight=loc_weight
        )
        score = 0.5 * val_metrics["accuracy"] + 0.5 * val_metrics["top1_localization_accuracy"]
        elapsed = time.time() - t0
        logger.info(
            f"  [ERM {mode} run {r+1}/{num_runs}] Val 5-shot Acc={val_metrics['accuracy']:.2f}% | "
            f"F1={val_metrics['macro_f1']:.4f} | Loc={val_metrics['top1_localization_accuracy']:.2f}% ({elapsed:.1f}s)"
        )
        run_summaries.append({"run": r, "seed": seed, **val_metrics})

        ckpt = {
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "in_dim": FEATURE_DIM,
            "hidden_dim": 64,
            "num_classes": NUM_FAILURE_CLASSES,
            "num_gat_layers": 4,
            "gat_heads": 4,
            "telemetry_mask_mode": mode,
            "norm_mode": "global_nominal",
            "baseline_mean": baseline_mean.cpu() if baseline_mean is not None else None,
            "baseline_std": baseline_std.cpu() if baseline_std is not None else None,
            "training_method": "ERM_wo_MAML",
            "erm_epochs": epochs,
            "loc_weight": loc_weight,
            "val_metrics": val_metrics,
        }
        torch.save(ckpt, os.path.join(mode_out, f"erm_model_run_{r}.pt"))
        if score > best_score:
            best_score = score
            best_ckpt = ckpt

    best_path = os.path.join(mode_out, "erm_best_model.pt")
    torch.save(best_ckpt, best_path)
    logger.info(f"Saved best ERM checkpoint for {mode} -> {best_path} (combined val score={best_score:.2f})")
    return {"mode": mode, "best_checkpoint": best_path, "runs": run_summaries}


def main():
    parser = argparse.ArgumentParser(description="Train ERM checkpoints for NICT/Ericsson hardware transfer comparison.")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--val_file", type=str, required=True)
    parser.add_argument("--modes", type=str, nargs="+", default=["receiver_only", "full"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--num_runs", type=int, default=3)
    parser.add_argument("--loc_weight", type=float, default=0.85)
    parser.add_argument("--max_train_tasks", type=int, default=1000)
    parser.add_argument("--max_val_tasks", type=int, default=200)
    parser.add_argument("--output_dir", type=str, default="weights/erm")
    parser.add_argument("--summary_json", type=str, default="results/erm_hardware/erm_training_summary.json")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if (torch.cuda.is_available() and args.device == "cuda") else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)

    results = {}
    for mode in args.modes:
        results[mode] = train_erm_mode(
            mode=mode,
            train_file=args.train_file,
            val_file=args.val_file,
            output_dir=args.output_dir,
            device=device,
            epochs=args.epochs,
            num_runs=args.num_runs,
            loc_weight=args.loc_weight,
            max_train_tasks=args.max_train_tasks,
            max_val_tasks=args.max_val_tasks,
        )

    with open(args.summary_json, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Wrote ERM training summary to {args.summary_json}")


if __name__ == "__main__":
    main()
