#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.config import CANONICAL_EVAL
from models.gnn_maml import TemporalGNNMAML, compute_multitask_loss
from training.train_maml import DEFAULT_CLASS_WEIGHTS, _ensure_task_tensors

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger("mc_dropout_calibration")


def load_tasks_from_jsonl(path: str, max_tasks: Optional[int] = None) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
                if max_tasks is not None and len(tasks) >= max_tasks:
                    break
    return tasks


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(probs))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(targets[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def bootstrap_auroc_ci(
    errs: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[List[float]]]:
    n_pos = int(np.sum(errs == 1))
    n_neg = int(np.sum(errs == 0))
    if n_pos < 5 or n_neg < 5:
        return None, None
    point = float(roc_auc_score(errs, scores))
    rng = np.random.default_rng(seed)
    n = len(errs)
    boots: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        e_b = errs[idx]
        if len(np.unique(e_b)) < 2:
            continue
        boots.append(float(roc_auc_score(e_b, scores[idx])))
    if not boots:
        return round(point, 4), None
    ci = [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
    return round(point, 4), ci


def _adapt_model_k_shot(
    base_model: TemporalGNNMAML,
    support: List[Dict[str, Any]],
    ei_task: torch.Tensor,
    cw_dev: torch.Tensor,
    device: torch.device,
) -> TemporalGNNMAML:
    adapted = copy.deepcopy(base_model).to(device)
    if not support:
        return adapted
    x_sup = torch.stack([s["x"] for s in support], dim=0).to(device)
    ev_sup = torch.stack([s["event_labels"] for s in support], dim=0).to(device)
    lt_sup = torch.stack([s["loc_target"] for s in support], dim=0).to(device)
    adapted.train()
    opt = torch.optim.SGD(adapted.parameters(), lr=float(CANONICAL_EVAL["inner_lr"]))
    for _ in range(int(CANONICAL_EVAL["inner_steps"])):
        opt.zero_grad()
        cl_s, ll_s = adapted(x_sup, ei_task)
        loss_s, _, _ = compute_multitask_loss(
            logits_cls=cl_s,
            logits_loc=ll_s,
            target_cls=ev_sup,
            target_loc=lt_sup,
            class_weights=cw_dev,
            loc_weight=float(CANONICAL_EVAL["loc_weight"]),
        )
        loss_s.backward()
        torch.nn.utils.clip_grad_norm_(adapted.parameters(), 2.0)
        opt.step()
    return adapted


def fit_validation_temperature(
    model: TemporalGNNMAML,
    val_tasks: List[Dict[str, Any]],
    b_mean: Optional[torch.Tensor],
    b_std: Optional[torch.Tensor],
    mode_key: str,
    device: torch.device,
    k_shot: int = 5,
    q_query: int = 10,
) -> float:
    if not val_tasks:
        return 1.0
    cw_dev = DEFAULT_CLASS_WEIGHTS.to(device)
    val_logits: List[torch.Tensor] = []
    val_targets: List[torch.Tensor] = []

    for t_obj in val_tasks:
        t_cp = copy.deepcopy(t_obj)
        _ensure_task_tensors(
            t_cp,
            baseline_mean=b_mean.cpu() if b_mean is not None else None,
            baseline_std=b_std.cpu() if b_std is not None else None,
            telemetry_mask_mode=mode_key,
        )
        samples = t_cp.get("tensor_samples", [])
        by_c: Dict[int, List[Dict[str, Any]]] = {}
        for s in samples:
            c = int(s["class_id"].item()) if torch.is_tensor(s["class_id"]) else int(s["class_id"])
            by_c.setdefault(c, []).append(s)
        support, query = [], []
        for c, items in by_c.items():
            support.extend(items[:k_shot])
            query.extend(items[k_shot : k_shot + q_query])
        if not query:
            continue
        ei_task = query[0]["edge_index"].to(device)
        adapted = _adapt_model_k_shot(model, support, ei_task, cw_dev, device)
        adapted.eval()
        with torch.no_grad():
            x_qry = torch.stack([q["x"] for q in query], dim=0).to(device)
            ev_qry = torch.stack([q["event_labels"] for q in query], dim=0).to(device)
            logits_q, _ = adapted(x_qry, ei_task)
            val_logits.append(logits_q.cpu())
            val_targets.append(ev_qry.cpu())

    if not val_logits:
        return 1.0

    all_logits = torch.cat(val_logits, dim=0)
    all_targets = torch.cat(val_targets, dim=0)
    best_t = 1.0
    best_nll = float("inf")
    for cand_t in np.linspace(0.25, 4.0, 76):
        nll = float(torch.nn.functional.binary_cross_entropy_with_logits(all_logits / float(cand_t), all_targets).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(cand_t)
    return round(best_t, 3)


def evaluate_mode_calibration(
    mode_key: str,
    weights_path: str,
    test_tasks: List[Dict[str, Any]],
    val_tasks: List[Dict[str, Any]],
    device: torch.device,
    mc_samples: int = 20,
    mc_dropout_p: float = 0.1,
    k_shot: int = 5,
    q_query: int = 10,
    max_tasks: int = 200,
) -> Dict[str, Any]:
    ckpt = torch.load(weights_path, map_location=device)
    model = TemporalGNNMAML.from_checkpoint_dict(ckpt, device=device, dropout=mc_dropout_p)
    b_mean = ckpt.get("baseline_mean")
    b_std = ckpt.get("baseline_std")
    cw_dev = DEFAULT_CLASS_WEIGHTS.to(device)

    val_temp = fit_validation_temperature(
        model=model,
        val_tasks=val_tasks,
        b_mean=b_mean,
        b_std=b_std,
        mode_key=mode_key,
        device=device,
        k_shot=k_shot,
        q_query=q_query,
    )
    logger.info("[%s] Validation-fitted temperature T = %.3f (n_val_tasks=%d)", mode_key, val_temp, len(val_tasks))

    tasks_sub = copy.deepcopy(test_tasks[:max_tasks])
    for t_obj in tasks_sub:
        _ensure_task_tensors(
            t_obj,
            baseline_mean=b_mean.cpu() if b_mean is not None else None,
            baseline_std=b_std.cpu() if b_std is not None else None,
            telemetry_mask_mode=mode_key,
        )

    all_probs: List[float] = []
    all_probs_cal: List[float] = []
    all_targets: List[int] = []
    all_sigmas: List[float] = []
    all_entropies: List[float] = []
    all_errors: List[int] = []

    for t_obj in tasks_sub:
        samples = t_obj.get("tensor_samples", [])
        if len(samples) < 10:
            continue
        by_c: Dict[int, List[Dict[str, Any]]] = {}
        for s in samples:
            c = int(s["class_id"].item()) if torch.is_tensor(s["class_id"]) else int(s["class_id"])
            by_c.setdefault(c, []).append(s)

        support, query = [], []
        for c, items in by_c.items():
            support.extend(items[:k_shot])
            query.extend(items[k_shot : k_shot + q_query])
        if not query:
            continue

        ei_task = query[0]["edge_index"].to(device)
        adapted = _adapt_model_k_shot(model, support, ei_task, cw_dev, device)

        adapted.train()
        for m in adapted.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.LayerNorm)):
                m.eval()
        x_qry = torch.stack([q["x"] for q in query], dim=0).to(device)
        ev_qry = np.asarray([q["event_labels"].cpu().numpy() for q in query], dtype=np.float64)
        with torch.no_grad():
            mc_preds = []
            mc_preds_cal = []
            for _ in range(mc_samples):
                cl_q, _ = adapted(x_qry, ei_task)
                mc_preds.append(torch.sigmoid(cl_q).cpu().numpy())
                mc_preds_cal.append(torch.sigmoid(cl_q / val_temp).cpu().numpy())
            mc_arr = np.asarray(mc_preds, dtype=np.float64)
            mc_arr_cal = np.asarray(mc_preds_cal, dtype=np.float64)
            mean_p_all = mc_arr.mean(axis=0)
            mean_p_cal_all = mc_arr_cal.mean(axis=0)
            std_p_all = mc_arr.std(axis=0)

            for qi in range(len(query)):
                mean_p = mean_p_all[qi]
                mean_p_cal = mean_p_cal_all[qi]
                std_p = std_p_all[qi]
                pred_bin = (mean_p >= 0.5).astype(int)
                true_bin = (ev_qry[qi] >= 0.5).astype(int)
                is_wrong = int(not np.all(pred_bin == true_bin))

                all_probs.append(float(np.max(mean_p)))
                all_probs_cal.append(float(np.max(mean_p_cal)))
                all_targets.append(int(np.any(true_bin == 1)))
                all_sigmas.append(float(np.mean(std_p)))
                p_clip = np.clip(mean_p, 1e-7, 1.0 - 1e-7)
                ent = float(np.mean(-(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))))
                all_entropies.append(ent)
                all_errors.append(is_wrong)

    probs_arr = np.asarray(all_probs, dtype=np.float64)
    probs_cal_arr = np.asarray(all_probs_cal, dtype=np.float64)
    targs_arr = np.asarray(all_targets, dtype=np.int64)
    sigs_arr = np.asarray(all_sigmas, dtype=np.float64)
    ents_arr = np.asarray(all_entropies, dtype=np.float64)
    errs_arr = np.asarray(all_errors, dtype=np.int64)

    n_errors = int(np.sum(errs_arr == 1))
    ece = compute_ece(probs_arr, targs_arr, n_bins=10)
    ece_cal = compute_ece(probs_cal_arr, targs_arr, n_bins=10)
    brier = float(np.mean((probs_arr - targs_arr) ** 2)) if len(probs_arr) > 0 else 0.0
    brier_cal = float(np.mean((probs_cal_arr - targs_arr) ** 2)) if len(probs_cal_arr) > 0 else 0.0

    err_auroc, err_auroc_ci = bootstrap_auroc_ci(errs_arr, sigs_arr)
    err_auroc_ent, err_auroc_ent_ci = bootstrap_auroc_ci(errs_arr, ents_arr)

    mean_sig_correct = float(np.mean(sigs_arr[errs_arr == 0])) if np.any(errs_arr == 0) else 0.0
    mean_sig_wrong = float(np.mean(sigs_arr[errs_arr == 1])) if np.any(errs_arr == 1) else 0.0
    mean_ent_correct = float(np.mean(ents_arr[errs_arr == 0])) if np.any(errs_arr == 0) else 0.0
    mean_ent_wrong = float(np.mean(ents_arr[errs_arr == 1])) if np.any(errs_arr == 1) else 0.0
    exact_acc = float(100.0 * np.mean(errs_arr == 0)) if len(errs_arr) > 0 else 0.0

    return {
        "mode": mode_key,
        "n_query_samples": int(len(probs_arr)),
        "n_errors": n_errors,
        "mc_samples": mc_samples,
        "mc_dropout_p": mc_dropout_p,
        "exact_accuracy_percent": round(exact_acc, 2),
        "ece_10bin": round(ece, 4),
        "ece_10bin_temp_scaled": round(ece_cal, 4),
        "brier_score": round(brier, 4),
        "brier_score_temp_scaled": round(brier_cal, 4),
        "val_fitted_temperature": val_temp,
        "error_detection_auroc": err_auroc,
        "error_detection_auroc_ci95": err_auroc_ci,
        "error_detection_auroc_entropy": err_auroc_ent,
        "error_detection_auroc_entropy_ci95": err_auroc_ent_ci,
        "mean_sigma_all": round(float(np.mean(sigs_arr)), 4),
        "mean_sigma_correct": round(mean_sig_correct, 4),
        "mean_sigma_misclassified": round(mean_sig_wrong, 4),
        "uncertainty_separation_ratio": round(mean_sig_wrong / max(mean_sig_correct, 1e-6), 2) if n_errors >= 5 else None,
        "mean_entropy_correct": round(mean_ent_correct, 4),
        "mean_entropy_misclassified": round(mean_ent_wrong, 4),
        "entropy_separation_ratio": round(mean_ent_wrong / max(mean_ent_correct, 1e-6), 2) if n_errors >= 5 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MC-Dropout uncertainty calibration (ECE, Brier, Error-AUROC with 95% CI).")
    parser.add_argument("--test_tasks", type=str, default="data/generated_tasks/test/optical_maml_test.jsonl")
    parser.add_argument("--val_tasks", type=str, default=None, help="Held-out validation tasks JSONL for unbiased Temperature Scaling")
    parser.add_argument("--weights_root", type=str, default="weights")
    parser.add_argument("--mc_samples", type=int, default=int(CANONICAL_EVAL["mc_samples"]))
    parser.add_argument("--mc_dropout_p", type=float, default=float(CANONICAL_EVAL["mc_dropout_p"]))
    parser.add_argument("--q_query", type=int, default=10)
    parser.add_argument("--max_tasks", type=int, default=200)
    parser.add_argument("--max_val_tasks", type=int, default=40)
    parser.add_argument("--output_json", type=str, default="results/uncertainty_calibration/mc_dropout_calibration.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_path = args.val_tasks
    if not val_path:
        cand = args.test_tasks.replace("/test/", "/val/").replace("_test.jsonl", "_val.jsonl")
        if os.path.isfile(cand):
            val_path = cand

    test_tasks = load_tasks_from_jsonl(args.test_tasks, max_tasks=args.max_tasks)
    val_tasks = load_tasks_from_jsonl(val_path, max_tasks=args.max_val_tasks) if (val_path and os.path.isfile(val_path)) else []
    logger.info(
        "Loaded %d test tasks (%s) and %d val tasks (%s); q_query=%d, mc_samples=%d.",
        len(test_tasks), args.test_tasks, len(val_tasks), val_path, args.q_query, args.mc_samples,
    )

    results = {}
    for mode_key in ("receiver_only", "sparse_opm_3link", "sparse_opm_2link", "full"):
        w_path = os.path.join(args.weights_root, mode_key, "best_meta_model.pt")
        if not os.path.isfile(w_path):
            logger.warning("Skipping %s (weights not found at %s)", mode_key, w_path)
            continue
        logger.info("Evaluating MC-Dropout calibration for [%s]...", mode_key)
        res = evaluate_mode_calibration(
            mode_key=mode_key,
            weights_path=w_path,
            test_tasks=test_tasks,
            val_tasks=val_tasks,
            device=device,
            mc_samples=args.mc_samples,
            mc_dropout_p=args.mc_dropout_p,
            q_query=args.q_query,
            max_tasks=args.max_tasks,
        )
        results[mode_key] = res
        logger.info(
            "  [%s] n=%d (err=%d) | Acc=%.2f%% | ECE=%.4f->%.4f (T=%.3f) | Brier=%.4f->%.4f | Sigma_AUROC=%s %s | Ent_AUROC=%s %s",
            mode_key,
            res["n_query_samples"],
            res["n_errors"],
            res["exact_accuracy_percent"],
            res["ece_10bin"],
            res["ece_10bin_temp_scaled"],
            res["val_fitted_temperature"],
            res["brier_score"],
            res["brier_score_temp_scaled"],
            res["error_detection_auroc"],
            res["error_detection_auroc_ci95"],
            res["error_detection_auroc_entropy"],
            res["error_detection_auroc_entropy_ci95"],
        )

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved MC-Dropout calibration report to %s", args.output_json)


if __name__ == "__main__":
    main()
