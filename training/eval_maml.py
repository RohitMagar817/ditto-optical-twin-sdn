from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import logging
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="torch.jit")
warnings.filterwarnings("ignore", category=FutureWarning)

if "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
    _alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    _clean_parts = [
        p.strip() for p in _alloc_conf.split(",")
        if p.strip() and not p.strip().startswith("expandable_segments")
    ]
    if _clean_parts:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(_clean_parts)
    else:
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

import numpy as np
import psutil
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
    convert_sample_to_tensors,
)
from training.train_maml import (
    DEFAULT_CLASS_WEIGHTS,
    _ensure_task_tensors,
    _group_samples_by_graph,
    adapt_inner_loop,
    extract_task_nominal_baseline,
    partition_task_support_query,
    stream_tasks_from_jsonl,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
)
logger = logging.getLogger("maml_real_world_eval")

EVENT_NAMES = [
    "Span Attenuation",
    "WSS Detuning",
    "EDFA Degradation",
    "Cascaded Saturation",
]
NUM_EVENTS = 4

CLASS_NAMES = [
    "Nominal",
    "Span Attenuation",
    "WSS Detuning",
    "EDFA Degradation",
    "Compound Multi-Fault",
]


def compute_classification_metrics(y_true: Any, y_pred: Any, num_classes: int = 4) -> Dict[str, Any]:
    if len(y_true) == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "per_class": {}}

    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)

    if y_t.ndim >= 2:
        exact_matches = np.all(y_t == y_p, axis=1)
        exact_match_acc = float(np.mean(exact_matches)) * 100.0
        hamming_loss = float(np.mean(y_t != y_p))

        per_event = {}
        f1_list = []
        n_ev = y_t.shape[1]
        for e in range(n_ev):
            t_col = y_t[:, e]
            p_col = y_p[:, e]
            tp = int(np.sum((t_col == 1) & (p_col == 1)))
            fp = int(np.sum((t_col == 0) & (p_col == 1)))
            fn = int(np.sum((t_col == 1) & (p_col == 0)))
            precision = tp / max(1, tp + fp)
            recall = tp / max(1, tp + fn)
            f1 = (2 * precision * recall) / max(1e-6, precision + recall)
            f1_list.append(f1)
            e_name = EVENT_NAMES[e] if e < len(EVENT_NAMES) else f"Event_{e}"
            per_event[e_name] = {
                "precision": float(round(precision, 4)),
                "recall": float(round(recall, 4)),
                "f1_score": float(round(f1, 4)),
                "support": int(np.sum(t_col == 1)),
            }

        t_nom = np.all(y_t == 0, axis=1)
        p_nom = np.all(y_p == 0, axis=1)
        tp_nom = int(np.sum(t_nom & p_nom))
        fp_nom = int(np.sum((~t_nom) & p_nom))
        fn_nom = int(np.sum(t_nom & (~p_nom)))
        prec_nom = tp_nom / max(1, tp_nom + fp_nom)
        rec_nom = tp_nom / max(1, tp_nom + fn_nom)
        f1_nom = (2 * prec_nom * rec_nom) / max(1e-6, prec_nom + rec_nom)
        per_event["Nominal"] = {
            "precision": float(round(prec_nom, 4)),
            "recall": float(round(rec_nom, 4)),
            "f1_score": float(round(f1_nom, 4)),
            "support": int(np.sum(t_nom)),
        }

        macro_f1 = float(np.mean(f1_list))
        hamming_acc = (1.0 - hamming_loss) * 100.0
        return {
            "accuracy": round(exact_match_acc, 2),
            "hamming_accuracy": round(hamming_acc, 2),
            "hamming_loss": round(hamming_loss, 4),
            "macro_f1": round(macro_f1, 4),
            "per_class": per_event,
        }
    else:
        total = len(y_t)
        cm = np.zeros((num_classes, num_classes), dtype=int)
        for t, p in zip(y_t, y_p):
            if 0 <= t < num_classes and 0 <= p < num_classes:
                cm[t, p] += 1

        per_class = {}
        f1_list = []
        for c in range(num_classes):
            tp = cm[c, c]
            fp = cm[:, c].sum() - tp
            fn = cm[c, :].sum() - tp
            precision = tp / max(1, tp + fp)
            recall = tp / max(1, tp + fn)
            f1 = (2 * precision * recall) / max(1e-6, precision + recall)
            f1_list.append(f1)
            c_name = CLASS_NAMES[c] if c < len(CLASS_NAMES) else f"Class_{c}"
            per_class[c_name] = {
                "precision": float(round(precision, 4)),
                "recall": float(round(recall, 4)),
                "f1_score": float(round(f1, 4)),
                "support": int(cm[c, :].sum()),
            }

        overall_acc = float(np.trace(cm) / total)
        macro_f1 = float(np.mean(f1_list))
        return {
            "accuracy": round(overall_acc * 100.0, 2),
            "macro_f1": round(macro_f1, 4),
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
        }


def evaluate_testbed_nominal_baselines(
    model: TemporalGNNMAML,
    baselines_path: str = "data/calibrated_baselines.json",
    device: torch.device = torch.device("cpu"),
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    if not os.path.exists(baselines_path):
        return {"status": "skipped", "message": f"File {baselines_path} not found"}

    try:
        with open(baselines_path, "r", encoding="utf-8") as f:
            baselines = json.load(f)
    except Exception as e:
        return {"status": "error", "message": str(e)}

    results = {}
    correct = 0
    total = 0

    was_training = model.training
    model.eval()

    with torch.no_grad():
        entries = baselines if isinstance(baselines, list) else list(baselines.values())
        for entry in entries:
            if not isinstance(entry, dict):
                continue

            path_name = entry.get("path", "unknown")
            tag = entry.get("baseline_tag", "ATT0")
            path_key = f"{path_name}_{tag}"

            osa = entry.get("osa") or {}
            trx = entry.get("transponder") or {}

            cd_val = trx.get("cd_ps_nm", {}).get("mean", 0.0) if trx.get("cd_ps_nm") else 0.0
            q_val = trx.get("q_factor_db", {}).get("mean", 15.0) if trx.get("q_factor_db") else 15.0
            osnr_val = osa.get("osnr_db", {}).get("mean", 25.0) if osa.get("osnr_db") else 25.0
            ber_val = trx.get("pre_fec_ber", {}).get("mean", 1e-12) if trx.get("pre_fec_ber") else 1e-12

            N = 5
            x = torch.zeros((10, N, FEATURE_DIM), dtype=torch.float32)
            p_sig_val = osa.get("signal_power_dbm", {}).get("mean", -17.5) if osa.get("signal_power_dbm") else -17.5
            p_noise_val = osa.get("noise_power_dbm", {}).get("mean", -42.5) if osa.get("noise_power_dbm") else (p_sig_val - osnr_val)
            trx_osnr_val = trx.get("osnr_db", {}).get("mean", osnr_val) if isinstance(trx.get("osnr_db"), dict) else osnr_val
            q_lin = 10.0 ** (q_val / 20.0)
            evm_val = min(65.0, 100.0 / max(q_lin, 1e-2))

            for n_i in range(N):
                x[:, n_i, 0] = p_sig_val / 20.0
                x[:, n_i, 1] = p_noise_val / 50.0
                x[:, n_i, 2] = osnr_val / 40.0
                x[:, n_i, 3] = trx_osnr_val / 40.0
                x[:, n_i, 4] = (trx_osnr_val - osnr_val) / 10.0
                x[:, n_i, 5] = q_val / 20.0
                x[:, n_i, 6] = math.log10(max(ber_val, 1e-14)) / 14.0
                x[:, n_i, 7] = evm_val / 50.0
                x[:, n_i, 8] = 36.0 / 40.0
                x[:, n_i, 9] = float(n_i) / 4.0
                x[:, n_i, 10] = 0.0 if n_i in (0, N - 1) else 1.0

            if baseline_mean is not None and baseline_std is not None:
                b_mean_8 = _expand_legacy_stat_vec(baseline_mean, is_mean=True).to(x.device)
                b_std_8 = _expand_legacy_stat_vec(baseline_std, is_mean=False).to(x.device)
                x[:, :, :NUM_DYNAMIC_FEATURES] = (
                    x[:, :, :NUM_DYNAMIC_FEATURES] - b_mean_8
                ) / (b_std_8 + 1e-4)
            else:
                x[:, :, :NUM_DYNAMIC_FEATURES] = 0.0

            x[:, :, NUM_DYNAMIC_FEATURES + 2 :] = (x[:, :, :NUM_DYNAMIC_FEATURES] - x[0:1, :, :NUM_DYNAMIC_FEATURES]) * 5.0

            srcs, dsts = [], []
            for i in range(N - 1):
                srcs.extend([i, i + 1])
                dsts.extend([i + 1, i])
            for i in range(N):
                srcs.append(i)
                dsts.append(i)
            edge_index = torch.tensor([srcs, dsts], dtype=torch.long)

            logits_cls, _ = model.forward(x.to(device), edge_index.to(device))
            if logits_cls.size(-1) == NUM_EVENTS:
                probs = torch.sigmoid(logits_cls).squeeze(0)
                pred_events = (probs >= 0.5).int()
                is_nominal = bool(pred_events.sum() == 0)
                pred_str = "Nominal" if is_nominal else ", ".join([EVENT_NAMES[i] for i, v in enumerate(pred_events) if v == 1])
            else:
                pred_c = torch.argmax(logits_cls, dim=-1).item()
                is_nominal = (pred_c == 0)
                pred_str = CLASS_NAMES[pred_c] if pred_c < len(CLASS_NAMES) else f"Class_{pred_c}"

            if is_nominal:
                correct += 1
            total += 1

            results[path_key] = {
                "predicted_class": pred_str,
                "is_correct_nominal": is_nominal,
                "osnr_db": round(float(osnr_val), 2),
                "q_db": round(float(q_val), 2),
                "cd_ps_nm": round(float(cd_val), 1),
            }

    if was_training:
        model.train()

    fidelity = round((correct / max(1, total)) * 100.0, 2)
    return {
        "status": "success",
        "nominal_fidelity_accuracy": fidelity,
        "total_paths": total,
        "correct_nominal": correct,
        "paths_tested": results,
    }


def _eval_single_task_kshot(
    task: Dict[str, Any],
    model: TemporalGNNMAML,
    k_shot: int,
    q_query: int,
    inner_lr: float,
    inner_steps: int,
    device: torch.device,
    norm_mode: str = "global_nominal",
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    class_weights: Optional[torch.Tensor] = None,
    loc_weight: float = 0.25,
) -> Optional[Tuple[List[Any], List[Any], int, int, List[float]]]:
    b_mean = baseline_mean if norm_mode in ("global_nominal", "task_relative") else None
    b_std = baseline_std if norm_mode in ("global_nominal", "task_relative") else None
    tensor_samples = _ensure_task_tensors(task, baseline_mean=b_mean, baseline_std=b_std)
    if len(tensor_samples) < (k_shot * NUM_FAILURE_CLASSES):
        return None

    if k_shot > 0:
        supp_tensors, query_tensors = partition_task_support_query(tensor_samples, k_shot=k_shot, q_query=q_query)
        adapted_params = adapt_inner_loop(
            model=model,
            support_samples=supp_tensors,
            inner_lr=inner_lr,
            inner_steps=inner_steps,
            first_order=True,
            device=device,
            class_weights=class_weights,
            loc_weight=loc_weight,
        )
    else:
        adapted_params = None
        query_tensors = tensor_samples[: q_query * NUM_FAILURE_CLASSES]

    y_true_task = []
    y_pred_task = []
    loc_correct = 0
    loc_total = 0
    latencies = []

    batched_query = _group_samples_by_graph(query_tensors, device=device)

    with torch.no_grad():
        for x_b, edge_index, target_cls_b, target_loc_b, B in batched_query:
            t0 = time.perf_counter()
            logits_cls, logits_loc = model.forward(x_b, edge_index, params=adapted_params)
            t1 = time.perf_counter()
            per_sample_lat_ms = ((t1 - t0) * 1000.0) / max(1, B)
            latencies.extend([per_sample_lat_ms] * B)

            if target_cls_b.dim() >= 2 and target_cls_b.size(-1) == NUM_EVENTS:
                probs = torch.sigmoid(logits_cls)
                preds_np = (probs >= 0.5).int().cpu().numpy()
                trues_np = target_cls_b.int().cpu().numpy()
                for b_idx in range(B):
                    y_true_task.append(trues_np[b_idx])
                    y_pred_task.append(preds_np[b_idx])
                    if trues_np[b_idx].sum() > 0 and target_loc_b[b_idx].sum() > 0:
                        loc_total += 1
                        pred_top1_idx = int(torch.argmax(logits_loc[b_idx]).item())
                        if target_loc_b[b_idx, pred_top1_idx].item() > 0.5:
                            loc_correct += 1
            else:
                preds_np = torch.argmax(logits_cls, dim=-1).cpu().numpy()
                trues_np = target_cls_b.view(-1).cpu().numpy()
                for b_idx in range(B):
                    y_true_task.append(int(trues_np[b_idx]))
                    y_pred_task.append(int(preds_np[b_idx]))
                    if trues_np[b_idx] > 0 and target_loc_b[b_idx].sum() > 0:
                        loc_total += 1
                        pred_top1_idx = int(torch.argmax(logits_loc[b_idx]).item())
                        if target_loc_b[b_idx, pred_top1_idx].item() > 0.5:
                            loc_correct += 1

    return y_true_task, y_pred_task, loc_correct, loc_total, latencies


def evaluate_k_shot_adaptation_parallel(
    model: TemporalGNNMAML,
    tasks_list: List[Dict[str, Any]],
    k_shots: List[int] = [0, 1, 3, 5],
    q_query: int = 20,
    inner_lr: float = 0.01,
    inner_steps: int = 2,
    device: torch.device = torch.device("cpu"),
    workers: int = 4,
    norm_mode: str = "global_nominal",
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    class_weights: Optional[torch.Tensor] = None,
    loc_weight: float = 0.2,
) -> Dict[str, Any]:
    benchmark_results: Dict[str, Any] = {}

    for k in k_shots:
        y_true_all: List[int] = []
        y_pred_all: List[int] = []
        correct_loc_count = 0
        total_loc_faults = 0
        inference_latencies_ms: List[float] = []

        if device.type == "cuda" or workers <= 1:
            for task in tasks_list:
                res = _eval_single_task_kshot(
                    task=task,
                    model=model,
                    k_shot=k,
                    q_query=q_query,
                    inner_lr=inner_lr,
                    inner_steps=inner_steps,
                    device=device,
                    norm_mode=norm_mode,
                    baseline_mean=baseline_mean,
                    baseline_std=baseline_std,
                    class_weights=class_weights,
                    loc_weight=loc_weight,
                )
                if res is not None:
                    yt, yp, lc, lt, lats = res
                    y_true_all.extend(yt)
                    y_pred_all.extend(yp)
                    correct_loc_count += lc
                    total_loc_faults += lt
                    inference_latencies_ms.extend(lats)
        else:
            worker_count = max(1, min(workers, len(tasks_list)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [
                    executor.submit(
                        _eval_single_task_kshot,
                        task,
                        model,
                        k,
                        q_query,
                        inner_lr,
                        inner_steps,
                        device,
                        norm_mode,
                        baseline_mean,
                        baseline_std,
                        class_weights,
                        loc_weight,
                    )
                    for task in tasks_list
                ]

                for future in concurrent.futures.as_completed(futures):
                    res = future.result()
                    if res is not None:
                        yt, yp, lc, lt, lats = res
                        y_true_all.extend(yt)
                        y_pred_all.extend(yp)
                        correct_loc_count += lc
                        total_loc_faults += lt
                        inference_latencies_ms.extend(lats)

        metrics = compute_classification_metrics(y_true_all, y_pred_all)
        loc_acc = (correct_loc_count / max(1, total_loc_faults)) * 100.0 if total_loc_faults > 0 else 100.0

        metrics["k_shot"] = k
        metrics["top1_localization_accuracy"] = round(loc_acc, 2)
        metrics["mean_latency_ms"] = round(float(np.mean(inference_latencies_ms)), 2) if inference_latencies_ms else 0.0
        metrics["p99_latency_ms"] = round(float(np.percentile(inference_latencies_ms, 99)), 2) if inference_latencies_ms else 0.0
        benchmark_results[f"{k}_shot"] = metrics

    return benchmark_results


def main():
    parser = argparse.ArgumentParser(description="Cross-Evaluate Inductive Spatiotemporal GNN-MAML on Real-World Dataset.")
    parser.add_argument("--weights_path", "--checkpoint", dest="weights_path", type=str, default="weights/maml_best_model.pth", help="Trained model weights")
    parser.add_argument("--baselines_file", type=str, default="data/calibrated_baselines.json", help="Politecnico di Milano testbed baselines")
    parser.add_argument("--test_file", type=str, default="data/generated_tasks/test/optical_maml_test.jsonl", help="Held-out verification tasks")
    parser.add_argument("--k_shots", type=int, nargs="+", default=[0, 1, 3, 5], help="K-shots to evaluate")
    parser.add_argument("--output_report", type=str, default="data/maml_real_world_evaluation_report.json")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker threads for task evaluation (default: 4)")
    parser.add_argument("--q_query", type=int, default=20, help="Query samples per class during evaluation (default: 20)")
    parser.add_argument("--inner_lr", type=float, default=0.01, help="Inner adaptation learning rate (default: 0.01)")
    parser.add_argument("--inner_steps", type=int, default=2, help="Inner adaptation steps for K-shot evaluation (default: 2)")
    parser.add_argument("--norm_mode", type=str, default="global_nominal", choices=["global_nominal", "none", "task_relative"], help="Feature normalization mode (default: global_nominal)")
    parser.add_argument("--loc_weight", type=float, default=0.2, help="Loss weight for spatial fault localization BCE (default: 0.2)")
    parser.add_argument("--class_weights", type=float, nargs="+", default=None, help="Custom per-event penalty weights (default: 2.5 1.8 1.5 2.0)")

    args = parser.parse_args()

    total_ram_gb = psutil.virtual_memory().total / (1024**3)
    avail_ram_gb = psutil.virtual_memory().available / (1024**3)
    cpu_cores = psutil.cpu_count(logical=True)
    device = torch.device(args.device if (torch.cuda.is_available() and args.device == "cuda") else "cpu")
    active_weights = args.class_weights if args.class_weights else DEFAULT_CLASS_WEIGHTS.tolist()

    logger.info(
        f"Evaluating MAML | device={device}, weights={args.weights_path}, "
        f"test={args.test_file}, k_shots={args.k_shots}, steps={args.inner_steps}"
    )

    baseline_mean = None
    baseline_std = None
    if not os.path.exists(args.weights_path):
        model = TemporalGNNMAML(
            in_dim=FEATURE_DIM,
            hidden_dim=64,
            num_classes=NUM_FAILURE_CLASSES,
            heads=4,
            dropout=0.0,
        ).to(device)
        logger.warning(
            f"Weights file '{args.weights_path}' not found! Evaluating with un-adapted initial weights."
        )
    else:
        ckpt = torch.load(args.weights_path, map_location=device)
        model = TemporalGNNMAML.from_checkpoint_dict(ckpt, device=device, dropout=0.0)
        ckpt_epoch = ckpt.get("epoch", "?")
        ckpt_acc = ckpt.get("val_acc", "?")
        ckpt_loc = ckpt.get("val_loc_acc", "?")
        logger.info(f"Loaded optimal checkpoint: Epoch {ckpt_epoch} | Val Acc: {ckpt_acc}% | Val Loc: {ckpt_loc}%")
        if "baseline_mean" in ckpt and ckpt["baseline_mean"] is not None:
            baseline_mean = ckpt["baseline_mean"].to(device)
            baseline_std = ckpt["baseline_std"].to(device)
            logger.info("Loaded Global Nominal Baseline Z-Score Normalization statistics from checkpoint.")

    model.eval()

    logger.info("Evaluating nominal testbed baselines...")
    testbed_nominal = evaluate_testbed_nominal_baselines(
        model, args.baselines_file, device=device,
        baseline_mean=baseline_mean, baseline_std=baseline_std
    )

    logger.info(f"Overall Real-World Testbed Fidelity: {testbed_nominal.get('nominal_fidelity_accuracy', 0.0):.2f}% "
                f"({testbed_nominal.get('correct_nominal', 0)}/{testbed_nominal.get('total_paths', 0)} links correct)")
    for path_key, p_info in testbed_nominal.get("paths_tested", {}).items():
        status = "PASSED" if p_info.get("is_correct_nominal") else "FAILED"
        logger.info(f"  Link {path_key:<15} | Status: [{status:<6}] | Pred: {p_info.get('predicted_class'):<20} | "
                    f"OSNR: {p_info.get('osnr_db'):>5.2f} dB | Q: {p_info.get('q_db'):>5.2f} dB | CD: {p_info.get('cd_ps_nm'):>6.1f} ps/nm")

    k_shot_results = {}
    if os.path.exists(args.test_file):
        logger.info("Evaluating few-shot adaptation across k-shots...")
        test_tasks = list(stream_tasks_from_jsonl(args.test_file))
        class_weights_t = torch.tensor(active_weights, dtype=torch.float32, device=device)
        k_shot_results = evaluate_k_shot_adaptation_parallel(
            model=model,
            tasks_list=test_tasks,
            k_shots=args.k_shots,
            q_query=args.q_query,
            inner_lr=args.inner_lr,
            inner_steps=args.inner_steps,
            device=device,
            workers=args.workers,
            norm_mode=args.norm_mode,
            baseline_mean=baseline_mean,
            baseline_std=baseline_std,
            class_weights=class_weights_t,
            loc_weight=args.loc_weight,
        )

        logger.info(f"{'K-Shot':<10} | {'Exact Acc':<10} | {'Hamming Acc':<12} | {'Macro-F1':<10} | {'Top-1 Loc':<12} | {'Mean Latency':<12}")
        for k in args.k_shots:
            m = k_shot_results.get(f"{k}_shot", {})
            logger.info(
                f"{k:<10} | {m.get('accuracy', 0.0):>8.2f}% | {m.get('hamming_accuracy', m.get('accuracy', 0.0)):>10.2f}% | "
                f"{m.get('macro_f1', 0.0):>10.4f} | {m.get('top1_localization_accuracy', 0.0):>10.2f}% | {m.get('mean_latency_ms', 0.0):>9.2f} ms"
            )

    weights_dir = os.path.dirname(os.path.abspath(args.weights_path))
    run_weight_files = sorted(
        glob.glob(os.path.join(weights_dir, "maml_model_weights_run_*.pth")),
        key=lambda p: int(re.search(r"run_(\d+)\.pth", os.path.basename(p)).group(1))
        if re.search(r"run_(\d+)\.pth", os.path.basename(p)) else 0,
    )
    multi_run_summary: Dict[str, Any] = {}
    if len(run_weight_files) > 1 and os.path.exists(args.test_file):
        logger.info(f"Aggregating across {len(run_weight_files)} run checkpoints in {weights_dir}")
        run_nominal_fidelities = []
        run_kshot_metrics: Dict[int, Dict[str, List[float]]] = {
            k: {"acc": [], "hamming": [], "f1": [], "loc": []} for k in args.k_shots
        }
        for rw_path in run_weight_files:
            r_ckpt = torch.load(rw_path, map_location=device)
            r_model = TemporalGNNMAML.from_checkpoint_dict(r_ckpt, device=device, dropout=0.0)
            r_model.eval()
            r_b_mean = r_ckpt.get("baseline_mean").to(device) if r_ckpt.get("baseline_mean") is not None else None
            r_b_std = r_ckpt.get("baseline_std").to(device) if r_ckpt.get("baseline_std") is not None else None

            r_nom = evaluate_testbed_nominal_baselines(
                r_model, args.baselines_file, device=device, baseline_mean=r_b_mean, baseline_std=r_b_std
            )
            run_nominal_fidelities.append(float(r_nom.get("nominal_fidelity_accuracy", 0.0)))

            r_tb = r_ckpt.get("test_benchmark")
            if not r_tb:
                r_tb = evaluate_k_shot_adaptation_parallel(
                    model=r_model,
                    tasks_list=test_tasks,
                    k_shots=args.k_shots,
                    q_query=args.q_query,
                    inner_lr=args.inner_lr,
                    inner_steps=args.inner_steps,
                    device=device,
                    workers=args.workers,
                    norm_mode=args.norm_mode,
                    baseline_mean=r_b_mean,
                    baseline_std=r_b_std,
                    class_weights=class_weights_t,
                    loc_weight=args.loc_weight,
                )
            for k in args.k_shots:
                mk = r_tb.get(f"{k}_shot", {})
                if mk:
                    run_kshot_metrics[k]["acc"].append(float(mk.get("accuracy", 0.0)))
                    run_kshot_metrics[k]["hamming"].append(float(mk.get("hamming_accuracy", mk.get("accuracy", 0.0))))
                    run_kshot_metrics[k]["f1"].append(float(mk.get("macro_f1", 0.0)))
                    run_kshot_metrics[k]["loc"].append(float(mk.get("top1_localization_accuracy", 0.0)))

        multi_run_summary["num_runs_evaluated"] = len(run_weight_files)
        multi_run_summary["nominal_fidelity_mean"] = round(float(np.mean(run_nominal_fidelities)), 2)
        multi_run_summary["nominal_fidelity_std"] = round(float(np.std(run_nominal_fidelities)), 2)
        multi_run_summary["k_shots"] = {}
        logger.info(
            f"  Multi-Run Nominal Fidelity: {multi_run_summary['nominal_fidelity_mean']:.2f}% +/- {multi_run_summary['nominal_fidelity_std']:.2f}%"
        )
        for k in args.k_shots:
            accs = run_kshot_metrics[k]["acc"]
            hams = run_kshot_metrics[k]["hamming"]
            f1s = run_kshot_metrics[k]["f1"]
            locs = run_kshot_metrics[k]["loc"]
            if accs:
                multi_run_summary["k_shots"][f"{k}_shot"] = {
                    "accuracy_mean": round(float(np.mean(accs)), 2),
                    "accuracy_std": round(float(np.std(accs)), 2),
                    "hamming_accuracy_mean": round(float(np.mean(hams)), 2),
                    "hamming_accuracy_std": round(float(np.std(hams)), 2),
                    "macro_f1_mean": round(float(np.mean(f1s)), 4),
                    "macro_f1_std": round(float(np.std(f1s)), 4),
                    "loc_acc_mean": round(float(np.mean(locs)), 2),
                    "loc_acc_std": round(float(np.std(locs)), 2),
                }
                logger.info(
                    f"  K = {k:02d}-Shot ({len(accs)} runs) | Exact Acc: {np.mean(accs):>5.2f}% +/- {np.std(accs):>4.2f}% | "
                    f"Hamming Acc: {np.mean(hams):>5.2f}% +/- {np.std(hams):>4.2f}% | "
                    f"Macro-F1: {np.mean(f1s):>6.4f} +/- {np.std(f1s):>6.4f} | "
                    f"Top-1 Loc: {np.mean(locs):>5.2f}% +/- {np.std(locs):>4.2f}%"
                )

    final_report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "weights_path": args.weights_path,
        "baselines_file": args.baselines_file,
        "real_world_testbed_fidelity": testbed_nominal,
        "k_shot_adaptation_benchmarks": k_shot_results,
        "multi_run_aggregated_benchmarks": multi_run_summary,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_report)), exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    logger.info(f"Real-world cross-evaluation report successfully exported to: {args.output_report}")


if __name__ == "__main__":
    main()
