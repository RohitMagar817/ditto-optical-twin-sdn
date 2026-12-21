from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import multiprocessing
import os
import random
import sys
import time
from typing import Any, Dict, Generator, List, Optional, Tuple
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
import torch.nn as nn
import torch.optim as optim

import resource
try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
except Exception:
    pass

try:
    import torch.multiprocessing as mp
    mp.set_sharing_strategy("file_system")
except Exception:
    pass

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.gnn_maml import (
    FEATURE_DIM,
    NUM_DYNAMIC_FEATURES,
    NUM_FAILURE_CLASSES,
    TemporalGNNMAML,
    compute_coral_loss,
    compute_multitask_loss,
    convert_sample_to_tensors,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
)
logger = logging.getLogger("maml_pipeline")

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
        recall_list = []
        n_ev = y_t.shape[1]
        for e in range(n_ev):
            t_col = y_t[:, e]
            p_col = y_p[:, e]
            support_e = int(np.sum(t_col == 1))
            tp = int(np.sum((t_col == 1) & (p_col == 1)))
            fp = int(np.sum((t_col == 0) & (p_col == 1)))
            fn = int(np.sum((t_col == 1) & (p_col == 0)))
            precision = tp / max(1, tp + fp)
            recall = tp / max(1, tp + fn)
            f1 = (2 * precision * recall) / max(1e-6, precision + recall)
            if support_e > 0:
                f1_list.append(f1)
                recall_list.append(recall)
            e_name = EVENT_NAMES[e] if e < len(EVENT_NAMES) else f"Event_{e}"
            per_event[e_name] = {
                "precision": float(round(precision, 4)),
                "recall": float(round(recall, 4)),
                "f1_score": float(round(f1, 4)),
                "support": support_e,
            }

        t_nom = np.all(y_t == 0, axis=1)
        p_nom = np.all(y_p == 0, axis=1)
        support_nom = int(np.sum(t_nom))
        tp_nom = int(np.sum(t_nom & p_nom))
        fp_nom = int(np.sum((~t_nom) & p_nom))
        fn_nom = int(np.sum(t_nom & (~p_nom)))
        prec_nom = tp_nom / max(1, tp_nom + fp_nom)
        rec_nom = tp_nom / max(1, tp_nom + fn_nom)
        f1_nom = (2 * prec_nom * rec_nom) / max(1e-6, prec_nom + rec_nom)
        if support_nom > 0:
            f1_list.append(f1_nom)
            recall_list.append(rec_nom)
        per_event["Nominal"] = {
            "precision": float(round(prec_nom, 4)),
            "recall": float(round(rec_nom, 4)),
            "f1_score": float(round(f1_nom, 4)),
            "support": support_nom,
        }

        macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0
        balanced_acc = float(np.mean(recall_list)) * 100.0 if recall_list else exact_match_acc
        hamming_acc = (1.0 - hamming_loss) * 100.0

        return {
            "accuracy": round(exact_match_acc, 2),
            "balanced_accuracy": round(balanced_acc, 2),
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


def resolve_dataset_file_path(file_path: str, split_name: str = "train") -> str:
    if os.path.exists(file_path):
        return file_path

    dir_name = os.path.dirname(file_path)
    base_name = os.path.basename(file_path)

    candidates = [
        file_path,
        os.path.join(dir_name, split_name, base_name),
        os.path.join(dir_name, split_name, f"optical_maml_{split_name}.jsonl"),
        os.path.join(dir_name, split_name, f"tasks_{split_name}.jsonl"),
        os.path.join(dir_name, f"optical_maml_{split_name}.jsonl"),
        os.path.join(dir_name, f"tasks_{split_name}.jsonl"),
    ]
    parent_dir = os.path.dirname(dir_name)
    candidates.extend([
        os.path.join(dir_name, f"optical_maml_{split_name}.jsonl"),
        os.path.join(dir_name, f"tasks_{split_name}.jsonl"),
        os.path.join(parent_dir, base_name),
        os.path.join(parent_dir, f"tasks_{split_name}.jsonl"),
    ])

    for cand in candidates:
        if cand and os.path.exists(cand):
            logger.info(f"Resolved dataset path '{file_path}' -> '{cand}'")
            return cand

    return file_path


def stream_tasks_from_jsonl(file_path: str) -> Generator[Dict[str, Any], None, None]:
    eff_path = resolve_dataset_file_path(file_path)
    if not os.path.exists(eff_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path} (also tried resolved paths)")

    with open(eff_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                task = json.loads(line)
                yield task
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping malformed line {line_num} in {eff_path}: {e}")
                continue


def compute_nominal_baseline_stats_streaming(
    file_path: str,
    device: torch.device,
    telemetry_mask_mode: str = "receiver_only",
    allowed_topologies: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logger.info("Computing Global Nominal Baseline Z-Score Stats (streaming Class 0 from %s)...", file_path)
    nom_features = []
    for task in stream_tasks_from_jsonl(file_path):
        if allowed_topologies and task.get("topology_name") not in allowed_topologies:
            continue
        for sample in task.get("samples", []):
            if int(sample.get("class_id", -1)) == 0:
                tensors = convert_sample_to_tensors(sample, telemetry_mask_mode=telemetry_mask_mode)
                rx_slice = tensors["x"][:, -3:, :NUM_DYNAMIC_FEATURES]
                nom_features.append(rx_slice.reshape(-1, NUM_DYNAMIC_FEATURES))
                if len(nom_features) >= 500:
                    break
        if len(nom_features) >= 500:
            break

    if nom_features:
        cat_features = torch.cat(nom_features, dim=0)
        mean = cat_features.mean(dim=0).to(device)
        std = torch.clamp(cat_features.std(dim=0), min=0.05).to(device)
    else:
        mean = torch.zeros(NUM_DYNAMIC_FEATURES, device=device)
        std = torch.ones(NUM_DYNAMIC_FEATURES, device=device)
    logger.info(f"Nominal Baseline Stats Computed (Streaming): Mean={mean.tolist()}, Std={std.tolist()}")
    return mean, std


def stream_and_preconvert_tasks(
    file_path: str,
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    norm_mode: str = "global_nominal",
    telemetry_mask_mode: str = "receiver_only",
    max_tasks: Optional[int] = None,
    allowed_topologies: Optional[List[str]] = None,
    split_name: str = "tasks",
) -> List[Dict[str, Any]]:
    t0 = time.time()
    tasks: List[Dict[str, Any]] = []
    eff_mean = baseline_mean.cpu() if (norm_mode == "global_nominal" and baseline_mean is not None) else None
    eff_std = baseline_std.cpu() if (norm_mode == "global_nominal" and baseline_std is not None) else None

    for task in stream_tasks_from_jsonl(file_path):
        if allowed_topologies and task.get("topology_name") not in allowed_topologies:
            continue
        _ensure_task_tensors(
            task,
            baseline_mean=eff_mean,
            baseline_std=eff_std,
            telemetry_mask_mode=telemetry_mask_mode,
        )
        task.pop("samples", None)
        tasks.append(task)
        if max_tasks is not None and len(tasks) >= max_tasks:
            break

    logger.info(
        f"Streamed & tensor-cached {len(tasks)} {split_name} in {time.time() - t0:.2f}s "
        f"(norm_mode={norm_mode}, mask_mode={telemetry_mask_mode}, raw JSON freed)"
    )
    return tasks


def load_and_cache_tasks(file_path: str, max_tasks: Optional[int] = None) -> List[Dict[str, Any]]:
    logger.info(f"Pre-caching dataset into host RAM: {file_path} ...")
    t0 = time.time()
    tasks: List[Dict[str, Any]] = []
    for task in stream_tasks_from_jsonl(file_path):
        tasks.append(task)
        if max_tasks is not None and len(tasks) >= max_tasks:
            break
    t_elapsed = time.time() - t0
    logger.info(f"Cached {len(tasks)} tasks into RAM in {t_elapsed:.2f}s ({file_path})")
    return tasks


def partition_task_support_query(
    samples: List[Dict[str, Any]],
    k_shot: int = 5,
    q_query: int = 5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    by_class: Dict[int, List[Dict[str, Any]]] = {}
    for s in samples:
        raw_cid = s.get("class_id", 0)
        cid = int(raw_cid.item()) if isinstance(raw_cid, torch.Tensor) else int(raw_cid)
        by_class.setdefault(cid, []).append(s)

    support_set: List[Dict[str, Any]] = []
    query_set: List[Dict[str, Any]] = []

    for cid, class_samples in by_class.items():
        shuffled = list(class_samples)
        random.shuffle(shuffled)
        k_actual = min(k_shot, len(shuffled) // 2)
        support_set.extend(shuffled[:k_actual])
        q_actual = min(q_query, len(shuffled) - k_actual)
        query_set.extend(shuffled[k_actual : k_actual + q_actual])

    random.shuffle(support_set)
    random.shuffle(query_set)
    return support_set, query_set


DEFAULT_CLASS_WEIGHTS = torch.tensor([2.5, 1.8, 1.5, 2.0], dtype=torch.float32)


def extract_task_nominal_baseline(
    samples: List[Dict[str, Any]],
    telemetry_mask_mode: str = "receiver_only",
) -> Optional[torch.Tensor]:
    nom_node_vecs = []
    for s in samples:
        raw_cid = s.get("class_id", -1)
        cid = int(raw_cid.item()) if isinstance(raw_cid, torch.Tensor) else int(raw_cid)
        if cid == 0:
            seq = s.get("telemetry_sequence", [])
            if seq:
                t_tensors = convert_sample_to_tensors(s, telemetry_mask_mode=telemetry_mask_mode)
                nom_node_vecs.append(t_tensors["x"][:, :, :NUM_DYNAMIC_FEATURES].mean(dim=0))
    if nom_node_vecs:
        first_n = nom_node_vecs[0].size(0)
        if all(v.size(0) == first_n for v in nom_node_vecs):
            return torch.stack(nom_node_vecs, dim=0).mean(dim=0)
        return torch.stack([v.mean(dim=0) for v in nom_node_vecs], dim=0).mean(dim=0)
    return None


def _split_task_turnup_calibration(
    samples_raw: List[Dict[str, Any]],
    telemetry_mask_mode: str = "receiver_only",
    n_cal: int = 2,
) -> Tuple[Optional[torch.Tensor], List[Dict[str, Any]]]:
    cal_vecs: List[torch.Tensor] = []
    eval_samples: List[Dict[str, Any]] = []
    nom_total = sum(1 for s in samples_raw if int(s.get("class_id", -1)) == 0)
    eff_n_cal = min(n_cal, max(0, nom_total - 6))

    for s in samples_raw:
        cid = int(s.get("class_id", -1))
        if cid == 0 and len(cal_vecs) < eff_n_cal:
            t_raw = convert_sample_to_tensors(s, telemetry_mask_mode=telemetry_mask_mode)
            cal_vecs.append(t_raw["x"][:, :, :NUM_DYNAMIC_FEATURES].mean(dim=0))
        else:
            eval_samples.append(s)

    if cal_vecs:
        first_n = cal_vecs[0].size(0)
        if all(v.size(0) == first_n for v in cal_vecs):
            return torch.stack(cal_vecs, dim=0).mean(dim=0), eval_samples
        return torch.stack([v.mean(dim=0) for v in cal_vecs], dim=0).mean(dim=0), eval_samples
    return None, samples_raw


def _ensure_task_tensors(
    task: Dict[str, Any],
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    telemetry_mask_mode: str = "receiver_only",
) -> List[Dict[str, torch.Tensor]]:
    if "tensor_samples" not in task:
        samples_raw = task.get("samples", [])
        if baseline_mean is not None or baseline_std is not None:
            task_b_mean, eval_raw = _split_task_turnup_calibration(
                samples_raw, telemetry_mask_mode=telemetry_mask_mode, n_cal=2
            )
            eff_mean = task_b_mean if task_b_mean is not None else baseline_mean
            task["tensor_samples"] = [
                convert_sample_to_tensors(
                    s,
                    baseline_mean=eff_mean,
                    baseline_std=baseline_std,
                    telemetry_mask_mode=telemetry_mask_mode,
                )
                for s in eval_raw
            ]
        else:
            task["tensor_samples"] = [
                convert_sample_to_tensors(
                    s,
                    baseline_mean=None,
                    baseline_std=None,
                    telemetry_mask_mode=telemetry_mask_mode,
                )
                for s in samples_raw
            ]
    return task["tensor_samples"]


def _group_samples_by_graph(
    samples: List[Dict[str, torch.Tensor]],
    device: torch.device,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]:
    groups: Dict[int, List[Dict[str, torch.Tensor]]] = {}
    for s in samples:
        n_nodes = int(s["x"].size(1))
        groups.setdefault(n_nodes, []).append(s)

    batched_groups = []
    for n_nodes, g_samples in groups.items():
        B = len(g_samples)
        x_b = torch.stack([s["x"] for s in g_samples], dim=0).to(device)
        edge_index = g_samples[0]["edge_index"].to(device)
        cls_list = [s.get("event_labels", s.get("class_id")) for s in g_samples]
        target_cls_b = torch.stack(cls_list, dim=0).to(device)
        target_loc_b = torch.stack([s["loc_target"] for s in g_samples], dim=0).to(device)
        batched_groups.append((x_b, edge_index, target_cls_b, target_loc_b, B))
    return batched_groups


def preconvert_tasks_to_tensors(
    tasks: List[Dict[str, Any]],
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    norm_mode: str = "global_nominal",
    split_name: str = "tasks",
    telemetry_mask_mode: str = "receiver_only",
) -> None:
    if norm_mode == "task_relative":
        logger.warning(
            "[DEPRECATION] norm_mode='task_relative' removes steady-state signals and cross-run drift; "
            "using global_nominal normalization instead."
        )
        norm_mode = "global_nominal"

    t0 = time.time()
    for task in tasks:
        if "tensor_samples" not in task:
            if norm_mode == "global_nominal":
                _ensure_task_tensors(
                    task,
                    baseline_mean=baseline_mean,
                    baseline_std=baseline_std,
                    telemetry_mask_mode=telemetry_mask_mode,
                )
            else:
                _ensure_task_tensors(
                    task,
                    baseline_mean=None,
                    baseline_std=None,
                    telemetry_mask_mode=telemetry_mask_mode,
                )
    t1 = time.time()
    logger.info(f"Pre-converted {len(tasks)} {split_name} into PyTorch tensors in RAM in {t1 - t0:.2f}s (norm_mode={norm_mode}, mask_mode={telemetry_mask_mode})")


def adapt_inner_loop(
    model: TemporalGNNMAML,
    support_samples: List[Dict[str, torch.Tensor]],
    inner_lr: float = 0.01,
    inner_steps: int = 1,
    first_order: bool = True,
    device: torch.device = torch.device("cpu"),
    class_weights: Optional[torch.Tensor] = None,
    loc_weight: float = 0.25,
) -> Dict[str, torch.Tensor]:
    adapted_params = {
        name: param.clone() for name, param in model.named_parameters() if param.requires_grad
    }

    if not support_samples:
        return adapted_params

    batched_support = _group_samples_by_graph(support_samples, device=device)
    total_samples = max(1, len(support_samples))

    use_cudnn = model.training or device.type != "cuda"

    for step in range(inner_steps):
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            total_supp_loss = torch.tensor(0.0, device=device)
            for x_b, edge_index, target_cls_b, target_loc_b, B in batched_support:
                logits_cls, logits_loc = model.forward(x_b, edge_index, params=adapted_params)
                loss, _, _ = compute_multitask_loss(
                    logits_cls, logits_loc, target_cls_b, target_loc_b,
                    loc_weight=loc_weight, class_weights=class_weights
                )
                total_supp_loss = total_supp_loss + (loss * B)

            total_supp_loss = total_supp_loss / total_samples

            grads = torch.autograd.grad(
                total_supp_loss,
                adapted_params.values(),
                create_graph=not first_order,
                retain_graph=not first_order,
                allow_unused=True,
            )

        new_params = {}
        for (name, param), grad in zip(adapted_params.items(), grads):
            if grad is not None:
                new_params[name] = param - (inner_lr * grad)
            else:
                new_params[name] = param
        adapted_params = new_params

    return adapted_params


def _eval_single_val_task(
    task: Dict[str, Any],
    model: TemporalGNNMAML,
    k_shot: int,
    q_query: int,
    inner_lr: float,
    inner_steps: int,
    device: torch.device,
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    class_weights: Optional[torch.Tensor] = None,
    loc_weight: float = 0.25,
    telemetry_mask_mode: str = "receiver_only",
) -> Optional[Tuple[float, List[Any], List[Any], int, int]]:
    tensor_samples = _ensure_task_tensors(
        task,
        baseline_mean=baseline_mean,
        baseline_std=baseline_std,
        telemetry_mask_mode=telemetry_mask_mode,
    )
    if len(tensor_samples) < (k_shot * NUM_FAILURE_CLASSES):
        return None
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

    task_loss = 0.0
    y_true_task = []
    y_pred_task = []
    loc_correct = 0
    loc_total = 0

    batched_query = _group_samples_by_graph(query_tensors, device=device)

    with torch.no_grad():
        for x_b, edge_index, target_cls_b, target_loc_b, B in batched_query:
            logits_cls, logits_loc = model.forward(x_b, edge_index, params=adapted_params)
            loss, _, _ = compute_multitask_loss(
                logits_cls, logits_loc, target_cls_b, target_loc_b,
                loc_weight=loc_weight, class_weights=class_weights
            )
            task_loss += loss.item() * B

            if target_cls_b.dim() >= 2 and target_cls_b.size(-1) == NUM_EVENTS:
                probs = torch.sigmoid(logits_cls)
                preds_np = (probs >= 0.5).int().cpu().numpy()
                trues_np = target_cls_b.int().cpu().numpy()
                for b_idx in range(B):
                    y_true_task.append(trues_np[b_idx])
                    y_pred_task.append(preds_np[b_idx])
                    if trues_np[b_idx].sum() > 0 and target_loc_b[b_idx].sum() > 0:
                        loc_total += 1
                        top1_pred = int(torch.argmax(logits_loc[b_idx]).item())
                        if target_loc_b[b_idx, top1_pred].item() > 0.5:
                            loc_correct += 1
            else:
                preds_np = torch.argmax(logits_cls, dim=-1).cpu().numpy()
                trues_np = target_cls_b.view(-1).cpu().numpy()
                for b_idx in range(B):
                    y_true_task.append(int(trues_np[b_idx]))
                    y_pred_task.append(int(preds_np[b_idx]))
                    if trues_np[b_idx] > 0 and target_loc_b[b_idx].sum() > 0:
                        loc_total += 1
                        top1_pred = int(torch.argmax(logits_loc[b_idx]).item())
                        if target_loc_b[b_idx, top1_pred].item() > 0.5:
                            loc_correct += 1

    mean_task_loss = task_loss / max(1, len(query_tensors))
    return mean_task_loss, y_true_task, y_pred_task, loc_correct, loc_total


def evaluate_meta_split_parallel(
    model: TemporalGNNMAML,
    tasks_list: List[Dict[str, Any]],
    k_shot: int = 5,
    q_query: int = 15,
    inner_lr: float = 0.01,
    inner_steps: int = 3,
    device: torch.device = torch.device("cpu"),
    max_tasks: Optional[int] = None,
    num_workers: int = 4,
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    class_weights: Optional[torch.Tensor] = None,
    loc_weight: float = 0.2,
    telemetry_mask_mode: str = "receiver_only",
) -> Tuple[float, float, float, float]:
    model.eval()
    tasks_to_eval = tasks_list[:max_tasks] if max_tasks is not None else tasks_list

    total_val_loss = 0.0
    all_y_true: List[int] = []
    all_y_pred: List[int] = []
    total_loc_correct = 0
    total_loc_faults = 0
    evaluated_count = 0

    if device.type == "cuda" or num_workers <= 1:
        for task in tasks_to_eval:
            res = _eval_single_val_task(
                task, model, k_shot, q_query, inner_lr, inner_steps, device,
                baseline_mean=baseline_mean, baseline_std=baseline_std,
                class_weights=class_weights, loc_weight=loc_weight,
                telemetry_mask_mode=telemetry_mask_mode,
            )
            if res is not None:
                t_loss, yt, yp, lc, lt = res
                total_val_loss += t_loss
                all_y_true.extend(yt)
                all_y_pred.extend(yp)
                total_loc_correct += lc
                total_loc_faults += lt
                evaluated_count += 1
    else:
        workers = max(1, min(num_workers, len(tasks_to_eval)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _eval_single_val_task,
                    task,
                    model,
                    k_shot,
                    q_query,
                    inner_lr,
                    inner_steps,
                    device,
                    baseline_mean,
                    baseline_std,
                    class_weights,
                    loc_weight,
                    telemetry_mask_mode,
                )
                for task in tasks_to_eval
            ]

            for future in concurrent.futures.as_completed(futures):
                res = future.result()
                if res is not None:
                    t_loss, yt, yp, lc, lt = res
                    total_val_loss += t_loss
                    all_y_true.extend(yt)
                    all_y_pred.extend(yp)
                    total_loc_correct += lc
                    total_loc_faults += lt
                    evaluated_count += 1

    metrics = compute_classification_metrics(all_y_true, all_y_pred)
    val_acc = metrics["accuracy"]
    val_macro_f1 = metrics["macro_f1"]
    loc_acc = (total_loc_correct / max(1, total_loc_faults)) * 100.0 if total_loc_faults > 0 else 100.0
    mean_loss = total_val_loss / max(1, evaluated_count)
    return val_acc, mean_loss, val_macro_f1, loc_acc


def _eval_single_test_task(
    task: Dict[str, Any],
    model: TemporalGNNMAML,
    k_shot: int,
    q_query: int,
    inner_lr: float,
    inner_steps: int,
    device: torch.device,
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    class_weights: Optional[torch.Tensor] = None,
    loc_weight: float = 0.25,
    telemetry_mask_mode: str = "receiver_only",
) -> Optional[Tuple[List[Any], List[Any], int, int, List[float]]]:
    tensor_samples = _ensure_task_tensors(
        task,
        baseline_mean=baseline_mean,
        baseline_std=baseline_std,
        telemetry_mask_mode=telemetry_mask_mode,
    )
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


def evaluate_test_benchmark_parallel(
    model: TemporalGNNMAML,
    test_tasks: List[Dict[str, Any]],
    k_shots: List[int] = [0, 1, 3, 5],
    q_query: int = 20,
    inner_lr: float = 0.01,
    inner_steps: int = 3,
    device: torch.device = torch.device("cpu"),
    workers: int = 4,
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    max_tasks: Optional[int] = None,
    class_weights: Optional[torch.Tensor] = None,
    loc_weight: float = 0.2,
    telemetry_mask_mode: str = "receiver_only",
) -> Dict[str, Any]:
    model.eval()
    tasks_to_test = test_tasks[:max_tasks] if max_tasks is not None else test_tasks
    logger.info("HELD-OUT TOPOLOGY META-TESTING BENCHMARK (TEST SPLIT)")
    logger.info(f"Held-out Tasks: {len(tasks_to_test)} | K-Shots Tested: {k_shots} | Parallel Workers: {workers}")

    benchmark_results: Dict[str, Any] = {}

    for k in k_shots:
        y_true_all: List[int] = []
        y_pred_all: List[int] = []
        correct_loc_count = 0
        total_loc_faults = 0
        inference_latencies_ms: List[float] = []

        if device.type == "cuda" or workers <= 1:
            for task in tasks_to_test:
                res = _eval_single_test_task(
                    task, model, k, q_query, inner_lr, inner_steps, device,
                    baseline_mean=baseline_mean, baseline_std=baseline_std,
                    class_weights=class_weights, loc_weight=loc_weight,
                    telemetry_mask_mode=telemetry_mask_mode,
                )
                if res is not None:
                    yt, yp, lc, lt, lats = res
                    y_true_all.extend(yt)
                    y_pred_all.extend(yp)
                    correct_loc_count += lc
                    total_loc_faults += lt
                    inference_latencies_ms.extend(lats)
        else:
            worker_count = max(1, min(workers, len(tasks_to_test)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [
                    executor.submit(
                        _eval_single_test_task,
                        task,
                        model,
                        k,
                        q_query,
                        inner_lr,
                        inner_steps,
                        device,
                        baseline_mean,
                        baseline_std,
                        class_weights,
                        loc_weight,
                        telemetry_mask_mode,
                    )
                    for task in tasks_to_test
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

        logger.info(
            f"  K = {k:02d}-Shot Adaptation | Exact Acc: {metrics['accuracy']:>6.2f}% | "
            f"Hamming Acc: {metrics.get('hamming_accuracy', metrics['accuracy']):>6.2f}% | "
            f"Macro-F1: {metrics['macro_f1']:>6.4f} | Top-1 Loc: {metrics['top1_localization_accuracy']:>6.2f}% | "
            f"Mean Latency: {metrics['mean_latency_ms']:>5.2f} ms"
        )

    return benchmark_results


def compute_nominal_baseline_stats(
    train_tasks: List[Dict[str, Any]],
    device: torch.device,
    telemetry_mask_mode: str = "receiver_only",
) -> Tuple[torch.Tensor, torch.Tensor]:
    logger.info("Computing Global Nominal Baseline Z-Score Normalization Statistics (Class 0)...")
    nom_features = []

    for task in train_tasks:
        for sample in task.get("samples", []):
            if int(sample.get("class_id", -1)) == 0:
                tensors = convert_sample_to_tensors(sample, telemetry_mask_mode=telemetry_mask_mode)
                rx_slice = tensors["x"][:, -3:, :NUM_DYNAMIC_FEATURES]
                nom_features.append(rx_slice.reshape(-1, NUM_DYNAMIC_FEATURES))
                if len(nom_features) >= 500:
                    break
        if len(nom_features) >= 500:
            break

    if nom_features:
        cat_features = torch.cat(nom_features, dim=0)
        mean = cat_features.mean(dim=0).to(device)
        std = torch.clamp(cat_features.std(dim=0), min=0.05).to(device)
    else:
        mean = torch.zeros(NUM_DYNAMIC_FEATURES, device=device)
        std = torch.ones(NUM_DYNAMIC_FEATURES, device=device)

    logger.info(f"Nominal Baseline Stats Computed: Mean={mean.tolist()}, Std={std.tolist()}")
    return mean, std


def run_single_experiment(
    run_idx: int,
    train_tasks: List[Dict[str, Any]],
    val_tasks: List[Dict[str, Any]],
    test_tasks: List[Dict[str, Any]],
    epochs: int = 100,
    meta_batch_size: int = 4,
    inner_lr: float = 0.01,
    meta_lr: float = 0.001,
    k_shot: int = 5,
    q_query: int = 5,
    inner_steps: int = 1,
    inner_steps_eval: int = 3,
    first_order: bool = True,
    device: torch.device = torch.device("cpu"),
    output_dir: str = "weights",
    max_train_tasks: Optional[int] = None,
    max_val_tasks: Optional[int] = None,
    log_interval: int = 50,
    eval_workers: int = 4,
    k_shots_test: List[int] = [0, 1, 3, 5],
    tasks_per_epoch: Optional[int] = None,
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    val_interval: int = 5,
    max_test_tasks: Optional[int] = None,
    use_class_weights: bool = True,
    loc_weight: float = 0.2,
    custom_class_weights: Optional[List[float]] = None,
    norm_mode: str = "global_nominal",
    telemetry_mask_mode: str = "receiver_only",
    num_gat_layers: int = 4,
    gat_heads: int = 4,
    use_coral: bool = False,
    coral_weight: float = 0.10,
) -> Tuple[float, float, List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    seed = 42 + run_idx
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if use_class_weights:
        if custom_class_weights:
            class_weights = torch.tensor(custom_class_weights, dtype=torch.float32, device=device)
        else:
            class_weights = DEFAULT_CLASS_WEIGHTS.to(device)
    else:
        class_weights = None

    budget_str = f"{tasks_per_epoch}/ep" if tasks_per_epoch else f"{len(train_tasks)}/ep"
    logger.info(
        f"Run {run_idx + 1} (seed={seed}) | epochs={epochs}, tasks={budget_str}, "
        f"meta_lr={meta_lr}, inner_lr={inner_lr}, loc_w={loc_weight}, mask={telemetry_mask_mode}"
    )

    model = TemporalGNNMAML(
        in_dim=FEATURE_DIM,
        hidden_dim=64,
        num_classes=NUM_FAILURE_CLASSES,
        heads=gat_heads,
        dropout=0.1,
        num_gat_layers=num_gat_layers,
    ).to(device)

    meta_optimizer = optim.AdamW(model.parameters(), lr=meta_lr, weight_decay=1e-4)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(meta_optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = -1.0
    best_loc_acc = 0.0
    best_checkpoint: Dict[str, Any] = {}
    run_history: List[Dict[str, Any]] = []
    last_val_acc = 0.0
    last_val_loss = 0.0
    last_val_macro_f1 = 0.0
    last_val_loc_acc = 0.0

    run_train_tasks = list(train_tasks)
    random.shuffle(run_train_tasks)

    for epoch in range(1, epochs + 1):
        epoch_start_time = time.time()
        model.train()

        meta_train_loss = 0.0
        meta_train_acc = 0.0
        meta_tasks_processed = 0

        current_meta_batch_loss = torch.tensor(0.0, device=device)
        tasks_in_batch = 0

        meta_optimizer.zero_grad()

        if tasks_per_epoch is not None:
            start_idx = ((epoch - 1) * tasks_per_epoch) % len(run_train_tasks)
            epoch_tasks = [run_train_tasks[(start_idx + i) % len(run_train_tasks)] for i in range(tasks_per_epoch)]
        else:
            epoch_tasks = list(run_train_tasks[:max_train_tasks]) if max_train_tasks else list(run_train_tasks)
            random.shuffle(epoch_tasks)

        total_train_tasks = len(epoch_tasks)
        epoch_train_y_true: List[int] = []
        epoch_train_y_pred: List[int] = []

        for task in epoch_tasks:
            tensor_samples = _ensure_task_tensors(
                task,
                baseline_mean=baseline_mean,
                baseline_std=baseline_std,
                telemetry_mask_mode=telemetry_mask_mode,
            )
            if len(tensor_samples) < (k_shot * NUM_FAILURE_CLASSES):
                continue
            supp_tensors, query_tensors = partition_task_support_query(
                tensor_samples, k_shot=k_shot, q_query=q_query
            )

            adapted_params = adapt_inner_loop(
                model=model,
                support_samples=supp_tensors,
                inner_lr=inner_lr,
                inner_steps=inner_steps,
                first_order=first_order,
                device=device,
                class_weights=class_weights,
                loc_weight=loc_weight,
            )

            task_query_loss = torch.tensor(0.0, device=device)
            correct_cls = 0
            batched_query = _group_samples_by_graph(query_tensors, device=device)
            z_source_list = []

            for x_b, edge_index, target_cls_b, target_loc_b, B in batched_query:
                if use_coral and val_tasks:
                    logits_cls, logits_loc, z_q_b = model.forward(
                        x_b, edge_index, params=adapted_params, return_features=True
                    )
                    z_source_list.append(z_q_b)
                else:
                    logits_cls, logits_loc = model.forward(x_b, edge_index, params=adapted_params)
                loss, _, _ = compute_multitask_loss(
                    logits_cls, logits_loc, target_cls_b, target_loc_b,
                    loc_weight=loc_weight, class_weights=class_weights
                )
                task_query_loss = task_query_loss + (loss * B)

                if target_cls_b.dim() >= 2 and target_cls_b.size(-1) == NUM_EVENTS:
                    probs = torch.sigmoid(logits_cls)
                    preds_ev = (probs >= 0.5).int()
                    trues_ev = target_cls_b.int()
                    preds_np = preds_ev.cpu().numpy()
                    trues_np = trues_ev.cpu().numpy()
                    for b_idx in range(B):
                        epoch_train_y_true.append(trues_np[b_idx])
                        epoch_train_y_pred.append(preds_np[b_idx])
                    correct_cls += int(torch.all(preds_ev == trues_ev, dim=-1).sum().item())
                else:
                    preds_c = torch.argmax(logits_cls, dim=-1)
                    trues_c = target_cls_b.view(-1)
                    for b_idx in range(B):
                        epoch_train_y_true.append(int(trues_c[b_idx].item()))
                        epoch_train_y_pred.append(int(preds_c[b_idx].item()))
                    correct_cls += int((preds_c == trues_c).sum().item())

            task_query_loss = task_query_loss / max(1, len(query_tensors))

            if use_coral and val_tasks and z_source_list:
                z_src = torch.cat(z_source_list, dim=0)
                tgt_task = random.choice(val_tasks)
                tgt_tensors = _ensure_task_tensors(
                    tgt_task,
                    baseline_mean=baseline_mean,
                    baseline_std=baseline_std,
                    telemetry_mask_mode=telemetry_mask_mode,
                )
                if len(tgt_tensors) >= 2:
                    tgt_sub = tgt_tensors if len(tgt_tensors) <= 16 else random.sample(tgt_tensors, 16)
                    batched_tgt = _group_samples_by_graph(tgt_sub, device=device)
                    z_tgt_list = []
                    for xt_b, et_b, _, _, _ in batched_tgt:
                        _, _, z_t_b = model.forward(xt_b, et_b, params=None, return_features=True)
                        z_tgt_list.append(z_t_b)
                    if z_tgt_list:
                        z_tgt = torch.cat(z_tgt_list, dim=0)
                        coral_loss = compute_coral_loss(z_src, z_tgt)
                        task_query_loss = task_query_loss + (coral_weight * coral_loss)

            task_acc = (correct_cls / max(1, len(query_tensors))) * 100.0

            current_meta_batch_loss = current_meta_batch_loss + task_query_loss
            meta_train_loss += task_query_loss.item()
            meta_train_acc += task_acc
            tasks_in_batch += 1
            meta_tasks_processed += 1

            if tasks_in_batch >= meta_batch_size:
                step_loss = current_meta_batch_loss / tasks_in_batch
                step_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                meta_optimizer.step()
                meta_optimizer.zero_grad()
                current_meta_batch_loss = torch.tensor(0.0, device=device)
                tasks_in_batch = 0

            if meta_tasks_processed % log_interval == 0:
                pct = (meta_tasks_processed / total_train_tasks) * 100.0
                logger.info(
                    f"Run {run_idx+1} | Ep [{epoch:03d}/{epochs:03d}] | "
                    f"Processed {meta_tasks_processed:04d}/{total_train_tasks:04d} tasks ({pct:5.1f}%) | "
                    f"Train Loss: {meta_train_loss / meta_tasks_processed:.4f} | "
                    f"Train Acc: {meta_train_acc / meta_tasks_processed:.2f}%"
                )

        if tasks_in_batch > 0:
            step_loss = current_meta_batch_loss / tasks_in_batch
            step_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            meta_optimizer.step()
            meta_optimizer.zero_grad()

        lr_scheduler.step()

        mean_train_loss = meta_train_loss / max(1, meta_tasks_processed)
        mean_train_acc = meta_train_acc / max(1, meta_tasks_processed)
        train_cls_metrics = compute_classification_metrics(epoch_train_y_true, epoch_train_y_pred)
        mean_train_macro_f1 = train_cls_metrics.get("macro_f1", 0.0)

        should_validate = (epoch % val_interval == 0) or (epoch == epochs)
        if should_validate:
            val_acc, val_loss, val_macro_f1, val_loc_acc = evaluate_meta_split_parallel(
                model=model,
                tasks_list=val_tasks,
                k_shot=k_shot,
                q_query=q_query,
                inner_lr=inner_lr,
                inner_steps=inner_steps_eval,
                device=device,
                max_tasks=max_val_tasks if max_val_tasks is not None else 10,
                num_workers=eval_workers,
                baseline_mean=baseline_mean,
                baseline_std=baseline_std,
                class_weights=class_weights,
                loc_weight=loc_weight,
                telemetry_mask_mode=telemetry_mask_mode,
            )
            last_val_acc = val_acc
            last_val_loss = val_loss
            last_val_macro_f1 = val_macro_f1
            last_val_loc_acc = val_loc_acc
        else:
            val_acc = last_val_acc
            val_loss = last_val_loss
            val_macro_f1 = last_val_macro_f1
            val_loc_acc = last_val_loc_acc

        epoch_duration = time.time() - epoch_start_time

        should_log_epoch = (epoch % val_interval == 0) or (epoch % 5 == 0) or (epoch == 1) or (epoch == epochs)
        if should_log_epoch:
            val_msg = (
                f"Val Loss={val_loss:.4f}, Acc={val_acc:.2f}%, F1={val_macro_f1:.4f}, Loc={val_loc_acc:.2f}%"
                if should_validate
                else f"Last Val Acc={val_acc:.2f}%"
            )
            logger.info(
                f"Run {run_idx+1} Ep {epoch:03d}/{epochs:03d} ({epoch_duration:.1f}s) | "
                f"Train Loss={mean_train_loss:.4f}, Acc={mean_train_acc:.2f}% | {val_msg}"
            )

        run_history.append({
            "epoch": epoch,
            "train_loss": round(float(mean_train_loss), 6),
            "train_acc": round(float(mean_train_acc), 4),
            "train_macro_f1": round(float(mean_train_macro_f1), 4),
            "val_loss": round(float(val_loss), 6),
            "val_acc": round(float(val_acc), 4),
            "val_macro_f1": round(float(val_macro_f1), 4),
            "val_loc_acc": round(float(val_loc_acc), 4),
            "epoch_duration_s": round(float(epoch_duration), 2),
        })

        min_ckpt_epoch = min(20, max(1, epochs // 2))
        val_score = val_acc + (10.0 * val_macro_f1)
        best_val_score = best_checkpoint.get("val_score", -1.0) if best_checkpoint else -1.0
        if (epoch >= min_ckpt_epoch or not best_checkpoint) and val_score > best_val_score:
            best_val_acc = val_acc
            best_loc_acc = val_loc_acc
            best_checkpoint = {
                "run_idx": run_idx,
                "seed": seed,
                "epoch": epoch,
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "val_acc": val_acc,
                "val_macro_f1": val_macro_f1,
                "val_score": val_score,
                "val_loss": val_loss,
                "val_loc_acc": val_loc_acc,
                "in_dim": FEATURE_DIM,
                "hidden_dim": 64,
                "num_classes": NUM_FAILURE_CLASSES,
                "num_gat_layers": num_gat_layers,
                "gat_heads": gat_heads,
                "telemetry_mask_mode": telemetry_mask_mode,
                "use_coral": use_coral,
                "coral_weight": coral_weight,
                "norm_mode": norm_mode,
                "baseline_mean": baseline_mean.cpu() if baseline_mean is not None else None,
                "baseline_std": baseline_std.cpu() if baseline_std is not None else None,
            }

    run_weights_path = os.path.join(output_dir, f"maml_model_weights_run_{run_idx}.pth")
    torch.save(best_checkpoint, run_weights_path)
    logger.info(f"Run {run_idx + 1} training complete. Best Val Acc: {best_val_acc:.2f}%. Saved to {run_weights_path}")

    if test_tasks:
        logger.info(f"Evaluating held-out test split for Run {run_idx + 1} (best epoch {best_checkpoint.get('epoch', '?')})")

        model.load_state_dict(best_checkpoint["model_state_dict"])
        test_benchmark = evaluate_test_benchmark_parallel(
            model=model,
            test_tasks=test_tasks,
            k_shots=k_shots_test,
            q_query=20,
            inner_lr=inner_lr,
            inner_steps=inner_steps_eval,
            device=device,
            workers=eval_workers,
            baseline_mean=baseline_mean,
            baseline_std=baseline_std,
            max_tasks=max_test_tasks,
            class_weights=class_weights,
            loc_weight=loc_weight,
            telemetry_mask_mode=telemetry_mask_mode,
        )
    else:
        logger.info("No held-out test tasks provided; skipping held-out test benchmark phase.")
        test_benchmark = {}

    best_checkpoint["test_benchmark"] = test_benchmark
    torch.save(best_checkpoint, run_weights_path)

    return best_val_acc, best_loc_acc, run_history, best_checkpoint, test_benchmark


def train_maml(
    train_file: str,
    val_file: str,
    test_file: str,
    num_runs: int = 1,
    start_run: int = 0,
    epochs: int = 100,
    meta_batch_size: int = 4,
    inner_lr: float = 0.01,
    meta_lr: float = 0.001,
    k_shot: int = 5,
    q_query: int = 5,
    inner_steps: int = 1,
    inner_steps_eval: int = 3,
    first_order: bool = True,
    device_name: str = "cuda",
    output_dir: str = "weights",
    history_file: str = "data/maml_training_history.json",
    max_train_tasks: Optional[int] = None,
    max_val_tasks: Optional[int] = None,
    log_interval: int = 50,
    cache_in_memory: bool = True,
    workers: int = 4,
    parallel_runs: bool = False,
    k_shots_test: List[int] = [0, 1, 3, 5],
    tasks_per_epoch: Optional[int] = None,
    val_interval: int = 5,
    max_test_tasks: Optional[int] = None,
    norm_mode: str = "global_nominal",
    use_class_weights: bool = True,
    loc_weight: float = 0.2,
    custom_class_weights: Optional[List[float]] = None,
    split_by_topology: bool = False,
    train_topologies: Optional[List[str]] = None,
    val_topologies: Optional[List[str]] = None,
    test_topologies: Optional[List[str]] = None,
    telemetry_mask_mode: str = "receiver_only",
    num_gat_layers: int = 4,
    gat_heads: int = 4,
    use_coral: bool = False,
    coral_weight: float = 0.10,
):
    if norm_mode == "task_relative":
        logger.warning(
            "[DEPRECATION] norm_mode='task_relative' removes steady-state signals and cross-run +/-0.5 dB drift; "
            "switching to norm_mode='global_nominal'."
        )
        norm_mode = "global_nominal"
    if telemetry_mask_mode == "full_monitoring":
        telemetry_mask_mode = "full"

    if train_topologies is None:
        train_topologies = ["Colt", "Dfn", "Garr201201"]
    if val_topologies is None:
        val_topologies = ["Abilene", "Nsfnet"]
    if test_topologies is None:
        test_topologies = ["Geant2012", "Surfnet"]
    total_ram_gb = psutil.virtual_memory().total / (1024**3)
    avail_ram_gb = psutil.virtual_memory().available / (1024**3)
    cpu_cores = os.cpu_count() or 1

    cuda_available = torch.cuda.is_available()
    cuda_device_name = torch.cuda.get_device_name(0) if cuda_available else "N/A"
    cuda_vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if cuda_available else 0.0

    actual_device = torch.device(device_name if (cuda_available and device_name == "cuda") else "cpu")
    if actual_device.type == "cuda":
        optimal_threads = min(4, cpu_cores)
        torch.set_num_threads(optimal_threads)
    cpu_threads = torch.get_num_threads()

    os.makedirs(output_dir, exist_ok=True)
    best_overall_weights_path = os.path.join(output_dir, "maml_best_model.pth")
    best_meta_model_pt = os.path.join(output_dir, "best_meta_model.pt")

    active_weights = custom_class_weights if custom_class_weights else (DEFAULT_CLASS_WEIGHTS.tolist() if use_class_weights else "DISABLED")

    gpu_str = f"{cuda_device_name} ({cuda_vram_gb:.1f} GB)" if cuda_available else "CPU"
    logger.info(
        f"Starting GNN-MAML training | device={actual_device} ({gpu_str}), runs={num_runs}, "
        f"epochs={epochs}, mask={telemetry_mask_mode}, norm={norm_mode}"
    )
    logger.info(
        f"Hyperparams: meta_lr={meta_lr}, inner_lr={inner_lr}, steps={inner_steps}/{inner_steps_eval}, "
        f"loc_weight={loc_weight}, k_shot={k_shot}, q_query={q_query}, out={output_dir}"
    )

    train_file = resolve_dataset_file_path(train_file, "train")
    val_file = resolve_dataset_file_path(val_file, "val")
    test_file = resolve_dataset_file_path(test_file, "test")

    has_test_file = bool(test_file) and os.path.exists(test_file)
    if not has_test_file:
        logger.warning(f"Test dataset not found ({test_file}); held-out test phase will be skipped unless tasks exist.")

    allowed_tr = train_topologies if split_by_topology else None
    allowed_va = val_topologies if split_by_topology else None
    allowed_te = test_topologies if split_by_topology else None
    if split_by_topology:
        logger.info("[TOPOLOGY SPLIT] Enforcing strict 3-way topology-disjoint partitioning:")
        logger.info(f"  Train Topologies:      {train_topologies}")
        logger.info(f"  Validation Topologies: {val_topologies}")
        logger.info(f"  Test Topologies:       {test_topologies}")

    if norm_mode == "global_nominal":
        baseline_mean, baseline_std = compute_nominal_baseline_stats_streaming(
            train_file,
            device=actual_device,
            telemetry_mask_mode=telemetry_mask_mode,
            allowed_topologies=allowed_tr,
        )
    else:
        baseline_mean, baseline_std = None, None

    if parallel_runs and actual_device.type == "cuda":
        logger.warning(
            "[OPTIMIZATION] Multi-process parallel runs (--parallel_runs) on a single CUDA device "
            "cause massive IPC memory serialization and GPU context contention. "
            "Automatically switching to sequential runs with pre-cached Host RAM tensors."
        )
        parallel_runs = False

    train_tasks = stream_and_preconvert_tasks(
        train_file, baseline_mean=baseline_mean, baseline_std=baseline_std,
        norm_mode=norm_mode, telemetry_mask_mode=telemetry_mask_mode,
        max_tasks=max_train_tasks, allowed_topologies=allowed_tr, split_name="train tasks",
    )
    val_tasks = stream_and_preconvert_tasks(
        val_file, baseline_mean=baseline_mean, baseline_std=baseline_std,
        norm_mode=norm_mode, telemetry_mask_mode=telemetry_mask_mode,
        max_tasks=max_val_tasks, allowed_topologies=allowed_va, split_name="val tasks",
    )
    test_tasks = (
        stream_and_preconvert_tasks(
            test_file, baseline_mean=baseline_mean, baseline_std=baseline_std,
            norm_mode=norm_mode, telemetry_mask_mode=telemetry_mask_mode,
            max_tasks=max_test_tasks, allowed_topologies=allowed_te, split_name="test tasks",
        )
        if has_test_file
        else []
    )
    logger.info(f"  Tensor-Cached Tasks: Train={len(train_tasks)}, Val={len(val_tasks)}, Test={len(test_tasks)}")

    all_run_best_accs: List[float] = []
    all_run_best_locs: List[float] = []
    all_run_best_f1s: List[float] = []
    all_run_final_train_accs: List[float] = []
    all_run_final_train_f1s: List[float] = []
    all_run_final_train_losses: List[float] = []
    all_run_test_benchmarks: List[Dict[str, Any]] = []
    all_run_histories: List[List[Dict[str, Any]]] = []
    best_overall_acc = 0.0
    best_overall_score = -1.0

    if parallel_runs and num_runs > 1 and workers > 1:
        pool_workers = min(workers, num_runs)
        logger.info(f"Executing {num_runs} independent runs concurrently using ProcessPoolExecutor ({pool_workers} workers)...")
        with concurrent.futures.ProcessPoolExecutor(max_workers=pool_workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            futures: Dict[concurrent.futures.Future, int] = {}
            run_idx_iter = iter(range(start_run, num_runs))

            def _submit_run(r_idx: int) -> concurrent.futures.Future:
                return executor.submit(
                    run_single_experiment,
                    r_idx,
                    train_tasks,
                    val_tasks,
                    test_tasks,
                    epochs,
                    meta_batch_size,
                    inner_lr,
                    meta_lr,
                    k_shot,
                    q_query,
                    inner_steps,
                    inner_steps_eval,
                    first_order,
                    actual_device,
                    output_dir,
                    max_train_tasks,
                    max_val_tasks,
                    log_interval,
                    1,
                    k_shots_test,
                    tasks_per_epoch,
                    baseline_mean,
                    baseline_std,
                    val_interval,
                    max_test_tasks,
                    use_class_weights,
                    loc_weight,
                    custom_class_weights,
                    norm_mode,
                    telemetry_mask_mode,
                    num_gat_layers,
                    gat_heads,
                    use_coral,
                    coral_weight,
                )

            for _ in range(pool_workers):
                try:
                    r = next(run_idx_iter)
                    futures[_submit_run(r)] = r
                except StopIteration:
                    break

            while futures:
                done, _ = concurrent.futures.wait(futures.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    ridx = futures.pop(future)
                    bacc, bloc, rhist, bchk, tbench = future.result()
                    all_run_best_accs.append(bacc)
                    all_run_best_locs.append(bloc)
                    all_run_best_f1s.append(bchk.get("val_macro_f1", 0.0))
                    all_run_final_train_accs.append(rhist[-1]["train_acc"] if rhist else 0.0)
                    all_run_final_train_losses.append(rhist[-1]["train_loss"] if rhist else 0.0)
                    all_run_final_train_f1s.append(rhist[-1].get("train_macro_f1", 0.0) if rhist else 0.0)
                    all_run_test_benchmarks.append(tbench)
                    all_run_histories.append(rhist)

                    run_score = float(bchk.get("val_score", bacc))
                    if run_score > best_overall_score:
                        best_overall_score = run_score
                        best_overall_acc = bacc
                        torch.save(bchk, best_overall_weights_path)
                        torch.save(bchk, best_meta_model_pt)
                        logger.info(f"  --> Updated Global Best Model: {best_overall_weights_path} & {best_meta_model_pt} (Val Acc: {bacc:.2f}%, Score: {run_score:.2f})")

                    try:
                        next_r = next(run_idx_iter)
                        futures[_submit_run(next_r)] = next_r
                    except StopIteration:
                        pass
    else:
        for run_idx in range(start_run, num_runs):
            bacc, bloc, rhist, bchk, tbench = run_single_experiment(
                run_idx=run_idx,
                train_tasks=train_tasks,
                val_tasks=val_tasks,
                test_tasks=test_tasks,
                epochs=epochs,
                meta_batch_size=meta_batch_size,
                inner_lr=inner_lr,
                meta_lr=meta_lr,
                k_shot=k_shot,
                q_query=q_query,
                inner_steps=inner_steps,
                inner_steps_eval=inner_steps_eval,
                first_order=first_order,
                device=actual_device,
                output_dir=output_dir,
                max_train_tasks=max_train_tasks,
                max_val_tasks=max_val_tasks,
                log_interval=log_interval,
                eval_workers=workers,
                k_shots_test=k_shots_test,
                tasks_per_epoch=tasks_per_epoch,
                baseline_mean=baseline_mean,
                baseline_std=baseline_std,
                val_interval=val_interval,
                max_test_tasks=max_test_tasks,
                use_class_weights=use_class_weights,
                loc_weight=loc_weight,
                custom_class_weights=custom_class_weights,
                norm_mode=norm_mode,
                telemetry_mask_mode=telemetry_mask_mode,
                num_gat_layers=num_gat_layers,
                gat_heads=gat_heads,
                use_coral=use_coral,
                coral_weight=coral_weight,
            )

            all_run_best_accs.append(bacc)
            all_run_best_locs.append(bloc)
            all_run_best_f1s.append(bchk.get("val_macro_f1", 0.0))
            all_run_final_train_accs.append(rhist[-1]["train_acc"] if rhist else 0.0)
            all_run_final_train_losses.append(rhist[-1]["train_loss"] if rhist else 0.0)
            all_run_final_train_f1s.append(rhist[-1].get("train_macro_f1", 0.0) if rhist else 0.0)
            all_run_test_benchmarks.append(tbench)
            all_run_histories.append(rhist)

            run_score = float(bchk.get("val_score", bacc))
            if run_score > best_overall_score:
                best_overall_score = run_score
                best_overall_acc = bacc
                torch.save(bchk, best_overall_weights_path)
                torch.save(bchk, best_meta_model_pt)
                logger.info(f"  --> Updated Global Best Model: {best_overall_weights_path} & {best_meta_model_pt} (Val Acc: {bacc:.2f}%, Score: {run_score:.2f})")

    mean_val_acc = float(np.mean(all_run_best_accs)) if all_run_best_accs else 0.0
    std_val_acc = float(np.std(all_run_best_accs)) if all_run_best_accs else 0.0
    mean_val_f1 = float(np.mean(all_run_best_f1s)) if all_run_best_f1s else 0.0
    std_val_f1 = float(np.std(all_run_best_f1s)) if all_run_best_f1s else 0.0
    mean_train_acc = float(np.mean(all_run_final_train_accs)) if all_run_final_train_accs else 0.0
    std_train_acc = float(np.std(all_run_final_train_accs)) if all_run_final_train_accs else 0.0
    mean_train_loss = float(np.mean(all_run_final_train_losses)) if all_run_final_train_losses else 0.0
    std_train_loss = float(np.std(all_run_final_train_losses)) if all_run_final_train_losses else 0.0
    mean_train_f1 = float(np.mean(all_run_final_train_f1s)) if all_run_final_train_f1s else 0.0
    std_train_f1 = float(np.std(all_run_final_train_f1s)) if all_run_final_train_f1s else 0.0
    mean_loc = float(np.mean(all_run_best_locs)) if all_run_best_locs else 0.0
    std_loc = float(np.std(all_run_best_locs)) if all_run_best_locs else 0.0

    logger.info(
        f"Summary ({len(all_run_best_accs)}/{num_runs} runs) | "
        f"Train Acc={mean_train_acc:.2f}±{std_train_acc:.2f}% | "
        f"Val Acc={mean_val_acc:.2f}±{std_val_acc:.2f}%, F1={mean_val_f1:.4f}±{std_val_f1:.4f}, "
        f"Loc={mean_loc:.2f}±{std_loc:.2f}% | Best={best_overall_weights_path}"
    )

    k_shot_summary = {}
    if all_run_test_benchmarks:
        logger.info("HELD-OUT TOPOLOGY META-TESTING (AGGREGATED ACROSS RUNS)")
        for k in k_shots_test:
            k_key = f"{k}_shot"
            k_accs = [tb[k_key]["accuracy"] for tb in all_run_test_benchmarks if k_key in tb]
            k_f1s = [tb[k_key]["macro_f1"] for tb in all_run_test_benchmarks if k_key in tb]
            k_locs = [tb[k_key]["top1_localization_accuracy"] for tb in all_run_test_benchmarks if k_key in tb]
            if k_accs:
                k_shot_summary[k_key] = {
                    "accuracy_mean": round(float(np.mean(k_accs)), 2),
                    "accuracy_std": round(float(np.std(k_accs)), 2),
                    "macro_f1_mean": round(float(np.mean(k_f1s)), 4),
                    "macro_f1_std": round(float(np.std(k_f1s)), 4),
                    "loc_acc_mean": round(float(np.mean(k_locs)), 2),
                    "loc_acc_std": round(float(np.std(k_locs)), 2),
                }
                logger.info(
                    f"  Test K = {k:02d}-Shot Adaptation | "
                    f"Accuracy: {np.mean(k_accs):>5.2f}% +/- {np.std(k_accs):>4.2f}% | "
                    f"Macro-F1: {np.mean(k_f1s):>6.4f} +/- {np.std(k_f1s):>6.4f} | "
                    f"Top-1 Loc: {np.mean(k_locs):>5.2f}% +/- {np.std(k_locs):>4.2f}%"
                )

    if all_run_histories:
        num_epochs = len(all_run_histories[0])
        aggregated_epochs = []
        for ep_idx in range(num_epochs):
            ep = all_run_histories[0][ep_idx]["epoch"]
            t_loss = [h[ep_idx]["train_loss"] for h in all_run_histories]
            t_acc = [h[ep_idx]["train_acc"] for h in all_run_histories]
            v_loss = [h[ep_idx]["val_loss"] for h in all_run_histories]
            v_acc = [h[ep_idx]["val_acc"] for h in all_run_histories]
            v_loc = [h[ep_idx]["val_loc_acc"] for h in all_run_histories]

            aggregated_epochs.append({
                "epoch": ep,
                "train_loss_mean": round(float(np.mean(t_loss)), 6),
                "train_loss_std": round(float(np.std(t_loss)), 6),
                "train_acc_mean": round(float(np.mean(t_acc)), 2),
                "train_acc_std": round(float(np.std(t_acc)), 2),
                "val_loss_mean": round(float(np.mean(v_loss)), 6),
                "val_loss_std": round(float(np.std(v_loss)), 6),
                "val_acc_mean": round(float(np.mean(v_acc)), 2),
                "val_acc_std": round(float(np.std(v_acc)), 2),
                "val_loc_acc_mean": round(float(np.mean(v_loc)), 2),
                "val_loc_acc_std": round(float(np.std(v_loc)), 2),
            })

        history_summary = {
            "num_runs": len(all_run_best_accs),
            "epochs_per_run": epochs,
            "mean_train_accuracy": mean_train_acc,
            "std_train_accuracy": std_train_acc,
            "mean_train_macro_f1": mean_train_f1,
            "std_train_macro_f1": std_train_f1,
            "mean_train_loss": mean_train_loss,
            "std_train_loss": std_train_loss,
            "mean_val_accuracy": mean_val_acc,
            "std_val_accuracy": std_val_acc,
            "mean_val_macro_f1": mean_val_f1,
            "std_val_macro_f1": std_val_f1,
            "mean_localization_accuracy": mean_loc,
            "std_localization_accuracy": std_loc,
            "aggregated_test_benchmarks": k_shot_summary,
            "test_benchmarks_per_run": all_run_test_benchmarks,
            "training_history": aggregated_epochs,
        }

        os.makedirs(os.path.dirname(history_file), exist_ok=True)
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(history_summary, f, indent=2)
        logger.info(f"Complete benchmark history and test results saved to {history_file}")


def main():
    parser = argparse.ArgumentParser(description="End-to-End MAML Training, Validation, and Testing Pipeline.")
    parser.add_argument("--train_file", "--tasks_train", dest="train_file", type=str, default="data/generated_tasks/train/optical_maml_train.jsonl")
    parser.add_argument("--val_file", "--tasks_val", dest="val_file", type=str, default="data/generated_tasks/val/optical_maml_val.jsonl")
    parser.add_argument("--test_file", "--tasks_test", dest="test_file", type=str, default="data/generated_tasks/test/optical_maml_test.jsonl")
    parser.add_argument("--num_runs", type=int, default=1, help="Total independent runs (benchmark: 30)")
    parser.add_argument("--start_run", type=int, default=0, help="Initial run index for resumption")
    parser.add_argument("--epochs", "--meta_epochs", dest="epochs", type=int, default=40, help="Epochs per run (optimal convergence window: 35-45)")
    parser.add_argument("--meta_batch_size", type=int, default=10, help="Tasks per outer step (default: 10)")
    parser.add_argument("--inner_lr", type=float, default=0.01, help="Inner learning rate alpha")
    parser.add_argument("--meta_lr", type=float, default=0.001, help="Outer learning rate beta")
    parser.add_argument("--k_shot", type=int, default=5, help="Support samples per class during training")
    parser.add_argument("--q_query", type=int, default=5, help="Query samples per class during training (default: 5)")
    parser.add_argument("--inner_steps", type=int, default=2, help="Inner gradient adaptation steps during training")
    parser.add_argument("--inner_steps_eval", type=int, default=2, help="Inner gradient adaptation steps during val/test")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--output_dir", type=str, default="weights")
    parser.add_argument("--history_file", type=str, default="data/maml_training_history.json")
    parser.add_argument("--first_order", action="store_true", default=True, help="Use FOMAML")
    parser.add_argument("--max_train_tasks", type=int, default=None, help="Cap train tasks per epoch")
    parser.add_argument("--max_val_tasks", type=int, default=50, help="Cap validation tasks (default: 50)")
    parser.add_argument("--max_test_tasks", type=int, default=200, help="Cap held-out testing tasks (default: 200 for full test set)")
    parser.add_argument("--val_interval", type=int, default=5, help="Epoch cadence for running validation (default: 5, matching previous thesis)")
    parser.add_argument("--log_interval", type=int, default=50, help="Periodic log frequency in tasks")
    parser.add_argument("--workers", "--eval_workers", dest="workers", type=int, default=4, help="Parallel worker threads for evaluation")
    parser.add_argument("--parallel_runs", action="store_true", default=False, help="Parallelize runs via ProcessPoolExecutor")
    parser.add_argument("--no_cache", action="store_true", default=False, help="Disable RAM task caching")
    parser.add_argument("--k_shots_test", type=int, nargs="+", default=[0, 1, 3, 5], help="K-shots to evaluate during testing phase")
    parser.add_argument("--tasks_per_epoch", type=int, default=80, help="Number of tasks to train on per epoch (default: 80 for 3,200 task exposures over 40 epochs)")
    parser.add_argument("--norm_mode", type=str, default="global_nominal", choices=["global_nominal", "none", "task_relative"], help="Feature normalization mode (default: global_nominal; task_relative deprecated)")
    parser.add_argument("--loc_weight", type=float, default=0.85, help="Loss weight for spatial fault localization (default: 0.85)")
    parser.add_argument("--no_class_weights", action="store_true", default=False, help="Disable class-weighted Cross-Entropy loss")
    parser.add_argument("--class_weights", type=float, nargs="+", default=None, help="Custom per-event penalty weights [w_att w_wss w_edfa w_sat] (default: 2.5 1.8 1.5 2.0)")
    parser.add_argument("--split_by_topology", action="store_true", default=False, help="Enforce strict 3-way topology-disjoint partitioning (Train: Colt, Dfn, Garr201201 | Val: Abilene, Nsfnet | Test: Geant2012, Surfnet)")
    parser.add_argument("--train_topologies", type=str, nargs="+", default=["Colt", "Dfn", "Garr201201"], help="Train topologies")
    parser.add_argument("--val_topologies", type=str, nargs="+", default=["Abilene", "Nsfnet"], help="Validation topologies")
    parser.add_argument("--test_topologies", type=str, nargs="+", default=["Geant2012", "Surfnet"], help="Test topologies")
    parser.add_argument("--telemetry_mask_mode", type=str, default="receiver_only", choices=["receiver_only", "sparse_opm_3link", "sparse_opm_2link", "full", "full_monitoring"], help="Telemetry observability mode: 'receiver_only', 'sparse_opm_3link' (33%% OPM), 'sparse_opm_2link' (50%% OPM), or 'full'")
    parser.add_argument("--num_gat_layers", type=int, default=4, help="Number of residual GATConv spatial layers (default: 4)")
    parser.add_argument("--gat_heads", type=int, default=4, help="Attention heads per GATConv layer (default: 4)")
    parser.add_argument("--use_coral", action="store_true", default=False, help="Enable Deep CORAL feature covariance alignment against unlabeled target/validation telemetry")
    parser.add_argument("--coral_weight", type=float, default=0.10, help="Loss weight for CORAL domain adaptation term (default: 0.10)")

    args = parser.parse_args()

    train_maml(
        train_file=args.train_file,
        val_file=args.val_file,
        test_file=args.test_file,
        num_runs=args.num_runs,
        start_run=args.start_run,
        epochs=args.epochs,
        meta_batch_size=args.meta_batch_size,
        inner_lr=args.inner_lr,
        meta_lr=args.meta_lr,
        k_shot=args.k_shot,
        q_query=args.q_query,
        inner_steps=args.inner_steps,
        inner_steps_eval=args.inner_steps_eval,
        first_order=args.first_order,
        device_name=args.device,
        output_dir=args.output_dir,
        history_file=args.history_file,
        max_train_tasks=args.max_train_tasks,
        max_val_tasks=args.max_val_tasks,
        log_interval=args.log_interval,
        cache_in_memory=not args.no_cache,
        workers=args.workers,
        parallel_runs=args.parallel_runs,
        k_shots_test=args.k_shots_test,
        tasks_per_epoch=args.tasks_per_epoch,
        val_interval=args.val_interval,
        max_test_tasks=args.max_test_tasks,
        norm_mode=args.norm_mode,
        use_class_weights=not args.no_class_weights,
        loc_weight=args.loc_weight,
        custom_class_weights=args.class_weights,
        split_by_topology=args.split_by_topology,
        train_topologies=args.train_topologies,
        val_topologies=args.val_topologies,
        test_topologies=args.test_topologies,
        telemetry_mask_mode=args.telemetry_mask_mode,
        num_gat_layers=args.num_gat_layers,
        gat_heads=args.gat_heads,
        use_coral=args.use_coral,
        coral_weight=args.coral_weight,
    )


if __name__ == "__main__":
    main()
