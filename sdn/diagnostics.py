from __future__ import annotations

import collections
import copy
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from models.gnn_maml import (
    EVENT_NAMES,
    TemporalGNNMAML,
    compute_multitask_loss,
    convert_sample_to_tensors,
)
from sdn.ditto_sync import WindowAssembler

logger = logging.getLogger("ACSR.DiagnosticEngine")


@dataclass
class DiagnosticResult:
    timestamp: float
    is_alarm: bool
    alarm_debounced: bool
    failure_type: str
    confidence: float
    culprit_component: Optional[str]
    culprit_score: float
    time_to_fec_s: float
    current_ber: float
    inference_latency_ms: float
    event_probabilities: Dict[str, float]
    uncertainty_std: float = 0.0
    confidence_95_low: float = 0.0
    predictive_entropy: float = 0.0
    candidate_evaluated: bool = False
    rejection_reason: str = "none"


class DiagnosticEngine:

    def __init__(
        self,
        weights_path: Union[str, Path] = "data/weights/maml_best_model.pth",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        debounce_m_of_n: Tuple[int, int] = (3, 5),
        telemetry_mask_mode: str = "receiver_only",
        localization_source: str = "gnn",
        mc_dropout_p: float = 0.1,
        mc_samples: int = 20,
        gate_mode: str = "conjunctive",
    ) -> None:
        self.device = torch.device(device)
        self.weights_path = Path(weights_path)
        self.m_required, self.n_window = debounce_m_of_n
        self.telemetry_mask_mode = telemetry_mask_mode
        self.localization_source = localization_source
        self.mc_dropout_p = float(mc_dropout_p)
        self.mc_samples = int(max(1, mc_samples))
        self.gate_mode = str(gate_mode).lower()

        self.model = TemporalGNNMAML(dropout=self.mc_dropout_p).to(self.device)
        self.adapted_weights: Optional[Dict[str, torch.Tensor]] = None
        self.baseline_mean: Optional[torch.Tensor] = None
        self.baseline_std: Optional[torch.Tensor] = None
        self.baseline_q_db: Optional[float] = None
        self.turnup_rx_power_dbm: Optional[float] = None
        self.turnup_preamp_powers: Dict[str, float] = {}
        self.turnup_preamp_out_powers: Dict[str, float] = {}
        self.turnup_preamp_osnrs: Dict[str, float] = {}

        self._load_checkpoint()

        self.alarm_history: Deque[bool] = collections.deque(maxlen=self.n_window)

    def calibrate_online_nominal_window(
        self,
        window_assembler: WindowAssembler,
        node_names: List[str],
    ) -> None:
        if not window_assembler.buffer:
            return
        sample = window_assembler.build_sample_dict(node_names)
        tensors = convert_sample_to_tensors(
            sample,
            baseline_mean=None,
            baseline_std=None,
            telemetry_mask_mode=self.telemetry_mask_mode,
        )
        from models.gnn_maml import NUM_DYNAMIC_FEATURES
        self.baseline_mean = tensors["x"][:, :, :NUM_DYNAMIC_FEATURES].mean(dim=0).to(self.device)
        self.baseline_q_db = float(np.mean([s.q_factor_db for s in window_assembler.buffer]))
        self.turnup_rx_power_dbm = float(np.mean([s.rx_power_dbm for s in window_assembler.buffer]))
        self.turnup_preamp_powers = {}
        self.turnup_preamp_out_powers = {}
        self.turnup_preamp_osnrs = {}
        last_snap = window_assembler.buffer[-1]
        for cname, cdata in last_snap.components.items():
            if cname.endswith("_Preamp") and not cdata.get("is_masked", 0.0) == 1.0:
                self.turnup_preamp_powers[cname] = float(cdata.get("input_power_dbm", -18.0))
                self.turnup_preamp_out_powers[cname] = float(cdata.get("output_power_dbm", 0.0))
                nt = last_snap.nodes_telemetry.get(cname, {})
                opm_d = nt.get("opm", {}) if isinstance(nt, dict) else {}
                if "osnr_db" in opm_d:
                    self.turnup_preamp_osnrs[cname] = float(opm_d["osnr_db"])
        self.alarm_history.clear()

    def _load_checkpoint(self) -> None:
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"Model weights not found at {self.weights_path}. Refusing silent fallback to random weights."
            )

        state = torch.load(self.weights_path, map_location=self.device)
        if isinstance(state, dict) and "model_state_dict" in state:
            self.model = TemporalGNNMAML.from_checkpoint_dict(
                state, device=self.device, dropout=self.mc_dropout_p
            )
            if "baseline_mean" in state and state["baseline_mean"] is not None:
                self.baseline_mean = state["baseline_mean"].to(self.device)
            if "baseline_std" in state and state["baseline_std"] is not None:
                self.baseline_std = state["baseline_std"].to(self.device)
            if state.get("telemetry_mask_mode"):
                self.telemetry_mask_mode = str(state["telemetry_mask_mode"])
            logger.info(
                "Loaded MAML model checkpoint from %s (epoch=%s, val_acc=%s, in_dim=%s, gat_layers=%s)",
                self.weights_path,
                state.get("epoch", "unknown"),
                state.get("val_acc", "unknown"),
                getattr(self.model, "in_dim", "unknown"),
                getattr(self.model, "num_gat_layers", "unknown"),
            )
        elif isinstance(state, dict):
            self.model.load_state_dict(state)
            logger.info("Loaded raw state dict from %s", self.weights_path)

        self.model.eval()

    def calibrate_twin_few_shot(
        self,
        support_samples: List[Dict[str, Any]],
        inner_steps: Optional[int] = None,
        inner_lr: Optional[float] = None,
    ) -> None:
        from models.config import CANONICAL_EVAL

        inner_steps = int(CANONICAL_EVAL["inner_steps"] if inner_steps is None else inner_steps)
        inner_lr = float(CANONICAL_EVAL["inner_lr"] if inner_lr is None else inner_lr)
        loc_weight = float(CANONICAL_EVAL["loc_weight"])
        if not support_samples:
            logger.warning("No support samples provided; using nominal meta-weights.")
            self.adapted_weights = {
                k: v.clone() for k, v in self.model.state_dict().items()
            }
            return

        logger.info(
            "Adapting MAML model to target lightpath with %d support shots...",
            len(support_samples),
        )

        from models.gnn_maml import NUM_DYNAMIC_FEATURES
        twin_nom_vecs = [
            convert_sample_to_tensors(s, baseline_mean=None, baseline_std=None, telemetry_mask_mode=self.telemetry_mask_mode)["x"][:, :, :NUM_DYNAMIC_FEATURES].mean(dim=0)
            for s in support_samples
            if int(s.get("class_id", -1)) == 0
        ]
        supp_b_mean = torch.stack(twin_nom_vecs, dim=0).mean(dim=0).to(self.device) if twin_nom_vecs else self.baseline_mean

        was_training = self.model.training
        self.model.train()
        adapted = {k: v.clone().detach().requires_grad_(True) for k, v in self.model.named_parameters()}

        for step in range(inner_steps):
            total_loss = torch.tensor(0.0, device=self.device, requires_grad=True)

            for sample in support_samples:
                tensors = convert_sample_to_tensors(
                    sample,
                    baseline_mean=supp_b_mean,
                    baseline_std=self.baseline_std,
                    telemetry_mask_mode=self.telemetry_mask_mode,
                )
                x = tensors["x"].unsqueeze(0).to(self.device)
                edge_index = tensors["edge_index"].to(self.device)
                event_target = tensors["event_labels"].unsqueeze(0).to(self.device)
                loc_target = tensors["loc_target"].to(self.device)

                logits_cls, logits_loc = self.model(x, edge_index, params=adapted)
                loss, _, _ = compute_multitask_loss(
                    logits_cls=logits_cls,
                    logits_loc=logits_loc,
                    target_cls=event_target,
                    target_loc=loc_target.unsqueeze(0),
                    loc_weight=loc_weight,
                )
                total_loss = total_loss + loss

            total_loss = total_loss / max(1, len(support_samples))

            grads = torch.autograd.grad(
                total_loss,
                adapted.values(),
                create_graph=False,
                retain_graph=False,
                allow_unused=True,
            )

            adapted = {
                name: (param - inner_lr * grad) if grad is not None else param
                for (name, param), grad in zip(adapted.items(), grads)
            }

        self.adapted_weights = {k: v.detach() for k, v in adapted.items()}
        if not was_training:
            self.model.eval()
        logger.info("Twin few-shot adaptation completed successfully.")

    def infer_window(
        self,
        window_assembler: WindowAssembler,
        node_names: List[str],
    ) -> DiagnosticResult:
        import time

        t_start = time.perf_counter()
        sample = window_assembler.build_sample_dict(node_names)

        tensors = convert_sample_to_tensors(
            sample,
            baseline_mean=self.baseline_mean,
            baseline_std=self.baseline_std,
            telemetry_mask_mode=self.telemetry_mask_mode,
        )

        x = tensors["x"].unsqueeze(0).to(self.device)
        edge_index = tensors["edge_index"].to(self.device)

        with torch.no_grad():
            logits_cls, logits_loc = self.model(x, edge_index, params=self.adapted_weights)

            ev_sig = torch.sigmoid(logits_cls)[0]
            event_probs: Dict[str, float] = {}
            for idx, ev_name in enumerate(EVENT_NAMES):
                if idx < len(ev_sig):
                    event_probs[ev_name] = float(ev_sig[idx].item())

            fail_prob = float(ev_sig.max().item()) if ev_sig.numel() > 0 else 0.0

            loc_vec = logits_loc[0] if logits_loc.dim() == 2 else logits_loc
            loc_scores_t = torch.sigmoid(loc_vec).clone()
            for idx, n_name in enumerate(node_names):
                if idx < loc_scores_t.numel() and (n_name.endswith("_Tx") or n_name.endswith("_Booster") or n_name.endswith("_Rx")):
                    loc_scores_t[idx] = -1.0
            loc_scores = loc_scores_t.cpu().numpy()

            culprit_idx = int(np.argmax(loc_scores))
            culprit_comp = node_names[culprit_idx] if culprit_idx < len(node_names) else None
            culprit_score = float(loc_scores[culprit_idx]) if culprit_idx < len(loc_scores) else 0.0

            top_ev = max(event_probs, key=event_probs.get) if event_probs else ""
            last_snap_for_map = window_assembler.buffer[-1] if window_assembler.buffer else None
            if culprit_comp is not None and last_snap_for_map is not None and last_snap_for_map.active_path_nodes:
                if top_ev == "span_attenuation" and culprit_comp.endswith("_Preamp"):
                    base_node = culprit_comp[: -len("_Preamp")]
                    path_n = last_snap_for_map.active_path_nodes
                    if base_node in path_n:
                        p_idx = path_n.index(base_node)
                        if p_idx > 0:
                            culprit_comp = f"{path_n[p_idx - 1]}_{base_node}"
                elif top_ev == "wss_detuning" and culprit_comp.endswith("_Preamp"):
                    base_node = culprit_comp[: -len("_Preamp")]
                    cand_wss = f"{base_node}_WSS"
                    if cand_wss in node_names:
                        culprit_comp = cand_wss
                elif top_ev == "edfa_pump_drop" and culprit_comp.endswith("_WSS"):
                    base_node = culprit_comp[: -len("_WSS")]
                    cand_pre = f"{base_node}_Preamp"
                    if cand_pre in node_names:
                        culprit_comp = cand_pre

        t_infer_ms = (time.perf_counter() - t_start) * 1000.0

        from models.config import CANONICAL_EVAL

        ber_list = [snap.ber for snap in window_assembler.buffer]
        current_ber = ber_list[-1] if ber_list else 1e-12
        last_snap = window_assembler.buffer[-1] if window_assembler.buffer else None
        q_drop = (self.baseline_q_db - last_snap.q_factor_db) if (self.baseline_q_db is not None and last_snap is not None) else 0.0
        obs_pwr_drop = 0.0
        obs_osnr_drop = 0.0
        if last_snap is not None and self.turnup_rx_power_dbm is not None:
            rx_drop_val = self.turnup_rx_power_dbm - float(last_snap.rx_power_dbm)
            if rx_drop_val > obs_pwr_drop:
                obs_pwr_drop = rx_drop_val
        if last_snap is not None and self.turnup_preamp_powers:
            dest_preamp = f"{last_snap.active_path_nodes[-1]}_Preamp" if last_snap.active_path_nodes else ""
            total_spans = max(1, len(last_snap.active_path_nodes) - 1) if last_snap.active_path_nodes else 1
            for cname, cdata in last_snap.components.items():
                if cname not in self.turnup_preamp_powers or float(cdata.get("is_masked", 0.0)) >= 0.5:
                    continue
                if self.telemetry_mask_mode == "receiver_only" and cname != dest_preamp:
                    continue
                if self.telemetry_mask_mode == "sparse_opm_3link" and cname != dest_preamp:
                    n_meta = last_snap.nodes_telemetry.get(cname, {})
                    s_idx = n_meta.get("span_index", -1)
                    is_3l_tap = bool(n_meta.get("sparse_opm_tap", False)) or (
                        isinstance(s_idx, int)
                        and (
                            (total_spans > 3 and s_idx >= 2 and ((s_idx + 1) % 3 == 0))
                            or (2 <= total_spans <= 3 and s_idx == (total_spans - 1) // 2)
                        )
                    )
                    if not is_3l_tap:
                        continue
                if self.telemetry_mask_mode == "sparse_opm_2link" and cname != dest_preamp:
                    n_meta = last_snap.nodes_telemetry.get(cname, {})
                    s_idx = n_meta.get("span_index", -1)
                    is_2l_tap = isinstance(s_idx, int) and (
                        (total_spans > 2 and s_idx >= 1 and ((s_idx + 1) % 2 == 0))
                        or (total_spans == 2 and s_idx == 0)
                    )
                    if not is_2l_tap:
                        continue
                drop_val = self.turnup_preamp_powers[cname] - float(cdata.get("input_power_dbm", self.turnup_preamp_powers[cname]))
                if drop_val > obs_pwr_drop:
                    obs_pwr_drop = drop_val
                if cname in self.turnup_preamp_out_powers:
                    out_drop_val = self.turnup_preamp_out_powers[cname] - float(cdata.get("output_power_dbm", self.turnup_preamp_out_powers[cname]))
                    if out_drop_val > obs_pwr_drop:
                        obs_pwr_drop = out_drop_val
                if cname in self.turnup_preamp_osnrs:
                    nt = last_snap.nodes_telemetry.get(cname, {})
                    opm_d = nt.get("opm", {}) if isinstance(nt, dict) else {}
                    if "osnr_db" in opm_d:
                        osnr_drop_val = self.turnup_preamp_osnrs[cname] - float(opm_d["osnr_db"])
                        if osnr_drop_val > obs_osnr_drop:
                            obs_osnr_drop = osnr_drop_val
        phys_degraded = (
            (current_ber >= float(CANONICAL_EVAL["sdn_actionable_ber_threshold"]))
            or (q_drop >= float(CANONICAL_EVAL["sdn_actionable_q_drop_db"]))
            or (obs_pwr_drop >= float(CANONICAL_EVAL["sdn_actionable_obs_pwr_drop_db"]))
            or (obs_osnr_drop >= float(CANONICAL_EVAL["sdn_actionable_obs_pwr_drop_db"]))
        )

        uncertainty_std = 0.0
        confidence_95_low = fail_prob
        p_init = np.clip(np.array(list(event_probs.values()), dtype=np.float64), 1e-7, 1.0 - 1e-7) if event_probs else np.array([0.5])
        predictive_entropy = float(np.mean(-(p_init * np.log(p_init) + (1.0 - p_init) * np.log(1.0 - p_init))))
        if (phys_degraded or fail_prob >= float(CANONICAL_EVAL["sdn_fail_prob_threshold"])) and self.mc_dropout_p > 0.0:
            mc_probs: List[float] = []
            mc_class_vecs: List[np.ndarray] = []
            self.model.train()
            for m in self.model.modules():
                if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.LayerNorm)):
                    m.eval()
            with torch.no_grad():
                for _ in range(self.mc_samples):
                    mc_cls, _ = self.model(x, edge_index, params=self.adapted_weights)
                    mc_ev = torch.sigmoid(mc_cls)[0]
                    mc_probs.append(float(mc_ev.max().item()) if mc_ev.numel() > 0 else 0.0)
                    mc_class_vecs.append(mc_ev.cpu().numpy())
            self.model.eval()
            fail_prob = float(np.mean(mc_probs))
            uncertainty_std = float(np.std(mc_probs))
            confidence_95_low = float(max(0.0, fail_prob - 1.96 * uncertainty_std))
            if mc_class_vecs:
                mean_p = np.clip(np.mean(np.stack(mc_class_vecs, axis=0), axis=0), 1e-7, 1.0 - 1e-7)
                predictive_entropy = float(np.mean(-(mean_p * np.log(mean_p) + (1.0 - mean_p) * np.log(1.0 - mean_p))))

        candidate_evaluated = bool(
            phys_degraded or (fail_prob >= float(CANONICAL_EVAL["sdn_fail_prob_threshold"]))
        )
        rejection_reason = "none"
        if self.localization_source == "rules":
            is_alarm = bool((q_drop >= 2.5) or (current_ber >= 3.0e-4))
        else:
            p_th_1 = float(CANONICAL_EVAL["sdn_fail_prob_threshold"])
            pl_th_1 = float(CANONICAL_EVAL["sdn_conf95_low_threshold"])
            h_th_1 = float(CANONICAL_EVAL["sdn_entropy_max_threshold"])
            p_th_2 = float(CANONICAL_EVAL["sdn_pure_model_fail_prob_threshold"])
            pl_th_2 = float(CANONICAL_EVAL["sdn_pure_model_conf95_threshold"])
            h_th_2 = float(CANONICAL_EVAL["sdn_pure_model_entropy_max_threshold"])

            use_spread = self.gate_mode in ("conjunctive", "spread")
            use_entropy = self.gate_mode in ("conjunctive", "entropy")

            t1_p = phys_degraded and (fail_prob >= p_th_1)
            t1_s = (not use_spread) or (confidence_95_low >= pl_th_1)
            t1_h = (not use_entropy) or (predictive_entropy <= h_th_1)
            endurance_alarm = bool(t1_p and t1_s and t1_h)

            t2_p = fail_prob >= p_th_2
            t2_s = (not use_spread) or (confidence_95_low >= pl_th_2)
            t2_h = (not use_entropy) or (predictive_entropy <= h_th_2)
            pure_model_alarm = bool(t2_p and t2_s and t2_h)

            is_alarm = bool(endurance_alarm or pure_model_alarm)
            if candidate_evaluated and not is_alarm:
                if t1_p:
                    if (not t1_s) and (not t1_h):
                        rejection_reason = "blocked_by_both"
                    elif not t1_s:
                        rejection_reason = "blocked_by_p_low"
                    elif not t1_h:
                        rejection_reason = "blocked_by_entropy"
                elif t2_p:
                    if (not t2_s) and (not t2_h):
                        rejection_reason = "blocked_by_both"
                    elif not t2_s:
                        rejection_reason = "blocked_by_p_low"
                    elif not t2_h:
                        rejection_reason = "blocked_by_entropy"
                else:
                    rejection_reason = "below_prob_threshold"
        self.alarm_history.append(is_alarm)
        debounced_alarm = sum(self.alarm_history) >= self.m_required

        best_event = "none"
        if debounced_alarm:
            if event_probs:
                best_event = max(event_probs.items(), key=lambda kv: kv[1])[0]
            else:
                best_event = "attenuation"
            if self.localization_source in ("hybrid", "rules") and last_snap is not None:
                pwr_cands = [
                    (cname, self.turnup_preamp_powers[cname] - float(cdata.get("input_power_dbm", -18.0)))
                    for cname, cdata in last_snap.components.items()
                    if cname in self.turnup_preamp_powers and not cdata.get("is_masked", 0.0) == 1.0
                ]
                if pwr_cands and max(pwr_cands, key=lambda kv: kv[1])[1] > 1.5:
                    culprit_comp = max(pwr_cands, key=lambda kv: kv[1])[0]
                    best_event = "attenuation"
                elif self.localization_source == "rules":
                    culprit_comp = None

        ttf = self._estimate_time_to_fec(ber_list)
        timestamp = last_snap.timestamp if last_snap else 0.0

        return DiagnosticResult(
            timestamp=timestamp,
            is_alarm=is_alarm,
            alarm_debounced=debounced_alarm,
            failure_type=best_event,
            confidence=fail_prob,
            culprit_component=culprit_comp if debounced_alarm else None,
            culprit_score=culprit_score,
            time_to_fec_s=ttf,
            current_ber=current_ber,
            inference_latency_ms=t_infer_ms,
            event_probabilities=event_probs,
            uncertainty_std=uncertainty_std,
            confidence_95_low=confidence_95_low,
            predictive_entropy=predictive_entropy,
            candidate_evaluated=candidate_evaluated,
            rejection_reason=rejection_reason,
        )

    def _estimate_time_to_fec(self, ber_history: List[float]) -> float:
        fec_target_log = math.log10(2.4e-2)
        if len(ber_history) < 2:
            return 999.0

        log_bers = [math.log10(max(1e-14, b)) for b in ber_history]
        current_log_ber = log_bers[-1]

        if current_log_ber >= fec_target_log:
            return 0.0

        n = len(log_bers)
        t_arr = np.arange(n)
        slope, _ = np.polyfit(t_arr, log_bers, 1)

        if slope <= 1e-5:
            return 999.0

        time_left = (fec_target_log - current_log_ber) / slope
        return float(max(0.0, time_left))

