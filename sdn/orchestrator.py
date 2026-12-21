from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np

from data_generation.optical_sim import (
    FEC_THRESHOLD,
    OpticalPropagationSimulator,
    simulate_snapshot,
)
from sdn.diagnostics import DiagnosticEngine, DiagnosticResult
from sdn.ditto_sync import DittoClient, WindowAssembler
from sdn.metrics import ACSRMetricsTracker, ACSRRunMetrics
from sdn.physics_twin import FailureProgressionProfile
from sdn.controller import SDNController
from sdn.telemetry import (
    HTTPPublisher,
    MQTTPublisher,
    ObservableFilter,
    SimulatedPlantSource,
    TelemetrySnapshot,
)
from sdn.whatif import CandidatePathEvaluation, WhatIfSandbox

logger = logging.getLogger("ACSR.Orchestrator")


class ACSROrchestrator:

    def __init__(
        self,
        topology_graph: nx.Graph,
        primary_path: List[str],
        diagnostics: DiagnosticEngine,
        sandbox: WhatIfSandbox,
        controller: SDNController,
        plant_source: SimulatedPlantSource,
        mqtt_publisher: Optional[MQTTPublisher] = None,
        http_publisher: Optional[HTTPPublisher] = None,
        window_assembler: Optional[WindowAssembler] = None,
        metrics_tracker: Optional[ACSRMetricsTracker] = None,
        paced: bool = False,
    ) -> None:
        self.topology = topology_graph
        self.primary_path = list(primary_path)
        self.diagnostics = diagnostics
        self.sandbox = sandbox
        self.controller = controller
        self.plant_source = plant_source
        self.mqtt_publisher = mqtt_publisher
        self.http_publisher = http_publisher
        self.window_assembler = window_assembler or WindowAssembler(window_size=10)
        self.metrics_tracker = metrics_tracker or ACSRMetricsTracker()
        self.paced = paced

        self.state = "MONITORING"
        self.node_names = self._build_node_names(primary_path)

    def _build_node_names(self, path: List[str]) -> List[str]:
        nodes: List[str] = [f"{path[0]}_Tx", f"{path[0]}_Booster"]
        for i, (u, v) in enumerate(zip(path[:-1], path[1:])):
            length_km = float(self.topology[u][v].get("length_km", 80.0)) if self.topology.has_edge(u, v) else 80.0
            n_spans = max(1, int(np.ceil(length_km / 80.0)))
            for s in range(n_spans - 1):
                nodes.append(f"{u}_{v}_ILA_{s}")
            nodes.append(f"{v}_Preamp")
            nodes.append(f"{v}_WSS")
            if i < len(path) - 2:
                nodes.append(f"{v}_Booster")
        nodes.append(f"{path[-1]}_Rx")
        return nodes

    def run_simulation(
        self,
        duration_s: int = 120,
        scenario_id: str = "run_01",
    ) -> ACSRRunMetrics:
        detection_time: Optional[float] = None
        actuation_time: Optional[float] = None
        ground_truth_culprit: Optional[str] = None
        predicted_culprit: Optional[str] = None
        pre_switch_ber = 1e-12
        post_switch_ber = 1e-12
        failure_type = "none"
        sandbox_latency_ms = 0.0
        sync_latencies: List[float] = []
        infer_latencies: List[float] = []
        trigger_uncertainty_std: float = 0.0
        trigger_predictive_entropy: float = 0.0
        trigger_conf_95_low: float = 0.0
        gate_diag = {
            "gate_mode": str(getattr(self.diagnostics, "gate_mode", "conjunctive")),
            "candidate_ticks": 0,
            "raw_alarm_ticks": 0,
            "rejected_below_prob": 0,
            "rejected_by_p_low": 0,
            "rejected_by_entropy": 0,
            "rejected_by_both": 0,
            "max_candidate_fail_prob": 0.0,
            "max_candidate_entropy": 0.0,
        }

        for t in range(duration_s):
            t_tick_start = time.perf_counter()

            raw_snapshot = self.plant_source.generate_tick(t_sim=float(t))
            filtered_snapshot = ObservableFilter.filter_snapshot(raw_snapshot)

            if raw_snapshot.is_soft_failure and ground_truth_culprit is None:
                ground_truth_culprit = raw_snapshot.culprit_component
                failure_type = raw_snapshot.failure_type

            t_pub_start = time.perf_counter()
            if self.mqtt_publisher is not None:
                self.mqtt_publisher.publish(filtered_snapshot)
            elif self.http_publisher is not None:
                self.http_publisher.publish(filtered_snapshot.path_id, filtered_snapshot)
            t_sync_ms = (time.perf_counter() - t_pub_start) * 1000.0
            sync_latencies.append(max(0.5, t_sync_ms))

            self.window_assembler.append(filtered_snapshot)

            if t == 9 and len(self.window_assembler.buffer) == self.window_assembler.window_size:
                self.diagnostics.calibrate_online_nominal_window(self.window_assembler, self.node_names)

            diag_res: Optional[DiagnosticResult] = None
            if t >= 10 and len(self.window_assembler.buffer) >= self.window_assembler.window_size:
                diag_res = self.diagnostics.infer_window(
                    window_assembler=self.window_assembler,
                    node_names=self.node_names,
                )
                infer_latencies.append(diag_res.inference_latency_ms)

            if self.state == "MONITORING":
                if diag_res is not None:
                    if getattr(diag_res, "candidate_evaluated", False):
                        gate_diag["candidate_ticks"] += 1
                        gate_diag["max_candidate_fail_prob"] = max(
                            gate_diag["max_candidate_fail_prob"], float(diag_res.confidence)
                        )
                        gate_diag["max_candidate_entropy"] = max(
                            gate_diag["max_candidate_entropy"], float(getattr(diag_res, "predictive_entropy", 0.0))
                        )
                        if diag_res.is_alarm:
                            gate_diag["raw_alarm_ticks"] += 1
                        else:
                            rr = getattr(diag_res, "rejection_reason", "none")
                            if rr == "below_prob_threshold":
                                gate_diag["rejected_below_prob"] += 1
                            elif rr == "blocked_by_p_low":
                                gate_diag["rejected_by_p_low"] += 1
                            elif rr == "blocked_by_entropy":
                                gate_diag["rejected_by_entropy"] += 1
                            elif rr == "blocked_by_both":
                                gate_diag["rejected_by_both"] += 1
                if diag_res is not None and diag_res.alarm_debounced:
                    self.state = "EARLY_WARNING"
                    detection_time = float(t)
                    predicted_culprit = diag_res.culprit_component
                    pre_switch_ber = diag_res.current_ber
                    trigger_uncertainty_std = float(getattr(diag_res, "uncertainty_std", 0.0))
                    trigger_predictive_entropy = float(getattr(diag_res, "predictive_entropy", 0.0))
                    trigger_conf_95_low = float(getattr(diag_res, "confidence_95_low", 0.0))
                    logger.warning(
                        "[%03ds] EARLY WARNING TRIGGERED: Soft failure detected! "
                        "Type=%s, Culprit=%s, BER=%.2e, TTF=%.1fs",
                        t,
                        diag_res.failure_type,
                        predicted_culprit,
                        pre_switch_ber,
                        diag_res.time_to_fec_s,
                    )

            if self.state == "EARLY_WARNING":
                t_sand_start = time.perf_counter()
                evaluations = self.sandbox.evaluate_candidates(
                    primary_path=self.primary_path,
                    culprit_component=predicted_culprit,
                )
                sandbox_latency_ms = (time.perf_counter() - t_sand_start) * 1000.0

                viable_candidates = [e for e in evaluations if e.is_feasible]
                if viable_candidates:
                    best_cand = viable_candidates[0]
                    logger.info(
                        "[%03ds] SANDBOX VERIFIED CANDIDATE: Strategy=%s, Path=%s, Margin=+%.2fdB",
                        t,
                        best_cand.remediation_strategy,
                        best_cand.path_id,
                        best_cand.osnr_margin_db,
                    )

                    if best_cand.remediation_strategy == "LOCAL_REMEDIATION":
                        self.controller.execute_local_remediation(
                            active_path=self.primary_path,
                            culprit_component=predicted_culprit or "Node2_WSS",
                        )
                    else:
                        self.controller.execute_make_before_break_reroute(
                            primary_path=self.primary_path,
                            backup_path=best_cand.path_nodes,
                            culprit_component=predicted_culprit,
                        )

                    self.state = "ACTUATED"
                    actuation_time = float(t)
                else:
                    logger.error(
                        "[%03ds] SANDBOX REJECTED ALL CANDIDATES! No backup path satisfies margin >= 2.0 dB",
                        t,
                    )

            if self.state == "ACTUATED":
                post_switch_ber = raw_snapshot.ber

            if self.paced:
                elapsed = time.perf_counter() - t_tick_start
                sleep_left = max(0.0, 1.0 - elapsed)
                time.sleep(sleep_left)

        fec_breach_time = self._compute_counterfactual_fec_outage(duration_s=duration_s + 60)

        proactive_lead_time_s = 0.0
        if actuation_time is not None and fec_breach_time is not None:
            proactive_lead_time_s = max(0.0, fec_breach_time - actuation_time)

        loc_strict = bool(ground_truth_culprit and predicted_culprit == ground_truth_culprit)
        loc_span = loc_strict
        if not loc_strict and ground_truth_culprit and predicted_culprit:
            parts = ground_truth_culprit.split("_")
            if (
                len(parts) == 2
                and parts[1] not in ("WSS", "Preamp", "Booster", "Tx", "Rx")
                and predicted_culprit == f"{parts[1]}_Preamp"
            ):
                loc_span = True
        loc_correct = loc_span

        onset_s = (
            float(self.plant_source.failure_profile.onset_time_s)
            if self.plant_source.failure_profile is not None
            else None
        )
        premature_false_alarm = bool(
            (detection_time is not None and onset_s is None)
            or (detection_time is not None and onset_s is not None and detection_time < onset_s)
        )
        if onset_s is None:
            success = not premature_false_alarm
        else:
            success = (
                self.state == "ACTUATED"
                and (not premature_false_alarm)
                and pre_switch_ber < FEC_THRESHOLD
                and post_switch_ber < 1e-4
            )

        metrics = ACSRRunMetrics(
            scenario_id=scenario_id,
            failure_type=failure_type,
            culprit_component_ground_truth=ground_truth_culprit,
            culprit_component_predicted=predicted_culprit,
            localization_correct=loc_correct,
            localization_strict=loc_strict,
            localization_span=loc_span,
            detection_timestamp_s=detection_time,
            actuation_timestamp_s=actuation_time,
            counterfactual_fec_outage_s=fec_breach_time,
            proactive_lead_time_s=proactive_lead_time_s,
            mbb_downtime_ms=0.0,
            reactive_downtime_ms=75.0,
            avg_twin_sync_latency_ms=float(np.mean(sync_latencies)) if sync_latencies else 0.5,
            avg_inference_latency_ms=float(np.mean(infer_latencies)) if infer_latencies else 2.5,
            whatif_sandbox_latency_ms=sandbox_latency_ms,
            total_loop_reaction_latency_ms=float(
                (np.mean(sync_latencies) if sync_latencies else 0.5)
                + (np.mean(infer_latencies) if infer_latencies else 2.5)
                + sandbox_latency_ms
                + 35.0
            ),
            final_post_switch_ber=post_switch_ber,
            pre_switch_ber=pre_switch_ber,
            success=success,
            details={
                "mc_dropout_epistemic_std": round(trigger_uncertainty_std, 4),
                "mc_dropout_predictive_entropy": round(trigger_predictive_entropy, 4),
                "confidence_95_low": round(trigger_conf_95_low, 4),
                "onset_time_s": onset_s,
                "premature_false_alarm": premature_false_alarm,
                "gate_diagnostics": {
                    **gate_diag,
                    "max_candidate_fail_prob": round(gate_diag["max_candidate_fail_prob"], 4),
                    "max_candidate_entropy": round(gate_diag["max_candidate_entropy"], 4),
                },
            },
        )

        self.metrics_tracker.record_run(metrics)
        logger.info(
            "Scenario %s finished: success=%s, lead=%.1fs, loc_correct=%s",
            scenario_id,
            success,
            proactive_lead_time_s,
            loc_correct,
        )
        return metrics

    def _compute_counterfactual_fec_outage(self, duration_s: int) -> Optional[float]:
        if self.plant_source.failure_profile is None:
            return None

        from models.config import CANONICAL_EVAL
        cf_seed = getattr(self.plant_source, "seed", 42)
        sim = OpticalPropagationSimulator(seed=cf_seed)
        ar1_cf: Dict[str, float] = {}
        pump_mult = float(CANONICAL_EVAL["sdn_pump_aging_nf_mult"])
        was_remediated = self.plant_source.failure_profile.is_remediated
        self.plant_source.failure_profile.is_remediated = False

        try:
            cf_bers: List[float] = []
            for t in range(0, duration_s):
                att, wss, f_type, culp, is_f = self.plant_source.failure_profile.evaluate(float(t))
                f_spans = {culp: att} if (is_f and culp and f_type == "attenuation") else {}
                f_nf = {culp: 1.0 + (att / 10.0) * pump_mult} if (is_f and culp and f_type == "pump_aging") else {}
                f_wss = {culp: wss} if (is_f and culp and f_type == "filter_drift") else {}

                snap = simulate_snapshot(
                    simulator=sim,
                    topology=self.topology,
                    lightpath=self.primary_path,
                    t_sec=float(t),
                    ar1_state=ar1_cf,
                    fault_spans=f_spans,
                    fault_nf_scale=f_nf,
                    fault_wss_shifts=f_wss,
                    strict_targeting=True,
                    task_params=self.plant_source.plant_params,
                )
                cf_bers.append(float(snap["ber"]))
                if snap["ber"] >= FEC_THRESHOLD:
                    return float(t)
            if len(cf_bers) >= 10:
                ttf_tail = self.diagnostics._estimate_time_to_fec(cf_bers[-10:])
                if ttf_tail > 0.0 and ttf_tail < 600.0:
                    return float(duration_s) + ttf_tail
            return None
        finally:
            self.plant_source.failure_profile.is_remediated = was_remediated

