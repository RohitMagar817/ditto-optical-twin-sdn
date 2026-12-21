from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np


@dataclass
class ACSRRunMetrics:
    scenario_id: str
    failure_type: str
    culprit_component_ground_truth: Optional[str]
    culprit_component_predicted: Optional[str]
    localization_correct: bool
    detection_timestamp_s: Optional[float]
    actuation_timestamp_s: Optional[float]
    counterfactual_fec_outage_s: Optional[float]
    proactive_lead_time_s: float
    mbb_downtime_ms: float
    reactive_downtime_ms: float
    avg_twin_sync_latency_ms: float
    avg_inference_latency_ms: float
    whatif_sandbox_latency_ms: float
    total_loop_reaction_latency_ms: float
    final_post_switch_ber: float
    pre_switch_ber: float
    success: bool
    localization_strict: bool = False
    localization_span: bool = False
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ACSRMetricsTracker:

    def __init__(self) -> None:
        self.runs: List[ACSRRunMetrics] = []

    def record_run(self, metrics: ACSRRunMetrics) -> None:
        self.runs.append(metrics)

    def compute_summary(self) -> Dict[str, Any]:
        if not self.runs:
            return {"num_runs": 0}

        all_lead_times = [r.proactive_lead_time_s for r in self.runs]
        cf_outage_runs = [r for r in self.runs if r.counterfactual_fec_outage_s is not None]
        outage_prevented_runs = [r for r in cf_outage_runs if r.success and r.proactive_lead_time_s > 0]
        outage_lead_times = [r.proactive_lead_time_s for r in outage_prevented_runs]
        premature_false_alarms = sum(1 for r in self.runs if bool(r.details.get("premature_false_alarm", False)))
        loc_acc = [1.0 if r.localization_correct else 0.0 for r in self.runs]
        loc_strict = [1.0 if r.localization_strict else 0.0 for r in self.runs]
        loc_span = [1.0 if r.localization_span else 0.0 for r in self.runs]
        success_rate = [1.0 if r.success else 0.0 for r in self.runs]
        sync_latencies = [r.avg_twin_sync_latency_ms for r in self.runs]
        infer_latencies = [r.avg_inference_latency_ms for r in self.runs]
        sandbox_latencies = [r.whatif_sandbox_latency_ms for r in self.runs]
        mc_stds = [float(r.details.get("mc_dropout_epistemic_std", 0.0)) for r in self.runs]
        mc_ents = [float(r.details.get("mc_dropout_predictive_entropy", 0.0)) for r in self.runs]

        return {
            "num_runs": len(self.runs),
            "success_rate_percent": float(np.mean(success_rate) * 100.0),
            "n_counterfactual_outages_total": len(cf_outage_runs),
            "outage_prevented_rate_percent": float((len(outage_prevented_runs) / len(cf_outage_runs)) * 100.0) if cf_outage_runs else 0.0,
            "premature_false_alarms": int(premature_false_alarms),
            "localization_accuracy_percent": float(np.mean(loc_acc) * 100.0),
            "localization_strict_percent": float(np.mean(loc_strict) * 100.0),
            "localization_span_percent": float(np.mean(loc_span) * 100.0),
            "proactive_lead_time_s": {
                "n_counterfactual_outage_runs": len(outage_lead_times),
                "mean_conditional_outage_runs": float(np.mean(outage_lead_times)) if outage_lead_times else 0.0,
                "median_conditional_outage_runs": float(np.median(outage_lead_times)) if outage_lead_times else 0.0,
                "mean_all_runs": float(np.mean(all_lead_times)),
                "median_all_runs": float(np.median(all_lead_times)),
                "min": float(np.min(outage_lead_times)) if outage_lead_times else 0.0,
                "max": float(np.max(outage_lead_times)) if outage_lead_times else 0.0,
            },
            "uncertainty_quantification": {
                "mc_dropout_epistemic_std_mean": float(np.mean(mc_stds)),
                "mc_dropout_epistemic_std_max": float(np.max(mc_stds)),
                "mc_dropout_predictive_entropy_mean": float(np.mean(mc_ents)),
                "mc_dropout_predictive_entropy_max": float(np.max(mc_ents)),
            },
            "latencies_ms": {
                "twin_sync_mean": float(np.mean(sync_latencies)),
                "inference_mean": float(np.mean(infer_latencies)),
                "sandbox_mean": float(np.mean(sandbox_latencies)),
                "assumed_actuation_delay_ms": 35.0,
                "total_closed_loop_mean": float(
                    np.mean(sync_latencies) + np.mean(infer_latencies) + np.mean(sandbox_latencies) + 35.0
                ),
            },
            "packet_loss_ms_modeled_assumptions": {
                "proposed_acsr_mbb": 0.0,
                "reactive_hard_outage_baseline": 75.0,
            },
        }

    def save_json(self, output_path: Union[str, Path]) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        summary = self.compute_summary()
        payload = {
            "summary": summary,
            "runs": [r.to_dict() for r in self.runs],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

