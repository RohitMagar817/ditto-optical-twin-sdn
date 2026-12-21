from __future__ import annotations

from typing import Any, Dict

CANONICAL_EVAL: Dict[str, Any] = {
    "feature_dim": 20,
    "num_dynamic_features": 9,
    "temporal_window_t": 10,
    "inner_lr": 0.015,
    "inner_steps": 5,
    "loc_weight": 0.85,
    "mc_dropout_p": 0.1,
    "mc_samples": 20,
    "sdn_primary_topology": "continental_6hop",
    "sdn_pump_aging_nf_mult": 3.0,
    "sdn_actionable_q_drop_db": 2.0,
    "sdn_actionable_ber_threshold": 1.0e-4,
    "sdn_actionable_obs_pwr_drop_db": 2.0,
    "sdn_fail_prob_threshold": 0.45,
    "sdn_conf95_low_threshold": 0.25,
    "sdn_entropy_max_threshold": 0.55,
    "sdn_pure_model_fail_prob_threshold": 0.85,
    "sdn_pure_model_conf95_threshold": 0.75,
    "sdn_pure_model_entropy_max_threshold": 0.40,
    "sdn_debounce_m_of_n": (3, 5),
    "sdn_assumed_wss_switch_ms": 35.0,
}
