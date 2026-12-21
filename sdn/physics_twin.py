from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import erfcinv

from data_generation.optical_sim import (
    FEC_THRESHOLD,
    TRANSPONDER_SNR_B2B_NOMINAL,
    TRANSPONDER_SYMBOL_RATE_GBAUD,
    ALPHA_DB_PER_KM_NOMINAL,
    EDFA_NOISE_FIGURE_NOMINAL,
    EDFA_PSAT_DBM_NOMINAL,
    DISPERSION_D_NOMINAL,
    D_PMD_NOMINAL,
)


def compute_required_osnr_db(
    target_ber: float = FEC_THRESHOLD,
    snr_b2b_db: float = TRANSPONDER_SNR_B2B_NOMINAL,
    evm_filter_sq: float = 0.0,
    symbol_rate_gbaud: float = TRANSPONDER_SYMBOL_RATE_GBAUD,
) -> float:
    target_ber_clamped = max(1e-15, min(0.4999, target_ber))
    q_lin_req = math.sqrt(2.0) * float(erfcinv(2.0 * target_ber_clamped))
    snr_eff_req = q_lin_req ** 2

    snr_b2b_lin = 10.0 ** (snr_b2b_db / 10.0)
    inv_osnr_sym = (1.0 / snr_eff_req) - (1.0 / snr_b2b_lin) - evm_filter_sq

    if inv_osnr_sym <= 1e-6:
        return float("inf")

    osnr_sym_req = 1.0 / inv_osnr_sym
    bw_ratio = 12.5 / symbol_rate_gbaud
    osnr_lin_req = osnr_sym_req / bw_ratio
    return 10.0 * math.log10(max(1e-4, osnr_lin_req))


class ProgressionEvaluationResult(tuple):
    __slots__ = ()

    @property
    def att_extra(self) -> float:
        return self[0]

    @property
    def filter_shift(self) -> float:
        return self[1]

    @property
    def failure_type(self) -> str:
        return self[2]

    @property
    def culprit_component(self) -> str:
        return self[3]

    @property
    def is_fault(self) -> bool:
        return self[4]

    @property
    def alpha_db(self) -> float:
        return self[0]

    @property
    def detuning_ghz(self) -> float:
        return self[1]

    @property
    def is_active(self) -> bool:
        return self[4]

    def get(self, key: str, default: Any = None) -> Any:
        m = {
            "alpha_db": self[0],
            "att_extra": self[0],
            "detuning_ghz": self[1],
            "filter_shift": self[1],
            "failure_type": self[2],
            "culprit_component": self[3],
            "target_component": self[3],
            "is_fault": self[4],
            "is_active": self[4],
        }
        return m.get(key, default)

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, str):
            return self.get(item)
        return super().__getitem__(item)


class FailureProgressionProfile:

    def __init__(
        self,
        failure_type: Optional[str] = None,
        fault_type: Optional[str] = None,
        culprit_component: Optional[str] = None,
        target_component: Optional[str] = None,
        onset_time_s: Optional[float] = None,
        t_onset: Optional[float] = None,
        rate_per_sec: Optional[float] = None,
        rate: Optional[float] = None,
        max_severity: float = 12.0,
        curve: str = "linear",
        rate_category: str = "medium",
        custom_params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ):
        raw_type = failure_type or fault_type or "attenuation"
        if raw_type in ("span_attenuation", "fiber_span_attenuation", "attenuation"):
            self.failure_type = "attenuation"
        elif raw_type in ("edfa_pump_degradation", "edfa_pump_drop", "pump_aging"):
            self.failure_type = "pump_aging"
        elif raw_type in ("wss_filter_detuning", "wss_detuning", "filter_drift"):
            self.failure_type = "filter_drift"
        else:
            self.failure_type = raw_type
        self.fault_type = self.failure_type

        self.culprit_component = culprit_component or target_component or "NodeB_NodeC_ILA_0"
        self.target_component = self.culprit_component

        if onset_time_s is not None:
            self.onset_time_s = float(onset_time_s)
        elif t_onset is not None:
            self.onset_time_s = float(t_onset)
        else:
            self.onset_time_s = 20.0
        self.t_onset = self.onset_time_s

        if rate_per_sec is not None:
            self.rate_per_sec = float(rate_per_sec)
        elif rate is not None:
            self.rate_per_sec = float(rate)
        else:
            rates = {"slow": 0.08, "medium": 0.20, "fast": 0.40}
            self.rate_per_sec = rates.get(rate_category, 0.20)
        self.rate = self.rate_per_sec

        self.max_severity = float(max_severity)
        self.curve = curve
        self.rate_category = rate_category
        self.params = custom_params or {}
        self.is_remediated = False

    def evaluate(self, current_t: float) -> ProgressionEvaluationResult:
        if current_t < self.onset_time_s or self.is_remediated:
            return ProgressionEvaluationResult(
                (0.0, 0.0, self.failure_type, self.culprit_component, False)
            )

        dt = max(0.0, float(current_t - self.onset_time_s))

        if self.curve == "exponential":
            tau = max(1.0, self.max_severity / max(0.01, self.rate_per_sec))
            val = self.max_severity * (1.0 - math.exp(-dt / tau))
        else:
            val = min(self.max_severity, self.rate_per_sec * dt)

        val = round(val, 4)
        is_active = (val > 0.0)

        if self.failure_type == "attenuation":
            return ProgressionEvaluationResult(
                (val, 0.0, "attenuation", self.culprit_component, is_active)
            )
        elif self.failure_type == "pump_aging":
            return ProgressionEvaluationResult(
                (val, 0.0, "pump_aging", self.culprit_component, is_active)
            )
        elif self.failure_type == "filter_drift":
            return ProgressionEvaluationResult(
                (0.0, val, "filter_drift", self.culprit_component, is_active)
            )
        else:
            return ProgressionEvaluationResult(
                (val, 0.0, self.failure_type, self.culprit_component, is_active)
            )


def sample_plant_parameters(rng: np.random.Generator) -> Dict[str, float]:
    return {
        "fiber_alpha_db_km": float(np.round(rng.uniform(0.185, 0.235), 4)),
        "fiber_dispersion_ps_nm_km": float(np.round(rng.uniform(16.0, 17.8), 3)),
        "fiber_pmd_coefficient": float(np.round(rng.uniform(0.06, 0.14), 4)),
        "edfa_noise_figure_db": float(np.round(rng.uniform(5.4, 6.8), 2)),
        "edfa_psat_dbm": float(np.round(rng.uniform(19.5, 22.5), 2)),
        "transponder_snr_b2b_db": float(np.round(rng.uniform(17.2, 19.0), 2)),
        "active_channels": int(rng.integers(20, 81)),
    }


def get_nominal_twin_parameters() -> Dict[str, float]:
    return {
        "fiber_alpha_db_km": ALPHA_DB_PER_KM_NOMINAL,
        "fiber_dispersion_ps_nm_km": DISPERSION_D_NOMINAL,
        "fiber_pmd_coefficient": D_PMD_NOMINAL,
        "edfa_noise_figure_db": EDFA_NOISE_FIGURE_NOMINAL,
        "edfa_psat_dbm": EDFA_PSAT_DBM_NOMINAL,
        "transponder_snr_b2b_db": TRANSPONDER_SNR_B2B_NOMINAL,
        "active_channels": 40.0,
    }

