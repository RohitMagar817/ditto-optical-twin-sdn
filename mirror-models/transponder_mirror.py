import math
import time
import random
import logging
from datetime import datetime, timezone
from typing import Dict, Any, Optional
from ditto_client import DittoClient, load_thing_from_file

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SPEED_OF_LIGHT_KM_S = 299792.458
FIBER_REFRACTIVE_INDEX = 1.4682
PROPAGATION_DELAY_US_PER_KM = (FIBER_REFRACTIVE_INDEX / SPEED_OF_LIGHT_KM_S) * 1e6


class TransponderMirrorModel:
    def __init__(self, thing_id: str, ditto_client: DittoClient,
                 fiber_length_km: float = 240.0,
                 dispersion_d: float = 17.20,
                 pmd_coefficient: float = 0.10,
                 data_rate: str = "100Gbps",
                 symbol_rate_gbaud: float = 32.0,
                 modulation_format: str = "DP-QPSK",
                 frequency_thz: float = 192.4,
                 wavelength_nm: float = 1558.17):
        self.thing_id = thing_id
        self.client = ditto_client

        self.launch_power_dbm = 0.0
        self.wavelength_nm = wavelength_nm
        self.frequency_thz = frequency_thz
        self.data_rate = data_rate
        self.symbol_rate_gbaud = symbol_rate_gbaud
        self.modulation_format = modulation_format

        self.fiber_length_km = fiber_length_km
        self.dispersion_d = dispersion_d
        self.pmd_coefficient = pmd_coefficient
        self.dgd_baseline_ps = 14.0
        self.transceiver_snr_b2b_db = 18.0
        self.fec_threshold = 0.024

        self.current_received_power_dbm = -17.5
        self.current_osnr_db = 24.5
        self.current_evm_filter_sq = 0.0
        self.current_q_factor_lin = 4.26
        self.current_q_factor_db = 12.60
        self.current_pre_fec_ber = 2.2e-5
        self.current_post_fec_ber = 0.0
        self.current_fec_status = "normal"

        self.current_cd_ps_nm = self.dispersion_d * self.fiber_length_km
        self.current_dgd_ps = self.dgd_baseline_ps + (self.pmd_coefficient * math.sqrt(self.fiber_length_km))
        self.current_opr_dbm = -17.5
        self.current_total_opr_dbm = -17.4
        self.current_snr_effective_db = 16.5
        self.current_evm_percent = 12.0

        self.cv_count = 0
        self.bbe_count = 0
        self.es_count = 0
        self.ses_count = 0

        self.optical_link_status = "up"

        self.failure_active = False
        self.failure_type = "none"
        self.failure_severity = 0.0

    def calculate_chromatic_dispersion(self, length_km: float) -> float:
        return self.dispersion_d * length_km

    def calculate_dgd(self, length_km: float) -> float:
        return self.dgd_baseline_ps + (self.pmd_coefficient * math.sqrt(max(length_km, 0.0)))

    def calculate_effective_snr(self, osnr_db: float, evm_filter_sq: float = 0.0) -> float:
        bw_ratio = 12.5 / self.symbol_rate_gbaud
        osnr_lin = (10.0 ** (osnr_db / 10.0)) * bw_ratio

        snr_b2b_lin = 10.0 ** (self.transceiver_snr_b2b_db / 10.0)

        inv_snr_eff = (1.0 / max(osnr_lin, 1e-4)) + (1.0 / snr_b2b_lin) + evm_filter_sq
        snr_eff_lin = 1.0 / max(inv_snr_eff, 1e-8)
        return snr_eff_lin

    def calculate_q_and_ber(self, snr_eff_lin: float) -> tuple[float, float, float]:
        q_lin = math.sqrt(max(snr_eff_lin, 1e-6))
        q_db = 20.0 * math.log10(max(q_lin, 1e-4))

        try:
            ber_pre = 0.5 * math.erfc(q_lin / math.sqrt(2.0))
        except (ValueError, OverflowError):
            ber_pre = 0.5

        ber_pre = max(min(ber_pre, 0.5), 1e-15)
        return q_lin, q_db, ber_pre

    def update_otn_counters(self, ber_pre: float, time_interval_s: float = 1.0) -> None:
        bit_rate_bps = 100e9
        total_bits = bit_rate_bps * time_interval_s

        mean_errors = ber_pre * total_bits
        if mean_errors > 1e7:
            self.cv_count = int(mean_errors)
        elif mean_errors > 0:
            self.cv_count = max(0, int(random.gauss(mean_errors, math.sqrt(mean_errors))))
        else:
            self.cv_count = 0

        if ber_pre < 1e-4:
            self.current_fec_status = "normal"
            self.current_post_fec_ber = 0.0
        elif ber_pre < self.fec_threshold:
            self.current_fec_status = "degraded"
            self.current_post_fec_ber = 0.0
            self.bbe_count += int(random.uniform(1, 5))
            self.es_count += 1
        else:
            self.current_fec_status = "fec_exhausted"
            excess_ratio = ber_pre / self.fec_threshold
            self.current_post_fec_ber = min(1e-2 * excess_ratio, 0.5)
            self.bbe_count += 100
            self.es_count += 1
            self.ses_count += 1

    def step(self, received_power_dbm: float, osnr_db: float, length_km: float,
             evm_filter_sq: float = 0.0, time_interval_s: float = 1.0) -> Dict[str, Any]:
        self.fiber_length_km = length_km
        self.current_received_power_dbm = received_power_dbm
        self.current_osnr_db = osnr_db
        self.current_evm_filter_sq = evm_filter_sq

        self.current_cd_ps_nm = self.calculate_chromatic_dispersion(length_km)
        self.current_dgd_ps = self.calculate_dgd(length_km)
        self.current_opr_dbm = received_power_dbm
        self.current_total_opr_dbm = received_power_dbm + 0.1

        self.path_latency_ms = (length_km * PROPAGATION_DELAY_US_PER_KM) / 1000.0

        snr_eff_lin = self.calculate_effective_snr(osnr_db, evm_filter_sq)
        self.current_snr_effective_db = 10.0 * math.log10(max(snr_eff_lin, 1e-4))
        self.current_evm_percent = (1.0 / math.sqrt(max(snr_eff_lin, 1e-4))) * 100.0

        q_lin, q_db, ber_pre = self.calculate_q_and_ber(snr_eff_lin)
        self.current_q_factor_lin = q_lin
        self.current_q_factor_db = q_db
        self.current_pre_fec_ber = ber_pre

        self.update_otn_counters(ber_pre, time_interval_s)

        is_link_up = (self.current_fec_status != "fec_exhausted" and received_power_dbm >= -30.0)
        self.optical_link_status = "up" if is_link_up else "down"

        return {
            "cd_ps_nm": self.current_cd_ps_nm,
            "dgd_ps": self.current_dgd_ps,
            "opr_dbm": self.current_opr_dbm,
            "osnr_db": self.current_osnr_db,
            "q_factor_db": self.current_q_factor_db,
            "pre_fec_ber": self.current_pre_fec_ber,
            "post_fec_ber": self.current_post_fec_ber,
            "fec_status": self.current_fec_status,
            "link_status": self.optical_link_status
        }

    def update_twin(self) -> None:
        try:
            self.client.update_feature(self.thing_id, "operational-parameters", {
                "properties": {
                    "launch_power": {"value": self.launch_power_dbm},
                    "wavelength":   {"value": self.wavelength_nm},
                    "frequency":    {"value": self.frequency_thz},
                    "temperature":  {"value": 40.0}
                }
            })

            self.client.update_feature(self.thing_id, "receiver-parameters", {
                "properties": {
                    "received_power": {"value": round(self.current_received_power_dbm, 2)},
                    "osnr":           {"value": round(self.current_osnr_db, 2)},
                    "q_factor":       {"value": round(self.current_q_factor_db, 2)},
                    "q_factor_lin":   {"value": round(self.current_q_factor_lin, 3)},
                    "ber":            {"value": self.current_pre_fec_ber}
                }
            })

            self.client.update_feature(self.thing_id, "dsp-parameters", {
                "properties": {
                    "chromatic_dispersion":     {"value": round(self.current_cd_ps_nm, 1)},
                    "differential_group_delay": {"value": round(self.current_dgd_ps, 2)},
                    "optical_power_received":   {"value": round(self.current_opr_dbm, 2)},
                    "total_opr":                {"value": round(self.current_total_opr_dbm, 2)},
                    "evm_percentage":           {"value": round(self.current_evm_percent, 2)},
                    "snr_effective":            {"value": round(self.current_snr_effective_db, 2)}
                }
            })

            self.client.update_feature(self.thing_id, "otn-framer-parameters", {
                "properties": {
                    "pre_fec_ber":   {"value": self.current_pre_fec_ber},
                    "post_fec_ber":  {"value": self.current_post_fec_ber},
                    "fec_status":    {"value": self.current_fec_status},
                    "fec_threshold": {"value": self.fec_threshold},
                    "cv_count":      {"value": self.cv_count},
                    "bbe_count":     {"value": self.bbe_count},
                    "es_count":      {"value": self.es_count},
                    "ses_count":     {"value": self.ses_count}
                }
            })

            health_status = "healthy"
            alarm_status = "none"
            if self.current_fec_status == "fec_exhausted":
                health_status, alarm_status = "critical", "loss-of-frame"
            elif self.current_fec_status == "degraded":
                health_status, alarm_status = "degraded", "high-ber"
            elif self.current_received_power_dbm < -24.0:
                health_status, alarm_status = "degraded", "low-power"

            self.client.update_feature(self.thing_id, "status", {
                "properties": {
                    "operational_state": {"value": "active"},
                    "health_status":     {"value": health_status},
                    "alarm_status":      {"value": alarm_status},
                    "link_status":       {"value": self.optical_link_status},
                    "last_updated":      {"value": datetime.now(timezone.utc).isoformat()}
                }
            })

        except Exception as e:
            logger.error(f"[{self.thing_id}] Failed to update transponder Ditto twin: {e}")
