import math
import time
import random
import logging
from datetime import datetime, timezone
from typing import Dict, Any, Tuple, Optional
from ditto_client import DittoClient, load_thing_from_file

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

H_PLANCK   = 6.626e-34
NU_CENTER  = 192.4e12
BW_REF_HZ  = 12.5e9

LOG_ASE_TERM = 10.0 * math.log10(H_PLANCK * NU_CENTER * BW_REF_HZ) + 30.0

ALPHA_DB_PER_KM = 0.20
ALPHA_NP = ALPHA_DB_PER_KM / (20.0 * math.log10(math.e))
GN_PREFACTOR = 8.0 / 27.0


def ase_power_dbm(gain_db: float, nf_db: float) -> float:
    g_clamped = max(gain_db, 0.01)
    return nf_db + g_clamped + LOG_ASE_TERM


class EDFAMirrorModel:
    def __init__(self, thing_id: str, ditto_client: DittoClient, amplifier_role: str = "inline"):
        self.thing_id = thing_id
        self.client = ditto_client
        self.amplifier_role = amplifier_role

        self.control_mode = "constant_output_power"
        self.target_output_power = 10.0
        self.nominal_gain = 20.0
        self.max_gain = 28.0
        self.p_sat_dbm = 21.0
        self.nominal_noise_figure = 6.0
        self.nominal_pump_current = 450.0

        self.fiber_length_km = 80.0
        self.gamma_coefficient = 1.3
        self.num_wdm_channels = 80
        self.enable_kerr = True

        self.current_gain = self.nominal_gain
        self.current_noise_figure = self.nominal_noise_figure
        self.current_pump_current = self.nominal_pump_current
        self.current_input_power = -10.0
        self.current_output_power = 10.0
        self.current_ase_power_dbm = -38.0
        self.current_cumulative_ase_dbm = -38.0
        self.current_osnr_db = 30.0

        self.failure_active = False
        self.failure_type = "none"
        self.failure_severity = 0.0
        self.gain_reduction_db = 0.0

        self.noise_profile = "medium"
        self.temp_variation = 5.0

    def calculate_gain(self, input_power_dbm: float) -> float:
        if self.control_mode == "constant_output_power":
            required_gain = self.target_output_power - input_power_dbm
            effective_gain = min(required_gain, self.max_gain) - self.gain_reduction_db
            effective_gain = max(0.0, effective_gain)
        else:
            effective_gain = max(0.0, self.nominal_gain - self.gain_reduction_db)

        if self.nominal_pump_current > 0:
            pump_factor = self.current_pump_current / self.nominal_pump_current
            effective_gain *= max(0.0, min(1.0, pump_factor))

        return effective_gain

    def calculate_output_power(self, input_power_dbm: float, gain_db: float) -> float:
        p_in_mw = 10.0 ** (input_power_dbm / 10.0)
        g_lin = 10.0 ** (gain_db / 10.0)
        p_sat_mw = 10.0 ** (self.p_sat_dbm / 10.0)

        raw_p_out_mw = g_lin * p_in_mw
        saturated_p_out_mw = raw_p_out_mw / (1.0 + (raw_p_out_mw / p_sat_mw))

        if saturated_p_out_mw <= 0:
            return -65.0
        return 10.0 * math.log10(saturated_p_out_mw)

    def calculate_noise_figure(self, gain_db: float) -> float:
        gain_deviation = max(0.0, self.nominal_gain - gain_db)
        nf = self.nominal_noise_figure + gain_deviation * 0.12
        return min(max(nf, 4.5), 9.0)

    def compute_kerr_nlsnr_penalty(self, output_power_dbm: float) -> float:
        if not self.enable_kerr or output_power_dbm < -15.0 or self.fiber_length_km <= 0:
            return 0.0

        l_eff = (1.0 - math.exp(-ALPHA_NP * self.fiber_length_km)) / ALPHA_NP
        p_ch_mw = 10.0 ** (min(output_power_dbm, 3.0) / 10.0)
        p_ratio = max(p_ch_mw / 1.0, 0.01)
        span_penalty = 0.03 * (p_ratio ** 1.5) * (l_eff / 20.0)
        return float(min(max(span_penalty, 0.0), 0.08))

    def compute_ase_and_osnr(self, input_power_dbm: float, output_power_dbm: float,
                              gain_db: float, cumulative_ase_dbm: float = -100.0) -> Tuple[float, float, float]:
        nf = self.calculate_noise_figure(gain_db)
        local_ase = ase_power_dbm(gain_db, nf)

        signal_mw = 10.0 ** (output_power_dbm / 10.0)
        local_ase_mw = 10.0 ** (local_ase / 10.0)

        if cumulative_ase_dbm > -90.0:
            upstream_ase_mw = 10.0 ** (cumulative_ase_dbm / 10.0)
            amplified_upstream_ase_mw = upstream_ase_mw * (10.0 ** (gain_db / 10.0))
            total_ase_mw = amplified_upstream_ase_mw + local_ase_mw
        else:
            total_ase_mw = local_ase_mw

        total_ase_dbm = 10.0 * math.log10(max(total_ase_mw, 1e-20))

        osnr_lin = signal_mw / total_ase_mw if total_ase_mw > 0 else 1e5
        osnr_db = 10.0 * math.log10(max(osnr_lin, 1e-5))

        kerr_penalty = self.compute_kerr_nlsnr_penalty(output_power_dbm)
        osnr_db = max(0.0, min(45.0, osnr_db - kerr_penalty))

        return local_ase, total_ase_dbm, osnr_db

    def simulate_amplification_failure(self, severity_percent: float, gain_reduction_db: Optional[float] = None) -> None:
        self.failure_active = True
        self.failure_type = "amplification-drop"
        self.failure_severity = severity_percent

        if gain_reduction_db is not None:
            self.gain_reduction_db = gain_reduction_db
        else:
            self.gain_reduction_db = (severity_percent / 100.0) * 15.0

        logger.warning(f"[{self.thing_id}] Injected amplification failure: "
                       f"{severity_percent:.1f}% severity, -{self.gain_reduction_db:.2f} dB gain")

    def simulate_pump_failure(self, severity_percent: float) -> None:
        self.failure_active = True
        self.failure_type = "pump-failure"
        self.failure_severity = severity_percent

        pump_drop = (severity_percent / 100.0) * self.nominal_pump_current
        self.current_pump_current = max(0.0, self.nominal_pump_current - pump_drop)
        logger.warning(f"[{self.thing_id}] Injected pump failure: {self.current_pump_current:.1f} mA")

    def clear_failure(self) -> None:
        self.failure_active = False
        self.failure_type = "none"
        self.failure_severity = 0.0
        self.gain_reduction_db = 0.0
        self.current_pump_current = self.nominal_pump_current
        logger.info(f"[{self.thing_id}] Failure cleared to nominal")

    def set_noise_profile(self, profile: str) -> None:
        self.noise_profile = profile

    def add_noise(self, value: float, noise_percent: float = 0.5) -> float:
        sigmas = {"low": 0.10, "medium": 0.25, "high": 0.60}
        sigma = sigmas.get(self.noise_profile, 0.25)
        return value + value * (noise_percent / 100.0) * random.gauss(0.0, sigma)

    def step(self, input_power_dbm: float, cumulative_ase_dbm: float = -100.0) -> Dict[str, float]:
        self.current_input_power = input_power_dbm

        if input_power_dbm < -45.0:
            self.current_gain = 0.0
            self.current_output_power = -65.0
            self.current_ase_power_dbm = -100.0
            self.current_cumulative_ase_dbm = -100.0
            self.current_osnr_db = 0.0
            return {
                "gain": 0.0, "output_power": -65.0,
                "ase_power": -100.0, "cumulative_ase": -100.0, "osnr": 0.0
            }

        gain = self.calculate_gain(input_power_dbm)
        output_power = self.calculate_output_power(input_power_dbm, gain)
        local_ase, total_ase, osnr = self.compute_ase_and_osnr(
            input_power_dbm, output_power, gain, cumulative_ase_dbm
        )

        self.current_gain = gain
        self.current_output_power = output_power
        self.current_noise_figure = self.calculate_noise_figure(gain)
        self.current_ase_power_dbm = local_ase
        self.current_cumulative_ase_dbm = total_ase
        self.current_osnr_db = osnr

        return {
            "gain": gain,
            "output_power": output_power,
            "ase_power": local_ase,
            "cumulative_ase": total_ase,
            "osnr": osnr
        }

    def update_twin(self) -> None:
        try:
            temperature = self.add_noise(35.0, 3.0)
            self.client.update_feature(self.thing_id, "operational-parameters", {
                "properties": {
                    "control_mode":         {"value": self.control_mode},
                    "target_output_power":  {"value": self.target_output_power},
                    "gain":                 {"value": round(self.current_gain, 2)},
                    "target_gain":          {"value": self.nominal_gain},
                    "max_gain":             {"value": self.max_gain},
                    "saturation_power":     {"value": self.p_sat_dbm},
                    "noise_figure":         {"value": round(self.current_noise_figure, 2)},
                    "input_power":          {"value": round(self.current_input_power, 2)},
                    "output_power":         {"value": round(self.current_output_power, 2)},
                    "tilt":                 {"value": 0.0},
                    "ase_power":            {"value": round(self.current_ase_power_dbm, 2)},
                    "cumulative_ase_power": {"value": round(self.current_cumulative_ase_dbm, 2)},
                    "osnr_db":              {"value": round(self.current_osnr_db, 2)},
                    "temperature":          {"value": round(temperature, 1)}
                }
            })

            health_status = "healthy"
            alarm_status = "none"
            if self.failure_active:
                if self.failure_severity > 50.0 or self.gain_reduction_db > 6.0:
                    health_status, alarm_status = "critical", "low-gain"
                else:
                    health_status, alarm_status = "degraded", "low-gain"
            elif self.current_output_power < (self.target_output_power - 3.0) and self.current_input_power >= -40.0:
                health_status, alarm_status = "degraded", "saturation-alarm"

            self.client.update_feature(self.thing_id, "status", {
                "properties": {
                    "operational_state": {"value": "active"},
                    "health_status":     {"value": health_status},
                    "alarm_status":      {"value": alarm_status},
                    "last_updated":      {"value": datetime.now(timezone.utc).isoformat()}
                }
            })

            self.client.update_feature(self.thing_id, "failure-simulation", {
                "properties": {
                    "failure_type":       {"value": self.failure_type},
                    "failure_severity":   {"value": self.failure_severity},
                    "gain_reduction_db":  {"value": round(self.gain_reduction_db, 2)},
                    "failure_start_time": {
                        "value": datetime.now(timezone.utc).isoformat() if self.failure_active else None
                    }
                }
            })

        except Exception as e:
            logger.error(f"[{self.thing_id}] Failed to update Ditto twin: {e}")
