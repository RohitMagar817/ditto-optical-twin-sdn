import math
import time
import random
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from ditto_client import DittoClient, load_thing_from_file

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OPMMirrorModel:
    def __init__(self, thing_id: str, ditto_client: DittoClient, num_channels: int = 96):
        self.thing_id = thing_id
        self.client = ditto_client
        self.num_channels = num_channels

        self.peak_frequency_thz = 192.4
        self.scan_resolution_nm = 0.1
        self.start_wavelength_nm = 1528.77
        self.channel_spacing_nm = 0.4
        self.wavelengths = [
            round(self.start_wavelength_nm + i * self.channel_spacing_nm, 2)
            for i in range(self.num_channels)
        ]

        self.osnr_jitter_std = 0.08
        self.ar1_phi = 0.70
        self.prev_ar1_noise = 0.0

        self.current_signal_power_dbm = -17.5
        self.current_noise_power_dbm = -42.0
        self.current_osnr_db = 24.5
        self.current_total_power_dbm = 5.0
        self.num_active_channels = 80
        self.channel_powers = [-60.0] * self.num_channels

        self.failure_active = False
        self.failure_type = "none"
        self.failure_severity = 0.0

    def sample_measurement_noise(self) -> float:
        white_noise = random.gauss(0.0, self.osnr_jitter_std)
        noise = (self.ar1_phi * self.prev_ar1_noise) + (math.sqrt(1.0 - self.ar1_phi ** 2) * white_noise)
        self.prev_ar1_noise = noise
        return noise

    def step(self, signal_power_dbm: float, osnr_raw_db: float,
             peak_freq_thz: float = 192.4) -> Dict[str, float]:
        self.peak_frequency_thz = peak_freq_thz

        jitter = self.sample_measurement_noise()
        osnr_measured = max(0.0, osnr_raw_db + jitter)

        noise_floor_dbm = signal_power_dbm - osnr_measured

        self.current_signal_power_dbm = signal_power_dbm
        self.current_noise_power_dbm = noise_floor_dbm
        self.current_osnr_db = osnr_measured

        p_sig_mw = 10.0 ** (signal_power_dbm / 10.0)
        self.current_total_power_dbm = 10.0 * math.log10(max(p_sig_mw * self.num_active_channels, 1e-6))

        return {
            "peak_frequency_thz": self.peak_frequency_thz,
            "signal_power_dbm": self.current_signal_power_dbm,
            "noise_power_dbm": self.current_noise_power_dbm,
            "osnr_db": self.current_osnr_db,
            "total_power_dbm": self.current_total_power_dbm
        }

    def update_twin(self) -> None:
        try:
            self.client.update_feature(self.thing_id, "monitoring-parameters", {
                "properties": {
                    "peak_frequency_thz":  {"value": self.peak_frequency_thz},
                    "signal_power_dbm":    {"value": round(self.current_signal_power_dbm, 2)},
                    "noise_power_dbm":     {"value": round(self.current_noise_power_dbm, 2)},
                    "osnr_db":             {"value": round(self.current_osnr_db, 2)},
                    "osnr_jitter_std":     {"value": self.osnr_jitter_std},
                    "total_power":         {"value": round(self.current_total_power_dbm, 2)},
                    "num_active_channels": {"value": self.num_active_channels},
                    "scan_resolution_nm":  {"value": self.scan_resolution_nm}
                }
            })

            health_status = "healthy"
            alarm_status = "none"
            if self.current_osnr_db < 14.0:
                health_status, alarm_status = "critical", "low-osnr"
            elif self.current_osnr_db < 18.0:
                health_status, alarm_status = "degraded", "low-osnr"
            elif self.current_signal_power_dbm < -25.0:
                health_status, alarm_status = "degraded", "low-power"

            self.client.update_feature(self.thing_id, "status", {
                "properties": {
                    "operational_state":  {"value": "active"},
                    "health_status":      {"value": health_status},
                    "alarm_status":       {"value": alarm_status},
                    "calibration_status": {"value": "calibrated"},
                    "last_updated":       {"value": datetime.now(timezone.utc).isoformat()}
                }
            })

        except Exception as e:
            logger.error(f"[{self.thing_id}] Failed to update OPM Ditto twin: {e}")
