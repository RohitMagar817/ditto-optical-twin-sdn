import math
import time
import random
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from ditto_client import DittoClient, load_thing_from_file

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WSSMirrorModel:
    def __init__(self, thing_id: str, ditto_client: DittoClient, num_channels: int = 96):
        self.thing_id = thing_id
        self.client = ditto_client
        self.num_channels = num_channels

        self.nominal_insertion_loss = 5.0
        self.nominal_attenuation = 0.0
        self.nominal_crosstalk = -40.0
        self.nominal_pdl = 0.4
        self.switching_time_ms = 10.0

        self.filter_profile = "super-gaussian"
        self.super_gaussian_order = 2.5
        self.filter_bandwidth_3db_ghz = 45.0
        self.central_frequency_thz = 192.4
        self.frequency_offset_ghz = 0.0
        self.in_band_ripple_db = 0.2

        self.current_input_power = 0.0
        self.current_output_power = 0.0
        self.current_insertion_loss = self.nominal_insertion_loss
        self.current_attenuation = self.nominal_attenuation

        self.active_channels = 80
        self.per_channel_attenuation = {i: 0.0 for i in range(1, num_channels + 1)}
        self.per_channel_offset = {i: 0.0 for i in range(1, num_channels + 1)}

        self.failure_active = False
        self.failure_type = "none"
        self.failure_severity = 0.0
        self.filter_shift_ghz = 0.0
        self.excess_loss_db = 0.0
        self.affected_channels = []

        self.noise_profile = "medium"

    def compute_filter_insertion_loss(self, frequency_offset_ghz: float) -> float:
        if abs(frequency_offset_ghz) < 1e-4:
            return 0.0

        m = self.super_gaussian_order
        half_power_factor = (2.0 * math.log(2.0)) ** (1.0 / (2.0 * m))
        sigma_f = (self.filter_bandwidth_3db_ghz / 2.0) / half_power_factor

        ratio = abs(frequency_offset_ghz) / sigma_f
        exponent = 0.5 * (ratio ** (2.0 * m))

        loss_db = 10.0 * math.log10(math.e) * exponent
        return min(loss_db, 40.0)

    def compute_filter_evm_penalty(self, frequency_offset_ghz: float, baud_rate_gbaud: float = 32.0) -> float:
        if abs(frequency_offset_ghz) < 1e-4:
            return 0.0

        normalized_offset = abs(frequency_offset_ghz) / baud_rate_gbaud
        evm_sq = 0.18 * (normalized_offset ** 2)
        return evm_sq

    def step(self, input_power_dbm: float, channel_idx: int = 1) -> Dict[str, float]:
        self.current_input_power = input_power_dbm

        ch_att = self.per_channel_attenuation.get(channel_idx, 0.0)
        ch_offset = self.per_channel_offset.get(channel_idx, self.filter_shift_ghz)

        filter_carrier_loss = self.compute_filter_insertion_loss(ch_offset)
        total_loss = (
            self.nominal_insertion_loss
            + self.current_attenuation
            + ch_att
            + self.excess_loss_db
            + filter_carrier_loss
        )

        output_power = input_power_dbm - total_loss
        self.current_output_power = output_power

        evm_penalty = self.compute_filter_evm_penalty(ch_offset)

        return {
            "output_power": output_power,
            "total_loss": total_loss,
            "filter_carrier_loss": filter_carrier_loss,
            "filter_evm_penalty": evm_penalty,
            "frequency_offset_ghz": ch_offset
        }

    def simulate_attenuation_failure(self, severity_percent: float,
                                     excess_loss_db: Optional[float] = None,
                                     affected_channels: Optional[List[int]] = None) -> None:
        self.failure_active = True
        self.failure_type = "attenuation-increase"
        self.failure_severity = severity_percent

        if excess_loss_db is not None:
            self.excess_loss_db = excess_loss_db
        else:
            self.excess_loss_db = (severity_percent / 100.0) * 12.0

        self.affected_channels = affected_channels or list(range(1, self.active_channels + 1))
        logger.warning(f"[{self.thing_id}] Injected WSS attenuation fault: +{self.excess_loss_db:.2f} dB")

    def simulate_filter_shift(self, shift_ghz: float, severity_percent: float = 50.0,
                              affected_channels: Optional[List[int]] = None) -> None:
        self.failure_active = True
        self.failure_type = "filter-shift"
        self.failure_severity = severity_percent
        self.filter_shift_ghz = shift_ghz

        self.affected_channels = affected_channels or list(range(1, self.active_channels + 1))
        for ch in self.affected_channels:
            self.per_channel_offset[ch] = shift_ghz

        logger.warning(f"[{self.thing_id}] Injected WSS filter shift: Delta_f = {shift_ghz:.2f} GHz")

    def simulate_compound_fault(self, excess_loss_db: float, shift_ghz: float,
                                severity_percent: float = 75.0) -> None:
        self.failure_active = True
        self.failure_type = "compound-fault"
        self.failure_severity = severity_percent
        self.excess_loss_db = excess_loss_db
        self.filter_shift_ghz = shift_ghz
        self.affected_channels = list(range(1, self.active_channels + 1))

        for ch in self.affected_channels:
            self.per_channel_offset[ch] = shift_ghz

        logger.warning(f"[{self.thing_id}] Injected WSS compound fault: +{excess_loss_db:.1f} dB loss, {shift_ghz:.1f} GHz shift")

    def clear_failure(self) -> None:
        self.failure_active = False
        self.failure_type = "none"
        self.failure_severity = 0.0
        self.filter_shift_ghz = 0.0
        self.excess_loss_db = 0.0
        self.affected_channels = []
        self.per_channel_offset = {i: 0.0 for i in range(1, self.num_channels + 1)}
        logger.info(f"[{self.thing_id}] WSS failure cleared to nominal")

    def update_twin(self) -> None:
        try:
            self.client.update_feature(self.thing_id, "operational-parameters", {
                "properties": {
                    "insertion_loss":             {"value": round(self.nominal_insertion_loss + self.excess_loss_db, 2)},
                    "attenuation":                {"value": round(self.current_attenuation, 2)},
                    "crosstalk":                  {"value": self.nominal_crosstalk},
                    "polarization_dependent_loss": {"value": self.nominal_pdl},
                    "switching_time":             {"value": self.switching_time_ms},
                    "temperature":                {"value": 32.0}
                }
            })

            self.client.update_feature(self.thing_id, "filter-parameters", {
                "properties": {
                    "filter_profile":           {"value": self.filter_profile},
                    "super_gaussian_order":     {"value": self.super_gaussian_order},
                    "filter_bandwidth_3db_ghz": {"value": self.filter_bandwidth_3db_ghz},
                    "central_frequency_thz":    {"value": self.central_frequency_thz},
                    "frequency_offset_ghz":     {"value": round(self.filter_shift_ghz, 2)},
                    "in_band_ripple_db":        {"value": self.in_band_ripple_db}
                }
            })

            health_status = "healthy"
            alarm_status = "none"
            if self.failure_active:
                if self.failure_type == "filter-shift" and abs(self.filter_shift_ghz) >= 10.0:
                    health_status, alarm_status = "critical", "filter-drift"
                elif self.failure_type == "filter-shift":
                    health_status, alarm_status = "degraded", "filter-drift"
                elif self.excess_loss_db >= 5.0:
                    health_status, alarm_status = "critical", "high-loss"
                else:
                    health_status, alarm_status = "degraded", "high-loss"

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
                    "filter_shift_ghz":   {"value": round(self.filter_shift_ghz, 2)},
                    "excess_loss_db":     {"value": round(self.excess_loss_db, 2)},
                    "affected_channels":  {"value": self.affected_channels[:5]},
                    "failure_start_time": {
                        "value": datetime.now(timezone.utc).isoformat() if self.failure_active else None
                    }
                }
            })

        except Exception as e:
            logger.error(f"[{self.thing_id}] Failed to update Ditto twin: {e}")
