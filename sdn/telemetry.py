from __future__ import annotations

import csv
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from data_generation.optical_sim import (
    OpticalPropagationSimulator,
    simulate_snapshot,
)
from sdn.physics_twin import FailureProgressionProfile, sample_plant_parameters

logger = logging.getLogger("ACSR.TelemetryStream")


@dataclass
class TelemetrySnapshot:
    timestamp: float
    sequence_id: int
    path_id: str
    active_path_nodes: List[str]
    ber: float
    q_factor_db: float
    osnr_eff_db: float
    osnr_ase_db: float
    osnr_nli_db: float
    rx_power_dbm: float
    accumulated_cd_ps_nm: float
    pmd_dgd_ps: float
    components: Dict[str, Dict[str, float]] = field(default_factory=dict)
    nodes_telemetry: Dict[str, Any] = field(default_factory=dict)
    is_soft_failure: bool = False
    failure_type: str = "none"
    culprit_component: Optional[str] = None
    attenuation_extra_db: float = 0.0
    filter_shift_ghz: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


class ObservableFilter:

    OBSERVABLE_SUFFIXES = ("_Tx", "_Preamp", "_WSS", "_Rx", "_Booster")

    @classmethod
    def filter_snapshot(cls, snapshot: TelemetrySnapshot) -> TelemetrySnapshot:
        filtered_components: Dict[str, Dict[str, float]] = {}
        for comp_name, metrics in snapshot.components.items():
            if any(comp_name.endswith(suffix) for suffix in cls.OBSERVABLE_SUFFIXES):
                filtered_components[comp_name] = dict(metrics)
            else:
                filtered_components[comp_name] = {
                    "input_power_dbm": -99.0,
                    "output_power_dbm": -99.0,
                    "nf_db": 0.0,
                    "gain_db": 0.0,
                    "is_masked": 1.0,
                }

        filtered_dict = snapshot.to_dict()
        filtered_dict["components"] = filtered_components
        return TelemetrySnapshot(**filtered_dict)


class SimulatedPlantSource:

    def __init__(
        self,
        topology_graph: Any,
        primary_path: List[str],
        simulator: Optional[OpticalPropagationSimulator] = None,
        failure_profile: Optional[FailureProgressionProfile] = None,
        plant_params: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = 42,
    ) -> None:
        self.topology_graph = topology_graph
        self.active_path = list(primary_path)
        self.active_path_id = "-".join(self.active_path)
        self.failure_profile = failure_profile
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        if plant_params is None:
            self.plant_params = sample_plant_parameters(self.rng)
        else:
            self.plant_params = plant_params

        if simulator is None:
            self.simulator = OpticalPropagationSimulator(
                alpha_db_per_km=self.plant_params.get("alpha_db_per_km", 0.2),
                edfa_noise_figure=self.plant_params.get("edfa_noise_figure", 5.5),
                edfa_psat_dbm=self.plant_params.get("edfa_psat_dbm", 21.0),
                dispersion_d=self.plant_params.get("dispersion_d", 17.0),
                d_pmd=self.plant_params.get("d_pmd", 0.04),
                seed=seed,
            )
        else:
            self.simulator = simulator

        self.sequence_id = 0
        self.start_wall_time = time.time()

        self.ar1_state: Dict[str, float] = {}

    def switch_active_path(self, new_path: List[str]) -> None:
        logger.info(
            "Plant switched active lightpath: %s -> %s",
            self.active_path_id,
            "-".join(new_path),
        )
        self.active_path = list(new_path)
        self.active_path_id = "-".join(self.active_path)

    def generate_tick(self, t_sim: float) -> TelemetrySnapshot:
        self.sequence_id += 1
        att_extra = 0.0
        filter_shift = 0.0
        failure_type = "none"
        culprit = None
        is_fault = False

        fault_spans: Dict[str, float] = {}
        fault_nf_scale: Dict[str, float] = {}
        fault_wss_shifts: Dict[str, float] = {}

        if self.failure_profile is not None:
            (
                att_extra,
                filter_shift,
                failure_type,
                culprit,
                is_fault,
            ) = self.failure_profile.evaluate(t_sim)

            if is_fault and culprit:
                if failure_type == "attenuation":
                    fault_spans[culprit] = att_extra
                elif failure_type == "pump_aging":
                    from models.config import CANONICAL_EVAL
                    fault_nf_scale[culprit] = 1.0 + (att_extra / 10.0) * float(CANONICAL_EVAL["sdn_pump_aging_nf_mult"])
                elif failure_type == "filter_drift":
                    wss_node = culprit.replace("_WSS", "")
                    if wss_node in self.active_path:
                        fault_wss_shifts[culprit] = filter_shift

        sim_result = simulate_snapshot(
            simulator=self.simulator,
            topology=self.topology_graph,
            lightpath=self.active_path,
            t_sec=t_sim,
            ar1_state=self.ar1_state,
            fault_spans=fault_spans,
            fault_nf_scale=fault_nf_scale,
            fault_wss_shifts=fault_wss_shifts,
            strict_targeting=True,
            smooth_onset=True,
            task_params=self.plant_params,
        )

        components: Dict[str, Dict[str, float]] = {}
        for comp_name, comp_data in sim_result.get("components", {}).items():
            components[comp_name] = {
                "input_power_dbm": float(comp_data.get("input_power_dbm", -99.0)),
                "output_power_dbm": float(comp_data.get("output_power_dbm", -99.0)),
                "nf_db": float(comp_data.get("nf_db", 0.0)),
                "gain_db": float(comp_data.get("gain_db", 0.0)),
                "filter_shift_ghz": float(comp_data.get("filter_shift_ghz", 0.0)),
            }

        return TelemetrySnapshot(
            timestamp=t_sim,
            sequence_id=self.sequence_id,
            path_id=self.active_path_id,
            active_path_nodes=list(self.active_path),
            ber=float(sim_result.get("ber", 1e-12)),
            q_factor_db=float(sim_result.get("q_factor_db", 16.0)),
            osnr_eff_db=float(sim_result.get("osnr_eff_db", 25.0)),
            osnr_ase_db=float(sim_result.get("osnr_ase_db", sim_result.get("osnr_eff_db", 25.0))),
            osnr_nli_db=float(sim_result.get("osnr_nli_db", 35.0)),
            rx_power_dbm=float(sim_result.get("rx_power_dbm", -18.0)),
            accumulated_cd_ps_nm=float(sim_result.get("accumulated_cd_ps_nm", 0.0)),
            pmd_dgd_ps=float(sim_result.get("pmd_dgd_ps", 0.0)),
            components=components,
            nodes_telemetry=sim_result.get("nodes", {}),
            is_soft_failure=is_fault,
            failure_type=failure_type,
            culprit_component=culprit,
            attenuation_extra_db=att_extra,
            filter_shift_ghz=filter_shift,
        )


class NICTReplaySource:

    def __init__(
        self,
        nict_root: Union[str, Path],
        experiment_id: str = "A1/888/ATT_7dB_G2",
        stride_s: int = 1,
    ) -> None:
        self.nict_root = Path(nict_root)
        self.experiment_id = experiment_id
        self.stride_s = stride_s
        self.records: List[Dict[str, Any]] = []
        self._load_experiment_records()
        self.current_idx = 0

    def _load_experiment_records(self) -> None:
        raise NotImplementedError(
            "NICTReplaySource synthetic fallback has been removed to prevent non-physical dummy traces. "
            "Use training/eval_nict.py for real NICT hardware evaluation."
        )

    def has_next(self) -> bool:
        return self.current_idx < len(self.records)

    def generate_tick(self) -> TelemetrySnapshot:
        if not self.has_next():
            raise StopIteration("NICT replay reached end of records.")

        rec = self.records[self.current_idx]
        self.current_idx += 1

        return TelemetrySnapshot(
            timestamp=rec["timestamp"],
            sequence_id=self.current_idx,
            path_id=self.experiment_id,
            active_path_nodes=["Node1", "Node2"],
            ber=rec["ber"],
            q_factor_db=rec["q_factor_db"],
            osnr_eff_db=rec["osnr_eff_db"],
            osnr_ase_db=rec["osnr_eff_db"],
            osnr_nli_db=38.0,
            rx_power_dbm=-17.5,
            accumulated_cd_ps_nm=80.0 * 17.0 * 3.0,
            pmd_dgd_ps=0.04 * math.sqrt(240.0),
            components={
                "Node1_Tx": {"output_power_dbm": 0.0},
                "Node2_Preamp": {"input_power_dbm": -18.0, "nf_db": 5.5},
                "Node2_WSS": {"filter_shift_ghz": 0.0},
                "Node2_Rx": {"input_power_dbm": -17.5},
            },
            is_soft_failure=rec["is_soft_failure"],
            failure_type=rec["failure_type"],
            culprit_component="Node1_Node2_span_1" if rec["is_soft_failure"] else None,
            attenuation_extra_db=rec["attenuation_extra_db"],
            filter_shift_ghz=0.0,
        )


class MQTTPublisher:

    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        topic_prefix: str = "optical/telemetry",
        client_id: str = "acsr_telemetry_pub",
    ) -> None:
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.topic_prefix = topic_prefix
        self.client_id = client_id
        self.connected = False
        self._client: Any = None
        self._init_client()

    def _init_client(self) -> None:
        try:
            import paho.mqtt.client as mqtt

            try:
                self._client = mqtt.Client(
                    mqtt.CallbackAPIVersion.VERSION2,
                    client_id=self.client_id,
                )
            except AttributeError:
                self._client = mqtt.Client(client_id=self.client_id)

            self._client.connect(self.broker_host, self.broker_port, keepalive=60)
            self._client.loop_start()
            self.connected = True
            logger.info(
                "MQTTPublisher connected to %s:%d",
                self.broker_host,
                self.broker_port,
            )
        except Exception as exc:
            self.connected = False
            logger.warning(
                "MQTTPublisher failed to connect to %s:%d: %s. Using offline/local mode.",
                self.broker_host,
                self.broker_port,
                exc,
            )

    def publish(self, snapshot: TelemetrySnapshot) -> bool:
        if not self.connected or self._client is None:
            return False

        topic = f"{self.topic_prefix}/{snapshot.path_id}"
        payload = snapshot.to_json()
        try:
            info = self._client.publish(topic, payload, qos=1)
            return info.rc == 0
        except Exception as exc:
            logger.error("Failed to publish snapshot over MQTT: %s", exc)
            return False

    def close(self) -> None:
        if self.connected and self._client:
            self._client.loop_stop()
            self._client.disconnect()
            self.connected = False


class HTTPPublisher:

    def __init__(
        self,
        ditto_url: str = "http://localhost:8080",
        auth: Tuple[str, str] = ("ditto", "ditto"),
    ) -> None:
        self.ditto_url = ditto_url.rstrip("/")
        self.auth = auth

    def publish(self, thing_id: str, snapshot: TelemetrySnapshot) -> bool:
        full_thing_id = thing_id if ":" in thing_id else f"org.optical:lightpath-{thing_id}"
        url = (
            f"{self.ditto_url}/api/2/things/{full_thing_id}/features/telemetry/properties"
        )
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-ditto-pre-authenticated": f"nginx:{self.auth[0]}",
        }
        payload_dict = snapshot.to_dict()
        payload_dict.pop("nodes_telemetry", None)
        data = json.dumps(payload_dict).encode("utf-8")

        import urllib.request
        import base64

        req = urllib.request.Request(url, data=data, headers=headers, method="PUT")
        auth_str = f"{self.auth[0]}:{self.auth[1]}"
        encoded_auth = base64.b64encode(auth_str.encode("utf-8")).decode("ascii")
        req.add_header("Authorization", f"Basic {encoded_auth}")

        try:
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return resp.status in (200, 201, 204)
        except Exception as exc:
            logger.debug("HTTPPublisher failed to reach Ditto at %s: %s", url, exc)
            return False

