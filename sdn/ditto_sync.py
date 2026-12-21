from __future__ import annotations

import base64
import json
import logging
import math
import os
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import torch

from sdn.telemetry import TelemetrySnapshot

logger = logging.getLogger("ACSR.DittoTwinSync")


class DittoClient:

    def __init__(
        self,
        endpoint: str = "http://localhost:8080",
        auth: Tuple[str, str] = ("ditto", "ditto"),
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.auth = auth
        self._auth_header = "Basic " + base64.b64encode(
            f"{auth[0]}:{auth[1]}".encode("utf-8")
        ).decode("ascii")

    def _request(
        self,
        method: str,
        path: str,
        data: Optional[Dict[str, Any]] = None,
        timeout: float = 3.0,
    ) -> Tuple[int, Any]:
        url = f"{self.endpoint}{path}"
        headers = {
            "Authorization": self._auth_header,
            "x-ditto-pre-authenticated": f"nginx:{self.auth[0]}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        body = json.dumps(data).encode("utf-8") if data is not None else None
        req = urllib.request.Request(url, data=body, headers=headers, method=method)

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                code = resp.status
                resp_body = resp.read().decode("utf-8")
                res_data = json.loads(resp_body) if resp_body else {}
                return code, res_data
        except urllib.error.HTTPError as err:
            logger.debug("Ditto HTTP %s on %s: %s", err.code, path, err.reason)
            return err.code, {}
        except Exception as exc:
            logger.debug("Ditto connection error on %s: %s", path, exc)
            return -1, {}

    def provision_policy(self, policy_id: str = "org.optical:policy") -> bool:
        policy_payload = {
            "policyId": policy_id,
            "entries": {
                "DEFAULT": {
                    "subjects": {
                        "nginx:ditto": {"type": "pre-authenticated"},
                    },
                    "resources": {
                        "thing:/": {"grant": ["READ", "WRITE"], "revoke": []},
                        "policy:/": {"grant": ["READ", "WRITE"], "revoke": []},
                        "message:/": {"grant": ["READ", "WRITE"], "revoke": []},
                    },
                }
            },
        }
        code, _ = self._request("PUT", f"/api/2/policies/{policy_id}", policy_payload)
        return code in (200, 201, 204)

    def provision_lightpath_thing(
        self,
        thing_id: str,
        policy_id: str = "org.optical:policy",
        attributes: Optional[Dict[str, Any]] = None,
    ) -> bool:
        payload = {
            "thingId": thing_id,
            "policyId": policy_id,
            "attributes": attributes or {
                "carrier_frequency_thz": 193.4,
                "baud_rate_gbaud": 32.0,
                "modulation_format": "DP-QPSK",
                "status": "ACTIVE",
            },
            "features": {
                "telemetry": {
                    "properties": {
                        "ber": 1e-12,
                        "q_factor_db": 15.0,
                        "osnr_eff_db": 25.0,
                    }
                },
                "maintenance": {
                    "properties": {
                        "maintenance_required": False,
                        "culprit_component": None,
                        "last_remediated_timestamp": 0.0,
                    }
                },
            },
        }
        code, _ = self._request("PUT", f"/api/2/things/{thing_id}", payload)
        return code in (200, 201, 204)

    def tag_maintenance_required(
        self,
        thing_id: str,
        culprit_component: str,
        severity: str = "SOFT_FAILURE",
    ) -> bool:
        patch_payload = {
            "maintenance_required": True,
            "culprit_component": culprit_component,
            "severity": severity,
            "flagged_timestamp": time.time(),
        }
        code, _ = self._request(
            "PUT",
            f"/api/2/things/{thing_id}/features/maintenance/properties",
            patch_payload,
        )
        return code in (200, 201, 204)


class TwinSubscriber:

    def __init__(
        self,
        ditto_client: DittoClient,
        thing_id: str,
        poll_interval_s: float = 0.5,
    ) -> None:
        self.ditto_client = ditto_client
        self.thing_id = thing_id
        self.poll_interval_s = poll_interval_s
        self.last_seq = -1

    def receive_update(self, timeout_s: float = 1.0) -> Optional[Tuple[TelemetrySnapshot, float]]:
        code, data = self.ditto_client._request(
            "GET",
            f"/api/2/things/{self.thing_id}/features/telemetry/properties",
            timeout=timeout_s,
        )
        if code != 200 or not data:
            return None

        seq = data.get("sequence_id", 0)
        if seq <= self.last_seq:
            return None

        self.last_seq = seq
        now = time.time()
        t_gen = data.get("timestamp", now)
        ingest_latency = max(0.0001, now - t_gen) if t_gen > 1000000000 else 0.005

        try:
            snapshot = TelemetrySnapshot(**data)
            return snapshot, ingest_latency
        except Exception:
            return None


class WindowAssembler:

    def __init__(self, window_size: int = 10) -> None:
        self.window_size = window_size
        self.buffer: Deque[TelemetrySnapshot] = deque(maxlen=window_size)

    def append(self, snapshot: TelemetrySnapshot) -> None:
        self.buffer.append(snapshot)

    def is_full(self) -> bool:
        return len(self.buffer) == self.window_size

    def clear(self) -> None:
        self.buffer.clear()

    def build_sample_dict(
        self,
        node_names: List[str],
        sample_id: str = "online_window",
    ) -> Dict[str, Any]:
        if not self.buffer:
            raise ValueError("Window buffer is empty.")

        telemetry_sequence: List[Dict[str, Any]] = []

        snaps = list(self.buffer)
        while len(snaps) < self.window_size:
            snaps.insert(0, snaps[0])

        last_snap = snaps[-1]

        for step_idx, snap in enumerate(snaps):
            if snap.nodes_telemetry:
                nodes_data = {
                    name: snap.nodes_telemetry[name]
                    for name in node_names
                    if name in snap.nodes_telemetry
                }
                if len(nodes_data) == len(node_names):
                    telemetry_sequence.append({
                        "time_step": step_idx,
                        "nodes": nodes_data,
                    })
                    continue

            nodes_data: Dict[str, Any] = {}
            q_lin_step = max(10.0 ** (snap.q_factor_db / 20.0), 1e-2)
            base_evm_pct = min(65.0, 100.0 / q_lin_step)
            for name in node_names:
                role = "edfa_inline"
                if name.endswith("_Tx"):
                    role = "transponder_tx"
                elif name.endswith("_Booster"):
                    role = "edfa_booster"
                elif name.endswith("_Preamp"):
                    role = "edfa_preamp"
                elif name.endswith("_WSS"):
                    role = "wss_roadm"
                elif name.endswith("_Rx"):
                    role = "receiver_terminal"

                comp_info = snap.components.get(name, {})
                masked = comp_info.get("is_masked", 0.0) == 1.0

                comp_in = float(comp_info.get("input_power_dbm", -18.0))
                comp_out = float(comp_info.get("output_power_dbm", snap.rx_power_dbm))
                comp_nf = float(comp_info.get("nf_db", 5.5))
                comp_shift = float(comp_info.get("filter_shift_ghz", 0.0))

                if name.endswith("_Preamp"):
                    p_sig = comp_in
                elif name.endswith("_Rx"):
                    p_sig = float(snap.rx_power_dbm)
                else:
                    p_sig = comp_out

                p_noise = -42.5 + (comp_nf - 5.5) * 2.0 - min(0.0, comp_in + 16.0) * 0.8
                if name.endswith("_Rx") or name == node_names[-1]:
                    comp_osnr = float(snap.osnr_ase_db)
                    trx_osnr = float(snap.osnr_eff_db)
                else:
                    comp_osnr = float(snap.osnr_ase_db) - max(0.0, (comp_nf - 5.5) * 1.5) - max(0.0, (-16.0 - comp_in) * 0.6)
                    trx_osnr = comp_osnr - (0.15 * comp_shift)

                nodes_data[name] = {
                    "role": role,
                    "masked": masked,
                    "opm": {
                        "peak_power_dbm": p_sig,
                        "noise_floor_dbm": p_noise,
                        "osnr_db": comp_osnr,
                    },
                    "transponder": {
                        "osnr_db": trx_osnr,
                        "osnr_diff_db": comp_osnr - trx_osnr,
                        "q_factor_db": snap.q_factor_db,
                        "pre_fec_ber": snap.ber,
                        "evm_percent": base_evm_pct + (0.4 * comp_shift),
                    },
                    "frequency_detuning_ghz": comp_shift,
                    "output_power_dbm": p_sig,
                    "cumulative_ase_dbm": p_noise,
                }

            telemetry_sequence.append({
                "time_step": step_idx,
                "nodes": nodes_data,
            })

        event_labels = [0.0, 0.0, 0.0, 0.0]
        if last_snap.is_soft_failure:
            if last_snap.failure_type == "attenuation":
                event_labels[0] = 1.0
            elif last_snap.failure_type == "filter_drift":
                event_labels[1] = 1.0
            elif last_snap.failure_type == "pump_aging":
                event_labels[2] = 1.0
            elif last_snap.failure_type == "compound":
                event_labels[0] = 1.0
                event_labels[2] = 1.0

        return {
            "sample_id": sample_id,
            "telemetry_sequence": telemetry_sequence,
            "class_id": 1 if last_snap.is_soft_failure else 0,
            "event_labels": event_labels,
            "target_component": last_snap.culprit_component or "none",
        }

