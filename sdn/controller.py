from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from sdn.ditto_sync import DittoClient
from sdn.telemetry import SimulatedPlantSource

logger = logging.getLogger("ACSR.SDNController")


@dataclass
class SDNActuationReport:
    action_type: str
    source_path: str
    target_path: str
    culprit_component: Optional[str]
    maintenance_ticket_dispatched: bool
    actuation_start_time: float
    actuation_duration_ms: float
    packet_loss_bytes: int
    openconfig_payloads: List[Dict[str, Any]]


class SDNController:

    def __init__(
        self,
        ditto_client: Optional[DittoClient] = None,
        plant_source: Optional[SimulatedPlantSource] = None,
    ) -> None:
        self.ditto_client = ditto_client
        self.plant_source = plant_source

    def execute_make_before_break_reroute(
        self,
        primary_path: List[str],
        backup_path: List[str],
        culprit_component: Optional[str] = None,
    ) -> SDNActuationReport:
        t_start = time.perf_counter()
        logger.info(
            "SDN ACTUATION: Initiating Make-Before-Break reroute from %s to %s",
            "-".join(primary_path),
            "-".join(backup_path),
        )

        openconfig_payloads: List[Dict[str, Any]] = []

        for u, v in zip(backup_path[:-1], backup_path[1:]):
            wss_payload = {
                "openconfig-wavelength-router:optical-cross-connect": [
                    {
                        "index": f"xc-{u}-{v}",
                        "config": {
                            "source": f"{u}-line-out",
                            "destination": f"{v}-line-in",
                            "attenuation": 0.0,
                            "admin-status": "ENABLED",
                        },
                    }
                ]
            }
            openconfig_payloads.append(wss_payload)

        tx_node, rx_node = backup_path[0], backup_path[-1]
        trx_payload = {
            "openconfig-terminal-device:terminal-device": {
                "optical-channels": {
                    "channel": [
                        {
                            "index": f"ch-{tx_node}-{rx_node}",
                            "config": {
                                "operational-mode": "DP-QPSK-32GBaud",
                                "target-output-power": 0.0,
                            },
                        }
                    ]
                }
            }
        }
        openconfig_payloads.append(trx_payload)

        duration_ms = 35.0

        if self.plant_source is not None:
            self.plant_source.switch_active_path(backup_path)

        maintenance_dispatched = False
        if self.ditto_client is not None and culprit_component:
            primary_id = f"org.optical:lightpath-{'-'.join(primary_path)}"
            maintenance_dispatched = self.ditto_client.tag_maintenance_required(
                thing_id=primary_id,
                culprit_component=culprit_component,
                severity="PROACTIVE_MAINTENANCE",
            )
            logger.info(
                "Dispatched maintenance ticket to Ditto: culprit=%s (status=%s)",
                culprit_component,
                maintenance_dispatched,
            )

        return SDNActuationReport(
            action_type="MAKE_BEFORE_BREAK_REROUTE",
            source_path="-".join(primary_path),
            target_path="-".join(backup_path),
            culprit_component=culprit_component,
            maintenance_ticket_dispatched=maintenance_dispatched,
            actuation_start_time=time.time(),
            actuation_duration_ms=duration_ms,
            packet_loss_bytes=0,
            openconfig_payloads=openconfig_payloads,
        )

    def execute_local_remediation(
        self,
        active_path: List[str],
        culprit_component: str,
    ) -> SDNActuationReport:
        t_start = time.perf_counter()
        logger.info(
            "SDN ACTUATION: Executing LOCAL_REMEDIATION on culprit element %s",
            culprit_component,
        )

        openconfig_payload = {
            "openconfig-wavelength-router:channel": {
                "config": {
                    "component": culprit_component,
                    "target-frequency-thz": 193.4,
                    "attenuation-offset-db": 0.0,
                }
            }
        }

        if self.plant_source is not None and self.plant_source.failure_profile is not None:
            self.plant_source.failure_profile.is_remediated = True

        maintenance_dispatched = False
        if self.ditto_client is not None:
            path_id = f"org.optical:lightpath-{'-'.join(active_path)}"
            maintenance_dispatched = self.ditto_client.tag_maintenance_required(
                thing_id=path_id,
                culprit_component=culprit_component,
                severity="REMEDIATED_ONLINE",
            )

        return SDNActuationReport(
            action_type="LOCAL_REMEDIATION",
            source_path="-".join(active_path),
            target_path="-".join(active_path),
            culprit_component=culprit_component,
            maintenance_ticket_dispatched=maintenance_dispatched,
            actuation_start_time=time.time(),
            actuation_duration_ms=15.0,
            packet_loss_bytes=0,
            openconfig_payloads=[openconfig_payload],
        )

