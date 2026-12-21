from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_generation.optical_sim import (
    FEC_THRESHOLD,
    OpticalPropagationSimulator,
)
from sdn import (
    ACSRMetricsTracker,
    ACSROrchestrator,
    DiagnosticEngine,
    DittoClient,
    FailureProgressionProfile,
    HTTPPublisher,
    MQTTPublisher,
    NICTReplaySource,
    ObservableFilter,
    SDNController,
    SimulatedPlantSource,
    WhatIfSandbox,
    WindowAssembler,
    get_nominal_twin_parameters,
    sample_plant_parameters,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
)
logger = logging.getLogger("eval_sdn")


def create_demo_topology(topology_name: str = "diamond_3hop") -> Tuple[nx.Graph, List[str], List[str]]:
    g = nx.Graph()
    if topology_name == "continental_6hop":
        primary_path = ["NodeA", "NodeB", "NodeC", "NodeD", "NodeE", "NodeF", "NodeG"]
        span_lens = [75.0, 80.0, 70.0, 75.0, 80.0, 70.0]
        for (u, v), L in zip(zip(primary_path[:-1], primary_path[1:]), span_lens):
            g.add_edge(u, v, length_km=L, alpha_db_per_km=0.2)
        backup_path = ["NodeA", "NodeH", "NodeI", "NodeG"]
        for u, v in zip(backup_path[:-1], backup_path[1:]):
            g.add_edge(u, v, length_km=80.0, alpha_db_per_km=0.2)
        return g, primary_path, backup_path

    g.add_edge("NodeA", "NodeB", length_km=80.0, alpha_db_per_km=0.2)
    g.add_edge("NodeB", "NodeC", length_km=80.0, alpha_db_per_km=0.2)
    g.add_edge("NodeC", "NodeD", length_km=80.0, alpha_db_per_km=0.2)
    g.add_edge("NodeA", "NodeE", length_km=100.0, alpha_db_per_km=0.2)
    g.add_edge("NodeE", "NodeD", length_km=100.0, alpha_db_per_km=0.2)

    primary_path = ["NodeA", "NodeB", "NodeC", "NodeD"]
    backup_path = ["NodeA", "NodeE", "NodeD"]
    return g, primary_path, backup_path


def run_demo_mode(
    weights_path: str,
    device: str,
    transport: str,
    broker_host: str,
    broker_port: int,
    ditto_url: str,
    paced: bool,
    output_report: str,
    telemetry_mask_mode: str = "sparse_opm_3link",
    localization_source: str = "gnn",
    mc_dropout_p: float = 0.1,
    mc_samples: int = 20,
    gate_mode: str = "conjunctive",
) -> Dict[str, Any]:
    logger.info("MODE: DEMO (ACSR LIVE SDN & DIGITAL TWIN CLOSED LOOP)")

    topo, primary_path, backup_path = create_demo_topology()

    profile = FailureProgressionProfile(
        failure_type="attenuation",
        culprit_component="NodeB_NodeC",
        onset_time_s=20.0,
        rate_per_sec=0.45,
        max_severity=16.0,
        curve="linear",
    )

    plant_source = SimulatedPlantSource(
        topology_graph=topo,
        primary_path=primary_path,
        failure_profile=profile,
        seed=101,
    )

    mqtt_pub: Optional[MQTTPublisher] = None
    http_pub: Optional[HTTPPublisher] = None
    ditto_client: Optional[DittoClient] = None

    if transport == "mqtt":
        mqtt_pub = MQTTPublisher(broker_host=broker_host, broker_port=broker_port)
        ditto_client = DittoClient(endpoint=ditto_url)
    elif transport == "http":
        http_pub = HTTPPublisher(ditto_url=ditto_url)
        ditto_client = DittoClient(endpoint=ditto_url)

    if ditto_client is not None:
        ditto_client.provision_policy()
        ditto_client.provision_lightpath_thing(
            thing_id=f"org.optical:lightpath-{'-'.join(primary_path)}"
        )

    diagnostics = DiagnosticEngine(
        weights_path=weights_path,
        device=device,
        debounce_m_of_n=(3, 5),
        telemetry_mask_mode=telemetry_mask_mode,
        localization_source=localization_source,
        mc_dropout_p=mc_dropout_p,
        mc_samples=mc_samples,
        gate_mode=gate_mode,
    )

    sandbox = WhatIfSandbox(
        topology_graph=topo,
        min_osnr_margin_db=2.0,
    )

    controller = SDNController(
        ditto_client=ditto_client,
        plant_source=plant_source,
    )

    tracker = ACSRMetricsTracker()

    orchestrator = ACSROrchestrator(
        topology_graph=topo,
        primary_path=primary_path,
        diagnostics=diagnostics,
        sandbox=sandbox,
        controller=controller,
        plant_source=plant_source,
        mqtt_publisher=mqtt_pub,
        http_publisher=http_pub,
        metrics_tracker=tracker,
        paced=paced,
    )

    run_res = orchestrator.run_simulation(duration_s=75, scenario_id="demo_single_span_fault")

    tracker.save_json(output_report)
    logger.info("Demo results saved to %s", output_report)
    return run_res.to_dict()


def run_monte_carlo_mode(
    weights_path: str,
    device: str,
    num_runs: int,
    output_report: str,
    telemetry_mask_mode: str = "sparse_opm_3link",
    localization_source: str = "gnn",
    mc_dropout_p: float = 0.1,
    mc_samples: int = 20,
    transport: str = "mock",
    broker_host: str = "localhost",
    broker_port: int = 1883,
    ditto_url: str = "http://localhost:8080",
    topology_name: str = "diamond_3hop",
    gate_mode: str = "conjunctive",
    fault_free: bool = False,
) -> Dict[str, Any]:
    logger.info("MODE: MONTE CARLO (%d RUNS | TOPOLOGY=%s)", num_runs, topology_name)

    tracker = ACSRMetricsTracker()
    rng = np.random.default_rng(2026)

    topo, primary_path, _ = create_demo_topology(topology_name)
    failure_types = ["attenuation", "pump_aging", "filter_drift"]
    span_culprits = [f"{u}_{v}" for u, v in zip(primary_path[:-1], primary_path[1:])]
    edfa_culprits = [f"{n}_Preamp" for n in primary_path[1:]]
    wss_culprits = [f"{n}_WSS" for n in primary_path[1:]]

    diagnostics = DiagnosticEngine(
        weights_path=weights_path,
        device=device,
        debounce_m_of_n=(3, 5),
        telemetry_mask_mode=telemetry_mask_mode,
        localization_source=localization_source,
        mc_dropout_p=mc_dropout_p,
        mc_samples=mc_samples,
        gate_mode=gate_mode,
    )

    sandbox = WhatIfSandbox(topology_graph=topo, min_osnr_margin_db=2.0)

    mqtt_pub: Optional[MQTTPublisher] = None
    http_pub: Optional[HTTPPublisher] = None
    ditto_client: Optional[DittoClient] = None
    if transport == "mqtt":
        mqtt_pub = MQTTPublisher(broker_host=broker_host, broker_port=broker_port)
        ditto_client = DittoClient(endpoint=ditto_url)
    elif transport == "http":
        http_pub = HTTPPublisher(ditto_url=ditto_url)
        ditto_client = DittoClient(endpoint=ditto_url)
    if ditto_client is not None:
        ditto_client.provision_policy()
        ditto_client.provision_lightpath_thing(
            thing_id=f"org.optical:lightpath-{'-'.join(primary_path)}"
        )

    cal_sim = OpticalPropagationSimulator(seed=777)
    cal_spans_km = [float(topo[u][v].get("length_km", 80.0)) for u, v in zip(primary_path[:-1], primary_path[1:])]
    cal_samples: List[Dict[str, Any]] = []
    cal_configs: List[Dict[str, Any]] = [
        {"class_id": 0, "failure_type": "nominal", "t_fault": 10, "severity_value": 0.0},
    ]
    for s_i in range(len(cal_spans_km)):
        cal_configs.append({"class_id": 1, "failure_type": "span_attenuation", "t_fault": 3, "span_index": s_i, "target_component": f"span_{s_i}", "severity_value": 5.0})
    for n_dst in primary_path[1:]:
        cal_configs.append({"class_id": 2, "failure_type": "wss_narrowing", "t_fault": 3, "target_component": f"{n_dst}_WSS", "severity_value": 10.0, "detuning_ghz": 3.0, "narrowing_ghz": 10.0})
    for n_dst in primary_path[1:]:
        cal_configs.append({"class_id": 3, "failure_type": "edfa_degradation", "t_fault": 3, "target_component": f"{n_dst}_Preamp", "severity_value": 5.0})
    for f_cfg in cal_configs:
        cal_samples.append(
            cal_sim.simulate_lightpath(
                path_nodes=primary_path,
                link_lengths_km=cal_spans_km,
                failure_config=f_cfg,
                temporal_window_t=10,
            )
        )
    diagnostics.calibrate_twin_few_shot(cal_samples)

    for run_idx in range(num_runs):
        if fault_free:
            f_type = "nominal"
            profile = None
        else:
            f_type = str(rng.choice(failure_types))
            if f_type == "attenuation":
                culprit = str(rng.choice(span_culprits))
                max_sev = float(rng.uniform(13.0, 18.0))
            elif f_type == "pump_aging":
                culprit = str(rng.choice(edfa_culprits))
                max_sev = float(rng.uniform(13.0, 18.0))
            else:
                culprit = str(rng.choice(wss_culprits))
                max_sev = float(rng.uniform(16.0, 24.0))
            onset = float(rng.uniform(15.0, 28.0))
            rate = float(rng.uniform(0.35, 0.70))

            profile = FailureProgressionProfile(
                failure_type=f_type,
                culprit_component=culprit,
                onset_time_s=onset,
                rate_per_sec=rate,
                max_severity=max_sev,
                curve="linear",
            )

        plant_source = SimulatedPlantSource(
            topology_graph=topo,
            primary_path=primary_path,
            failure_profile=profile,
            seed=run_idx + 1000,
        )

        controller = SDNController(
            ditto_client=ditto_client,
            plant_source=plant_source,
        )

        orchestrator = ACSROrchestrator(
            topology_graph=topo,
            primary_path=primary_path,
            diagnostics=diagnostics,
            sandbox=sandbox,
            controller=controller,
            plant_source=plant_source,
            mqtt_publisher=mqtt_pub,
            http_publisher=http_pub,
            metrics_tracker=tracker,
            paced=False,
        )

        orchestrator.run_simulation(
            duration_s=80,
            scenario_id=f"mc_run_{run_idx+1:03d}_{f_type}",
        )

    summary = tracker.compute_summary()
    tracker.save_json(output_report)
    logger.info("Monte Carlo evaluation completed. Summary:")
    logger.info(json.dumps(summary, indent=2))
    return summary


def run_nict_replay_mode(
    weights_path: str,
    device: str,
    nict_root: str,
    output_report: str,
    telemetry_mask_mode: str = "sparse_opm_3link",
    localization_source: str = "gnn",
    mc_dropout_p: float = 0.1,
    mc_samples: int = 20,
    gate_mode: str = "conjunctive",
) -> Dict[str, Any]:
    logger.info("MODE: NICT TESTBED TRACE REPLAY (%s)", nict_root)
    if not nict_root or not os.path.isdir(nict_root):
        logger.warning("NICT dataset directory '%s' not found (third-party dataset). Skipping replay.", nict_root)
        return {}

    replay_source = NICTReplaySource(
        nict_root=nict_root,
        experiment_id="A1/888/ATT_7dB_G2",
        stride_s=1,
    )

    topo, primary_path, _ = create_demo_topology()
    diagnostics = DiagnosticEngine(
        weights_path=weights_path,
        device=device,
        debounce_m_of_n=(3, 5),
        telemetry_mask_mode=telemetry_mask_mode,
        localization_source=localization_source,
        mc_dropout_p=mc_dropout_p,
        mc_samples=mc_samples,
        gate_mode=gate_mode,
    )
    sandbox = WhatIfSandbox(topology_graph=topo)
    window_assembler = WindowAssembler(window_size=10)
    tracker = ACSRMetricsTracker()

    alarm_t: Optional[float] = None
    node_names = ["Node1_Tx", "Node1_Booster", "Node1_Node2_ILA_0", "Node2_Preamp", "Node2_WSS", "Node2_Rx"]

    step = 0
    while replay_source.has_next() and step < 600:
        step += 1
        snap = replay_source.generate_tick()
        filtered = ObservableFilter.filter_snapshot(snap)
        window_assembler.append(filtered)

        if len(window_assembler.buffer) >= 5:
            res = diagnostics.infer_window(window_assembler, node_names)
            if res.alarm_debounced and alarm_t is None:
                alarm_t = snap.timestamp
                logger.info(
                    "[%03ds] NICT Replay Early Warning Triggered! Type=%s, Culprit=%s, BER=%.2e",
                    snap.timestamp,
                    res.failure_type,
                    res.culprit_component,
                    res.current_ber,
                )
                break

    report = {
        "dataset_root": nict_root,
        "experiment": "A1/888/ATT_7dB_G2",
        "alarm_triggered": alarm_t is not None,
        "alarm_timestamp_s": alarm_t,
    }
    rep_dir = os.path.dirname(output_report)
    if rep_dir:
        os.makedirs(rep_dir, exist_ok=True)
    with open(output_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("NICT replay report saved to %s", output_report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ACSR Live SDN & Closed-Loop Digital Twin.")
    parser.add_argument("--mode", type=str, choices=["demo", "montecarlo", "nict_replay", "all"], default="demo")
    parser.add_argument("--weights_path", type=str, default="data/weights/maml_best_model.pth")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--transport", type=str, choices=["mqtt", "http", "mock"], default="mqtt")
    parser.add_argument("--broker_host", type=str, default="localhost")
    parser.add_argument("--broker_port", type=int, default=1883)
    parser.add_argument("--ditto_url", type=str, default="http://localhost:8080")
    parser.add_argument("--paced", action="store_true", help="Pace at real-world 1 Hz ticks")
    parser.add_argument("--num_runs", type=int, default=50, help="Number of Monte Carlo iterations")
    _default_nict = os.environ.get(
        "NICT_DIR",
        "data/NICT_dataset_organized" if os.path.isdir("data/NICT_dataset_organized") else os.path.expanduser("~/Documents/NICT_dataset_organized"),
    )
    parser.add_argument("--nict_root", type=str, default=_default_nict)
    parser.add_argument("--output_report", type=str, default="data/sdn_closed_loop_report.json")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to store evaluation reports (overrides output_report path)")
    parser.add_argument("--telemetry_mask_mode", type=str, default="sparse_opm_3link", choices=["receiver_only", "sparse_opm_3link", "sparse_opm_2link", "full"], help="Observability mode for diagnostic engine")
    parser.add_argument("--localization_source", type=str, default="gnn", choices=["gnn", "hybrid", "rules"], help="Culprit localization source: pure GNN, hybrid (GNN + observable preamp input_power_dbm), or power-drop rules baseline")
    parser.add_argument("--mc_dropout_p", type=float, default=0.1, help="Dropout probability for MC-Dropout epistemic uncertainty (default: 0.1)")
    parser.add_argument("--mc_samples", type=int, default=20, help="Number of stochastic MC-Dropout forward passes (default: 20)")
    parser.add_argument("--topology", type=str, default="diamond_3hop", choices=["diamond_3hop", "continental_6hop"], help="SDN evaluation topology: 3-hop diamond or 6-hop continental path")
    parser.add_argument("--gate_mode", type=str, default="conjunctive", choices=["conjunctive", "spread", "entropy"], help="MC-Dropout confidence gate mode for ablation (default: conjunctive)")
    parser.add_argument("--fault_free", action="store_true", help="Run fault-free healthy endurance scenarios (no fault injected) to measure true false-alarm rate")
    args = parser.parse_args()

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        args.output_report = os.path.join(args.output_dir, f"sdn_closed_loop_report_{args.localization_source}.json")

    if args.mode == "all":
        demo_report = os.path.join(os.path.dirname(args.output_report), f"acsr_demo_report_{args.localization_source}.json")
        run_demo_mode(
            weights_path=args.weights_path,
            device=args.device,
            transport=args.transport,
            broker_host=args.broker_host,
            broker_port=args.broker_port,
            ditto_url=args.ditto_url,
            paced=args.paced,
            output_report=demo_report,
            telemetry_mask_mode=args.telemetry_mask_mode,
            localization_source=args.localization_source,
            mc_dropout_p=args.mc_dropout_p,
            mc_samples=args.mc_samples,
            gate_mode=args.gate_mode,
        )
        run_monte_carlo_mode(
            weights_path=args.weights_path,
            device=args.device,
            num_runs=args.num_runs,
            output_report=args.output_report,
            telemetry_mask_mode=args.telemetry_mask_mode,
            localization_source=args.localization_source,
            mc_dropout_p=args.mc_dropout_p,
            mc_samples=args.mc_samples,
            transport=args.transport,
            broker_host=args.broker_host,
            broker_port=args.broker_port,
            ditto_url=args.ditto_url,
            topology_name=args.topology,
            gate_mode=args.gate_mode,
            fault_free=args.fault_free,
        )
        if os.path.exists(args.nict_root):
            replay_report = os.path.join(os.path.dirname(args.output_report), f"acsr_nict_replay_report_{args.localization_source}.json")
            run_nict_replay_mode(
                weights_path=args.weights_path,
                device=args.device,
                nict_root=args.nict_root,
                output_report=replay_report,
                telemetry_mask_mode=args.telemetry_mask_mode,
                localization_source=args.localization_source,
                mc_dropout_p=args.mc_dropout_p,
                mc_samples=args.mc_samples,
                gate_mode=args.gate_mode,
            )
    elif args.mode == "demo":
        run_demo_mode(
            weights_path=args.weights_path,
            device=args.device,
            transport=args.transport,
            broker_host=args.broker_host,
            broker_port=args.broker_port,
            ditto_url=args.ditto_url,
            paced=args.paced,
            output_report=args.output_report,
            telemetry_mask_mode=args.telemetry_mask_mode,
            localization_source=args.localization_source,
            mc_dropout_p=args.mc_dropout_p,
            mc_samples=args.mc_samples,
            gate_mode=args.gate_mode,
        )
    elif args.mode == "montecarlo":
        run_monte_carlo_mode(
            weights_path=args.weights_path,
            device=args.device,
            num_runs=args.num_runs,
            output_report=args.output_report,
            telemetry_mask_mode=args.telemetry_mask_mode,
            localization_source=args.localization_source,
            mc_dropout_p=args.mc_dropout_p,
            mc_samples=args.mc_samples,
            transport=args.transport,
            broker_host=args.broker_host,
            broker_port=args.broker_port,
            ditto_url=args.ditto_url,
            topology_name=args.topology,
            gate_mode=args.gate_mode,
            fault_free=args.fault_free,
        )
    elif args.mode == "nict_replay":
        run_nict_replay_mode(
            weights_path=args.weights_path,
            device=args.device,
            nict_root=args.nict_root,
            output_report=args.output_report,
            telemetry_mask_mode=args.telemetry_mask_mode,
            localization_source=args.localization_source,
            mc_dropout_p=args.mc_dropout_p,
            mc_samples=args.mc_samples,
            gate_mode=args.gate_mode,
        )


if __name__ == "__main__":
    main()
