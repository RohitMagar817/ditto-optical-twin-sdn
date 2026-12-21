from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

try:
    from data_generation.optical_sim import (
        FAILURE_CLASSES,
        OpticalPropagationSimulator,
    )
except ImportError:
    sys.path.append(os.path.abspath(os.path.dirname(__file__)))
    from optical_sim import (
        FAILURE_CLASSES,
        OpticalPropagationSimulator,
    )

EARTH_RADIUS_KM: float = 6371.0
CABLE_ROUTING_FACTOR: float = 1.2


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1_r, lon1_r, lat2_r, lon2_r = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2.0) ** 2
    c = 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, a))))
    return EARTH_RADIUS_KM * c


def _extract_node_coordinates(node_data: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    norm_dict = {str(k).lower(): v for k, v in node_data.items()}
    lat_keys = ["latitude", "lat", "y"]
    lon_keys = ["longitude", "long", "lon", "x"]

    lat_val = next((norm_dict[k] for k in lat_keys if k in norm_dict), None)
    lon_val = next((norm_dict[k] for k in lon_keys if k in norm_dict), None)

    if lat_val is not None and lon_val is not None:
        try:
            return float(lat_val), float(lon_val)
        except (ValueError, TypeError):
            pass
    return None


def load_topology_zoo_graph(graphml_path: str) -> nx.Graph:
    g_raw = nx.read_graphml(graphml_path)
    G = nx.Graph()
    G.add_nodes_from(g_raw.nodes(data=True))
    for u, v, data in g_raw.edges(data=True):
        if not G.has_edge(u, v):
            G.add_edge(u, v, **data)

    coords = {}
    for node, data in G.nodes(data=True):
        pos = _extract_node_coordinates(data)
        if pos is not None:
            coords[node] = pos
            G.nodes[node]["latitude"] = pos[0]
            G.nodes[node]["longitude"] = pos[1]

    for u, v, data in G.edges(data=True):
        if u in coords and v in coords:
            d_hav = haversine_distance(coords[u][0], coords[u][1], coords[v][0], coords[v][1])
            length_km = max(40.0, d_hav * CABLE_ROUTING_FACTOR)
        else:
            length_km = 80.0

        data["length_km"] = round(length_km, 2)
        data["weight"] = length_km

    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()

    return G


def find_primary_and_backup_paths(
    G: nx.Graph, source: str, target: str, weight: str = "length_km"
) -> Tuple[Optional[List[str]], Optional[List[str]]]:
    if source not in G or target not in G or source == target:
        return None, None

    try:
        primary = nx.shortest_path(G, source, target, weight=weight)
        if len(primary) < 2:
            return None, None

        H = G.copy()
        primary_edges = list(zip(primary[:-1], primary[1:]))
        H.remove_edges_from(primary_edges)

        if nx.has_path(H, source, target):
            backup = nx.shortest_path(H, source, target, weight=weight)
            return primary, backup

        gen = nx.shortest_simple_paths(G, source, target, weight=weight)
        p0 = next(gen, None)
        p1 = next(gen, None)
        if p0 and p1:
            return p0, p1

        return primary, primary

    except (nx.NetworkXNoPath, nx.NodeNotFound, StopIteration):
        return None, None


def sample_task_parameters(rng: np.random.Generator) -> Dict[str, Any]:
    return {
        "fiber_alpha_db_km": float(np.round(rng.uniform(0.18, 0.25), 4)),
        "fiber_dispersion_ps_nm_km": float(np.round(rng.uniform(15.5, 18.0), 3)),
        "fiber_pmd_coefficient": float(np.round(rng.uniform(0.05, 0.15), 4)),
        "edfa_noise_figure_db": float(np.round(rng.uniform(5.0, 7.0), 2)),
        "edfa_psat_dbm": float(np.round(rng.uniform(19.0, 23.0), 2)),
        "transponder_snr_b2b_db": float(np.round(rng.uniform(17.0, 19.5), 2)),
        "active_channels": int(rng.integers(10, 81)),
    }


def sample_failure_config(
    class_id: int,
    path_nodes: List[str],
    link_lengths: List[float],
    rng: np.random.Generator,
    enable_remediation: bool = False,
) -> Dict[str, Any]:
    t_fault = 0 if float(rng.random()) < 0.50 else int(rng.integers(2, 5))
    t_remediation = (t_fault + 2) if (enable_remediation and class_id > 0) else None

    def get_link_for_span(idx: int) -> List[str]:
        accumulated = 0
        for hop_idx, (u, v) in enumerate(zip(path_nodes[:-1], path_nodes[1:])):
            n_sp = max(1, math.ceil(link_lengths[hop_idx] / 80.0))
            if accumulated <= idx < accumulated + n_sp:
                return [str(u), str(v)]
            accumulated += n_sp
        return [str(path_nodes[-2]), str(path_nodes[-1])] if len(path_nodes) >= 2 else []

    if class_id == 0:
        return {
            "class_id": 0,
            "failure_type": "nominal",
            "t_fault": t_fault,
            "target_component": "none",
            "faulty_node": "none",
            "faulty_edge": [],
            "severity_value": 0.0,
            "unit": "none",
            "t_remediation": None,
        }

    elif class_id == 1:
        n_spans_total = sum(max(1, math.ceil(l / 80.0)) for l in link_lengths)
        span_idx = int(rng.integers(0, n_spans_total))
        edge = get_link_for_span(span_idx)
        severity = float(np.round(rng.choice([3.0, 5.0, 7.0, 11.0]), 2))
        return {
            "class_id": 1,
            "failure_type": "fiber_span_attenuation",
            "t_fault": t_fault,
            "target_component": f"span_{span_idx}",
            "faulty_node": edge[1] if len(edge) >= 2 else (path_nodes[0] if path_nodes else "none"),
            "faulty_edge": edge,
            "span_index": span_idx,
            "severity_value": severity,
            "unit": "dB",
            "t_remediation": t_remediation,
        }

    elif class_id == 2:
        severity = float(np.round(rng.choice([6.25, 12.50, rng.uniform(4.0, 12.0)]), 2))
        wss_candidate_nodes = path_nodes[1:] if len(path_nodes) > 1 else path_nodes
        chosen_node = str(rng.choice(wss_candidate_nodes))
        node_idx = path_nodes.index(chosen_node) if chosen_node in path_nodes else (len(path_nodes) - 1)
        wss_edge = [str(path_nodes[max(0, node_idx - 1)]), str(path_nodes[node_idx])] if len(path_nodes) >= 2 else []
        return {
            "class_id": 2,
            "failure_type": "wss_filter_detuning",
            "t_fault": t_fault,
            "target_component": f"{chosen_node}_WSS",
            "faulty_node": chosen_node,
            "faulty_edge": wss_edge,
            "severity_value": severity,
            "narrowing_ghz": severity,
            "detuning_ghz": float(np.round(severity * 0.25, 2)),
            "unit": "GHz",
            "t_remediation": t_remediation,
        }

    elif class_id == 3:
        severity = float(np.round(rng.uniform(2.0, 6.0), 2))
        candidates = []
        if len(path_nodes) > 2:
            for tn in path_nodes[1:-1]:
                candidates.extend([(f"{tn}_Preamp", tn), (f"{tn}_Booster", tn)])
        n_spans_total = sum(max(1, math.ceil(l / 80.0)) for l in link_lengths)
        if n_spans_total > 1:
            for s_idx in range(n_spans_total - 1):
                edfa_edge = get_link_for_span(s_idx)
                candidates.append((f"edfa_{s_idx}", edfa_edge[1] if len(edfa_edge) >= 2 else path_nodes[0]))
        candidates.append((f"{path_nodes[0]}_Booster", path_nodes[0]))

        target_comp, culprit_node = candidates[int(rng.integers(0, len(candidates)))]
        first_edge = [str(path_nodes[0]), str(path_nodes[1])] if len(path_nodes) >= 2 else []

        return {
            "class_id": 3,
            "failure_type": "edfa_pump_degradation",
            "t_fault": t_fault,
            "target_component": target_comp,
            "faulty_node": culprit_node,
            "faulty_edge": first_edge,
            "severity_value": severity,
            "unit": "dB",
            "t_remediation": t_remediation,
        }

    elif class_id == 4:
        alpha_sev = float(np.round(rng.uniform(5.0, 9.0), 2))
        detune_sev = float(np.round(rng.choice([6.25, 12.50, rng.uniform(5.0, 11.0)]), 2))
        n_spans_total = sum(max(1, math.ceil(l / 80.0)) for l in link_lengths)
        span_idx = int(rng.integers(0, n_spans_total))
        edge = get_link_for_span(span_idx)
        wss_candidate_nodes = path_nodes[1:] if len(path_nodes) > 1 else path_nodes
        chosen_wss_node = str(rng.choice(wss_candidate_nodes))
        return {
            "class_id": 4,
            "failure_type": "compound_multi_fault",
            "t_fault": t_fault,
            "target_component": f"span_{span_idx}",
            "wss_target_component": f"{chosen_wss_node}_WSS",
            "faulty_node": edge[1] if len(edge) >= 2 else (path_nodes[0] if path_nodes else "none"),
            "faulty_edge": edge,
            "span_index": span_idx,
            "alpha_fault": alpha_sev,
            "detuning_fault": detune_sev,
            "force_saturation": True,
            "severity_value": alpha_sev,
            "unit": "dB+GHz",
            "t_remediation": t_remediation,
        }

    raise ValueError(f"Unknown class_id: {class_id}")


def configure_telemetry_masks(
    nodes_telemetry: Dict[str, Any],
    observability_mode: str = "sparse_opm_3link",
) -> None:
    node_names = list(nodes_telemetry.keys())
    N = len(node_names)
    if N == 0:
        return

    span_indices = [
        int(nodes_telemetry[n].get("span_index", -1))
        for n in node_names
        if "span_index" in nodes_telemetry[n]
    ]
    total_spans = (max(span_indices) + 1) if span_indices else 1

    rx_start_idx = max(0, N - 3)
    for idx, name in enumerate(node_names):
        n_data = nodes_telemetry[name]
        role = n_data.get("role", "")
        span_idx = n_data.get("span_index", -1)
        is_sparse_tap = False
        if idx < rx_start_idx and total_spans > 3 and role in ("edfa_preamp", "edfa_inline"):
            if isinstance(span_idx, int) and span_idx >= 2 and ((span_idx + 1) % 3 == 0):
                is_sparse_tap = True
        n_data["sparse_opm_tap"] = is_sparse_tap

        if observability_mode in ("full_monitoring", "full", "unmasked_inline"):
            n_data["masked"] = False
        elif observability_mode == "receiver_only":
            n_data["masked"] = False if (idx == 0 or idx >= rx_start_idx) else True
        else:
            n_data["masked"] = False if (idx == 0 or idx >= rx_start_idx or is_sparse_tap) else True


def generate_task_worker(worker_args: Tuple[Any, ...]) -> int:
    if len(worker_args) >= 9:
        topology_path, shard_out_path, split, num_tasks, samples_per_task, base_seed, worker_idx, device, observability_mode = worker_args[:9]
    else:
        topology_path, shard_out_path, split, num_tasks, samples_per_task, base_seed, worker_idx, device = worker_args[:8]
        observability_mode = "sparse_opm_3link"

    rng = np.random.default_rng(base_seed + (worker_idx * 10007))
    py_rng = random.Random(base_seed + (worker_idx * 10007))
    simulator = OpticalPropagationSimulator(seed=int(rng.integers(0, 1_000_000)))

    G = load_topology_zoo_graph(topology_path)
    nodes_list = list(G.nodes())
    if len(nodes_list) < 2:
        return 0

    topology_name = os.path.splitext(os.path.basename(topology_path))[0]
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()

    candidate_node_pairs: List[Tuple[str, str]] = []
    for _ in range(min(500, n_nodes * (n_nodes - 1))):
        u, v = rng.choice(nodes_list, size=2, replace=False)
        candidate_node_pairs.append((str(u), str(v)))

    os.makedirs(os.path.dirname(shard_out_path), exist_ok=True)

    NUM_CLASSES = 5
    samples_per_class = max(1, samples_per_task // NUM_CLASSES)

    with open(shard_out_path, "w", encoding="utf-8", buffering=1 << 20) as f_out:
        for task_idx in range(num_tasks):
            task_id = f"task_{topology_name.lower()}_w{worker_idx:02d}_{task_idx:04d}"
            task_params = sample_task_parameters(rng)

            samples: List[Dict[str, Any]] = []
            sample_seq = 0

            class_order = []
            for cid in range(NUM_CLASSES):
                class_order.extend([cid] * samples_per_class)
            rng.shuffle(class_order)

            chain_profile = "topology_zoo"
            primary_path = None
            backup_path = None
            p_lengths: List[float] = []
            b_lengths: List[float] = []

            for _ in range(50):
                u, v = candidate_node_pairs[int(rng.integers(0, len(candidate_node_pairs)))]
                p_path, b_path = find_primary_and_backup_paths(G, u, v)
                if p_path and len(p_path) >= 2:
                    p_len = sum(
                        G[p_path[i]][p_path[i + 1]].get("length_km", 80.0)
                        for i in range(len(p_path) - 1)
                    )
                    if p_len <= 1200.0:
                        primary_path = p_path
                        backup_path = b_path if b_path else p_path
                        break

            if not primary_path:
                edges = list(G.edges())
                rng.shuffle(edges)
                for edge in edges:
                    p_path, b_path = find_primary_and_backup_paths(G, edge[0], edge[1])
                    if p_path and len(p_path) >= 2:
                        primary_path = p_path
                        backup_path = b_path if b_path else p_path
                        break

            if not primary_path:
                first_edge = list(G.edges())[0]
                primary_path = [first_edge[0], first_edge[1]]
                backup_path = [first_edge[0], first_edge[1]]

            p_lengths = [
                G[primary_path[i]][primary_path[i + 1]].get("length_km", 80.0)
                for i in range(len(primary_path) - 1)
            ]
            b_lengths = [
                G[backup_path[i]][backup_path[i + 1]].get("length_km", 80.0)
                for i in range(len(backup_path) - 1)
            ]

            for cid in class_order:
                enable_remediation = False
                failure_cfg = sample_failure_config(
                    cid, primary_path, p_lengths, rng, enable_remediation=enable_remediation
                )

                sample_result = simulator.simulate_lightpath(
                    path_nodes=primary_path,
                    link_lengths_km=p_lengths,
                    failure_config=failure_cfg,
                    task_params=task_params,
                    temporal_window_t=10,
                    backup_path_nodes=backup_path,
                    backup_link_lengths_km=b_lengths,
                )

                for step_data in sample_result["telemetry_sequence"]:
                    configure_telemetry_masks(step_data["nodes"], observability_mode=observability_mode)

                sample_dict = {
                    "sample_id": f"s_{sample_seq:03d}",
                    "class_id": sample_result["class_id"],
                    "failure_type": sample_result["failure_type"],
                    "event_labels": sample_result["event_labels"],
                    "temporal_window_t": sample_result["temporal_window_t"],
                    "ground_truth": sample_result["ground_truth"],
                    "telemetry_sequence": sample_result["telemetry_sequence"],
                }
                samples.append(sample_dict)
                sample_seq += 1

            task_dict = {
                "task_id": task_id,
                "topology_name": topology_name,
                "chain_profile": chain_profile,
                "graph_nodes": n_nodes,
                "graph_edges": n_edges,
                "split": split,
                "observability_mode": observability_mode,
                "task_params": task_params,
                "samples": samples,
            }

            f_out.write(json.dumps(task_dict, separators=(",", ":")) + "\n")

    return num_tasks


def main():
    parser = argparse.ArgumentParser(
        description="Physics-informed, Topology Zoo-driven MAML dataset generator for optical networks."
    )
    parser.add_argument("--mode", choices=["train", "val", "test"], default="train", help="Dataset split")
    parser.add_argument("--tasks", type=int, default=1000, help="Total MAML tasks to generate (default: 1000)")
    parser.add_argument("--samples", type=int, default=100, help="Samples per task (default: 100 = 20/condition x 5 conditions)")
    parser.add_argument("--workers", type=int, default=14, help="CPU worker processes (default: 14)")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="Acceleration device (default: cuda)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (defaults to 100 for train, 200 for val, 42 for test)")
    parser.add_argument("--topologies_dir", type=str, default="data/topology_zoo", help="Path to GraphML topologies")
    parser.add_argument("--output_dir", type=str, default="data/generated_tasks", help="Output directory")
    parser.add_argument(
        "--observability_mode",
        type=str,
        default="sparse_opm_3link",
        choices=["sparse_opm_3link", "receiver_only", "full_monitoring"],
        help="Default telemetry mask annotations (full raw physics are always exported for ablation)",
    )

    args = parser.parse_args()

    mode_seeds = {"train": 100, "val": 200, "test": 42}
    actual_seed = args.seed if args.seed is not None else mode_seeds.get(args.mode, 100)

    all_topology_files = sorted(glob.glob(os.path.join(args.topologies_dir, "*.graphml")))
    if not all_topology_files:
        print(f"Error: No .graphml topology files found in '{args.topologies_dir}'.")
        sys.exit(1)

    test_topology_names = ["Geant2012.graphml", "Surfnet.graphml"]
    val_topology_names = ["Abilene.graphml", "Nsfnet.graphml"]
    train_topology_names = ["Colt.graphml", "Dfn.graphml", "Garr201201.graphml"]

    if args.mode == "test":
        topology_files = [f for f in all_topology_files if os.path.basename(f) in test_topology_names]
    elif args.mode == "val":
        topology_files = [f for f in all_topology_files if os.path.basename(f) in val_topology_names]
    else:
        topology_files = [f for f in all_topology_files if os.path.basename(f) in train_topology_names]

    if not topology_files:
        raise RuntimeError(
            f"No matching disjoint topologies found for mode '{args.mode}' in {args.topologies_dir}. "
            "Refusing to fall back to all graphs (would cause train/val/test topology leakage)."
        )

    print(
        f"Generating {args.tasks} {args.mode} tasks "
        f"({args.samples} samples/task, seed={actual_seed}, workers={args.workers}, "
        f"topologies={len(topology_files)})"
    )

    out_split_dir = os.path.join(args.output_dir, args.mode)
    shards_dir = os.path.join(out_split_dir, "shards")
    os.makedirs(shards_dir, exist_ok=True)

    n_workers = min(args.workers, args.tasks)
    tasks_per_worker = math.ceil(args.tasks / n_workers)

    worker_payloads = []
    for w_idx in range(n_workers):
        topo_path = topology_files[w_idx % len(topology_files)]
        shard_path = os.path.join(shards_dir, f"shard_{w_idx:02d}.jsonl")
        n_tasks_w = min(tasks_per_worker, args.tasks - (w_idx * tasks_per_worker))
        if n_tasks_w <= 0:
            break
        worker_payloads.append((
            topo_path,
            shard_path,
            args.mode,
            n_tasks_w,
            args.samples,
            actual_seed,
            w_idx,
            args.device,
            args.observability_mode,
        ))

    print(f"Launching {len(worker_payloads)} parallel workers...")
    with Pool(processes=len(worker_payloads)) as pool:
        counts = pool.map(generate_task_worker, worker_payloads)

    total_generated = sum(counts)
    print(f"Workers finished. Generated {total_generated} tasks across {len(worker_payloads)} shards.")

    master_file = os.path.join(out_split_dir, f"optical_maml_{args.mode}.jsonl")
    print(f"Merging shards into '{master_file}'...")
    with open(master_file, "w", encoding="utf-8") as f_master:
        for payload in worker_payloads:
            shard_path = payload[1]
            if os.path.exists(shard_path):
                with open(shard_path, "r", encoding="utf-8") as f_shard:
                    for line in f_shard:
                        f_master.write(line)

    alias_file = os.path.join(out_split_dir, f"tasks_{args.mode}.jsonl")
    parent_alias_file = os.path.join(args.output_dir, f"tasks_{args.mode}.jsonl")
    try:
        if os.path.islink(alias_file) or os.path.exists(alias_file):
            os.remove(alias_file)
        os.symlink(os.path.basename(master_file), alias_file)
    except OSError:
        pass

    try:
        if os.path.islink(parent_alias_file) or os.path.exists(parent_alias_file):
            os.remove(parent_alias_file)
        rel_target = os.path.join(args.mode, os.path.basename(master_file))
        os.symlink(rel_target, parent_alias_file)
    except OSError:
        pass

    file_size_mb = os.path.getsize(master_file) / (1024 * 1024)
    print(f"Generation Complete! File: {master_file} (alias: {alias_file}, {file_size_mb:.2f} MB, {total_generated} tasks)")


if __name__ == "__main__":
    main()
