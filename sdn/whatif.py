from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from data_generation.optical_sim import (
    FEC_THRESHOLD,
    OpticalPropagationSimulator,
    simulate_snapshot,
)
from sdn.physics_twin import compute_required_osnr_db

logger = logging.getLogger("ACSR.WhatIfSandbox")


@dataclass
class CandidatePathEvaluation:
    path_nodes: List[str]
    path_id: str
    osnr_predicted_db: float
    osnr_required_db: float
    osnr_margin_db: float
    q_factor_predicted_db: float
    ber_predicted: float
    accumulated_cd_ps_nm: float
    propagation_latency_ms: float
    is_feasible: bool
    remediation_strategy: str
    rank_score: float
    rejection_reason: Optional[str] = None


class WhatIfSandbox:

    def __init__(
        self,
        topology_graph: nx.Graph,
        twin_simulator: Optional[OpticalPropagationSimulator] = None,
        min_osnr_margin_db: float = 2.0,
        max_cd_ps_nm: float = 40000.0,
    ) -> None:
        self.topology = topology_graph
        self.simulator = twin_simulator or OpticalPropagationSimulator()
        self.min_osnr_margin_db = min_osnr_margin_db
        self.max_cd_ps_nm = max_cd_ps_nm

    def evaluate_candidates(
        self,
        primary_path: List[str],
        culprit_component: Optional[str] = None,
        k_candidates: int = 3,
    ) -> List[CandidatePathEvaluation]:
        src, dst = primary_path[0], primary_path[-1]

        shared_terminal_components = {
            f"{src}_Tx",
            f"{src}_Booster",
            f"{dst}_Preamp",
            f"{dst}_WSS",
            f"{dst}_Rx",
        }

        is_shared_element_fault = (
            culprit_component is not None
            and any(culprit_component.endswith(suffix) for suffix in shared_terminal_components)
        )

        if is_shared_element_fault:
            logger.warning(
                "Shared-Element Check: Culprit %s is a common terminal element! "
                "Triggering LOCAL_REMEDIATION instead of path rerouting.",
                culprit_component,
            )
            sim_remediated = simulate_snapshot(
                simulator=self.simulator,
                topology=self.topology,
                lightpath=primary_path,
                t_sec=0.0,
                fault_spans={},
                fault_nf_scale={},
                fault_wss_shifts={},
            )
            req_osnr = compute_required_osnr_db(target_ber=FEC_THRESHOLD)
            margin = sim_remediated["osnr_eff_db"] - req_osnr

            return [
                CandidatePathEvaluation(
                    path_nodes=list(primary_path),
                    path_id="-".join(primary_path),
                    osnr_predicted_db=sim_remediated["osnr_eff_db"],
                    osnr_required_db=req_osnr,
                    osnr_margin_db=margin,
                    q_factor_predicted_db=sim_remediated["q_factor_db"],
                    ber_predicted=sim_remediated["ber"],
                    accumulated_cd_ps_nm=sim_remediated.get("accumulated_cd_ps_nm", 0.0),
                    propagation_latency_ms=0.5,
                    is_feasible=margin >= self.min_osnr_margin_db,
                    remediation_strategy="LOCAL_REMEDIATION",
                    rank_score=100.0,
                    rejection_reason=None if margin >= self.min_osnr_margin_db else "Insufficient margin",
                )
            ]

        candidate_paths = self._find_candidate_paths(primary_path, k_candidates)
        evaluations: List[CandidatePathEvaluation] = []

        for cand_path in candidate_paths:
            eval_res = self._simulate_candidate_path(cand_path)
            evaluations.append(eval_res)

        evaluations.sort(
            key=lambda e: (e.is_feasible, e.osnr_margin_db, -e.propagation_latency_ms),
            reverse=True,
        )
        return evaluations

    def _find_candidate_paths(
        self,
        primary_path: List[str],
        k: int,
    ) -> List[List[str]]:
        src, dst = primary_path[0], primary_path[-1]

        g_copy = self.topology.copy()
        for u, v in zip(primary_path[:-1], primary_path[1:]):
            if g_copy.has_edge(u, v):
                g_copy.remove_edge(u, v)

        candidates: List[List[str]] = []
        try:
            for p in nx.shortest_simple_paths(g_copy, src, dst):
                if p != primary_path and p not in candidates:
                    candidates.append(p)
                if len(candidates) >= k:
                    break
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            pass

        if not candidates:
            try:
                for p in nx.shortest_simple_paths(self.topology, src, dst):
                    if p != primary_path and p not in candidates:
                        candidates.append(p)
                    if len(candidates) >= k:
                        break
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass

        if not candidates:
            candidates = [primary_path]

        return candidates

    def _simulate_candidate_path(self, path: List[str]) -> CandidatePathEvaluation:
        path_id = "-".join(path)

        sim_res = simulate_snapshot(
            simulator=self.simulator,
            topology=self.topology,
            lightpath=path,
            t_sec=0.0,
            fault_spans={},
            fault_nf_scale={},
            fault_wss_shifts={},
            strict_targeting=True,
        )

        osnr_eff = float(sim_res["osnr_eff_db"])
        osnr_req = compute_required_osnr_db(target_ber=FEC_THRESHOLD)
        margin = osnr_eff - osnr_req
        cd = float(sim_res.get("accumulated_cd_ps_nm", 0.0))

        total_dist_km = 0.0
        for u, v in zip(path[:-1], path[1:]):
            edge_data = self.topology.get_edge_data(u, v, default={})
            dist = edge_data.get("length_km", 80.0)
            total_dist_km += dist
        latency_ms = total_dist_km * 0.005

        is_feasible = True
        reason = None

        if margin < self.min_osnr_margin_db:
            is_feasible = False
            reason = f"OSNR margin {margin:.2f} dB < required {self.min_osnr_margin_db:.1f} dB"
        elif abs(cd) > self.max_cd_ps_nm:
            is_feasible = False
            reason = f"Accumulated CD {cd:.1f} ps/nm exceeds tolerance {self.max_cd_ps_nm:.1f} ps/nm"

        rank_score = (margin * 10.0) - (latency_ms * 2.0) if is_feasible else -100.0

        return CandidatePathEvaluation(
            path_nodes=path,
            path_id=path_id,
            osnr_predicted_db=osnr_eff,
            osnr_required_db=osnr_req,
            osnr_margin_db=margin,
            q_factor_predicted_db=float(sim_res["q_factor_db"]),
            ber_predicted=float(sim_res["ber"]),
            accumulated_cd_ps_nm=cd,
            propagation_latency_ms=latency_ms,
            is_feasible=is_feasible,
            remediation_strategy="REROUTE",
            rank_score=rank_score,
            rejection_reason=reason,
        )

