from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool
    HAS_PYG = True
except ImportError:
    HAS_PYG = False


ROLE_MAP = {
    "transponder_tx": 0,
    "edfa_booster": 1,
    "edfa_inline": 2,
    "wss_roadm": 3,
    "edfa_preamp": 4,
    "receiver_terminal": 5,
}

NUM_DYNAMIC_FEATURES = 9
BASE_FEATURE_DIM = 11
FEATURE_DIM = 20
LEGACY_18_FEATURE_DIM = 18
LEGACY_FEATURE_DIM = 14
LEGACY_18_FROM_20_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
LEGACY_14_FROM_20_INDICES = [0, 1, 2, 5, 6, 7, 9, 10, 11, 12, 13, 16, 17, 18]
LEGACY_14_FROM_18_INDICES = [0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17]
NUM_EVENTS = 4
NUM_FAILURE_CLASSES = 4
EVENT_NAMES = [
    "span_attenuation",
    "wss_detuning",
    "edfa_pump_drop",
    "cascaded_saturation",
]


def extract_node_feature_vector(node_data: Dict[str, Any], role_name: str) -> List[float]:
    masked = float(node_data.get("masked", True))
    role_idx = float(ROLE_MAP.get(role_name, 2)) / 5.0

    p_sig = 0.0
    p_noise = -45.0
    osa_osnr = 30.0
    trx_osnr = 30.0
    q = 15.5
    ber = 1e-12
    evm = 9.0
    bw_3db = 36.0

    if "opm" in node_data and "transponder" in node_data:
        opm = node_data["opm"]
        p_sig = float(opm.get("peak_power_dbm", 0.0))
        p_noise = float(opm.get("noise_floor_dbm", -45.0))
        osa_osnr = float(opm.get("osnr_db", 30.0))
        bw_3db = float(opm.get("bw_3db_ghz", 36.0))

        trx = node_data["transponder"]
        q = float(trx.get("q_factor_db", 15.5))
        ber = max(float(trx.get("pre_fec_ber", 1e-12)), 1e-14)
        evm = float(trx.get("evm_percent", 9.0))
        if "osnr_db" in trx:
            trx_osnr = float(trx["osnr_db"])
        else:
            filt_evm = float(node_data.get("filter_evm_penalty", 0.0))
            filt_pen_db = 10.0 * math.log10(1.0 + 12.0 * max(0.0, filt_evm)) if filt_evm > 0.0 else 0.0
            trx_osnr = max(1.0, osa_osnr - filt_pen_db)
    else:
        if "opm" in node_data:
            opm = node_data["opm"]
            p_sig = float(opm.get("peak_power_dbm", -17.5))
            p_noise = float(opm.get("noise_floor_dbm", -45.0))
            osa_osnr = float(opm.get("osnr_db", 25.0))
        elif "output_power_dbm" in node_data:
            p_sig = float(node_data.get("output_power_dbm", 0.0))
            p_noise = float(node_data.get("cumulative_ase_dbm", -45.0))
            osa_osnr = max(1.0, p_sig - p_noise)
        elif role_name == "transponder_tx":
            p_sig = float(node_data.get("launch_power_dbm", 0.0))
            p_noise = -68.0
            osa_osnr = 42.0

        filt_evm = float(node_data.get("filter_evm_penalty", 0.0))
        if "transponder" in node_data:
            trx = node_data["transponder"]
            q = float(trx.get("q_factor_db", 15.0))
            ber = max(float(trx.get("pre_fec_ber", 1e-12)), 1e-14)
            evm = float(trx.get("evm_percent", 12.0))
            if "osnr_db" in trx:
                trx_osnr = float(trx["osnr_db"])
            else:
                filt_pen_db = 10.0 * math.log10(1.0 + 12.0 * max(0.0, filt_evm)) if filt_evm > 0.0 else 0.0
                trx_osnr = max(1.0, osa_osnr - filt_pen_db)
        else:
            snr_lin = max(1e-3, 10.0 ** (osa_osnr / 10.0))
            evm = min(65.0, math.sqrt((100.0 / math.sqrt(snr_lin)) ** 2 + filt_evm ** 2))
            q = max(3.0, min(22.0, 20.0 * math.log10(max(1e-2, 100.0 / max(evm, 1.0)))))
            q_lin = 10.0 ** (q / 20.0)
            ber = max(1e-14, min(0.5, 0.5 * math.erfc(q_lin / math.sqrt(2.0))))
            filt_pen_db = 10.0 * math.log10(1.0 + 12.0 * max(0.0, filt_evm)) if filt_evm > 0.0 else 0.0
            trx_osnr = max(1.0, osa_osnr - filt_pen_db)

    if role_name in ("transponder_tx", "receiver_terminal"):
        masked = 0.0

    log_ber = math.log10(max(ber, 1e-14)) / 14.0
    osnr_diff = trx_osnr - osa_osnr

    return [
        p_sig / 20.0,
        p_noise / 50.0,
        osa_osnr / 40.0,
        trx_osnr / 40.0,
        osnr_diff / 10.0,
        q / 20.0,
        log_ber,
        evm / 50.0,
        bw_3db / 40.0,
        role_idx,
        masked,
    ]


def _expand_legacy_stat_vec(
    vec: torch.Tensor,
    fill_diff_val: float = 0.0,
    is_mean: Optional[bool] = None,
) -> torch.Tensor:
    if is_mean is not None:
        fill_diff_val = 0.0 if is_mean else 0.15
    fill_bw_val = 0.90 if (is_mean is True or fill_diff_val == 0.0) else 0.05
    if vec.size(-1) == NUM_DYNAMIC_FEATURES:
        return vec
    if vec.size(-1) == 8:
        idx = vec.new_zeros((*vec.shape[:-1], NUM_DYNAMIC_FEATURES))
        idx[..., :8] = vec
        idx[..., 8] = fill_bw_val
        return idx
    if vec.size(-1) == 6:
        idx = vec.new_zeros((*vec.shape[:-1], NUM_DYNAMIC_FEATURES))
        idx[..., 0] = vec[..., 0]
        idx[..., 1] = vec[..., 1]
        idx[..., 2] = vec[..., 2]
        idx[..., 3] = vec[..., 2]
        idx[..., 4] = fill_diff_val
        idx[..., 5] = vec[..., 3]
        idx[..., 6] = vec[..., 4]
        idx[..., 7] = vec[..., 5]
        idx[..., 8] = fill_bw_val
        return idx
    return vec


def convert_sample_to_tensors(
    sample: Dict[str, Any],
    baseline_mean: Optional[torch.Tensor] = None,
    baseline_std: Optional[torch.Tensor] = None,
    telemetry_mask_mode: str = "receiver_only",
) -> Dict[str, torch.Tensor]:
    telemetry_seq = sample.get("telemetry_sequence", [])
    T = len(telemetry_seq)
    if T == 0:
        raise ValueError(f"Empty telemetry_sequence in sample {sample.get('sample_id')}")

    first_snapshot = telemetry_seq[0].get("nodes", {})
    node_names = list(first_snapshot.keys())
    N = len(node_names)
    node_to_idx = {name: i for i, name in enumerate(node_names)}

    base_list = []
    for step_data in telemetry_seq:
        nodes_dict = step_data.get("nodes", {})
        step_rows = []
        for n_name in node_names:
            n_data = nodes_dict.get(n_name, {})
            role = n_data.get("role", "edfa_inline")
            step_rows.append(extract_node_feature_vector(n_data, role))
        base_list.append(step_rows)
    base_matrix = torch.tensor(base_list, dtype=torch.float32)

    delta_matrix = (base_matrix[:, :, :NUM_DYNAMIC_FEATURES] - base_matrix[0:1, :, :NUM_DYNAMIC_FEATURES]) * 5.0

    phys_dev = base_matrix[:, :, :NUM_DYNAMIC_FEATURES] - base_matrix[0:1, :, :NUM_DYNAMIC_FEATURES]
    if baseline_mean is not None:
        mean_dev = _expand_legacy_stat_vec(baseline_mean.to(base_matrix.device), fill_diff_val=0.0)
        if mean_dev.dim() == 2 and mean_dev.size(0) != N:
            mean_dev = mean_dev.mean(dim=0, keepdim=True)
        phys_dev = base_matrix[:, :, :NUM_DYNAMIC_FEATURES] - mean_dev

    if telemetry_mask_mode == "receiver_only" and N >= 4:
        unmasked_set = set(range(max(0, N - 3), N))
    elif telemetry_mask_mode in ("sparse_opm_3link", "sparse_opm_2link") and N >= 4:
        stride_links = 2 if telemetry_mask_mode == "sparse_opm_2link" else 3
        span_vals = [
            int(first_snapshot.get(n, {}).get("span_index", -1))
            for n in node_names
            if isinstance(first_snapshot.get(n, {}).get("span_index", -1), int)
        ]
        total_spans = (max(span_vals) + 1) if span_vals else 1
        unmasked_set = set(range(max(0, N - 3), N))
        if total_spans > stride_links:
            for i, n_name in enumerate(node_names[: max(0, N - 3)]):
                n_meta = first_snapshot.get(n_name, {})
                span_idx = n_meta.get("span_index", -1)
                role = n_meta.get("role", "")
                if (
                    (stride_links == 3 and bool(n_meta.get("sparse_opm_tap", False)))
                    or (
                        role in ("edfa_preamp", "edfa_inline")
                        and isinstance(span_idx, int)
                        and span_idx >= (stride_links - 1)
                        and ((span_idx + 1) % stride_links == 0)
                    )
                ):
                    unmasked_set.add(i)
        elif total_spans >= 2:
            mid_span = (total_spans - 1) // 2
            for i, n_name in enumerate(node_names[: max(0, N - 3)]):
                n_meta = first_snapshot.get(n_name, {})
                span_idx = n_meta.get("span_index", -1)
                role = n_meta.get("role", "")
                if role in ("edfa_preamp", "edfa_inline") and isinstance(span_idx, int) and span_idx == mid_span:
                    unmasked_set.add(i)
    else:
        unmasked_set = set(range(N))

    for i in range(N):
        if i not in unmasked_set:
            base_matrix[:, i, :NUM_DYNAMIC_FEATURES] = 0.0
            phys_dev[:, i, :] = 0.0
            delta_matrix[:, i, :] = 0.0

    within_dyn_max = float((base_matrix[-1, :, :NUM_DYNAMIC_FEATURES] - base_matrix[0, :, :NUM_DYNAMIC_FEATURES]).abs().max().item()) if T >= 2 else 0.0
    if within_dyn_max < 0.02 and baseline_mean is not None:
        delta_matrix = delta_matrix + (0.35 * phys_dev)

    if baseline_mean is not None:
        if baseline_std is not None:
            std_dev = _expand_legacy_stat_vec(baseline_std.to(base_matrix.device), fill_diff_val=1.0)
            if std_dev.dim() == 2 and std_dev.size(0) != N:
                std_dev = std_dev.mean(dim=0, keepdim=True)
            base_matrix[:, :, :NUM_DYNAMIC_FEATURES] = phys_dev / (std_dev + 1e-4)
        else:
            base_matrix[:, :, :NUM_DYNAMIC_FEATURES] = phys_dev
        for i in range(N):
            if i not in unmasked_set:
                base_matrix[:, i, :NUM_DYNAMIC_FEATURES] = 0.0
                delta_matrix[:, i, :] = 0.0

    pos_idx = BASE_FEATURE_DIM - 1
    for i in range(N):
        if i == 0:
            base_matrix[:, i, pos_idx] = 0.0
        elif i == N - 1:
            base_matrix[:, i, pos_idx] = 1.0
        else:
            base_matrix[:, i, pos_idx] = 0.15 + 0.70 * (float(i) / max(1, N - 1))

    x_matrix = torch.cat([base_matrix, delta_matrix], dim=-1)

    edge_set = set()
    for i in range(N - 1):
        edge_set.add((i, i + 1))
        edge_set.add((i + 1, i))
    for i in range(N):
        edge_set.add((i, i))
    disable_shortcuts = os.environ.get("DISABLE_MONITOR_SHORTCUT_EDGES", "0") == "1"
    if (not disable_shortcuts) and len(unmasked_set) < N and len(unmasked_set) > 0:
        sorted_mon = sorted(unmasked_set)
        for i in range(N):
            u_mon = None
            d_mon = None
            for m in sorted_mon:
                if m < i:
                    u_mon = m
                elif m > i:
                    d_mon = m
                    break
            if u_mon is not None:
                edge_set.add((u_mon, i))
            if d_mon is not None:
                edge_set.add((d_mon, i))

    srcs = [e[0] for e in sorted(edge_set)]
    dsts = [e[1] for e in sorted(edge_set)]
    edge_index = torch.tensor([srcs, dsts], dtype=torch.long)

    class_id = int(sample.get("class_id", 0))
    gt = sample.get("ground_truth", {})
    target_comp = str(gt.get("target_component", "none")).lower()

    if "event_labels" in sample:
        event_labels = torch.tensor(sample["event_labels"], dtype=torch.float32)
    elif "event_labels" in gt:
        event_labels = torch.tensor(gt["event_labels"], dtype=torch.float32)
    else:
        ev = [0.0, 0.0, 0.0, 0.0]
        if class_id == 1:
            ev[0] = 1.0
        elif class_id == 2:
            ev[1] = 1.0
        elif class_id == 3:
            ev[2] = 1.0
        elif class_id == 4:
            ev[0] = 1.0
            ev[1] = 1.0
            ev[3] = 1.0
        event_labels = torch.tensor(ev, dtype=torch.float32)

    carrier_nodes = []
    for n_name in node_names:
        c_node = first_snapshot.get(n_name, {}).get("carrier_node", None)
        if not c_node:
            c_node = n_name.split("_")[0]
        carrier_nodes.append(str(c_node))

    loc_target = torch.zeros(N, dtype=torch.float32)
    has_active_fault = (class_id > 0) or (event_labels.sum() > 0)
    if has_active_fault and target_comp != "none":
        matched = False
        for n_name, idx in node_to_idx.items():
            name_lower = n_name.lower()
            if target_comp == name_lower or target_comp in name_lower:
                loc_target[idx] = 1.0
                matched = True

        if not matched and (target_comp.startswith("span_") or target_comp.startswith("edfa_")):
            try:
                target_span_idx = int(target_comp.split("_")[1])
            except (IndexError, ValueError):
                target_span_idx = -1

            if target_span_idx >= 0:
                for n_name, idx in node_to_idx.items():
                    n_meta = first_snapshot.get(n_name, {})
                    if n_meta.get("span_index", -999) == target_span_idx:
                        loc_target[idx] = 1.0
                        matched = True
                        break
                if not matched:
                    for n_name, idx in node_to_idx.items():
                        if f"ila_{target_span_idx}" in n_name.lower():
                            loc_target[idx] = 1.0
                            matched = True
                            break

        if not matched:
            faulty_node_str = str(gt.get("faulty_node", "")).lower()
            for n_name, idx in node_to_idx.items():
                if faulty_node_str and n_name.lower().startswith(f"{faulty_node_str}_preamp"):
                    loc_target[idx] = 1.0
                    matched = True
                    break
            if not matched and faulty_node_str:
                for idx, c_name in enumerate(carrier_nodes):
                    if c_name.lower() == faulty_node_str:
                        loc_target[idx] = 1.0
                        matched = True
                        break

    faulty_node = str(gt.get("faulty_node", "")).lower()
    loc_node_target = torch.zeros(N, dtype=torch.float32)
    if has_active_fault and loc_target.sum() > 0:
        culprit_idx = int(torch.argmax(loc_target).item())
        parent_c = carrier_nodes[culprit_idx].lower()
        for idx, c_name in enumerate(carrier_nodes):
            if c_name.lower() == parent_c:
                loc_node_target[idx] = 1.0
    elif has_active_fault and faulty_node and faulty_node != "none":
        for idx, c_name in enumerate(carrier_nodes):
            if c_name.lower() == faulty_node:
                loc_node_target[idx] = 1.0

    return {
        "x": x_matrix,
        "edge_index": edge_index,
        "class_id": torch.tensor(class_id, dtype=torch.long),
        "event_labels": event_labels,
        "loc_target": loc_target,
        "loc_node_target": loc_node_target,
        "node_names": node_names,
        "carrier_nodes": carrier_nodes,
    }


class TemporalGNNMAML(nn.Module):

    def __init__(
        self,
        in_dim: int = FEATURE_DIM,
        hidden_dim: int = 64,
        num_classes: int = NUM_FAILURE_CLASSES,
        heads: int = 4,
        dropout: float = 0.1,
        num_gat_layers: int = 4,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.heads = heads
        self.dropout_rate = dropout
        self.num_gat_layers = max(2, min(4, int(num_gat_layers)))

        if not HAS_PYG:
            raise ImportError(
                "torch_geometric (GATConv) is required for TemporalGNNMAML; "
                "silent fallback to nn.Linear is forbidden."
            )
        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads, concat=False, dropout=dropout)
        self.gat2 = GATConv(hidden_dim, hidden_dim, heads=heads if self.num_gat_layers >= 3 else 1, concat=False, dropout=dropout)
        self.gat3 = GATConv(hidden_dim, hidden_dim, heads=heads if self.num_gat_layers >= 4 else 1, concat=False, dropout=dropout) if self.num_gat_layers >= 3 else None
        self.gat4 = GATConv(hidden_dim, hidden_dim, heads=1, concat=False, dropout=dropout) if self.num_gat_layers >= 4 else None

        self.spatial_norm = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim) if self.num_gat_layers >= 3 else None
        self.norm4 = nn.LayerNorm(hidden_dim) if self.num_gat_layers >= 4 else None
        self.spatial_proj = nn.Linear(in_dim, hidden_dim)

        self.temporal_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.temporal_proj = nn.Linear(hidden_dim * 4, hidden_dim * 2)
        self.gru_norm = nn.LayerNorm(hidden_dim * 2)

        self.attn_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 6, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

        self.localizer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.inner_lrs = nn.Parameter(torch.ones(num_classes) * 0.01)

    @classmethod
    def from_checkpoint_dict(
        cls,
        ckpt: Dict[str, Any],
        device: Optional[torch.device] = None,
        dropout: float = 0.0,
    ) -> "TemporalGNNMAML":
        state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else {}
        in_dim = int(ckpt.get("in_dim", 0)) if isinstance(ckpt, dict) else 0
        if in_dim <= 0 and "spatial_proj.weight" in state_dict:
            in_dim = int(state_dict["spatial_proj.weight"].shape[1])
        if in_dim <= 0:
            in_dim = FEATURE_DIM

        hidden_dim = int(ckpt.get("hidden_dim", 0)) if isinstance(ckpt, dict) else 0
        if hidden_dim <= 0 and "spatial_proj.weight" in state_dict:
            hidden_dim = int(state_dict["spatial_proj.weight"].shape[0])
        if hidden_dim <= 0:
            hidden_dim = 64

        num_classes = int(ckpt.get("num_classes", 0)) if isinstance(ckpt, dict) else 0
        if num_classes <= 0 and "classifier.3.weight" in state_dict:
            num_classes = int(state_dict["classifier.3.weight"].shape[0])
        if num_classes <= 0:
            num_classes = NUM_FAILURE_CLASSES

        num_gat_layers = int(ckpt.get("num_gat_layers", 0)) if isinstance(ckpt, dict) else 0
        if num_gat_layers <= 0:
            if any(k.startswith("gat4.") for k in state_dict):
                num_gat_layers = 4
            elif any(k.startswith("gat3.") for k in state_dict):
                num_gat_layers = 3
            else:
                num_gat_layers = 2

        heads = int(ckpt.get("gat_heads", 0)) if isinstance(ckpt, dict) else 0
        if heads <= 0 and "gat1.att_src" in state_dict:
            heads = int(state_dict["gat1.att_src"].shape[1])
        if heads <= 0:
            heads = 4

        model = cls(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            heads=heads,
            dropout=dropout,
            num_gat_layers=num_gat_layers,
        )
        if device is not None:
            model = model.to(device)
        if state_dict and isinstance(ckpt, dict) and ("model_state_dict" in ckpt or "spatial_proj.weight" in ckpt):
            model.load_state_dict(state_dict)
        return model

    def _adapt_input_features_dim(self, x: torch.Tensor) -> torch.Tensor:
        f_dim = x.size(-1)
        if f_dim == self.in_dim:
            return x
        if f_dim == FEATURE_DIM and self.in_dim == LEGACY_18_FEATURE_DIM:
            return x[..., LEGACY_18_FROM_20_INDICES]
        if f_dim == FEATURE_DIM and self.in_dim == LEGACY_FEATURE_DIM:
            return x[..., LEGACY_14_FROM_20_INDICES]
        if f_dim == LEGACY_18_FEATURE_DIM and self.in_dim == FEATURE_DIM:
            out = x.new_zeros((*x.shape[:-1], FEATURE_DIM))
            out[..., LEGACY_18_FROM_20_INDICES] = x
            return out
        if f_dim == LEGACY_18_FEATURE_DIM and self.in_dim == LEGACY_FEATURE_DIM:
            return x[..., LEGACY_14_FROM_18_INDICES]
        if f_dim == LEGACY_FEATURE_DIM and self.in_dim == FEATURE_DIM:
            out = x.new_zeros((*x.shape[:-1], FEATURE_DIM))
            out[..., LEGACY_14_FROM_20_INDICES] = x
            out[..., 3] = x[..., 2]
            out[..., 14] = x[..., 11]
            return out
        return x

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        params: Optional[Dict[str, torch.Tensor]] = None,
        return_features: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        if params is not None:
            return torch.func.functional_call(self, params, (x, edge_index), {"return_features": return_features})

        single_input = (x.dim() == 3)
        if single_input:
            x = x.unsqueeze(0)

        x = self._adapt_input_features_dim(x)
        B, T, N, F_dim = x.shape
        S = B * T

        x_flat = x.reshape(S * N, F_dim)
        if HAS_PYG and isinstance(self.gat1, GATConv):
            E = edge_index.size(1)
            offsets = (torch.arange(S, device=x.device, dtype=edge_index.dtype) * N).view(1, S, 1)
            edge_index_bt = (edge_index.unsqueeze(1) + offsets).reshape(2, S * E)
            h1 = F.relu(self.gat1(x_flat, edge_index_bt))
            h2 = self.gat2(h1, edge_index_bt)
            h_norm = self.spatial_norm(h2 + self.spatial_proj(x_flat))
            if self.gat3 is not None and self.norm3 is not None:
                h_norm = self.norm3(h_norm + F.elu(self.gat3(h_norm, edge_index_bt)))
            if self.gat4 is not None and self.norm4 is not None:
                h_norm = self.norm4(h_norm + F.elu(self.gat4(h_norm, edge_index_bt)))
        else:
            h1 = F.relu(self.gat1(x_flat))
            h2 = self.gat2(h1)
            h_norm = self.spatial_norm(h2 + self.spatial_proj(x_flat))
            if self.gat3 is not None and self.norm3 is not None:
                h_norm = self.norm3(h_norm + F.elu(self.gat3(h_norm)))
            if self.gat4 is not None and self.norm4 is not None:
                h_norm = self.norm4(h_norm + F.elu(self.gat4(h_norm)))

        H_dim = h_norm.size(-1)
        h_spatial_seq = h_norm.view(B, T, N, H_dim).permute(0, 2, 1, 3).reshape(B * N, T, H_dim)

        gru_out, _ = self.temporal_gru(h_spatial_seq)
        z_mean = torch.mean(gru_out, dim=1)
        z_max_t, _ = torch.max(gru_out, dim=1)
        z_nodes_flat = self.gru_norm(F.relu(self.temporal_proj(torch.cat([z_mean, z_max_t], dim=-1))))
        z_nodes = z_nodes_flat.view(B, N, 2 * H_dim)

        attn_scores = self.attn_mlp(z_nodes)
        attn_weights = F.softmax(attn_scores, dim=1)
        z_attn = torch.sum(attn_weights * z_nodes, dim=1)
        z_max_g, _ = torch.max(z_nodes, dim=1)
        z_rx = z_nodes[:, -1, :]
        z_graph = torch.cat([z_attn, z_max_g, z_rx], dim=-1)

        logits_cls = self.classifier(z_graph)
        z_loc_in = z_nodes + z_rx.unsqueeze(1) + 0.5 * z_attn.unsqueeze(1)
        logits_loc = self.localizer(z_loc_in).squeeze(-1)

        out_loc = logits_loc.squeeze(0) if single_input else logits_loc
        if return_features:
            return logits_cls, out_loc, z_graph
        return logits_cls, out_loc


def compute_multitask_loss(
    logits_cls: torch.Tensor,
    logits_loc: torch.Tensor,
    target_cls: torch.Tensor,
    target_loc: torch.Tensor,
    loc_weight: float = 0.25,
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = logits_cls.size(0)
    num_cls = logits_cls.size(-1)

    if target_cls.numel() == B * num_cls:
        target_t = target_cls.view(B, num_cls).float().to(logits_cls.device)
        if label_smoothing > 0.0:
            target_smooth = target_t * (1.0 - label_smoothing) + 0.5 * label_smoothing
        else:
            target_smooth = target_t
        bce_loss = F.binary_cross_entropy_with_logits(logits_cls, target_smooth, reduction="none")
        sig_p = torch.sigmoid(logits_cls)
        pt = target_t * sig_p + (1.0 - target_t) * (1.0 - sig_p)
        focal_weight = (1.0 - pt) ** focal_gamma
        if class_weights is not None:
            w = class_weights.to(logits_cls.device).view(1, num_cls)
            alpha_t = target_t * w + (1.0 - target_t) * 1.0
            loss_cls = (alpha_t * focal_weight * bce_loss).mean()
        else:
            loss_cls = (focal_weight * bce_loss).mean()
        active_mask = (target_t.sum(dim=-1) > 0)
    else:
        ce_loss = F.cross_entropy(logits_cls, target_cls.view(-1), reduction="none")
        pt = torch.exp(-ce_loss)
        focal_weight = (1.0 - pt) ** focal_gamma
        if class_weights is not None:
            alpha_t = class_weights.to(logits_cls.device)[target_cls.view(-1)]
            loss_cls = (alpha_t * focal_weight * ce_loss).mean()
        else:
            loss_cls = (focal_weight * ce_loss).mean()
        active_mask = (target_cls.view(-1) > 0)

    if logits_loc.dim() == 1:
        logits_loc_b = logits_loc.unsqueeze(0)
        target_loc_b = target_loc.unsqueeze(0).to(logits_cls.device)
    else:
        logits_loc_b = logits_loc
        target_loc_b = target_loc.to(logits_cls.device)

    valid_loc_mask = active_mask & (target_loc_b.sum(dim=-1) > 0)
    if bool(valid_loc_mask.any()):
        active_logits_loc = logits_loc_b[valid_loc_mask]
        active_target_loc = target_loc_b[valid_loc_mask]
        pos_weight = torch.tensor(float(max(1, active_logits_loc.size(-1) - 1)), device=logits_cls.device)
        bce_loc = F.binary_cross_entropy_with_logits(
            active_logits_loc, active_target_loc, pos_weight=pos_weight
        )
        soft_targets = active_target_loc / active_target_loc.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        ce_loc = -(soft_targets * F.log_softmax(active_logits_loc, dim=-1)).sum(dim=-1).mean()
        loss_loc = 0.5 * bce_loc + 0.5 * ce_loc
    else:
        loss_loc = torch.tensor(0.0, device=logits_cls.device)

    total_loss = loss_cls + (loc_weight * loss_loc)
    return total_loss, loss_cls, loss_loc


def compute_coral_loss(source_repr: torch.Tensor, target_repr: torch.Tensor) -> torch.Tensor:
    if source_repr.dim() != 2 or target_repr.dim() != 2:
        return torch.tensor(0.0, device=source_repr.device)
    n_s, d = source_repr.size(0), source_repr.size(1)
    n_t = target_repr.size(0)
    if n_s <= 1 or n_t <= 1 or d != target_repr.size(1):
        return torch.tensor(0.0, device=source_repr.device)

    src_centered = source_repr - source_repr.mean(dim=0, keepdim=True)
    tgt_centered = target_repr - target_repr.mean(dim=0, keepdim=True)
    cov_s = (src_centered.t() @ src_centered) / float(n_s - 1)
    cov_t = (tgt_centered.t() @ tgt_centered) / float(n_t - 1)
    diff = cov_s - cov_t
    return (diff * diff).sum() / (4.0 * float(d * d))

