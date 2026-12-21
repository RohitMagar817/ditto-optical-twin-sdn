from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


H_PLANCK: float = 6.626e-34
NU_CENTER: float = 192.4e12
BW_REF_HZ: float = 12.5e9
SPEED_OF_LIGHT_KM_S: float = 299792.458
FIBER_REFRACTIVE_INDEX: float = 1.4682
PROPAGATION_DELAY_US_PER_KM: float = (FIBER_REFRACTIVE_INDEX / SPEED_OF_LIGHT_KM_S) * 1e6

LOG_ASE_TERM: float = 10.0 * math.log10(H_PLANCK * NU_CENTER * BW_REF_HZ) + 30.0

ALPHA_DB_PER_KM_NOMINAL: float = 0.20
ALPHA_NP_NOMINAL: float = ALPHA_DB_PER_KM_NOMINAL / (20.0 * math.log10(math.e))
DISPERSION_D_NOMINAL: float = 17.20
D_PMD_NOMINAL: float = 0.10
DGD_BASELINE_PS_NOMINAL: float = 14.0
SPAN_CONNECTOR_LOSS_NOMINAL: float = 2.0
GAMMA_NONLINEAR_NOMINAL: float = 1.3
GN_PREFACTOR: float = 8.0 / 27.0

EDFA_NOMINAL_GAIN: float = 20.0
EDFA_MAX_GAIN: float = 28.0
EDFA_PSAT_DBM_NOMINAL: float = 21.0
EDFA_NOISE_FIGURE_NOMINAL: float = 6.0
TARGET_PREAMP_POWER_DBM: float = -17.5

WSS_INSERTION_LOSS_NOMINAL: float = 5.0
WSS_SUPER_GAUSSIAN_ORDER: float = 2.5
WSS_3DB_BW_GHZ: float = 45.0
WSS_EVM_KAPPA: float = 0.18

TRANSPONDER_SNR_B2B_NOMINAL: float = 18.0
TRANSPONDER_SYMBOL_RATE_GBAUD: float = 32.0
FEC_THRESHOLD: float = 0.024
TRANSPONDER_OPR_NOMINAL_DBM: float = -13.34

AR1_PHI: float = 0.70
AR1_SIGMA: float = 0.08

EVENT_NAMES = [
    "span_attenuation",
    "wss_detuning",
    "edfa_pump_drop",
    "cascaded_saturation",
]
NUM_EVENTS = 4

FAILURE_CLASSES = {
    0: "nominal",
    1: "fiber_span_attenuation",
    2: "wss_filter_detuning",
    3: "edfa_pump_degradation",
    4: "compound_multi_fault",
}


def ase_power_dbm(gain_db: float, nf_db: float) -> float:
    g_clamped = max(gain_db, 0.01)
    return nf_db + g_clamped + LOG_ASE_TERM


def compute_edfa_saturation(input_power_dbm: float, gain_db: float, p_sat_dbm: float = EDFA_PSAT_DBM_NOMINAL) -> float:
    p_in_mw = 10.0 ** (input_power_dbm / 10.0)
    g_lin = 10.0 ** (gain_db / 10.0)
    p_sat_mw = 10.0 ** (p_sat_dbm / 10.0)

    raw_p_out_mw = g_lin * p_in_mw
    saturated_p_out_mw = raw_p_out_mw / (1.0 + (raw_p_out_mw / p_sat_mw))
    if saturated_p_out_mw <= 0:
        return -65.0
    return 10.0 * math.log10(saturated_p_out_mw)


def compute_edfa_noise_figure(gain_db: float, nominal_gain: float = EDFA_NOMINAL_GAIN, nominal_nf: float = EDFA_NOISE_FIGURE_NOMINAL) -> float:
    gain_deviation = max(0.0, nominal_gain - gain_db)
    nf = nominal_nf + gain_deviation * 0.12
    return min(max(nf, 4.5), 10.0)


def compute_kerr_nlsnr_penalty(output_power_dbm: float, fiber_length_km: float = 80.0,
                               num_channels: int = 80, gamma: float = GAMMA_NONLINEAR_NOMINAL) -> float:
    if output_power_dbm < -15.0 or fiber_length_km <= 0:
        return 0.0

    l_eff = (1.0 - math.exp(-ALPHA_NP_NOMINAL * fiber_length_km)) / ALPHA_NP_NOMINAL
    p_ch_mw = 10.0 ** (min(output_power_dbm, 3.0) / 10.0)
    p_ratio = max(p_ch_mw / 1.0, 0.01)
    span_penalty = 0.03 * (p_ratio ** 1.5) * (l_eff / 20.0)
    return float(np.clip(span_penalty, 0.0, 0.08))


def compute_wss_evm_penalty(
    frequency_offset_ghz: float,
    bandwidth_narrowing_ghz: float = 0.0,
    baud_rate_gbaud: float = TRANSPONDER_SYMBOL_RATE_GBAUD,
) -> float:
    total_penalty = 0.0
    if abs(frequency_offset_ghz) >= 1e-4:
        normalized_offset = abs(frequency_offset_ghz) / baud_rate_gbaud
        total_penalty += WSS_EVM_KAPPA * (normalized_offset ** 2)
    if bandwidth_narrowing_ghz >= 1e-4:
        norm_shrink = bandwidth_narrowing_ghz / baud_rate_gbaud
        total_penalty += (WSS_EVM_KAPPA * 1.5) * (norm_shrink ** 2)
    return total_penalty


NOMINAL_BW_3DB_GHZ = 36.0


def compute_supergaussian_wss_response(
    narrowing_ghz: float,
    detuning_ghz: float = 0.0,
    nominal_bw_ghz: float = NOMINAL_BW_3DB_GHZ,
    order_m: float = 2.5,
    baud_rate_gbaud: float = TRANSPONDER_SYMBOL_RATE_GBAUD,
    roll_off: float = 0.15,
    osa_rbw_ghz: float = 12.5,
) -> Tuple[float, float]:
    narrow = max(0.0, float(narrowing_ghz))
    detune = abs(float(detuning_ghz))
    if narrow < 1e-4 and detune < 1e-4:
        return float(nominal_bw_ghz), 0.0

    f_ghz = np.linspace(-45.0, 45.0, 901)
    half_bw = 0.5 * baud_rate_gbaud
    f_abs = np.abs(f_ghz)
    s_rrc = np.zeros_like(f_ghz)
    flat_edge = half_bw * (1.0 - roll_off)
    roll_edge = half_bw * (1.0 + roll_off)
    s_rrc[f_abs <= flat_edge] = 1.0
    trans = (f_abs > flat_edge) & (f_abs <= roll_edge)
    if np.any(trans):
        s_rrc[trans] = 0.5 * (
            1.0 + np.cos((math.pi / max(roll_off * baud_rate_gbaud, 1e-6)) * (f_abs[trans] - flat_edge))
        )

    b_wss_nom = 50.0
    b_wss_eff = max(14.0, b_wss_nom - narrow)
    ln2 = math.log(2.0)
    h_nom_sq = np.exp(-ln2 * (np.abs(2.0 * f_ghz / b_wss_nom) ** (2.0 * order_m)))
    h_eff_sq = np.exp(-ln2 * (np.abs(2.0 * (f_ghz - detune) / b_wss_eff) ** (2.0 * order_m)))

    s_nom = s_rrc * h_nom_sq
    s_out = s_rrc * h_eff_sq

    osa_kernel = np.exp(-4.0 * ln2 * ((f_ghz / max(osa_rbw_ghz, 1.0)) ** 2))
    osa_kernel = osa_kernel / max(float(np.sum(osa_kernel)), 1e-12)
    s_nom_osa = np.convolve(s_nom, osa_kernel, mode="same")
    s_out_osa = np.convolve(s_out, osa_kernel, mode="same")

    peak_nom = float(np.max(s_nom_osa)) if np.max(s_nom_osa) > 0 else 1.0
    peak_out = float(np.max(s_out_osa)) if np.max(s_out_osa) > 0 else 1.0
    idx_nom = np.where(s_nom_osa >= 0.5 * peak_nom)[0]
    idx_out = np.where(s_out_osa >= 0.5 * peak_out)[0]
    w_nom = float(f_ghz[idx_nom[-1]] - f_ghz[idx_nom[0]]) if len(idx_nom) >= 2 else nominal_bw_ghz
    w_out = float(f_ghz[idx_out[-1]] - f_ghz[idx_out[0]]) if len(idx_out) >= 2 else nominal_bw_ghz
    bw_shrink = max(0.0, w_nom - w_out)
    bw_3db_ghz = max(14.0, nominal_bw_ghz - bw_shrink)

    p_nom = float(np.sum(s_nom))
    p_out = float(np.sum(s_out))
    frac_clipped = max(0.0, 1.0 - (p_out / max(p_nom, 1e-12)))
    evm_sq = compute_wss_evm_penalty(detune, bandwidth_narrowing_ghz=narrow, baud_rate_gbaud=baud_rate_gbaud)
    gsnr_penalty_db = (10.0 * math.log10(1.0 + 12.0 * evm_sq)) + (8.0 * frac_clipped)
    return float(bw_3db_ghz), float(gsnr_penalty_db)


def compute_effective_snr(osnr_db: float, snr_b2b_db: float = TRANSPONDER_SNR_B2B_NOMINAL,
                          evm_filter_sq: float = 0.0, symbol_rate_gbaud: float = TRANSPONDER_SYMBOL_RATE_GBAUD) -> float:
    bw_ratio = 12.5 / symbol_rate_gbaud
    osnr_lin = (10.0 ** (osnr_db / 10.0)) * bw_ratio
    snr_b2b_lin = 10.0 ** (snr_b2b_db / 10.0)

    inv_snr_eff = (1.0 / max(osnr_lin, 1e-4)) + (1.0 / snr_b2b_lin) + evm_filter_sq
    return 1.0 / max(inv_snr_eff, 1e-8)


def compute_q_and_ber(snr_eff_lin: float) -> Tuple[float, float, float, float, str]:
    q_lin = math.sqrt(max(snr_eff_lin, 1e-6))
    q_db = 20.0 * math.log10(max(q_lin, 1e-4))

    try:
        pre_fec_ber = 0.5 * math.erfc(q_lin / math.sqrt(2.0))
    except (ValueError, OverflowError):
        pre_fec_ber = 0.5
    pre_fec_ber = max(min(pre_fec_ber, 0.5), 1e-15)

    if pre_fec_ber < FEC_THRESHOLD:
        fec_status = "NORMAL"
        post_fec_ber = 0.0
    else:
        fec_status = "EXHAUSTED"
        excess_ratio = pre_fec_ber / FEC_THRESHOLD
        post_fec_ber = min(1e-2 * excess_ratio, 0.5)

    return q_lin, q_db, pre_fec_ber, post_fec_ber, fec_status


def sample_ar1_jitter(prev_noise: float, phi: float = AR1_PHI, sigma: float = AR1_SIGMA, rng: Optional[random.Random] = None) -> Tuple[float, float]:
    rand_func = rng.gauss if rng is not None else random.gauss
    white_noise = rand_func(0.0, sigma)
    noise = (phi * prev_noise) + (math.sqrt(1.0 - phi ** 2) * white_noise)
    return noise, noise


class OpticalPropagationSimulator:

    def __init__(self, seed: Optional[int] = None, **kwargs: Any):
        self.rng = random.Random(seed) if seed is not None else random.Random()
        self.np_rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        self.plant_params = kwargs

    def simulate_lightpath(
        self,
        path_nodes: List[str],
        link_lengths_km: List[float],
        failure_config: Optional[Dict[str, Any]] = None,
        task_params: Optional[Dict[str, Any]] = None,
        temporal_window_t: int = 10,
        backup_path_nodes: Optional[List[str]] = None,
        backup_link_lengths_km: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        params = self._resolve_task_params(task_params)
        f_cfg = failure_config or {"class_id": 0, "failure_type": "nominal", "t_fault": 4}

        class_id = f_cfg.get("class_id", 0)
        t_fault = f_cfg.get("t_fault", 4)
        target_component = f_cfg.get("target_component", "span_0")
        severity_value = f_cfg.get("severity_value", 0.0)

        t_remediation = f_cfg.get("t_remediation", None)
        remediation_performed = False

        telemetry_sequence: List[Dict[str, Any]] = []
        ar1_prev_noise = 0.0

        enable_wander = bool((task_params or {}).get("enable_wander", self.plant_params.get("enable_wander", True)))
        wander_db = float(f_cfg.get("wander_db", self.rng.uniform(-0.50, 0.50) if enable_wander else 0.0))

        current_path_nodes = list(path_nodes)
        current_link_lengths = list(link_lengths_km)
        protection_active = False
        active_path_id = "primary"

        cascaded_saturation_detected = False

        for t in range(temporal_window_t):
            if t_remediation is not None and t >= t_remediation and backup_path_nodes and backup_link_lengths_km:
                current_path_nodes = list(backup_path_nodes)
                current_link_lengths = list(backup_link_lengths_km)
                protection_active = True
                active_path_id = "backup"
                remediation_performed = True

            fault_active = (t >= t_fault) and (not protection_active)
            current_fault_alpha = 0.0
            current_fault_detuning = 0.0
            current_fault_narrowing = 0.0
            current_edfa_pump_drop = 0.0

            if fault_active:
                if class_id == 1 or "span" in f_cfg.get("failure_type", ""):
                    current_fault_alpha = severity_value
                elif class_id == 2 or "wss" in f_cfg.get("failure_type", ""):
                    current_fault_detuning = f_cfg.get("detuning_ghz", severity_value * 0.3)
                    current_fault_narrowing = f_cfg.get("narrowing_ghz", severity_value)
                elif class_id == 3 or "edfa" in f_cfg.get("failure_type", ""):
                    current_edfa_pump_drop = severity_value
                elif class_id == 4 or "compound" in f_cfg.get("failure_type", ""):
                    current_fault_alpha = f_cfg.get("alpha_fault", max(severity_value, 6.0))
                    current_fault_detuning = f_cfg.get("detuning_fault", 3.0)
                    current_fault_narrowing = f_cfg.get("narrowing_fault", 9.5)
                    current_edfa_pump_drop = f_cfg.get("pump_drop_fault", 0.0)
                if "alpha_fault" in f_cfg:
                    current_fault_alpha = f_cfg["alpha_fault"]
                if "detuning_fault" in f_cfg:
                    current_fault_detuning = f_cfg["detuning_fault"]
                if "narrowing_fault" in f_cfg:
                    current_fault_narrowing = f_cfg["narrowing_fault"]
                if "pump_drop_fault" in f_cfg:
                    current_edfa_pump_drop = f_cfg["pump_drop_fault"]

            ar1_prev_noise, current_jitter = sample_ar1_jitter(
                ar1_prev_noise, phi=AR1_PHI, sigma=AR1_SIGMA, rng=self.rng
            )

            t_step_data, has_sat = self._simulate_timestep_cascade(
                t=t,
                path_nodes=current_path_nodes,
                link_lengths_km=current_link_lengths,
                params=params,
                fault_alpha_db=current_fault_alpha,
                fault_target_component=target_component,
                fault_detuning_ghz=current_fault_detuning,
                fault_narrowing_ghz=current_fault_narrowing,
                edfa_pump_drop_db=current_edfa_pump_drop,
                protection_active=protection_active,
                active_path_id=active_path_id,
                jitter_db=current_jitter,
                wss_target_component=f_cfg.get("wss_target_component", None),
                force_saturation=bool(class_id == 4 or f_cfg.get("force_saturation", False)),
                wander_db=wander_db,
            )
            if fault_active and has_sat:
                cascaded_saturation_detected = True

            telemetry_sequence.append(t_step_data)

        has_span_fault = 1.0 if (class_id in (1, 4) or f_cfg.get("alpha_fault", 0.0) > 0.0 or (class_id == 1 and severity_value > 0)) else 0.0
        has_wss_fault = 1.0 if (class_id in (2, 4) or f_cfg.get("detuning_fault", 0.0) > 0.0 or f_cfg.get("narrowing_fault", 0.0) > 0.0 or (class_id == 2 and severity_value > 0)) else 0.0
        has_edfa_fault = 1.0 if (class_id == 3 or f_cfg.get("pump_drop_fault", 0.0) > 0.0 or (class_id == 3 and severity_value > 0)) else 0.0
        has_sat_event = 1.0 if (cascaded_saturation_detected or class_id == 4) else 0.0

        event_labels = [float(has_span_fault), float(has_wss_fault), float(has_edfa_fault), float(has_sat_event)]
        active_events = [EVENT_NAMES[i] for i, val in enumerate(event_labels) if val > 0.5]

        total_primary_length = sum(link_lengths_km)
        total_backup_length = sum(backup_link_lengths_km) if backup_link_lengths_km else total_primary_length
        primary_cd_ps_nm = round(params["fiber_dispersion_ps_nm_km"] * total_primary_length, 1)
        backup_cd_ps_nm = round(params["fiber_dispersion_ps_nm_km"] * total_backup_length, 1)
        total_spans = sum(max(1, math.ceil(l / 80.0)) for l in link_lengths_km)
        span_idx = f_cfg.get("span_index", 0)
        is_final_span = (
            ("final" in str(target_component).lower())
            or (target_component == f"span_{total_spans - 1}")
            or (span_idx == total_spans - 1)
        )

        faulty_edge = f_cfg.get("faulty_edge", [path_nodes[0], path_nodes[1]] if len(path_nodes) >= 2 else [])
        faulty_node = f_cfg.get("faulty_node", faulty_edge[1] if len(faulty_edge) >= 2 else (path_nodes[0] if path_nodes else "none"))

        if class_id == 0:
            loc_label = "Nominal"
        elif class_id == 1:
            loc_label = f"Link {span_idx + 1}"
        elif class_id == 2:
            loc_label = f"{faulty_node} WSS"
        elif class_id == 3:
            loc_label = f"{faulty_node} EDFA ({target_component})"
        else:
            wss_comp = str(f_cfg.get("wss_target_component", "WSS")).replace("_WSS", " WSS")
            loc_label = f"Link {span_idx + 1} + {wss_comp}"

        ground_truth = {
            "class_id": class_id,
            "failure_type": FAILURE_CLASSES.get(class_id, "nominal"),
            "event_labels": event_labels,
            "event_names": active_events,
            "is_nominal": bool(sum(event_labels) == 0),
            "target_component": target_component,
            "wss_target_component": f_cfg.get("wss_target_component", "none"),
            "localization_label": loc_label,
            "faulty_node": faulty_node,
            "faulty_edge": faulty_edge,
            "span_index": span_idx,
            "is_final_span": is_final_span,
            "severity_value": severity_value,
            "wander_db": round(wander_db, 3),
            "unit": f_cfg.get("unit", "dB" if class_id in (1, 3, 4) else "GHz"),
            "primary_path_length_km": round(total_primary_length, 2),
            "backup_path_length_km": round(total_backup_length, 2),
            "primary_cd_ps_nm": primary_cd_ps_nm,
            "backup_cd_ps_nm": backup_cd_ps_nm,
            "lightpath_nodes": path_nodes,
            "remediation_performed": remediation_performed,
            "t_remediation": t_remediation,
        }

        return {
            "class_id": class_id,
            "failure_type": FAILURE_CLASSES.get(class_id, "nominal"),
            "event_labels": event_labels,
            "temporal_window_t": temporal_window_t,
            "ground_truth": ground_truth,
            "telemetry_sequence": telemetry_sequence,
        }

    def _build_node_qot_monitors(
        self,
        signal_power_dbm: float,
        ase_power_dbm_val: float,
        kerr_penalty_db: float,
        evm_filter_sq: float,
        snr_b2b_db: float,
        jitter_db: float = 0.0,
        protection_active: bool = False,
        extra_snr_penalty_db: float = 0.0,
        wander_db: float = 0.0,
        bw_3db_ghz: float = NOMINAL_BW_3DB_GHZ,
        sensed_power_dbm: Optional[float] = None,
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        reported_pwr = signal_power_dbm if sensed_power_dbm is None else sensed_power_dbm
        eff_sig_power = reported_pwr + (0.4 * wander_db)
        eff_kerr = min(kerr_penalty_db, 1.20)
        raw_osnr = signal_power_dbm - ase_power_dbm_val
        raw_osnr = max(0.0, min(42.0, raw_osnr - eff_kerr))
        measured_osnr = max(0.0, raw_osnr + jitter_db + wander_db)
        noise_floor = eff_sig_power - measured_osnr

        rx_sensitivity_penalty_db = max(0.0, (-24.0 - eff_sig_power) * 0.25)
        effective_osnr_for_dsp = max(1.0, measured_osnr - rx_sensitivity_penalty_db - extra_snr_penalty_db)

        filter_osnr_penalty_db = 10.0 * math.log10(1.0 + 12.0 * evm_filter_sq) if evm_filter_sq > 0.0 else 0.0
        trx_osnr_db = max(1.0, effective_osnr_for_dsp - filter_osnr_penalty_db)
        osnr_diff_db = trx_osnr_db - measured_osnr

        snr_eff_lin = compute_effective_snr(
            osnr_db=effective_osnr_for_dsp,
            snr_b2b_db=snr_b2b_db,
            evm_filter_sq=evm_filter_sq,
        )
        _, q_db, pre_fec_ber, post_fec_ber, fec_status = compute_q_and_ber(snr_eff_lin)
        evm_pct = math.sqrt(max(1.0 / snr_eff_lin, 1e-6)) * 100.0
        measured_bw_3db = max(14.0, float(bw_3db_ghz) + (0.35 * jitter_db))

        opm_dict = {
            "peak_power_dbm": round(eff_sig_power, 2),
            "noise_floor_dbm": round(noise_floor, 2),
            "osnr_db": round(measured_osnr, 2),
            "bw_3db_ghz": round(measured_bw_3db, 3),
        }
        trx_dict = {
            "opr_dbm": round(eff_sig_power, 2),
            "osnr_db": round(trx_osnr_db, 2),
            "osnr_diff_db": round(osnr_diff_db, 2),
            "evm_percent": round(evm_pct, 2),
            "q_factor_db": round(q_db, 2),
            "pre_fec_ber": float(f"{pre_fec_ber:.2e}"),
            "post_fec_ber": float(f"{post_fec_ber:.2e}"),
            "fec_status": fec_status,
            "protection_active": protection_active,
        }
        return opm_dict, trx_dict

    def _simulate_timestep_cascade(
        self,
        t: int,
        path_nodes: List[str],
        link_lengths_km: List[float],
        params: Dict[str, float],
        fault_alpha_db: float,
        fault_target_component: str,
        fault_detuning_ghz: float,
        fault_narrowing_ghz: float,
        edfa_pump_drop_db: float,
        protection_active: bool,
        active_path_id: str,
        jitter_db: float,
        wss_target_component: Optional[str] = None,
        force_saturation: bool = False,
        wander_db: float = 0.0,
    ) -> Tuple[Dict[str, Any], bool]:
        nodes_telemetry: Dict[str, Any] = {}
        saturated_amplifiers: List[str] = []

        n_ch = max(1, int(params.get("active_channels", 40)))
        wdm_loading_db = 10.0 * math.log10(n_ch)
        per_ch_psat_dbm = max(4.0, params["edfa_psat_dbm"] - wdm_loading_db + 8.0)
        if force_saturation and (fault_alpha_db > 0 or fault_detuning_ghz > 0 or edfa_pump_drop_db > 0):
            per_ch_psat_dbm = 1.5

        testbed_nf_offset = 0.0

        tx_node_name = f"{path_nodes[0]}_Tx"
        launch_power_dbm = 0.0
        tx_ase_dbm = -36.0
        tx_opm, tx_trx = self._build_node_qot_monitors(
            signal_power_dbm=launch_power_dbm,
            ase_power_dbm_val=tx_ase_dbm,
            kerr_penalty_db=0.0,
            evm_filter_sq=0.0,
            snr_b2b_db=params["transponder_snr_b2b_db"],
            jitter_db=jitter_db * 0.2,
            protection_active=protection_active,
            wander_db=wander_db * 0.2,
        )

        nodes_telemetry[tx_node_name] = {
            "role": "transponder_tx",
            "masked": False,
            "carrier_node": path_nodes[0],
            "launch_power_dbm": launch_power_dbm,
            "opm": tx_opm,
            "transponder": tx_trx,
        }

        booster_name = f"{path_nodes[0]}_Booster"
        booster_target_out = 0.0
        booster_in_dbm = launch_power_dbm - 3.0
        booster_gain = max(0.0, booster_target_out - booster_in_dbm)
        is_faulty_booster = (fault_target_component == booster_name)
        booster_gain_deficit = edfa_pump_drop_db if is_faulty_booster else 0.0
        booster_nf = params["edfa_noise_figure_db"] + testbed_nf_offset + (4.5 if is_faulty_booster and edfa_pump_drop_db > 0 else 0.0)
        effective_booster_gain = max(0.0, booster_gain - booster_gain_deficit)
        booster_out_dbm = compute_edfa_saturation(booster_in_dbm, effective_booster_gain, per_ch_psat_dbm)

        booster_compression = effective_booster_gain - (booster_out_dbm - booster_in_dbm)
        if booster_compression > 1.2 or (force_saturation and (fault_alpha_db > 0 or edfa_pump_drop_db > 0)):
            saturated_amplifiers.append(booster_name)

        tx_ase_floor_mw = 10.0 ** (tx_ase_dbm / 10.0)
        local_booster_ase_mw = 10.0 ** (ase_power_dbm(effective_booster_gain, booster_nf) / 10.0)
        booster_ase_mw = (tx_ase_floor_mw * (10.0 ** (effective_booster_gain / 10.0))) + local_booster_ase_mw
        booster_ase_dbm = 10.0 * math.log10(max(booster_ase_mw, 1e-25))

        b0_opm, b0_trx = self._build_node_qot_monitors(
            signal_power_dbm=booster_out_dbm,
            ase_power_dbm_val=booster_ase_dbm,
            kerr_penalty_db=0.0,
            evm_filter_sq=0.0,
            snr_b2b_db=params["transponder_snr_b2b_db"],
            jitter_db=jitter_db * 0.5,
            protection_active=protection_active,
            wander_db=wander_db * 0.5,
        )

        nodes_telemetry[booster_name] = {
            "role": "edfa_booster",
            "masked": True,
            "carrier_node": path_nodes[0],
            "gain_db": round(effective_booster_gain, 2),
            "noise_figure_db": round(booster_nf - testbed_nf_offset, 2),
            "input_power_dbm": round(booster_in_dbm, 2),
            "output_power_dbm": round(booster_out_dbm, 2),
            "cumulative_ase_dbm": round(booster_ase_dbm, 2),
            "opm": b0_opm,
            "transponder": b0_trx,
        }

        current_signal_power = booster_out_dbm
        current_ase_dbm = booster_ase_dbm
        accumulated_kerr_penalty = 0.0
        current_bw_3db_ghz = NOMINAL_BW_3DB_GHZ
        accumulated_evm_filter_sq = 0.0
        accumulated_upstream_dsp_penalty_db = 0.0

        span_global_idx = 0
        total_hops = len(path_nodes) - 1
        total_spans_all = sum(max(1, math.ceil(l / 80.0)) for l in link_lengths_km)

        for hop_idx, (u, v) in enumerate(zip(path_nodes[:-1], path_nodes[1:])):
            link_length = link_lengths_km[hop_idx]
            n_spans = max(1, math.ceil(link_length / 80.0))
            span_len = link_length / n_spans
            is_final_hop = (hop_idx == total_hops - 1)

            for s in range(n_spans):
                span_name = f"span_{span_global_idx}"
                is_last_span_overall = (span_global_idx == total_spans_all - 1)
                is_faulty_span = (
                    (fault_target_component == span_name)
                    or (fault_target_component == f"{u}_{v}")
                    or (fault_target_component == f"span_{u}_{v}_{s}")
                    or (fault_target_component == f"{u}_{v}_span_{s}")
                    or (f"{u}_{v}" in str(fault_target_component) and f"span_{s}" in str(fault_target_component))
                    or ("final" in str(fault_target_component).lower() and is_last_span_overall)
                )
                extra_loss = fault_alpha_db if is_faulty_span else 0.0
                nominal_span_loss_db = (params["fiber_alpha_db_km"] * span_len) + SPAN_CONNECTOR_LOSS_NOMINAL
                span_loss_db = nominal_span_loss_db + extra_loss

                span_kerr = compute_kerr_nlsnr_penalty(current_signal_power, span_len, n_ch)
                if force_saturation and extra_loss > 0:
                    span_kerr += 0.35
                accumulated_kerr_penalty += span_kerr

                current_signal_power -= span_loss_db
                current_ase_dbm -= span_loss_db

                if s < n_spans - 1:
                    ila_name = f"{u}_{v}_ILA_{s}"
                    is_faulty_edfa = (
                        (fault_target_component == ila_name)
                        or (fault_target_component == f"edfa_{span_global_idx}")
                    )

                    edfa_nf = params["edfa_noise_figure_db"] + testbed_nf_offset + (4.5 if (is_faulty_edfa and edfa_pump_drop_db > 0) else 0.0)
                    edfa_gain_deficit = edfa_pump_drop_db if is_faulty_edfa else 0.0

                    target_gain = 0.0 - current_signal_power
                    effective_gain = max(0.0, min(target_gain, EDFA_MAX_GAIN) - edfa_gain_deficit)

                    out_pwr = compute_edfa_saturation(current_signal_power, effective_gain, per_ch_psat_dbm)
                    gain_compression = effective_gain - (out_pwr - current_signal_power)
                    if gain_compression > 1.2 or (extra_loss >= 6.0) or (force_saturation and extra_loss > 0):
                        saturated_amplifiers.append(ila_name)

                    local_ase = ase_power_dbm(effective_gain, edfa_nf)
                    p_ase_up_mw = 10.0 ** (current_ase_dbm / 10.0)
                    p_ase_loc_mw = 10.0 ** (local_ase / 10.0)
                    p_ase_tot_mw = (p_ase_up_mw * (10.0 ** (effective_gain / 10.0))) + p_ase_loc_mw
                    tot_ase_dbm = 10.0 * math.log10(max(p_ase_tot_mw, 1e-25))

                    ila_opm, ila_trx = self._build_node_qot_monitors(
                        signal_power_dbm=out_pwr,
                        ase_power_dbm_val=tot_ase_dbm,
                        kerr_penalty_db=accumulated_kerr_penalty,
                        evm_filter_sq=accumulated_evm_filter_sq,
                        snr_b2b_db=params["transponder_snr_b2b_db"],
                        jitter_db=jitter_db * 0.6,
                        protection_active=protection_active,
                        extra_snr_penalty_db=0.0,
                        wander_db=wander_db,
                        sensed_power_dbm=current_signal_power,
                    )

                    nodes_telemetry[ila_name] = {
                        "role": "edfa_inline",
                        "masked": True,
                        "carrier_node": v,
                        "carrier_link": f"{u}_{v}",
                        "span_index": span_global_idx,
                        "gain_db": round(effective_gain, 2),
                        "noise_figure_db": round(edfa_nf - testbed_nf_offset, 2),
                        "input_power_dbm": round(current_signal_power, 2),
                        "output_power_dbm": round(out_pwr, 2),
                        "cumulative_ase_dbm": round(tot_ase_dbm, 2),
                        "opm": ila_opm,
                        "transponder": ila_trx,
                    }

                    current_signal_power = out_pwr
                    current_ase_dbm = tot_ase_dbm

                span_global_idx += 1

            last_span_of_hop_idx = span_global_idx - 1
            if not is_final_hop:
                preamp_name = f"{v}_Preamp"
                is_faulty_preamp = (
                    (fault_target_component == preamp_name)
                    or (fault_target_component == f"edfa_{last_span_of_hop_idx}")
                )
                preamp_deficit = edfa_pump_drop_db if is_faulty_preamp else 0.0
                preamp_nf = params["edfa_noise_figure_db"] + testbed_nf_offset + (4.5 if (is_faulty_preamp and edfa_pump_drop_db > 0) else 0.0)
                preamp_target_gain = 0.0 - current_signal_power
                eff_preamp_gain = max(0.0, min(preamp_target_gain, EDFA_MAX_GAIN) - preamp_deficit)
                preamp_out = compute_edfa_saturation(current_signal_power, eff_preamp_gain, per_ch_psat_dbm)
                if (eff_preamp_gain - (preamp_out - current_signal_power)) > 1.2 or (extra_loss >= 6.0):
                    saturated_amplifiers.append(preamp_name)

                preamp_loc_ase = ase_power_dbm(eff_preamp_gain, preamp_nf)
                p_ase_up = 10.0 ** (current_ase_dbm / 10.0)
                p_ase_loc = 10.0 ** (preamp_loc_ase / 10.0)
                preamp_ase = 10.0 * math.log10(max((p_ase_up * (10.0 ** (eff_preamp_gain / 10.0))) + p_ase_loc, 1e-25))

                pa_opm, pa_trx = self._build_node_qot_monitors(
                    signal_power_dbm=preamp_out,
                    ase_power_dbm_val=preamp_ase,
                    kerr_penalty_db=accumulated_kerr_penalty,
                    evm_filter_sq=accumulated_evm_filter_sq,
                    snr_b2b_db=params["transponder_snr_b2b_db"],
                    jitter_db=jitter_db * 0.7,
                    protection_active=protection_active,
                    extra_snr_penalty_db=0.0,
                    wander_db=wander_db,
                    sensed_power_dbm=current_signal_power,
                )

                nodes_telemetry[preamp_name] = {
                    "role": "edfa_preamp",
                    "masked": True,
                    "carrier_node": v,
                    "span_index": last_span_of_hop_idx,
                    "gain_db": round(eff_preamp_gain, 2),
                    "noise_figure_db": round(preamp_nf - testbed_nf_offset, 2),
                    "input_power_dbm": round(current_signal_power, 2),
                    "output_power_dbm": round(preamp_out, 2),
                    "cumulative_ase_dbm": round(preamp_ase, 2),
                    "opm": pa_opm,
                    "transponder": pa_trx,
                }
                current_signal_power = preamp_out
                current_ase_dbm = preamp_ase

                wss_name = f"{v}_WSS"
                is_faulty_wss = (
                    (fault_target_component == wss_name)
                    or (wss_target_component == wss_name)
                )
                wss_detune = fault_detuning_ghz if is_faulty_wss else 0.0
                wss_narrow = fault_narrowing_ghz if is_faulty_wss else 0.0
                wss_evm = compute_wss_evm_penalty(wss_detune, bandwidth_narrowing_ghz=wss_narrow)
                accumulated_evm_filter_sq += wss_evm
                if is_faulty_wss and (wss_narrow > 0.0 or wss_detune > 0.0):
                    bw_after_wss, _ = compute_supergaussian_wss_response(wss_narrow, wss_detune, nominal_bw_ghz=current_bw_3db_ghz)
                    current_bw_3db_ghz = min(current_bw_3db_ghz, bw_after_wss)
                    current_signal_power -= 0.08 * wss_narrow
                    accumulated_upstream_dsp_penalty_db += 0.12 * wss_narrow
                wss_loss = WSS_INSERTION_LOSS_NOMINAL
                current_signal_power -= wss_loss
                current_ase_dbm -= wss_loss

                wss_opm, wss_trx = self._build_node_qot_monitors(
                    signal_power_dbm=current_signal_power,
                    ase_power_dbm_val=current_ase_dbm,
                    kerr_penalty_db=accumulated_kerr_penalty,
                    evm_filter_sq=accumulated_evm_filter_sq,
                    snr_b2b_db=params["transponder_snr_b2b_db"],
                    jitter_db=jitter_db * 0.8,
                    protection_active=protection_active,
                    extra_snr_penalty_db=accumulated_upstream_dsp_penalty_db,
                    wander_db=wander_db,
                    bw_3db_ghz=current_bw_3db_ghz,
                )

                nodes_telemetry[wss_name] = {
                    "role": "wss_roadm",
                    "masked": True,
                    "carrier_node": v,
                    "span_index": last_span_of_hop_idx,
                    "insertion_loss_db": wss_loss,
                    "frequency_detuning_ghz": round(wss_detune, 2),
                    "passband_narrowing_ghz": round(wss_narrow, 2),
                    "filter_evm_penalty": round(wss_evm, 5),
                    "opm": wss_opm,
                    "transponder": wss_trx,
                }

                booster_name_v = f"{v}_Booster"
                is_faulty_b = (fault_target_component == booster_name_v)
                b_deficit = edfa_pump_drop_db if is_faulty_b else 0.0
                b_nf = params["edfa_noise_figure_db"] + testbed_nf_offset + (4.5 if (is_faulty_b and edfa_pump_drop_db > 0) else 0.0)
                b_target_gain = max(0.0, 0.0 - current_signal_power)
                eff_b_gain = max(0.0, min(b_target_gain, EDFA_MAX_GAIN) - b_deficit)
                b_out = compute_edfa_saturation(current_signal_power, eff_b_gain, per_ch_psat_dbm)
                if (eff_b_gain - (b_out - current_signal_power)) > 1.2 or (is_faulty_b and b_deficit >= 4.0):
                    saturated_amplifiers.append(booster_name_v)

                b_loc_ase = ase_power_dbm(eff_b_gain, b_nf)
                p_ase_up = 10.0 ** (current_ase_dbm / 10.0)
                p_ase_loc = 10.0 ** (b_loc_ase / 10.0)
                b_ase = 10.0 * math.log10(max((p_ase_up * (10.0 ** (eff_b_gain / 10.0))) + p_ase_loc, 1e-25))

                bv_opm, bv_trx = self._build_node_qot_monitors(
                    signal_power_dbm=b_out,
                    ase_power_dbm_val=b_ase,
                    kerr_penalty_db=accumulated_kerr_penalty,
                    evm_filter_sq=accumulated_evm_filter_sq,
                    snr_b2b_db=params["transponder_snr_b2b_db"],
                    jitter_db=jitter_db * 0.8,
                    protection_active=protection_active,
                    extra_snr_penalty_db=0.0,
                    wander_db=wander_db,
                )

                nodes_telemetry[booster_name_v] = {
                    "role": "edfa_booster",
                    "masked": True,
                    "carrier_node": v,
                    "span_index": last_span_of_hop_idx,
                    "gain_db": round(eff_b_gain, 2),
                    "noise_figure_db": round(b_nf - testbed_nf_offset, 2),
                    "input_power_dbm": round(current_signal_power, 2),
                    "output_power_dbm": round(b_out, 2),
                    "cumulative_ase_dbm": round(b_ase, 2),
                    "opm": bv_opm,
                    "transponder": bv_trx,
                }
                current_signal_power = b_out
                current_ase_dbm = b_ase

        dest_node = path_nodes[-1]
        final_span_idx = total_spans_all - 1

        dest_preamp_name = f"{dest_node}_Preamp"
        is_faulty_dest_preamp = (
            (fault_target_component == dest_preamp_name)
            or (fault_target_component == f"edfa_{final_span_idx}")
        )
        dest_preamp_deficit = edfa_pump_drop_db if is_faulty_dest_preamp else 0.0
        dest_preamp_nf = params["edfa_noise_figure_db"] + testbed_nf_offset + (4.5 if (is_faulty_dest_preamp and edfa_pump_drop_db > 0) else 0.0)

        nominal_rx_input = -nominal_span_loss_db
        preamp_nominal_gain = max(0.0, (TARGET_PREAMP_POWER_DBM + WSS_INSERTION_LOSS_NOMINAL) - nominal_rx_input)
        eff_dest_preamp_gain = max(0.0, min(preamp_nominal_gain, EDFA_MAX_GAIN) - dest_preamp_deficit)
        dest_preamp_out = compute_edfa_saturation(current_signal_power, eff_dest_preamp_gain, per_ch_psat_dbm)
        if (eff_dest_preamp_gain - (dest_preamp_out - current_signal_power)) > 1.2 or (extra_loss >= 6.0):
            saturated_amplifiers.append(dest_preamp_name)

        dest_preamp_loc_ase = ase_power_dbm(eff_dest_preamp_gain, dest_preamp_nf)
        p_ase_up = 10.0 ** (current_ase_dbm / 10.0)
        p_ase_loc = 10.0 ** (dest_preamp_loc_ase / 10.0)
        dest_preamp_ase = 10.0 * math.log10(max((p_ase_up * (10.0 ** (eff_dest_preamp_gain / 10.0))) + p_ase_loc, 1e-25))

        dpa_opm, dpa_trx = self._build_node_qot_monitors(
            signal_power_dbm=dest_preamp_out,
            ase_power_dbm_val=dest_preamp_ase,
            kerr_penalty_db=accumulated_kerr_penalty,
            evm_filter_sq=accumulated_evm_filter_sq,
            snr_b2b_db=params["transponder_snr_b2b_db"],
            jitter_db=jitter_db * 0.9,
            protection_active=protection_active,
            extra_snr_penalty_db=0.0,
            wander_db=wander_db,
            sensed_power_dbm=current_signal_power,
            bw_3db_ghz=current_bw_3db_ghz,
        )

        nodes_telemetry[dest_preamp_name] = {
            "role": "edfa_preamp",
            "masked": True,
            "carrier_node": dest_node,
            "span_index": final_span_idx,
            "gain_db": round(eff_dest_preamp_gain, 2),
            "noise_figure_db": round(dest_preamp_nf - testbed_nf_offset, 2),
            "input_power_dbm": round(current_signal_power, 2),
            "output_power_dbm": round(dest_preamp_out, 2),
            "cumulative_ase_dbm": round(dest_preamp_ase, 2),
            "opm": dpa_opm,
            "transponder": dpa_trx,
        }
        current_signal_power = dest_preamp_out
        current_ase_dbm = dest_preamp_ase

        dest_wss_name = f"{dest_node}_WSS"
        is_dest_wss_fault = (
            (fault_target_component == dest_wss_name)
            or (wss_target_component == dest_wss_name)
            or ((fault_detuning_ghz > 0.0 or fault_narrowing_ghz > 0.0) and accumulated_evm_filter_sq == 0.0)
        )
        total_filter_detuning = fault_detuning_ghz if is_dest_wss_fault else 0.0
        total_filter_narrowing = fault_narrowing_ghz if is_dest_wss_fault else 0.0
        wss_loss = WSS_INSERTION_LOSS_NOMINAL
        current_signal_power -= wss_loss
        current_ase_dbm -= wss_loss
        wss_evm_penalty = compute_wss_evm_penalty(total_filter_detuning, bandwidth_narrowing_ghz=total_filter_narrowing)
        accumulated_evm_filter_sq += wss_evm_penalty
        if is_dest_wss_fault and (total_filter_narrowing > 0.0 or total_filter_detuning > 0.0):
            bw_after_dwss, _ = compute_supergaussian_wss_response(
                total_filter_narrowing, total_filter_detuning, nominal_bw_ghz=current_bw_3db_ghz
            )
            current_bw_3db_ghz = min(current_bw_3db_ghz, bw_after_dwss)

        dwss_opm, dwss_trx = self._build_node_qot_monitors(
            signal_power_dbm=current_signal_power,
            ase_power_dbm_val=current_ase_dbm,
            kerr_penalty_db=accumulated_kerr_penalty,
            evm_filter_sq=accumulated_evm_filter_sq,
            snr_b2b_db=params["transponder_snr_b2b_db"],
            jitter_db=jitter_db * 0.95,
            protection_active=protection_active,
            extra_snr_penalty_db=accumulated_upstream_dsp_penalty_db,
            wander_db=wander_db,
            bw_3db_ghz=current_bw_3db_ghz,
        )

        nodes_telemetry[dest_wss_name] = {
            "role": "wss_roadm",
            "masked": True,
            "carrier_node": dest_node,
            "insertion_loss_db": wss_loss,
            "frequency_detuning_ghz": round(total_filter_detuning, 2),
            "passband_narrowing_ghz": round(total_filter_narrowing, 2),
            "filter_evm_penalty": round(wss_evm_penalty, 5),
            "opm": dwss_opm,
            "transponder": dwss_trx,
        }

        rx_opm, rx_trx = self._build_node_qot_monitors(
            signal_power_dbm=current_signal_power,
            ase_power_dbm_val=current_ase_dbm,
            kerr_penalty_db=accumulated_kerr_penalty,
            evm_filter_sq=accumulated_evm_filter_sq,
            snr_b2b_db=params["transponder_snr_b2b_db"],
            jitter_db=jitter_db,
            protection_active=protection_active,
            extra_snr_penalty_db=accumulated_upstream_dsp_penalty_db,
            wander_db=wander_db,
            bw_3db_ghz=current_bw_3db_ghz,
        )
        rx_opm["ar1_jitter_db"] = round(jitter_db, 4)

        rx_terminal_name = f"{dest_node}_Rx"
        nodes_telemetry[rx_terminal_name] = {
            "role": "receiver_terminal",
            "masked": False,
            "carrier_node": dest_node,
            "opm": rx_opm,
            "transponder": rx_trx,
        }

        has_cascaded_saturation = len(saturated_amplifiers) >= 1
        return {"t": t, "nodes": nodes_telemetry}, has_cascaded_saturation

    def _resolve_task_params(self, task_params: Optional[Dict[str, Any]]) -> Dict[str, float]:
        tp = dict(self.plant_params) if hasattr(self, "plant_params") and self.plant_params else {}
        if task_params:
            tp.update(task_params)
        return {
            "fiber_alpha_db_km": tp.get("fiber_alpha_db_km", tp.get("alpha_db_per_km", ALPHA_DB_PER_KM_NOMINAL)),
            "fiber_dispersion_ps_nm_km": tp.get("fiber_dispersion_ps_nm_km", tp.get("dispersion_d", DISPERSION_D_NOMINAL)),
            "fiber_pmd_coefficient": tp.get("fiber_pmd_coefficient", tp.get("d_pmd", D_PMD_NOMINAL)),
            "edfa_noise_figure_db": tp.get("edfa_noise_figure_db", tp.get("edfa_noise_figure", EDFA_NOISE_FIGURE_NOMINAL)),
            "edfa_psat_dbm": tp.get("edfa_psat_dbm", EDFA_PSAT_DBM_NOMINAL),
            "transponder_snr_b2b_db": tp.get("transponder_snr_b2b_db", TRANSPONDER_SNR_B2B_NOMINAL),
            "active_channels": int(tp.get("active_channels", 40)),
        }


def simulate_tensor_cascade(
    batch_span_losses: Any,
    batch_gains: Any,
    batch_nfs: Any,
    launch_power_dbm: float = 0.0,
    device: str = "cpu",
) -> Tuple[Any, Any]:
    if not TORCH_AVAILABLE:
        span_losses = np.asarray(batch_span_losses)
        gains = np.asarray(batch_gains)
        nfs = np.asarray(batch_nfs)
        net_gains_lin = 10.0 ** ((-span_losses + gains) / 10.0)
        local_ase_mw = 10.0 ** ((nfs + gains + LOG_ASE_TERM) / 10.0)

        total_ase_mw = np.zeros(span_losses.shape[0])
        for s in range(span_losses.shape[1]):
            total_ase_mw = (total_ase_mw * net_gains_lin[:, s]) + local_ase_mw[:, s]
        total_ase_dbm = 10.0 * np.log10(np.maximum(total_ase_mw, 1e-25))
        signal_dbm = launch_power_dbm + np.sum(-span_losses + gains, axis=1)
        return signal_dbm, total_ase_dbm

    dev = torch.device(device if (torch.cuda.is_available() and device == "cuda") else "cpu")
    losses_t = torch.as_tensor(batch_span_losses, dtype=torch.float32, device=dev)
    gains_t = torch.as_tensor(batch_gains, dtype=torch.float32, device=dev)
    nfs_t = torch.as_tensor(batch_nfs, dtype=torch.float32, device=dev)

    net_gains_lin = torch.pow(10.0, (-losses_t + gains_t) / 10.0)
    local_ase_mw = torch.pow(10.0, (nfs_t + gains_t + LOG_ASE_TERM) / 10.0)

    b_size, n_spans = losses_t.shape
    total_ase_mw = torch.zeros(b_size, dtype=torch.float32, device=dev)
    for s in range(n_spans):
        total_ase_mw = (total_ase_mw * net_gains_lin[:, s]) + local_ase_mw[:, s]

    total_ase_dbm = 10.0 * torch.log10(torch.clamp(total_ase_mw, min=1e-25))
    signal_dbm = launch_power_dbm + torch.sum(-losses_t + gains_t, dim=1)

    return signal_dbm, total_ase_dbm


def simulate_snapshot(
    simulator: Optional[OpticalPropagationSimulator] = None,
    topology: Optional[Any] = None,
    lightpath: Optional[List[str]] = None,
    t_sec: float = 0.0,
    ar1_state: Optional[Dict[str, float]] = None,
    fault_spans: Optional[Dict[str, float]] = None,
    fault_nf_scale: Optional[Dict[str, float]] = None,
    fault_wss_shifts: Optional[Dict[str, float]] = None,
    strict_targeting: bool = True,
    smooth_onset: bool = True,
    task_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    sim = simulator if simulator is not None else OpticalPropagationSimulator()
    path_nodes = list(lightpath) if lightpath else ["Node1", "Node2"]

    lengths: List[float] = []
    for u, v in zip(path_nodes[:-1], path_nodes[1:]):
        if topology is not None and hasattr(topology, "has_edge") and topology.has_edge(u, v):
            edge_data = topology[u][v]
            lengths.append(float(edge_data.get("length_km", edge_data.get("weight", 80.0))))
        else:
            lengths.append(80.0)
    if not lengths:
        lengths = [80.0]

    params = sim._resolve_task_params(task_params)

    fault_alpha_db = 0.0
    fault_target_component = "none"
    if fault_spans:
        for comp, val in fault_spans.items():
            f_val = float(val)
            if f_val > fault_alpha_db:
                fault_alpha_db = f_val
                fault_target_component = str(comp)

    fault_detuning_ghz = 0.0
    fault_narrowing_ghz = 0.0
    wss_target_component = None
    if fault_wss_shifts:
        for comp, val in fault_wss_shifts.items():
            f_val = float(val)
            if f_val > fault_narrowing_ghz or f_val > fault_detuning_ghz:
                fault_narrowing_ghz = f_val
                fault_detuning_ghz = f_val * 0.35
                wss_target_component = str(comp)
                if fault_target_component == "none":
                    fault_target_component = str(comp)

    edfa_pump_drop_db = 0.0
    if fault_nf_scale:
        for comp, val in fault_nf_scale.items():
            f_val = float(val)
            if f_val > 1.0:
                edfa_pump_drop_db = max(edfa_pump_drop_db, (f_val - 1.0) * 4.0)
                if fault_target_component == "none":
                    fault_target_component = str(comp)

    jitter_db = 0.0
    if ar1_state is not None:
        prev_n = ar1_state.get("prev_noise", 0.0)
        raw_n, proc_n = sample_ar1_jitter(prev_n, rng=getattr(sim, "rng", None))
        ar1_state["prev_noise"] = raw_n
        jitter_db = proc_n

    step_dict, has_cascaded_sat = sim._simulate_timestep_cascade(
        t=int(t_sec),
        path_nodes=path_nodes,
        link_lengths_km=lengths,
        params=params,
        fault_alpha_db=fault_alpha_db,
        fault_target_component=fault_target_component,
        fault_detuning_ghz=fault_detuning_ghz,
        fault_narrowing_ghz=fault_narrowing_ghz,
        edfa_pump_drop_db=edfa_pump_drop_db,
        protection_active=False,
        active_path_id="primary",
        jitter_db=jitter_db,
        wss_target_component=wss_target_component,
    )

    dest_rx_name = f"{path_nodes[-1]}_Rx"
    nodes_data = step_dict["nodes"]
    rx_node = nodes_data.get(dest_rx_name, {})
    rx_trx = rx_node.get("transponder", {})
    rx_opm = rx_node.get("opm", {})

    ber_val = float(rx_trx.get("pre_fec_ber", 1e-12))
    q_val = float(rx_trx.get("q_factor_db", 15.5))
    osnr_val = float(rx_opm.get("osnr_db", 25.0))
    accumulated_cd = sum(lengths) * params.get("fiber_dispersion_ps_nm_km", DISPERSION_D_NOMINAL)

    components: Dict[str, Dict[str, float]] = {}
    for comp_name, comp_data in nodes_data.items():
        opm = comp_data.get("opm", {})
        components[comp_name] = {
            "input_power_dbm": float(comp_data.get("input_power_dbm", opm.get("peak_power_dbm", -20.0))),
            "output_power_dbm": float(comp_data.get("output_power_dbm", opm.get("peak_power_dbm", 0.0))),
            "nf_db": float(comp_data.get("noise_figure_db", 6.0)),
            "gain_db": float(comp_data.get("gain_db", 0.0)),
            "filter_shift_ghz": float(comp_data.get("frequency_detuning_ghz", 0.0)),
        }

    return {
        "t": t_sec,
        "ber": ber_val,
        "q_factor_db": q_val,
        "osnr_eff_db": osnr_val,
        "osnr_ase_db": osnr_val,
        "osnr_nli_db": float(rx_opm.get("osnr_nli_db", 35.0)),
        "rx_power_dbm": float(rx_opm.get("peak_power_dbm", -18.0)),
        "pmd_dgd_ps": float(rx_trx.get("pmd_dgd_ps", 0.0)),
        "accumulated_cd_ps_nm": accumulated_cd,
        "has_cascaded_saturation": has_cascaded_sat,
        "components": components,
        "nodes": nodes_data,
    }
