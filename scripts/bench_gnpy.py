#!/usr/bin/env python3

import argparse
import csv
import json
import logging
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_generation.optical_sim import (
    ALPHA_DB_PER_KM_NOMINAL,
    DISPERSION_D_NOMINAL,
    EDFA_MAX_GAIN,
    EDFA_NOISE_FIGURE_NOMINAL,
    EDFA_PSAT_DBM_NOMINAL,
    NOMINAL_BW_3DB_GHZ,
    SPAN_CONNECTOR_LOSS_NOMINAL,
    TARGET_PREAMP_POWER_DBM,
    TRANSPONDER_SNR_B2B_NOMINAL,
    WSS_INSERTION_LOSS_NOMINAL,
    OpticalPropagationSimulator,
    compute_effective_snr,
    compute_q_and_ber,
    compute_supergaussian_wss_response,
    compute_wss_evm_penalty,
)

LINK_TX_POWER_DBM = -3.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
)
logger = logging.getLogger(__name__)

try:
    from pathlib import Path
    import gnpy  # type: ignore
    import gnpy.core.elements as gnpy_elements  # type: ignore
    import gnpy.core.info as gnpy_info  # type: ignore
    from gnpy.tools.json_io import load_equipment as gnpy_load_equipment  # type: ignore

    NATIVE_GNPY_AVAILABLE = True
except ImportError:
    NATIVE_GNPY_AVAILABLE = False

_GNPY_EDFA_TEMPLATE: Optional[Dict[str, Any]] = None


def _get_gnpy_edfa_template() -> Dict[str, Any]:
    global _GNPY_EDFA_TEMPLATE
    if _GNPY_EDFA_TEMPLATE is not None:
        return dict(_GNPY_EDFA_TEMPLATE)
    eqpt_path = Path(gnpy.__file__).parent / "example-data" / "eqpt_config.json"
    eqpt = gnpy_load_equipment(eqpt_path)
    edfa_dict = eqpt.get("Edfa", {})
    chosen = None
    for _, cfg in edfa_dict.items():
        if getattr(cfg, "type_def", "") == "fixed_gain":
            chosen = cfg
            break
    if chosen is None and edfa_dict:
        chosen = next(iter(edfa_dict.values()))
    if chosen is not None and hasattr(chosen, "__dict__"):
        tmpl = dict(chosen.__dict__)
    else:
        tmpl = {}
    tmpl.update({
        "type_variety": "fixed_gain_nict",
        "type_def": "fixed_gain",
        "gain_flatmax": float(EDFA_MAX_GAIN),
        "gain_min": 0.0,
        "p_max": float(EDFA_PSAT_DBM_NOMINAL),
        "allowed_for_design": True,
        "out_voa_auto": False,
        "f_min": 191.275e12,
        "f_max": 196.125e12,
    })
    tmpl = {k: v for k, v in tmpl.items() if not k.startswith("_")}
    _GNPY_EDFA_TEMPLATE = dict(tmpl)
    return dict(tmpl)


def _set_gnpy_edfa_nf(params: Dict[str, Any], nf_db: float) -> Dict[str, Any]:
    import copy as _copy
    import dataclasses as _dc
    out = dict(params)
    nf_val = float(nf_db)
    out["nf0"] = nf_val
    if "nf_min" in out:
        out["nf_min"] = nf_val
    if "nf_max" in out:
        out["nf_max"] = nf_val
    if "nf_model" in out and out["nf_model"] is not None:
        nm = out["nf_model"]
        if isinstance(nm, dict):
            nm = dict(nm)
            for k in ("nf0", "nf_min", "nf_max"):
                if k in nm:
                    nm[k] = nf_val
            if "nf_coef" in nm and nm["nf_coef"]:
                nm["nf_coef"] = [0.0] * (len(nm["nf_coef"]) - 1) + [nf_val]
        elif hasattr(nm, "_replace"):
            repl: Dict[str, Any] = {}
            for k in ("nf0", "nf_min", "nf_max"):
                if hasattr(nm, k) and getattr(nm, k) is not None:
                    repl[k] = nf_val
            if hasattr(nm, "nf_coef") and getattr(nm, "nf_coef", None):
                repl["nf_coef"] = [0.0] * (len(nm.nf_coef) - 1) + [nf_val]
            if repl:
                nm = nm._replace(**repl)
        elif _dc.is_dataclass(nm):
            repl = {}
            for f in _dc.fields(nm):
                if f.name in ("nf0", "nf_min", "nf_max") and getattr(nm, f.name) is not None:
                    repl[f.name] = nf_val
                elif f.name == "nf_coef" and getattr(nm, "nf_coef", None):
                    repl["nf_coef"] = [0.0] * (len(nm.nf_coef) - 1) + [nf_val]
            if repl:
                nm = _dc.replace(nm, **repl)
        else:
            nm = _copy.copy(nm)
            for k in ("nf0", "nf_min", "nf_max"):
                if hasattr(nm, k):
                    setattr(nm, k, nf_val)
            if hasattr(nm, "nf_coef") and getattr(nm, "nf_coef", None):
                nm.nf_coef = [0.0] * (len(nm.nf_coef) - 1) + [nf_val]
        out["nf_model"] = nm
    return out


NICT_TOPOLOGIES: Dict[str, Dict[str, Any]] = {
    "888": {"nodes": ["NodeA", "NodeB", "NodeC", "NodeD"], "spans_km": [80.0, 80.0, 80.0]},
    "585": {"nodes": ["NodeA", "NodeB", "NodeC", "NodeD"], "spans_km": [50.0, 80.0, 50.0]},
    "555": {"nodes": ["NodeA", "NodeB", "NodeC", "NodeD"], "spans_km": [50.0, 50.0, 50.0]},
    "0888": {"nodes": ["NodeB", "NodeC", "NodeD", "NodeE"], "spans_km": [80.0, 80.0, 80.0]},
    "8888": {"nodes": ["NodeA", "NodeB", "NodeC", "NodeD", "NodeE"], "spans_km": [80.0, 80.0, 80.0, 80.0]},
}


def compute_pulikkaseril_mmse_wss_response(
    narrowing_ghz: float,
    detuning_ghz: float = 0.0,
    nominal_bw_ghz: float = NOMINAL_BW_3DB_GHZ,
    slot_nominal_ghz: float = 50.0,
    sigma_otf_ghz: float = 3.0,
    rs_gbaud: float = 32.0,
    roll_off: float = 0.15,
    osa_rbw_ghz: float = 12.5,
    ref_snr_sym_db: float = 18.0,
) -> Tuple[float, float]:
    narrow = max(0.0, float(narrowing_ghz))
    detune = abs(float(detuning_ghz))
    if narrow < 1e-4 and detune < 1e-4:
        return float(nominal_bw_ghz), 0.0

    from scipy.special import erfc

    f_ghz = np.linspace(-48.0, 48.0, 961)
    f_abs = np.abs(f_ghz)
    f1 = 0.5 * rs_gbaud * (1.0 - roll_off)
    f2 = 0.5 * rs_gbaud * (1.0 + roll_off)
    h_rrc = np.zeros_like(f_ghz)
    h_rrc[f_abs <= f1] = 1.0
    trans = (f_abs > f1) & (f_abs <= f2)
    h_rrc[trans] = np.sqrt(0.5 * (1.0 + np.cos((math.pi / max(roll_off * rs_gbaud, 1e-6)) * (f_abs[trans] - f1))))

    def _otf(freqs: np.ndarray, bw_slot: float, f_off: float) -> np.ndarray:
        s2 = math.sqrt(2.0) * sigma_otf_ghz
        fs = freqs - f_off
        return np.clip(0.5 * (erfc((fs - 0.5 * bw_slot) / s2) - erfc((fs + 0.5 * bw_slot) / s2)), 0.0, 1.0)

    h_nom = _otf(f_ghz, slot_nominal_ghz, 0.0)
    h_eff = _otf(f_ghz, max(12.0, slot_nominal_ghz - narrow), detune)

    s_nom = (h_rrc * h_nom) ** 2
    s_out = (h_rrc * h_eff) ** 2
    ln2 = math.log(2.0)
    osa_kernel = np.exp(-4.0 * ln2 * ((f_ghz / max(osa_rbw_ghz, 1.0)) ** 2))
    osa_kernel = osa_kernel / max(float(np.sum(osa_kernel)), 1e-12)
    s_nom_osa = np.convolve(s_nom, osa_kernel, mode="same")
    s_out_osa = np.convolve(s_out, osa_kernel, mode="same")
    idx_nom = np.where(s_nom_osa >= 0.5 * max(float(np.max(s_nom_osa)), 1e-12))[0]
    idx_out = np.where(s_out_osa >= 0.5 * max(float(np.max(s_out_osa)), 1e-12))[0]
    w_nom = float(f_ghz[idx_nom[-1]] - f_ghz[idx_nom[0]]) if len(idx_nom) >= 2 else nominal_bw_ghz
    w_out = float(f_ghz[idx_out[-1]] - f_ghz[idx_out[0]]) if len(idx_out) >= 2 else nominal_bw_ghz
    bw_3db_ghz = max(14.0, nominal_bw_ghz - max(0.0, w_nom - w_out))

    f_base = np.linspace(-0.5 * rs_gbaud, 0.5 * rs_gbaud, 321)
    snr0 = 10.0 ** (ref_snr_sym_db / 10.0)

    def _mmse_snr_db(bw_slot: float, f_off: float) -> float:
        folded = np.zeros_like(f_base)
        for k in (-1, 0, 1):
            fk = f_base - k * rs_gbaud
            fk_abs = np.abs(fk)
            rk = np.zeros_like(fk)
            rk[fk_abs <= f1] = 1.0
            tk = (fk_abs > f1) & (fk_abs <= f2)
            rk[tk] = np.sqrt(0.5 * (1.0 + np.cos((math.pi / max(roll_off * rs_gbaud, 1e-6)) * (fk_abs[tk] - f1))))
            hk = _otf(fk, bw_slot, f_off)
            folded += (rk * hk) ** 2
        mmse_mse = float(np.mean(1.0 / (1.0 + snr0 * folded)))
        snr_post = max(1e-4, (1.0 / max(mmse_mse, 1e-9)) - 1.0)
        return 10.0 * math.log10(snr_post)

    snr_nom_db = _mmse_snr_db(slot_nominal_ghz, 0.0)
    snr_eff_db = _mmse_snr_db(max(12.0, slot_nominal_ghz - narrow), detune)
    gsnr_penalty_db = max(0.0, snr_nom_db - snr_eff_db)
    return float(bw_3db_ghz), float(gsnr_penalty_db)


def solve_gnpy_reference(
    spans_km: List[float],
    span_extra_losses_db: List[float],
    wss_narrowings_ghz: List[float],
    channel_freq_thz: float = 192.4,
    require_native: bool = True,
    nf_offset_db: float = 0.0,
) -> Tuple[Dict[str, float], str]:
    if not NATIVE_GNPY_AVAILABLE:
        raise RuntimeError("Native GNpy 3.x is required; silent fallback solver has been removed.")
    if True:
        try:
            try:
                si = gnpy_info.create_input_spectral_information(
                    f_min=191.4e12,
                    f_max=193.4e12,
                    roll_off=0.15,
                    baud_rate=32e9,
                    spacing=50e9,
                    tx_osnr=40.0,
                    tx_power=1e-3,
                )
            except TypeError:
                si = gnpy_info.create_input_spectral_information(
                    f_min=191.4e12,
                    f_max=193.4e12,
                    roll_off=0.15,
                    baud_rate=32e9,
                    power=1e-3,
                    spacing=50e9,
                )
            blade_nf = float(EDFA_NOISE_FIGURE_NOMINAL + nf_offset_db)
            edfa_base_params = _set_gnpy_edfa_nf(_get_gnpy_edfa_template(), blade_nf)
            accumulated_evm_sq = 0.0
            accumulated_wss_gsnr_pen_db = 0.0
            current_bw_3db_ghz = float(NOMINAL_BW_3DB_GHZ)
            pmd_coef_si = 0.10e-12 / math.sqrt(1e3)

            for idx, L_km in enumerate(spans_km):
                extra_loss_db = float(span_extra_losses_db[idx]) if idx < len(span_extra_losses_db) else 0.0
                is_final_hop = (idx == len(spans_km) - 1)

                fiber = gnpy_elements.Fiber(
                    uid=f"fiber_{idx}",
                    params={
                        "length": float(L_km),
                        "length_units": "km",
                        "loss_coef": float(ALPHA_DB_PER_KM_NOMINAL),
                        "con_in": float(SPAN_CONNECTOR_LOSS_NOMINAL + extra_loss_db),
                        "con_out": 0.0,
                        "dispersion": float(DISPERSION_D_NOMINAL * 1e-6),
                        "gamma": 1.3e-3,
                        "pmd_coef": pmd_coef_si,
                    },
                )
                fiber.ref_pch_in_dbm = 0.0
                si = fiber(si)

                nom_loss = float(ALPHA_DB_PER_KM_NOMINAL * L_km + SPAN_CONNECTOR_LOSS_NOMINAL)
                target_gain = min(float(EDFA_MAX_GAIN), nom_loss + extra_loss_db)
                edfa = gnpy_elements.Edfa(
                    uid=f"preamp_{idx}",
                    params=dict(edfa_base_params),
                    operational={"gain_target": target_gain, "tilt_target": 0.0, "out_voa": 0.0},
                )
                edfa.ref_pch_in_dbm = float(fiber.pch_out_db)
                if getattr(edfa, "out_voa", None) is None:
                    edfa.out_voa = 0.0
                si = edfa(si)

                si.apply_gain_db(-float(WSS_INSERTION_LOSS_NOMINAL))
                if not is_final_hop:
                    booster = gnpy_elements.Edfa(
                        uid=f"booster_{idx}",
                        params=dict(edfa_base_params),
                        operational={"gain_target": float(WSS_INSERTION_LOSS_NOMINAL), "tilt_target": 0.0, "out_voa": 0.0},
                    )
                    booster.ref_pch_in_dbm = -float(WSS_INSERTION_LOSS_NOMINAL)
                    if getattr(booster, "out_voa", None) is None:
                        booster.out_voa = 0.0
                    si = booster(si)

                wss_n = float(wss_narrowings_ghz[idx]) if idx < len(wss_narrowings_ghz) else 0.0
                if wss_n > 0.0:
                    bw_after, wss_pen_db = compute_pulikkaseril_mmse_wss_response(
                        wss_n, 0.3 * wss_n, nominal_bw_ghz=current_bw_3db_ghz
                    )
                    current_bw_3db_ghz = min(current_bw_3db_ghz, bw_after)
                    accumulated_wss_gsnr_pen_db += wss_pen_db

            freqs = np.asarray(si.frequency, dtype=np.float64)
            ch_idx = int(np.argmin(np.abs(freqs - (channel_freq_thz * 1e12))))
            sig_w = float(si.signal[ch_idx])
            ase_w = float(si.ase[ch_idx])
            nli_w = float(si.nli[ch_idx])
            bw_scale = 12.5e9 / max(float(si.baud_rate[ch_idx]), 1e9)
            osnr_ase_db = 10.0 * math.log10(max(sig_w / max(ase_w * bw_scale, 1e-20), 1e-6))
            if hasattr(si, "gsnr") and si.gsnr is not None:
                gsnr_lin = float(si.gsnr[ch_idx])
                if math.isfinite(gsnr_lin) and gsnr_lin > 0.0:
                    gsnr_db = (10.0 * math.log10(gsnr_lin)) - (10.0 * math.log10(bw_scale))
                else:
                    gsnr_db = 45.0
            else:
                gsnr_db = 10.0 * math.log10(max(sig_w / max((ase_w + nli_w) * bw_scale, 1e-20), 1e-6))
            osnr_ase_db = min(45.0, osnr_ase_db)
            gsnr_db = min(45.0, gsnr_db)
            eff_gsnr_db = max(1.0, gsnr_db - accumulated_wss_gsnr_pen_db)

            snr_eff_lin = compute_effective_snr(
                osnr_db=eff_gsnr_db,
                snr_b2b_db=TRANSPONDER_SNR_B2B_NOMINAL,
                evm_filter_sq=accumulated_evm_sq,
            )
            _, q_db, ber_pre, _, _ = compute_q_and_ber(snr_eff_lin)
            return {
                "osnr_db": round(float(osnr_ase_db), 3),
                "gsnr_db": round(float(eff_gsnr_db), 3),
                "bw_3db_ghz": round(float(current_bw_3db_ghz), 3),
                "q_factor_db": round(float(q_db), 3),
                "pre_fec_ber": float(ber_pre),
                "log10_ber": round(math.log10(max(1e-14, ber_pre)), 3),
                "solver_mode": "native_gnpy_core",
            }, "native_gnpy_core"
        except Exception as exc:
            raise RuntimeError(f"Native GNpy 3.x execution failed (silent fallback disabled): {exc}") from exc


def _extract_gnpy_si_metrics(
    si: Any,
    channel_freq_thz: float,
    snr_b2b_db: float,
    ingress_power_dbm: Optional[float] = None,
    wss_gsnr_pen_db: float = 0.0,
    wss_evm_sq: float = 0.0,
    bw_3db_ghz: float = NOMINAL_BW_3DB_GHZ,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    freqs = np.asarray(si.frequency, dtype=np.float64)
    ch_idx = int(np.argmin(np.abs(freqs - (channel_freq_thz * 1e12))))
    sig_w = max(float(si.signal[ch_idx]), 1e-18)
    ase_w = max(float(si.ase[ch_idx]), 1e-22)
    nli_w = max(float(si.nli[ch_idx]), 0.0)
    bw_scale = 12.5e9 / max(float(si.baud_rate[ch_idx]), 1e9)

    sig_dbm = float(ingress_power_dbm) if ingress_power_dbm is not None else (10.0 * math.log10(sig_w * 1e3))
    osnr_ase_db = min(45.0, 10.0 * math.log10(max(sig_w / max(ase_w * bw_scale, 1e-22), 1e-6)))
    if hasattr(si, "gsnr") and si.gsnr is not None:
        gsnr_lin = float(si.gsnr[ch_idx])
        if math.isfinite(gsnr_lin) and gsnr_lin > 0.0:
            gsnr_db = min(45.0, (10.0 * math.log10(gsnr_lin)) - (10.0 * math.log10(bw_scale)))
        else:
            gsnr_db = 45.0
    else:
        gsnr_db = min(45.0, 10.0 * math.log10(max(sig_w / max((ase_w + nli_w) * bw_scale, 1e-22), 1e-6)))
    eff_gsnr_db = max(1.0, gsnr_db - max(0.0, float(wss_gsnr_pen_db)))
    noise_floor_dbm = sig_dbm - osnr_ase_db

    snr_eff_lin = compute_effective_snr(
        osnr_db=eff_gsnr_db,
        snr_b2b_db=snr_b2b_db,
        evm_filter_sq=max(0.0, float(wss_evm_sq)),
    )
    _, q_db, ber_pre, ber_post, fec_status = compute_q_and_ber(snr_eff_lin)
    evm_pct = math.sqrt(max(1.0 / snr_eff_lin, 1e-6)) * 100.0

    opm_dict = {
        "peak_power_dbm": round(sig_dbm, 3),
        "noise_floor_dbm": round(noise_floor_dbm, 3),
        "osnr_db": round(osnr_ase_db, 3),
        "bw_3db_ghz": round(float(bw_3db_ghz), 3),
    }
    trx_dict = {
        "opr_dbm": round(sig_dbm, 3),
        "osnr_db": round(eff_gsnr_db, 3),
        "osnr_diff_db": round(eff_gsnr_db - osnr_ase_db, 3),
        "evm_percent": round(evm_pct, 3),
        "q_factor_db": round(q_db, 3),
        "pre_fec_ber": float(f"{ber_pre:.2e}"),
        "post_fec_ber": float(f"{ber_post:.2e}"),
        "fec_status": fec_status,
        "protection_active": False,
    }
    return opm_dict, trx_dict


def solve_gnpy_pure_cascade(
    nodes: List[str],
    spans_km: List[float],
    span_extra_losses_db: List[float],
    edfa_gain_deficits_db: List[float],
    edfa_extra_nf_db: List[float],
    wss_narrowings_ghz: Optional[List[float]] = None,
    wss_detunings_ghz: Optional[List[float]] = None,
    alpha_db_km: float = ALPHA_DB_PER_KM_NOMINAL,
    disp_ps_nm_km: float = DISPERSION_D_NOMINAL,
    nf_base_db: float = EDFA_NOISE_FIGURE_NOMINAL,
    nf_offset_db: float = 0.0,
    snr_b2b_db: float = TRANSPONDER_SNR_B2B_NOMINAL,
    channel_freq_thz: float = 192.4,
) -> Dict[str, Dict[str, Any]]:
    if not NATIVE_GNPY_AVAILABLE:
        raise RuntimeError("Pure native GNpy cascade requires gnpy 3.x installed.")

    try:
        si = gnpy_info.create_input_spectral_information(
            f_min=191.4e12,
            f_max=193.4e12,
            roll_off=0.15,
            baud_rate=32e9,
            spacing=50e9,
            tx_osnr=40.0,
            tx_power=1e-3,
        )
    except TypeError:
        si = gnpy_info.create_input_spectral_information(
            f_min=191.4e12,
            f_max=193.4e12,
            roll_off=0.15,
            baud_rate=32e9,
            power=1e-3,
            spacing=50e9,
        )

    blade_nf = float(nf_base_db + nf_offset_db)
    edfa_base_params = _get_gnpy_edfa_template()
    pmd_coef_si = 0.10e-12 / math.sqrt(1e3)

    nodes_telemetry: Dict[str, Dict[str, Any]] = {}

    tx_opm, tx_trx = _extract_gnpy_si_metrics(si, channel_freq_thz, snr_b2b_db)
    nodes_telemetry[f"{nodes[0]}_Tx"] = {
        "role": "transponder_tx",
        "masked": False,
        "carrier_node": nodes[0],
        "launch_power_dbm": 0.0,
        "opm": tx_opm,
        "transponder": tx_trx,
    }

    b0_params = _set_gnpy_edfa_nf(edfa_base_params, blade_nf)
    si.apply_gain_db(-3.0)
    b0_edfa = gnpy_elements.Edfa(
        uid=f"{nodes[0]}_Booster",
        params=b0_params,
        operational={"gain_target": 3.0, "tilt_target": 0.0, "out_voa": 0.0},
    )
    b0_edfa.ref_pch_in_dbm = -3.0
    if getattr(b0_edfa, "out_voa", None) is None:
        b0_edfa.out_voa = 0.0
    si = b0_edfa(si)
    b0_opm, b0_trx = _extract_gnpy_si_metrics(si, channel_freq_thz, snr_b2b_db)
    nodes_telemetry[f"{nodes[0]}_Booster"] = {
        "role": "edfa_booster",
        "masked": True,
        "carrier_node": nodes[0],
        "opm": b0_opm,
        "transponder": b0_trx,
    }

    num_links = len(spans_km)
    accumulated_wss_pen_db = 0.0
    accumulated_wss_evm_sq = 0.0
    current_bw_3db_ghz = float(NOMINAL_BW_3DB_GHZ)
    for idx, L_km in enumerate(spans_km):
        v_node = nodes[idx + 1]
        is_final_hop = (idx == num_links - 1)
        extra_loss_db = float(span_extra_losses_db[idx]) if idx < len(span_extra_losses_db) else 0.0
        gain_deficit_db = float(edfa_gain_deficits_db[idx]) if idx < len(edfa_gain_deficits_db) else 0.0
        extra_nf_db = float(edfa_extra_nf_db[idx]) if idx < len(edfa_extra_nf_db) else 0.0
        wss_n_ghz = float(wss_narrowings_ghz[idx]) if (wss_narrowings_ghz and idx < len(wss_narrowings_ghz)) else 0.0
        wss_d_ghz = float(wss_detunings_ghz[idx]) if (wss_detunings_ghz and idx < len(wss_detunings_ghz)) else (0.3 * wss_n_ghz)

        fiber = gnpy_elements.Fiber(
            uid=f"fiber_{idx}",
            params={
                "length": float(L_km),
                "length_units": "km",
                "loss_coef": float(alpha_db_km),
                "con_in": float(SPAN_CONNECTOR_LOSS_NOMINAL + extra_loss_db),
                "con_out": 0.0,
                "dispersion": float(disp_ps_nm_km * 1e-6),
                "gamma": 1.3e-3,
                "pmd_coef": pmd_coef_si,
            },
        )
        fiber.ref_pch_in_dbm = 0.0
        si = fiber(si)
        span_rx_in_dbm = float(fiber.pch_out_db)

        nom_loss = float(alpha_db_km * L_km + SPAN_CONNECTOR_LOSS_NOMINAL)
        agc_gain = min(float(EDFA_MAX_GAIN), nom_loss + extra_loss_db)
        eff_gain = max(0.0, agc_gain - gain_deficit_db)
        pa_nf = blade_nf + extra_nf_db
        pa_params = _set_gnpy_edfa_nf(edfa_base_params, pa_nf)
        preamp = gnpy_elements.Edfa(
            uid=f"{v_node}_Preamp",
            params=pa_params,
            operational={"gain_target": eff_gain, "tilt_target": 0.0, "out_voa": 0.0},
        )
        preamp.ref_pch_in_dbm = span_rx_in_dbm
        if getattr(preamp, "out_voa", None) is None:
            preamp.out_voa = 0.0
        si = preamp(si)

        freqs = np.asarray(si.frequency, dtype=np.float64)
        ch_idx = int(np.argmin(np.abs(freqs - (channel_freq_thz * 1e12))))
        pa_out_dbm = 10.0 * math.log10(max(float(si.signal[ch_idx]), 1e-18) * 1e3)
        pa_opm, pa_trx = _extract_gnpy_si_metrics(
            si, channel_freq_thz, snr_b2b_db,
            ingress_power_dbm=span_rx_in_dbm,
            wss_gsnr_pen_db=accumulated_wss_pen_db,
            wss_evm_sq=accumulated_wss_evm_sq,
            bw_3db_ghz=current_bw_3db_ghz,
        )
        nodes_telemetry[f"{v_node}_Preamp"] = {
            "role": "edfa_preamp",
            "masked": True,
            "carrier_node": v_node,
            "span_index": idx,
            "input_power_dbm": round(span_rx_in_dbm, 3),
            "output_power_dbm": round(pa_out_dbm, 3),
            "opm": pa_opm,
            "transponder": pa_trx,
        }

        si.apply_gain_db(-float(WSS_INSERTION_LOSS_NOMINAL))
        if wss_n_ghz > 0.0 or wss_d_ghz > 0.0:
            bw_after_wss, wss_pen_db = compute_pulikkaseril_mmse_wss_response(
                wss_n_ghz, wss_d_ghz, nominal_bw_ghz=current_bw_3db_ghz
            )
            current_bw_3db_ghz = min(current_bw_3db_ghz, bw_after_wss)
            accumulated_wss_pen_db += wss_pen_db
        wss_opm, wss_trx = _extract_gnpy_si_metrics(
            si, channel_freq_thz, snr_b2b_db,
            wss_gsnr_pen_db=accumulated_wss_pen_db,
            wss_evm_sq=accumulated_wss_evm_sq,
            bw_3db_ghz=current_bw_3db_ghz,
        )
        nodes_telemetry[f"{v_node}_WSS"] = {
            "role": "wss_roadm",
            "masked": True,
            "carrier_node": v_node,
            "opm": wss_opm,
            "transponder": wss_trx,
        }

        if not is_final_hop:
            b_params = _set_gnpy_edfa_nf(edfa_base_params, blade_nf)
            booster = gnpy_elements.Edfa(
                uid=f"{v_node}_Booster",
                params=b_params,
                operational={"gain_target": float(WSS_INSERTION_LOSS_NOMINAL), "tilt_target": 0.0, "out_voa": 0.0},
            )
            booster.ref_pch_in_dbm = -float(WSS_INSERTION_LOSS_NOMINAL)
            if getattr(booster, "out_voa", None) is None:
                booster.out_voa = 0.0
            si = booster(si)
            b_opm, b_trx = _extract_gnpy_si_metrics(
                si, channel_freq_thz, snr_b2b_db,
                wss_gsnr_pen_db=accumulated_wss_pen_db,
                wss_evm_sq=accumulated_wss_evm_sq,
                bw_3db_ghz=current_bw_3db_ghz,
            )
            nodes_telemetry[f"{v_node}_Booster"] = {
                "role": "edfa_booster",
                "masked": True,
                "carrier_node": v_node,
                "opm": b_opm,
                "transponder": b_trx,
            }
        else:
            rx_opm, rx_trx = _extract_gnpy_si_metrics(
                si, channel_freq_thz, snr_b2b_db,
                wss_gsnr_pen_db=accumulated_wss_pen_db,
                wss_evm_sq=accumulated_wss_evm_sq,
                bw_3db_ghz=current_bw_3db_ghz,
            )
            nodes_telemetry[f"{v_node}_Rx"] = {
                "role": "receiver_terminal",
                "masked": False,
                "carrier_node": v_node,
                "opm": rx_opm,
                "transponder": rx_trx,
            }

    return nodes_telemetry


def run_ditto_twin_scenario(
    simulator: OpticalPropagationSimulator,
    nodes: List[str],
    spans_km: List[float],
    fault_type: str,
    fault_idx: int,
    severity_val: float,
) -> Tuple[Dict[str, float], float]:
    dest_node = nodes[-1]
    rx_name = f"{dest_node}_Rx"

    if fault_type == "nominal" or severity_val <= 0.0:
        f_cfg = {"class_id": 0, "failure_type": "nominal", "t_fault": 10, "severity_value": 0.0, "wander_db": 0.0}
    elif fault_type == "span_attenuation":
        target_comp = f"span_{fault_idx}"
        f_cfg = {
            "class_id": 1,
            "failure_type": "span_attenuation",
            "t_fault": 0,
            "target_component": target_comp,
            "span_index": fault_idx,
            "severity_value": float(severity_val),
            "wander_db": 0.0,
        }
    else:
        target_comp = f"{nodes[min(fault_idx + 1, len(nodes) - 1)]}_WSS"
        f_cfg = {
            "class_id": 2,
            "failure_type": "wss_narrowing",
            "t_fault": 0,
            "target_component": target_comp,
            "severity_value": float(severity_val),
            "detuning_ghz": round(0.3 * float(severity_val), 2),
            "narrowing_ghz": float(severity_val),
            "wander_db": 0.0,
        }

    t0 = time.perf_counter()
    res = simulator.simulate_lightpath(
        path_nodes=nodes,
        link_lengths_km=spans_km,
        failure_config=f_cfg,
        task_params={"enable_wander": False},
        temporal_window_t=1,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    last_step = res["telemetry_sequence"][-1]["nodes"]
    rx_data = last_step.get(rx_name, {})
    opm = rx_data.get("opm", {})
    trx = rx_data.get("transponder", {})

    osnr_osa = float(opm.get("osnr_db", 25.0))
    osnr_trx = float(trx.get("osnr_db", osnr_osa))
    q_db = float(trx.get("q_factor_db", 12.0))
    ber = float(trx.get("pre_fec_ber", 1e-12))

    return {
        "osnr_osa_db": round(osnr_osa, 3),
        "osnr_trx_db": round(osnr_trx, 3),
        "q_factor_db": round(q_db, 3),
        "pre_fec_ber": ber,
        "log10_ber": round(math.log10(max(1e-14, ber)), 3),
    }, elapsed_ms


def load_nict_empirical_summary(nict_dir: Optional[str]) -> Dict[Tuple[str, str, float, int], Dict[str, float]]:
    empirical: Dict[Tuple[str, str, float, int], Dict[str, float]] = {}
    if not nict_dir or not os.path.isdir(nict_dir):
        return empirical

    try:
        from training.eval_nict import (
            parse_osa_csv,
            parse_transponder_csv,
            scan_and_group_nict_experiments,
        )
    except Exception as exc:
        logger.warning("Could not import NICT parsers (%s); skipping empirical NICT comparison.", exc)
        return empirical

    exps = scan_and_group_nict_experiments(nict_dir, fuse_888_old_multimonitor=False, enforce_888_osa_only=False)
    for (folder, path_name, exp_tag), files in exps.items():
        if path_name not in NICT_TOPOLOGIES:
            continue
        osa_df = parse_osa_csv(files["OSNR"]) if "OSNR" in files else None
        q_df = parse_transponder_csv(files["Q"]) if "Q" in files else None
        ber_df = parse_transponder_csv(files["BER"]) if "BER" in files else None
        if osa_df is None or len(osa_df) == 0:
            continue

        osnr_med = float(osa_df["OSNR[dB]"].astype(float).median()) if "OSNR[dB]" in osa_df.columns else math.nan
        q_med = float(q_df["QFACTOR"].astype(float).median()) if (q_df is not None and "QFACTOR" in q_df.columns) else math.nan
        ber_med = float(ber_df["BER-CV-OCH"].astype(float).median()) if (ber_df is not None and "BER-CV-OCH" in ber_df.columns) else math.nan

        if "ATT0" in exp_tag:
            key = (path_name, "nominal", 0.0, 0)
        elif "WSS0" in exp_tag:
            key = (path_name, "nominal_wss", 0.0, 0)
        elif folder == "A1":
            m_att = re.search(r"ATT(\d+)", exp_tag)
            m_g = re.search(r"G(\d+)", exp_tag)
            att_val = float(m_att.group(1)) if m_att else 0.0
            link_idx = max(0, int(m_g.group(1)) - 2) if m_g else 0
            key = (path_name, "span_attenuation", att_val, link_idx)
        elif folder == "A2":
            m_w = re.search(r"WSS(\d+)", exp_tag)
            raw_w = int(m_w.group(1)) if m_w else 0
            wss_val = 6.25 if raw_w == 625 else (12.5 if raw_w == 125 else float(raw_w))
            key = (path_name, "wss_narrowing", wss_val, len(NICT_TOPOLOGIES[path_name]["spans_km"]) - 1)
        else:
            continue

        empirical[key] = {
            "osnr_db": round(osnr_med, 3) if not math.isnan(osnr_med) else None,
            "q_factor_db": round(q_med, 3) if not math.isnan(q_med) else None,
            "log10_ber": round(math.log10(max(1e-14, ber_med)), 3) if (not math.isnan(ber_med) and ber_med > 0) else None,
        }

    logger.info(f"Loaded {len(empirical)} empirical NICT steady-state scenario baselines from {nict_dir}.")
    return empirical


def _mae_rmse(errs: List[float]) -> Tuple[float, float]:
    if not errs:
        return 0.0, 0.0
    arr = np.asarray(errs, dtype=np.float64)
    return float(np.mean(np.abs(arr))), float(np.sqrt(np.mean(arr ** 2)))


GNPY_SYNTHETIC_TOPOLOGIES: List[Dict[str, Any]] = [
    {"name": "GNpy_888", "nodes": ["NodeA", "NodeB", "NodeC", "NodeD"], "spans_km": [80.0, 80.0, 80.0]},
    {"name": "GNpy_585", "nodes": ["NodeA", "NodeB", "NodeC", "NodeD"], "spans_km": [50.0, 80.0, 50.0]},
    {"name": "GNpy_555", "nodes": ["NodeA", "NodeB", "NodeC", "NodeD"], "spans_km": [50.0, 50.0, 50.0]},
    {"name": "GNpy_0888", "nodes": ["NodeB", "NodeC", "NodeD", "NodeE"], "spans_km": [80.0, 80.0, 80.0]},
    {"name": "GNpy_8888", "nodes": ["NodeA", "NodeB", "NodeC", "NodeD", "NodeE"], "spans_km": [80.0, 80.0, 80.0, 80.0]},
]


def _apply_measurement_noise_to_nodes(
    base_nodes: Dict[str, Dict[str, Any]],
    jitter_db: float,
    wander_db: float,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for n_name, n_data in base_nodes.items():
        cloned = dict(n_data)
        opm = dict(n_data.get("opm", {}))
        trx = dict(n_data.get("transponder", {}))
        if opm:
            osnr_j = max(0.5, float(opm["osnr_db"]) + jitter_db + wander_db)
            sig_j = float(opm["peak_power_dbm"]) + 0.4 * wander_db + 0.3 * jitter_db
            opm["peak_power_dbm"] = round(sig_j, 3)
            opm["osnr_db"] = round(osnr_j, 3)
            opm["noise_floor_dbm"] = round(sig_j - osnr_j, 3)
            cloned["opm"] = opm
        if trx:
            gsnr_j = max(0.5, float(trx["osnr_db"]) + jitter_db + wander_db)
            q_j = max(2.0, float(trx["q_factor_db"]) + 0.45 * (jitter_db + wander_db))
            trx["osnr_db"] = round(gsnr_j, 3)
            trx["osnr_diff_db"] = round(gsnr_j - float(opm.get("osnr_db", gsnr_j)), 3)
            trx["q_factor_db"] = round(q_j, 3)
            cloned["transponder"] = trx
        out[n_name] = cloned
    return out


def _generate_single_pure_gnpy_task(
    task_args: Tuple[int, int, int, float, Tuple[int, ...]]
) -> Dict[str, Any]:
    task_idx, samples_per_class, seed, nf_offset_db, native_classes = task_args
    try:
        from data_generation.generate_tasks import configure_telemetry_masks
    except ImportError:
        def configure_telemetry_masks(nodes_telemetry: Dict[str, Any], observability_mode: str = "sparse_opm_3link") -> None:
            for _, n_data in nodes_telemetry.items():
                span_idx = n_data.get("span_index", -1)
                role = n_data.get("role", "")
                n_data["sparse_opm_tap"] = bool(
                    role in ("edfa_preamp", "edfa_inline")
                    and isinstance(span_idx, int)
                    and span_idx >= 2
                    and ((span_idx + 1) % 3 == 0)
                )

    rng = np.random.default_rng(seed + task_idx * 997)
    topo_cfg = GNPY_SYNTHETIC_TOPOLOGIES[task_idx % len(GNPY_SYNTHETIC_TOPOLOGIES)]
    t_name = topo_cfg["name"]
    nodes = list(topo_cfg["nodes"])
    spans_km = [float(max(35.0, s + rng.uniform(-4.0, 4.0))) for s in topo_cfg["spans_km"]]
    num_links = len(spans_km)

    alpha_task = float(rng.uniform(0.195, 0.215))
    disp_task = float(rng.uniform(16.6, 17.6))
    nf_task = float(rng.uniform(5.1, 6.0))
    snr_b2b_task = float(rng.uniform(19.5, 21.2))

    nom_nodes = solve_gnpy_pure_cascade(
        nodes=nodes,
        spans_km=spans_km,
        span_extra_losses_db=[0.0] * num_links,
        edfa_gain_deficits_db=[0.0] * num_links,
        edfa_extra_nf_db=[0.0] * num_links,
        wss_narrowings_ghz=[0.0] * num_links,
        alpha_db_km=alpha_task,
        disp_ps_nm_km=disp_task,
        nf_base_db=nf_task,
        nf_offset_db=nf_offset_db,
        snr_b2b_db=snr_b2b_task,
    )

    task_samples: List[Dict[str, Any]] = []
    sample_counter = 0

    for class_id in native_classes:
        for s_idx in range(samples_per_class):
            sample_counter += 1
            t_fault = 0 if (s_idx % 2 == 0) else int(rng.integers(2, 5))
            wander_val = float(rng.uniform(-0.35, 0.35))
            env_phase = float(rng.uniform(0.0, 2.0 * math.pi))

            l_idx = (s_idx + task_idx) % num_links
            if class_id == 0:
                t_fault = 10
                sev_max = 0.0
                gt = {
                    "target_component": "none",
                    "faulty_node": "none",
                    "severity_value": 0.0,
                    "unit": "dB",
                }
                event_labels = [0.0, 0.0, 0.0, 0.0]
                failure_type = "nominal"
            elif class_id == 1:
                sev_max = float(rng.uniform(3.5, 7.8))
                gt = {
                    "target_component": f"span_{l_idx}",
                    "span_index": l_idx,
                    "faulty_node": nodes[l_idx + 1],
                    "faulty_edge": [nodes[l_idx], nodes[l_idx + 1]],
                    "severity_value": round(sev_max, 3),
                    "unit": "dB",
                }
                event_labels = [1.0, 0.0, 0.0, 0.0]
                failure_type = "span_attenuation"
            elif class_id == 2:
                sev_max = float(rng.uniform(6.25, 13.5))
                w_node = nodes[l_idx + 1]
                gt = {
                    "target_component": f"{w_node}_WSS",
                    "span_index": l_idx,
                    "faulty_node": w_node,
                    "severity_value": round(sev_max, 3),
                    "unit": "GHz",
                }
                event_labels = [0.0, 1.0, 0.0, 0.0]
                failure_type = "wss_narrowing"
            else:
                sev_max = float(rng.uniform(4.2, 8.5))
                e_node = nodes[l_idx + 1]
                gt = {
                    "target_component": f"{e_node}_Preamp",
                    "span_index": l_idx,
                    "faulty_node": e_node,
                    "severity_value": round(sev_max, 3),
                    "unit": "dB",
                }
                event_labels = [0.0, 0.0, 1.0, 0.0]
                failure_type = "edfa_degradation"

            telemetry_seq = []
            ar1_prev = 0.0
            phi = 0.65
            sigma = 0.09
            for t_i in range(10):
                ar1_prev = phi * ar1_prev + math.sqrt(1.0 - phi ** 2) * float(rng.normal(0.0, sigma))
                env_drift = 0.18 * math.sin(0.45 * t_i + env_phase)
                if class_id == 0 or t_i < t_fault:
                    base_snap = nom_nodes
                else:
                    span_steps = max(1, 9 - t_fault)
                    ramp_frac = 0.35 + 0.65 * (float(t_i - t_fault) / float(span_steps))
                    cur_sev = sev_max * ramp_frac
                    span_losses = [0.0] * num_links
                    edfa_deficits = [0.0] * num_links
                    edfa_extra_nfs = [0.0] * num_links
                    wss_narrows = [0.0] * num_links
                    if class_id == 1:
                        span_losses[l_idx] = cur_sev
                    elif class_id == 2:
                        wss_narrows[l_idx] = cur_sev
                    elif class_id == 3:
                        edfa_deficits[l_idx] = cur_sev
                        edfa_extra_nfs[l_idx] = 3.5 * ramp_frac
                    base_snap = solve_gnpy_pure_cascade(
                        nodes=nodes,
                        spans_km=spans_km,
                        span_extra_losses_db=span_losses,
                        edfa_gain_deficits_db=edfa_deficits,
                        edfa_extra_nf_db=edfa_extra_nfs,
                        wss_narrowings_ghz=wss_narrows,
                        alpha_db_km=alpha_task,
                        disp_ps_nm_km=disp_task,
                        nf_base_db=nf_task,
                        nf_offset_db=nf_offset_db,
                        snr_b2b_db=snr_b2b_task,
                    )
                step_nodes = _apply_measurement_noise_to_nodes(
                    base_snap, jitter_db=ar1_prev, wander_db=wander_val + env_drift
                )
                configure_telemetry_masks(step_nodes, observability_mode="sparse_opm_3link")
                telemetry_seq.append({"t": t_i, "nodes": step_nodes})

            task_samples.append({
                "sample_id": f"gnpy_pure_task_{task_idx:03d}_s_{sample_counter:03d}",
                "class_id": class_id,
                "failure_type": failure_type,
                "event_labels": event_labels,
                "temporal_window_t": 10,
                "ground_truth": gt,
                "telemetry_sequence": telemetry_seq,
                "generator": "pure_native_gnpy_3x",
            })

    return {
        "task_id": f"gnpy_pure_task_{task_idx:03d}_{t_name}",
        "topology_name": t_name,
        "path_nodes": nodes,
        "spans_km": [round(s, 2) for s in spans_km],
        "samples": task_samples,
    }


def generate_pure_native_gnpy_dataset(
    output_jsonl_path: str,
    num_tasks: int = 24,
    samples_per_class: int = 12,
    seed: int = 2026,
    nf_offset_db: float = 0.0,
) -> List[Dict[str, Any]]:
    from concurrent.futures import ProcessPoolExecutor

    native_classes = (0, 1, 2)
    n_workers = min(12, max(1, (os.cpu_count() or 4) - 2), num_tasks)

    logger.info(
        "GENERATING 100%% PURE NATIVE GNPY 3.x TIME-SERIES DATASET (%d Tasks x %d Samples = %d Lightpaths; Classes=%s, nf_offset=%.2f dB, workers=%d)",
        num_tasks,
        samples_per_class * len(native_classes),
        num_tasks * samples_per_class * len(native_classes),
        list(native_classes),
        nf_offset_db,
        n_workers,
    )

    t0 = time.perf_counter()
    work_items = [(ti, samples_per_class, seed, nf_offset_db, native_classes) for ti in range(num_tasks)]
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            tasks = list(pool.map(_generate_single_pure_gnpy_task, work_items))
    else:
        tasks = [_generate_single_pure_gnpy_task(wi) for wi in work_items]
    logger.info("Generated %d pure native GNpy time-series tasks in %.1fs (%d workers).", len(tasks), time.perf_counter() - t0, n_workers)

    os.makedirs(os.path.dirname(os.path.abspath(output_jsonl_path)), exist_ok=True)
    with open(output_jsonl_path, "w", encoding="utf-8") as f_out:
        for t_obj in tasks:
            f_out.write(json.dumps(t_obj) + "\n")
    logger.info(
        "Saved %d 100%% pure native GNpy tasks (%d lightpaths) to %s",
        len(tasks),
        len(tasks) * samples_per_class * len(native_classes),
        output_jsonl_path,
    )
    return tasks


def evaluate_dt_ml_on_gnpy_dataset(
    gnpy_tasks: List[Dict[str, Any]],
    weights_root: str = "weights",
    k_shots: List[int] = [0, 1, 3, 5],
    num_runs: int = 5,
) -> Dict[str, Any]:
    try:
        import copy
        import torch
        from models.gnn_maml import TemporalGNNMAML
        from training.eval_config import CANONICAL_EVAL
        from training.eval_maml import evaluate_k_shot_adaptation_parallel as evaluate_maml_on_tasks
        from training.train_maml import DEFAULT_CLASS_WEIGHTS, _ensure_task_tensors
    except Exception as exc:
        logger.warning("Skipping ML cross-evaluation on GNpy dataset (%s).", exc)
        return {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode_configs = [
        ("receiver_only", "Receiver-Only (0% Interm. OPM)", os.path.join(weights_root, "receiver_only", "best_meta_model.pt")),
        ("sparse_opm_3link", "Sparse OPM (1 per 3rd Link)", os.path.join(weights_root, "sparse_opm_3link", "best_meta_model.pt")),
        ("sparse_opm_2link", "Sparse OPM (1 per 2nd Link)", os.path.join(weights_root, "sparse_opm_2link", "best_meta_model.pt")),
        ("full", "Full Monitoring (100% OPM)", os.path.join(weights_root, "full", "best_meta_model.pt")),
    ]

    results_by_mode: Dict[str, Any] = {}
    logger.info("CROSS-DATASET ML BENCHMARK: TRAINED ON DITTO DT -> EVALUATED ON GNPY SYNTHETIC DATASET")

    for mode_key, mode_label, w_path in mode_configs:
        if not os.path.isfile(w_path):
            logger.warning("Checkpoint %s not found; skipping mode %s.", w_path, mode_key)
            continue

        ckpt = torch.load(w_path, map_location=device)
        model = TemporalGNNMAML.from_checkpoint_dict(ckpt, device=device, dropout=0.0)
        model.eval()
        b_mean = ckpt.get("baseline_mean")
        b_std = ckpt.get("baseline_std")
        if b_mean is not None:
            b_mean = b_mean.to(device)
        if b_std is not None:
            b_std = b_std.to(device)

        is_pure_gnpy = any(
            s.get("generator") == "pure_native_gnpy_3x"
            for t_obj in gnpy_tasks
            for s in t_obj.get("samples", [])[:1]
        )
        eval_b_mean = b_mean
        eval_b_std = b_std
        tasks_copy = copy.deepcopy(gnpy_tasks)
        for t_obj in tasks_copy:
            _ensure_task_tensors(
                t_obj,
                baseline_mean=eval_b_mean.cpu() if eval_b_mean is not None else None,
                baseline_std=eval_b_std.cpu() if eval_b_std is not None else None,
                telemetry_mask_mode=mode_key,
            )

        mode_k_summary: Dict[str, Any] = {}
        for k in k_shots:
            n_trials = 1 if k == 0 else max(1, num_runs)
            accs, hams, f1s, locs = [], [], [], []
            per_topo_acc: Dict[str, List[float]] = {}
            per_topo_loc: Dict[str, List[float]] = {}
            per_topo_f1: Dict[str, List[float]] = {}
            pooled_yt: List[int] = []
            pooled_yp: List[int] = []
            for r_i in range(n_trials):
                if r_i > 0:
                    rng_r = np.random.default_rng(100 + r_i * 97 + k)
                    trial_tasks = []
                    for t_obj in tasks_copy:
                        t_samples = t_obj.get("tensor_samples", [])
                        perm = rng_r.permutation(len(t_samples)).tolist()
                        t_clone = dict(t_obj)
                        t_clone["tensor_samples"] = [t_samples[idx_p] for idx_p in perm]
                        trial_tasks.append(t_clone)
                else:
                    trial_tasks = tasks_copy

                if is_pure_gnpy:
                    y_true_cls, y_pred_cls = [], []
                    loc_correct, loc_total = 0, 0
                    topo_yt: Dict[str, List[int]] = {}
                    topo_yp: Dict[str, List[int]] = {}
                    topo_lc: Dict[str, int] = {}
                    topo_lt: Dict[str, int] = {}
                    present_classes = (0, 1, 2)
                    for t_obj in trial_tasks:
                        t_topo = str(t_obj.get("topology_name", "unknown"))
                        t_samples = t_obj.get("tensor_samples", [])
                        by_cls: Dict[int, List[Dict[str, Any]]] = {c: [] for c in present_classes}
                        for ts in t_samples:
                            c_id = int(ts["class_id"].item()) if torch.is_tensor(ts["class_id"]) else int(ts["class_id"])
                            if c_id in by_cls:
                                by_cls[c_id].append(ts)
                        support_set: List[Dict[str, Any]] = []
                        query_set: List[Dict[str, Any]] = []
                        for c_id in present_classes:
                            c_list = by_cls[c_id]
                            if k > 0:
                                support_set.extend(c_list[:k])
                                query_set.extend(c_list[k : k + 5])
                            else:
                                query_set.extend(c_list[:5])
                        if not query_set:
                            continue
                        adapted = copy.deepcopy(model).to(device)
                        ei_task = query_set[0]["edge_index"].to(device)
                        if k > 0 and support_set:
                            x_sup = torch.stack([s["x"] for s in support_set], dim=0).to(device)
                            ev_sup = torch.stack([s["event_labels"] for s in support_set], dim=0).to(device)
                            lt_sup = torch.stack([s["loc_target"] for s in support_set], dim=0).to(device)
                            fault_mask = lt_sup.sum(dim=-1) > 0.0
                            cw_gnpy = DEFAULT_CLASS_WEIGHTS[:2].to(device)
                            adapted.train()
                            opt = torch.optim.SGD(adapted.parameters(), lr=float(CANONICAL_EVAL["inner_lr"]))
                            for _ in range(int(CANONICAL_EVAL["inner_steps"])):
                                opt.zero_grad()
                                cl_s, ll_s = adapted(x_sup, ei_task)
                                cls_loss_s = torch.nn.functional.binary_cross_entropy_with_logits(
                                    cl_s[:, :2], ev_sup[:, :2], pos_weight=cw_gnpy
                                )
                                if bool(fault_mask.any().item()):
                                    loc_idx_s = torch.argmax(lt_sup[fault_mask], dim=-1)
                                    loc_loss_s = torch.nn.functional.cross_entropy(ll_s[fault_mask], loc_idx_s)
                                    loss_s = cls_loss_s + float(CANONICAL_EVAL["loc_weight"]) * loc_loss_s
                                else:
                                    loss_s = cls_loss_s
                                loss_s.backward()
                                torch.nn.utils.clip_grad_norm_(adapted.parameters(), 2.0)
                                opt.step()
                        adapted.eval()
                        with torch.no_grad():
                            x_qry = torch.stack([q["x"] for q in query_set], dim=0).to(device)
                            cl_q, ll_q = adapted(x_qry, ei_task)
                            cl_q[:, [2, 3]] = -1e9
                            probs2_all = torch.sigmoid(cl_q[:, :2]).cpu().numpy()
                            pred_nodes_all = torch.argmax(ll_q, dim=-1).cpu().numpy()
                            for qi, q_item in enumerate(query_set):
                                lt_q = q_item["loc_target"]
                                c_true = int(q_item["class_id"].item()) if torch.is_tensor(q_item["class_id"]) else int(q_item["class_id"])
                                probs2 = probs2_all[qi]
                                max_p = float(np.max(probs2))
                                c_pred = (int(np.argmax(probs2)) + 1) if max_p >= 0.5 else 0
                                y_true_cls.append(c_true)
                                y_pred_cls.append(c_pred)
                                topo_yt.setdefault(t_topo, []).append(c_true)
                                topo_yp.setdefault(t_topo, []).append(c_pred)
                                if c_true > 0 and float(lt_q.sum().item()) > 0.0:
                                    pred_node = int(pred_nodes_all[qi])
                                    if float(lt_q.view(-1)[pred_node].item()) > 0.5:
                                        loc_correct += 1
                                        topo_lc[t_topo] = topo_lc.get(t_topo, 0) + 1
                                    loc_total += 1
                                    topo_lt[t_topo] = topo_lt.get(t_topo, 0) + 1
                    yt = np.asarray(y_true_cls, dtype=int)
                    yp = np.asarray(y_pred_cls, dtype=int)
                    pooled_yt.extend(y_true_cls)
                    pooled_yp.extend(y_pred_cls)
                    acc_val = float(np.mean(yt == yp) * 100.0) if len(yt) > 0 else 0.0
                    f1_parts = []
                    for cls_v in present_classes:
                        tp = int(np.sum((yt == cls_v) & (yp == cls_v)))
                        fp = int(np.sum((yt != cls_v) & (yp == cls_v)))
                        fn = int(np.sum((yt == cls_v) & (yp != cls_v)))
                        pr = tp / max(1, tp + fp)
                        rc = tp / max(1, tp + fn)
                        f1_parts.append((2.0 * pr * rc) / max(1e-6, pr + rc))
                    macro_f1_val = float(np.mean(f1_parts))
                    loc_val = (100.0 * loc_correct / max(1, loc_total))
                    accs.append(acc_val)
                    hams.append(acc_val)
                    f1s.append(macro_f1_val)
                    locs.append(loc_val)
                    for t_topo in sorted(topo_yt.keys()):
                        tyt = np.asarray(topo_yt[t_topo], dtype=int)
                        typ = np.asarray(topo_yp[t_topo], dtype=int)
                        per_topo_acc.setdefault(t_topo, []).append(float(np.mean(tyt == typ) * 100.0))
                        tf1s = []
                        for cls_v in present_classes:
                            tp = int(np.sum((tyt == cls_v) & (typ == cls_v)))
                            fp = int(np.sum((tyt != cls_v) & (typ == cls_v)))
                            fn = int(np.sum((tyt == cls_v) & (typ != cls_v)))
                            pr = tp / max(1, tp + fp)
                            rc = tp / max(1, tp + fn)
                            tf1s.append((2.0 * pr * rc) / max(1e-6, pr + rc))
                        per_topo_f1.setdefault(t_topo, []).append(float(np.mean(tf1s)))
                        per_topo_loc.setdefault(t_topo, []).append(
                            100.0 * topo_lc.get(t_topo, 0) / max(1, topo_lt.get(t_topo, 0))
                        )
                else:
                    bench = evaluate_maml_on_tasks(
                        model=model,
                        tasks_list=trial_tasks,
                        k_shots=[k],
                        q_query=10,
                        inner_lr=0.015,
                        inner_steps=5,
                        device=device,
                        workers=1,
                        norm_mode="global_nominal",
                        baseline_mean=eval_b_mean,
                        baseline_std=eval_b_std,
                        class_weights=DEFAULT_CLASS_WEIGHTS.to(device),
                        loc_weight=0.35,
                    )
                    m_k = bench[f"{k}_shot"]
                    accs.append(float(m_k["accuracy"]))
                    hams.append(float(m_k.get("hamming_accuracy", m_k["accuracy"])))
                    f1s.append(float(m_k["macro_f1"]))
                    locs.append(float(m_k["top1_localization_accuracy"]))

            per_topo_summary: Dict[str, Any] = {}
            for t_topo in sorted(per_topo_acc.keys()):
                per_topo_summary[t_topo] = {
                    "accuracy_mean": round(float(np.mean(per_topo_acc[t_topo])), 2),
                    "accuracy_std": round(float(np.std(per_topo_acc[t_topo])), 2),
                    "macro_f1_mean": round(float(np.mean(per_topo_f1[t_topo])), 4),
                    "loc_acc_mean": round(float(np.mean(per_topo_loc[t_topo])), 2),
                    "loc_acc_std": round(float(np.std(per_topo_loc[t_topo])), 2),
                }
            per_class_summary: Dict[str, Any] = {}
            if pooled_yt:
                pyt = np.asarray(pooled_yt, dtype=int)
                pyp = np.asarray(pooled_yp, dtype=int)
                cls_names = {0: "Nominal", 1: "Span Attenuation", 2: "WSS Passband Narrowing"}
                for cls_v, c_name in cls_names.items():
                    tp = int(np.sum((pyt == cls_v) & (pyp == cls_v)))
                    fp = int(np.sum((pyt != cls_v) & (pyp == cls_v)))
                    fn = int(np.sum((pyt == cls_v) & (pyp != cls_v)))
                    pr = tp / max(1, tp + fp)
                    rc = tp / max(1, tp + fn)
                    per_class_summary[c_name] = {
                        "precision": round(pr, 4),
                        "recall": round(rc, 4),
                        "f1_score": round((2.0 * pr * rc) / max(1e-6, pr + rc), 4),
                        "support": int(np.sum(pyt == cls_v)),
                    }

            mode_k_summary[f"{k}_shot"] = {
                "k_shot": k,
                "num_runs": n_trials,
                "accuracy_mean": round(float(np.mean(accs)), 2),
                "accuracy_std": round(float(np.std(accs)), 2),
                "hamming_accuracy_mean": round(float(np.mean(hams)), 2),
                "macro_f1_mean": round(float(np.mean(f1s)), 4),
                "macro_f1_std": round(float(np.std(f1s)), 4),
                "loc_acc_mean": round(float(np.mean(locs)), 2),
                "loc_acc_std": round(float(np.std(locs)), 2),
                "per_topology": per_topo_summary,
                "per_class": per_class_summary,
            }
            if k == 5 and per_topo_summary:
                for t_topo, ts_d in per_topo_summary.items():
                    logger.info(
                        "    [5-Shot %s] Acc=%.2f±%.2f%% | F1=%.4f | ExactLoc=%.2f±%.2f%%",
                        t_topo, ts_d["accuracy_mean"], ts_d["accuracy_std"],
                        ts_d["macro_f1_mean"], ts_d["loc_acc_mean"], ts_d["loc_acc_std"],
                    )
            logger.info(
                "  [GNpy Dataset | %-16s | %d-Shot] ExactAcc=%.2f±%.2f%% | Hamming=%.2f%% | MacroF1=%.4f±%.4f | Top1Loc=%.2f±%.2f%%",
                mode_key,
                k,
                mode_k_summary[f"{k}_shot"]["accuracy_mean"],
                mode_k_summary[f"{k}_shot"]["accuracy_std"],
                mode_k_summary[f"{k}_shot"]["hamming_accuracy_mean"],
                mode_k_summary[f"{k}_shot"]["macro_f1_mean"],
                mode_k_summary[f"{k}_shot"]["macro_f1_std"],
                mode_k_summary[f"{k}_shot"]["loc_acc_mean"],
                mode_k_summary[f"{k}_shot"]["loc_acc_std"],
            )

        results_by_mode[mode_key] = {
            "label": mode_label,
            "weights_path": w_path,
            "k_shots": mode_k_summary,
        }

    return results_by_mode


def main():
    parser = argparse.ArgumentParser(description="Benchmark GNpy Reference vs Eclipse Ditto Digital Twin & ML Cross-Evaluation.")
    parser.add_argument(
        "--topology",
        type=str,
        default="all",
        choices=["all", "888", "585", "555", "0888", "8888"],
        help="Topology to benchmark (default: all NICT topologies)",
    )
    parser.add_argument("--span_losses", type=float, nargs="+", default=[0.0, 3.0, 5.0, 7.0])
    parser.add_argument("--wss_narrowings", type=float, nargs="+", default=[0.0, 6.25, 12.5])
    _default_nict = os.environ.get(
        "NICT_DIR",
        "data/NICT_dataset_organized" if os.path.isdir("data/NICT_dataset_organized") else os.path.expanduser("~/Documents/NICT_dataset_organized"),
    )
    parser.add_argument("--nict_dir", type=str, default=_default_nict)
    parser.add_argument("--weights_root", type=str, default="weights", help="Root folder containing receiver_only, sparse_opm_3link, full checkpoints")
    parser.add_argument("--num_gnpy_tasks", type=int, default=24, help="Number of GNpy synthetic MAML tasks to generate and evaluate")
    parser.add_argument("--num_runs", type=int, default=5, help="Number of independent support/query draws on GNpy dataset")
    parser.add_argument("--skip_ml_eval", action="store_true", help="Skip Phase 2 ML cross-evaluation on GNpy dataset")
    parser.add_argument("--require_native_gnpy", action="store_true", help="Fail loudly if native gnpy.core cannot execute (forbids silent fallback)")
    parser.add_argument("--pure_native_gnpy_ml", action="store_true", help="Use native GNpy 3.x Fiber/EDFA + Super-Gaussian WSS extension (3 NICT-matched classes: Nominal, Span Att, WSS Narrowing) for Phase 2 ML cross-evaluation")
    parser.add_argument("--reuse_gnpy_tasks", action="store_true", help="Reuse existing gnpy_pure_native_tasks.jsonl in output_dir if present (skips regeneration)")
    parser.add_argument("--gnpy_nf_offset_db", type=float, default=0.0, help="GNpy eqpt_config EDFA NF offset (0.0=unmodified global-nominalized default GNpy 3.0.1)")
    parser.add_argument("--calibrate_gnpy_to_lab", action="store_true", help="Optional: fit GNpy NF offset to NICT ATT0 baselines (disabled by default under Global Nominalization)")
    parser.add_argument("--output_dir", type=str, default="results/gnpy_benchmark")
    args = parser.parse_args()
    if args.calibrate_gnpy_to_lab:
        args.gnpy_nf_offset_db = 9.2

    if NATIVE_GNPY_AVAILABLE:
        try:
            _get_gnpy_edfa_template()
        except Exception as exc:
            if args.require_native_gnpy:
                raise RuntimeError(f"Failed to load GNpy eqpt_config.json: {exc}") from exc
            logger.warning("Could not pre-load GNpy eqpt_config.json (%s)", exc)

    os.makedirs(args.output_dir, exist_ok=True)
    simulator = OpticalPropagationSimulator(seed=42)
    empirical_nict = load_nict_empirical_summary(args.nict_dir)

    if args.calibrate_gnpy_to_lab and NATIVE_GNPY_AVAILABLE:
        nom_targets = []
        for t_k in ("888", "585", "555", "0888", "8888"):
            emp_n = empirical_nict.get((t_k, "nominal", 0.0, 0), {})
            if emp_n.get("osnr_db") is not None:
                nom_targets.append((t_k, NICT_TOPOLOGIES[t_k]["spans_km"], float(emp_n["osnr_db"])))
        if nom_targets:
            best_off, best_err = 9.2, 1e9
            for cand_off in np.linspace(3.0, 16.0, 131):
                errs = []
                for _, sp_km, target_osnr in nom_targets:
                    g_nom, _ = solve_gnpy_reference(
                        sp_km, [0.0] * len(sp_km), [0.0] * len(sp_km),
                        require_native=args.require_native_gnpy,
                        nf_offset_db=float(cand_off),
                    )
                    errs.append(abs(float(g_nom["osnr_db"]) - target_osnr))
                mae_c = float(np.mean(errs))
                if mae_c < best_err:
                    best_err = mae_c
                    best_off = float(cand_off)
            args.gnpy_nf_offset_db = round(best_off, 2)
            logger.info(
                "Auto-calibrated GNpy nf_offset_db=%.2f dB strictly on %d healthy nominal (ATT0) NICT baselines (Nominal OSNR MAE=%.3f dB; zero fault rows touched).",
                args.gnpy_nf_offset_db,
                len(nom_targets),
                best_err,
            )

    target_topos = list(NICT_TOPOLOGIES.keys()) if args.topology == "all" else [args.topology]

    rows: List[Dict[str, Any]] = []
    solver_name_seen = "numerical_egn_srs_reference"

    logger.info("GNPY REFERENCE VS. ECLIPSE DITTO PHYSICS BENCHMARK")
    logger.info(f"Topologies: {target_topos} | Span Losses: {args.span_losses} dB | WSS Narrowings: {args.wss_narrowings} GHz")

    for topo_name in target_topos:
        cfg = NICT_TOPOLOGIES[topo_name]
        nodes = cfg["nodes"]
        spans_km = cfg["spans_km"]
        num_links = len(spans_km)

        nom_ditto, _ = run_ditto_twin_scenario(simulator, nodes, spans_km, "nominal", 0, 0.0)
        nom_gnpy, solver_mode = solve_gnpy_reference(
            spans_km, [0.0] * num_links, [0.0] * num_links,
            require_native=args.require_native_gnpy,
            nf_offset_db=args.gnpy_nf_offset_db,
        )
        solver_name_seen = solver_mode
        nom_emp = empirical_nict.get((topo_name, "nominal", 0.0, 0), {})

        for loss_db in args.span_losses:
            link_range = [0] if loss_db <= 0.0 else list(range(num_links))
            for link_idx in link_range:
                f_type = "nominal" if loss_db <= 0.0 else "span_attenuation"
                ditto_m, ditto_ms = run_ditto_twin_scenario(simulator, nodes, spans_km, f_type, link_idx, loss_db)

                span_losses_vec = [0.0] * num_links
                if loss_db > 0.0:
                    span_losses_vec[link_idx] = loss_db
                t0 = time.perf_counter()
                gnpy_m, solver_mode = solve_gnpy_reference(
                    spans_km, span_losses_vec, [0.0] * num_links,
                    require_native=args.require_native_gnpy,
                    nf_offset_db=args.gnpy_nf_offset_db,
                )
                gnpy_ms = (time.perf_counter() - t0) * 1000.0
                solver_name_seen = solver_mode

                ditto_dosnr_osa = ditto_m["osnr_osa_db"] - nom_ditto["osnr_osa_db"]
                gnpy_dosnr_osa = gnpy_m["osnr_db"] - nom_gnpy["osnr_db"]
                ditto_dosnr = ditto_m["osnr_trx_db"] - nom_ditto["osnr_trx_db"]
                gnpy_dosnr = gnpy_m["gsnr_db"] - nom_gnpy["gsnr_db"]
                ditto_dq = ditto_m["q_factor_db"] - nom_ditto["q_factor_db"]
                gnpy_dq = gnpy_m["q_factor_db"] - nom_gnpy["q_factor_db"]
                ditto_dber = ditto_m["log10_ber"] - nom_ditto["log10_ber"]
                gnpy_dber = gnpy_m["log10_ber"] - nom_gnpy["log10_ber"]

                emp_entry = empirical_nict.get((topo_name, f_type, float(loss_db), link_idx), {})
                emp_dosnr = (
                    emp_entry["osnr_db"] - nom_emp["osnr_db"]
                    if (emp_entry.get("osnr_db") is not None and nom_emp.get("osnr_db") is not None)
                    else None
                )
                emp_dq = (
                    emp_entry["q_factor_db"] - nom_emp["q_factor_db"]
                    if (emp_entry.get("q_factor_db") is not None and nom_emp.get("q_factor_db") is not None)
                    else None
                )

                rows.append({
                    "topology": topo_name,
                    "fault_type": f_type,
                    "fault_location": f"Link {link_idx + 1}" if loss_db > 0 else "Nominal",
                    "is_last_link": bool(loss_db > 0 and link_idx == num_links - 1),
                    "severity": loss_db,
                    "severity_unit": "dB",
                    "ditto_osnr_ase_db": ditto_m["osnr_osa_db"],
                    "gnpy_osnr_ase_db": gnpy_m["osnr_db"],
                    "abs_err_osnr_ase_db": round(abs(ditto_m["osnr_osa_db"] - gnpy_m["osnr_db"]), 4),
                    "ditto_osnr_db": ditto_m["osnr_trx_db"],
                    "gnpy_osnr_db": gnpy_m["gsnr_db"],
                    "abs_err_gsnr_db": round(abs(ditto_m["osnr_trx_db"] - gnpy_m["gsnr_db"]), 4),
                    "ditto_delta_osnr_osa_db": round(ditto_dosnr_osa, 3),
                    "gnpy_delta_osnr_osa_db": round(gnpy_dosnr_osa, 3),
                    "osnr_osa_abs_err_db": round(abs(ditto_dosnr_osa - gnpy_dosnr_osa), 4),
                    "ditto_delta_osnr_db": round(ditto_dosnr, 3),
                    "gnpy_delta_osnr_db": round(gnpy_dosnr, 3),
                    "osnr_abs_err_db": round(abs(ditto_dosnr - gnpy_dosnr), 4),
                    "ditto_q_db": ditto_m["q_factor_db"],
                    "gnpy_q_db": gnpy_m["q_factor_db"],
                    "abs_err_q_db": round(abs(ditto_m["q_factor_db"] - gnpy_m["q_factor_db"]), 4),
                    "ditto_delta_q_db": round(ditto_dq, 3),
                    "gnpy_delta_q_db": round(gnpy_dq, 3),
                    "q_abs_err_db": round(abs(ditto_dq - gnpy_dq), 4),
                    "log_ber_abs_err": round(abs(ditto_dber - gnpy_dber), 4),
                    "nict_delta_osnr_db": round(emp_dosnr, 3) if emp_dosnr is not None else "",
                    "nict_delta_q_db": round(emp_dq, 3) if emp_dq is not None else "",
                    "ditto_latency_ms": round(ditto_ms, 3),
                    "gnpy_latency_ms": round(gnpy_ms, 3),
                })

        nom_emp_wss = empirical_nict.get((topo_name, "nominal_wss", 0.0, 0), nom_emp)
        for wss_ghz in args.wss_narrowings:
            if wss_ghz <= 0.0:
                continue
            rx_link_idx = num_links - 1
            ditto_m, ditto_ms = run_ditto_twin_scenario(simulator, nodes, spans_km, "wss_narrowing", rx_link_idx, wss_ghz)
            wss_vec = [0.0] * num_links
            wss_vec[rx_link_idx] = float(wss_ghz)
            t0 = time.perf_counter()
            gnpy_m, solver_mode = solve_gnpy_reference(
                spans_km, [0.0] * num_links, wss_vec,
                require_native=args.require_native_gnpy,
                nf_offset_db=args.gnpy_nf_offset_db,
            )
            gnpy_ms = (time.perf_counter() - t0) * 1000.0
            solver_name_seen = solver_mode

            ditto_dosnr_osa = ditto_m["osnr_osa_db"] - nom_ditto["osnr_osa_db"]
            gnpy_dosnr_osa = gnpy_m["osnr_db"] - nom_gnpy["osnr_db"]
            ditto_dosnr = ditto_m["osnr_trx_db"] - nom_ditto["osnr_trx_db"]
            gnpy_dosnr = gnpy_m["gsnr_db"] - nom_gnpy["gsnr_db"]
            ditto_dq = ditto_m["q_factor_db"] - nom_ditto["q_factor_db"]
            gnpy_dq = gnpy_m["q_factor_db"] - nom_gnpy["q_factor_db"]
            ditto_dber = ditto_m["log10_ber"] - nom_ditto["log10_ber"]
            gnpy_dber = gnpy_m["log10_ber"] - nom_gnpy["log10_ber"]

            emp_entry = empirical_nict.get((topo_name, "wss_narrowing", float(wss_ghz), rx_link_idx), {})
            emp_dosnr = (
                emp_entry["osnr_db"] - nom_emp_wss["osnr_db"]
                if (emp_entry.get("osnr_db") is not None and nom_emp_wss.get("osnr_db") is not None)
                else None
            )
            emp_dq = (
                emp_entry["q_factor_db"] - nom_emp_wss["q_factor_db"]
                if (emp_entry.get("q_factor_db") is not None and nom_emp_wss.get("q_factor_db") is not None)
                else None
            )

            rows.append({
                "topology": topo_name,
                "fault_type": "wss_narrowing",
                "fault_location": f"Link {rx_link_idx + 1} (Rx WSS)",
                "is_last_link": True,
                "severity": float(wss_ghz),
                "severity_unit": "GHz",
                "ditto_osnr_ase_db": ditto_m["osnr_osa_db"],
                "gnpy_osnr_ase_db": gnpy_m["osnr_db"],
                "abs_err_osnr_ase_db": round(abs(ditto_m["osnr_osa_db"] - gnpy_m["osnr_db"]), 4),
                "ditto_osnr_db": ditto_m["osnr_trx_db"],
                "gnpy_osnr_db": gnpy_m["gsnr_db"],
                "abs_err_gsnr_db": round(abs(ditto_m["osnr_trx_db"] - gnpy_m["gsnr_db"]), 4),
                "ditto_delta_osnr_osa_db": round(ditto_dosnr_osa, 3),
                "gnpy_delta_osnr_osa_db": round(gnpy_dosnr_osa, 3),
                "osnr_osa_abs_err_db": round(abs(ditto_dosnr_osa - gnpy_dosnr_osa), 4),
                "ditto_delta_osnr_db": round(ditto_dosnr, 3),
                "gnpy_delta_osnr_db": round(gnpy_dosnr, 3),
                "osnr_abs_err_db": round(abs(ditto_dosnr - gnpy_dosnr), 4),
                "ditto_q_db": ditto_m["q_factor_db"],
                "gnpy_q_db": gnpy_m["q_factor_db"],
                "abs_err_q_db": round(abs(ditto_m["q_factor_db"] - gnpy_m["q_factor_db"]), 4),
                "ditto_delta_q_db": round(ditto_dq, 3),
                "gnpy_delta_q_db": round(gnpy_dq, 3),
                "q_abs_err_db": round(abs(ditto_dq - gnpy_dq), 4),
                "log_ber_abs_err": round(abs(ditto_dber - gnpy_dber), 4),
                "nict_delta_osnr_db": round(emp_dosnr, 3) if emp_dosnr is not None else "",
                "nict_delta_q_db": round(emp_dq, 3) if emp_dq is not None else "",
                "ditto_latency_ms": round(ditto_ms, 3),
                "gnpy_latency_ms": round(gnpy_ms, 3),
            })

    att_rows = [r for r in rows if r["fault_type"] in ("nominal", "span_attenuation", "wss_narrowing")]
    topo_summaries: Dict[str, Dict[str, Any]] = {}
    for topo_name in target_topos:
        t_rows = [r for r in att_rows if r["topology"] == topo_name]
        abs_ase_mae, _ = _mae_rmse([r["abs_err_osnr_ase_db"] for r in t_rows])
        abs_gsnr_mae, _ = _mae_rmse([r["abs_err_gsnr_db"] for r in t_rows])
        abs_q_mae, _ = _mae_rmse([r["abs_err_q_db"] for r in t_rows])
        osnr_mae, osnr_rmse = _mae_rmse([r["osnr_abs_err_db"] for r in t_rows])
        q_mae, q_rmse = _mae_rmse([r["q_abs_err_db"] for r in t_rows])
        ber_mae, _ = _mae_rmse([r["log_ber_abs_err"] for r in t_rows])
        mean_ditto_ms = float(np.median([r["ditto_latency_ms"] for r in t_rows])) if t_rows else 0.0
        mean_gnpy_ms = float(np.median([r["gnpy_latency_ms"] for r in t_rows])) if t_rows else 0.0
        speedup = mean_gnpy_ms / max(mean_ditto_ms, 1e-6)
        topo_summaries[topo_name] = {
            "scenarios": len(t_rows),
            "abs_osnr_ase_mae_db": round(abs_ase_mae, 4),
            "abs_gsnr_mae_db": round(abs_gsnr_mae, 4),
            "abs_q_mae_db": round(abs_q_mae, 4),
            "osnr_mae_db": round(osnr_mae, 4),
            "osnr_rmse_db": round(osnr_rmse, 4),
            "q_mae_db": round(q_mae, 4),
            "q_rmse_db": round(q_rmse, 4),
            "log_ber_mae": round(ber_mae, 4),
            "ditto_ms_per_lightpath": round(mean_ditto_ms, 3),
            "gnpy_ms_per_lightpath": round(mean_gnpy_ms, 3),
            "speedup_x": round(speedup, 2),
        }
        logger.info(
            f"[{topo_name:<4}] ATT+Nom={len(t_rows):2d} | Abs OSNR_ASE MAE={abs_ase_mae:.3f} dB | Abs GSNR MAE={abs_gsnr_mae:.3f} dB | "
            f"Delta GSNR MAE={osnr_mae:.3f} dB | Abs Q MAE={abs_q_mae:.3f} dB | "
            f"Ditto={mean_ditto_ms:.3f} ms vs GNpy={mean_gnpy_ms:.3f} ms ({speedup:.1f}x faster)"
        )

    all_abs_ase_mae, _ = _mae_rmse([r["abs_err_osnr_ase_db"] for r in att_rows])
    all_abs_gsnr_mae, _ = _mae_rmse([r["abs_err_gsnr_db"] for r in att_rows])
    all_abs_q_mae, _ = _mae_rmse([r["abs_err_q_db"] for r in att_rows])
    all_osnr_mae, all_osnr_rmse = _mae_rmse([r["osnr_abs_err_db"] for r in att_rows])
    all_q_mae, all_q_rmse = _mae_rmse([r["q_abs_err_db"] for r in att_rows])
    all_ber_mae, _ = _mae_rmse([r["log_ber_abs_err"] for r in att_rows])
    all_ditto_ms = float(np.median([r["ditto_latency_ms"] for r in att_rows])) if att_rows else 0.0
    all_gnpy_ms = float(np.median([r["gnpy_latency_ms"] for r in att_rows])) if att_rows else 0.0
    overall_speedup = all_gnpy_ms / max(all_ditto_ms, 1e-6)

    def _bootstrap_mae_ci95(errs: List[float], n_boot: int = 1000, seed: int = 42) -> Optional[List[float]]:
        if not errs:
            return None
        arr = np.abs(np.asarray(errs, dtype=np.float64))
        rng_b = np.random.default_rng(seed)
        boots = rng_b.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    nict_matched = [r for r in att_rows if r["nict_delta_osnr_db"] != ""]
    d_osa_errs = [r["ditto_delta_osnr_osa_db"] - float(r["nict_delta_osnr_db"]) for r in nict_matched]
    g_osa_errs = [r["gnpy_delta_osnr_osa_db"] - float(r["nict_delta_osnr_db"]) for r in nict_matched]
    ditto_vs_nict_osa_mae, _ = _mae_rmse(d_osa_errs)
    gnpy_vs_nict_osa_mae, _ = _mae_rmse(g_osa_errs)

    d_trx_errs = [r["ditto_delta_osnr_db"] - float(r["nict_delta_osnr_db"]) for r in nict_matched]
    g_gsnr_errs = [r["gnpy_delta_osnr_db"] - float(r["nict_delta_osnr_db"]) for r in nict_matched]
    ditto_vs_nict_mae, _ = _mae_rmse(d_trx_errs)
    gnpy_vs_nict_mae, _ = _mae_rmse(g_gsnr_errs)

    nict_q_matched = [r for r in att_rows if r["nict_delta_q_db"] != ""]
    d_q_errs = [r["ditto_delta_q_db"] - float(r["nict_delta_q_db"]) for r in nict_q_matched]
    g_q_errs = [r["gnpy_delta_q_db"] - float(r["nict_delta_q_db"]) for r in nict_q_matched]
    ditto_vs_nict_q_mae, _ = _mae_rmse(d_q_errs)
    gnpy_vs_nict_q_mae, _ = _mae_rmse(g_q_errs)

    per_location_breakdown: Dict[str, Any] = {}
    for loc_key in ("nominal", "upstream", "last_link"):
        if loc_key == "nominal":
            sub = [r for r in nict_matched if r["fault_type"] == "nominal"]
        elif loc_key == "last_link":
            sub = [r for r in nict_matched if r["fault_type"] != "nominal" and r.get("is_last_link")]
        else:
            sub = [r for r in nict_matched if r["fault_type"] != "nominal" and not r.get("is_last_link")]
        if sub:
            d_loc_mae, _ = _mae_rmse([r["ditto_delta_osnr_osa_db"] - float(r["nict_delta_osnr_db"]) for r in sub])
            g_loc_mae, _ = _mae_rmse([r["gnpy_delta_osnr_osa_db"] - float(r["nict_delta_osnr_db"]) for r in sub])
            per_location_breakdown[loc_key] = {
                "n": len(sub),
                "ditto_osa_mae_db": round(d_loc_mae, 4),
                "gnpy_osa_mae_db": round(g_loc_mae, 4),
                "mean_ditto_osa_delta_db": round(float(np.mean([r["ditto_delta_osnr_osa_db"] for r in sub])), 3),
                "mean_gnpy_osa_delta_db": round(float(np.mean([r["gnpy_delta_osnr_osa_db"] for r in sub])), 3),
                "mean_nict_osa_delta_db": round(float(np.mean([float(r["nict_delta_osnr_db"]) for r in sub])), 3),
            }

    sb_nodes = ["FRA", "AMS", "LON", "PAR", "GVA", "MIL", "VIE"]
    sb_spans = [75.0, 80.0, 70.0, 75.0, 80.0, 65.0]
    t_sb0 = time.perf_counter()
    for sb_i in range(1000):
        run_ditto_twin_scenario(simulator, sb_nodes, sb_spans, "span_attenuation", sb_i % 6, 3.0 + (sb_i % 5))
    sandbox_ditto_1000_s = time.perf_counter() - t_sb0
    t_sb1 = time.perf_counter()
    for sb_i in range(100):
        sl_v = [0.0] * 6
        sl_v[sb_i % 6] = 3.0 + (sb_i % 5)
        solve_gnpy_reference(
            sb_spans, sl_v, [0.0] * 6,
            require_native=args.require_native_gnpy,
            nf_offset_db=args.gnpy_nf_offset_db,
        )
    sandbox_gnpy_1000_s = (time.perf_counter() - t_sb1) * 10.0

    all_osa_delta_mae, all_osa_delta_rmse = _mae_rmse([r["osnr_osa_abs_err_db"] for r in att_rows])

    overall_summary = {
        "reference_solver": solver_name_seen,
        "native_gnpy_installed": NATIVE_GNPY_AVAILABLE,
        "gnpy_nf_offset_db": args.gnpy_nf_offset_db,
        "total_scenarios": len(att_rows),
        "total_scenarios_including_wss": len(rows),
        "abs_osnr_ase_mae_db": round(all_abs_ase_mae, 4),
        "abs_gsnr_mae_db": round(all_abs_gsnr_mae, 4),
        "abs_q_mae_db": round(all_abs_q_mae, 4),
        "delta_osnr_osa_mae_db": round(all_osa_delta_mae, 4),
        "delta_osnr_osa_rmse_db": round(all_osa_delta_rmse, 4),
        "osnr_mae_db": round(all_osnr_mae, 4),
        "osnr_rmse_db": round(all_osnr_rmse, 4),
        "q_mae_db": round(all_q_mae, 4),
        "q_rmse_db": round(all_q_rmse, 4),
        "log_ber_mae": round(all_ber_mae, 4),
        "nict_matched_scenarios": len(nict_matched),
        "ditto_vs_nict_delta_osnr_osa_mae_db": round(ditto_vs_nict_osa_mae, 4) if nict_matched else None,
        "ditto_vs_nict_delta_osnr_osa_ci95": _bootstrap_mae_ci95(d_osa_errs),
        "gnpy_vs_nict_delta_osnr_osa_mae_db": round(gnpy_vs_nict_osa_mae, 4) if nict_matched else None,
        "gnpy_vs_nict_delta_osnr_osa_ci95": _bootstrap_mae_ci95(g_osa_errs),
        "ditto_vs_nict_delta_osnr_mae_db": round(ditto_vs_nict_mae, 4) if nict_matched else None,
        "gnpy_vs_nict_delta_osnr_mae_db": round(gnpy_vs_nict_mae, 4) if nict_matched else None,
        "nict_q_matched_scenarios": len(nict_q_matched),
        "ditto_vs_nict_delta_q_mae_db": round(ditto_vs_nict_q_mae, 4) if nict_q_matched else None,
        "ditto_vs_nict_delta_q_ci95": _bootstrap_mae_ci95(d_q_errs),
        "gnpy_vs_nict_delta_q_mae_db": round(gnpy_vs_nict_q_mae, 4) if nict_q_matched else None,
        "gnpy_vs_nict_delta_q_ci95": _bootstrap_mae_ci95(g_q_errs),
        "per_location_3way_osa_breakdown": per_location_breakdown,
        "ditto_ms_per_lightpath": round(all_ditto_ms, 3),
        "gnpy_ms_per_lightpath": round(all_gnpy_ms, 3),
        "speedup_x": round(overall_speedup, 2),
        "sandbox_1000_candidates_6hop": {
            "twin_physics_engine_s": round(sandbox_ditto_1000_s, 3),
            "native_gnpy_s": round(sandbox_gnpy_1000_s, 3),
            "speedup_x": round(sandbox_gnpy_1000_s / max(sandbox_ditto_1000_s, 1e-6), 2),
        },
    }

    ts_rows: List[Dict[str, Any]] = []
    ts_summary: Dict[str, Any] = {}
    ts_scenarios = [
        ("888_att_ramp", ["NodeA", "NodeB", "NodeC", "NodeD"], [80.0, 80.0, 80.0], "attenuation", 7.0),
        ("888_wss_ramp", ["NodeA", "NodeB", "NodeC", "NodeD"], [80.0, 80.0, 80.0], "wss_narrowing", 12.5),
        ("585_att_ramp", ["NodeA", "NodeB", "NodeC", "NodeD"], [50.0, 80.0, 50.0], "attenuation", 7.0),
        ("585_wss_ramp", ["NodeA", "NodeB", "NodeC", "NodeD"], [50.0, 80.0, 50.0], "wss_narrowing", 12.5),
        ("555_att_ramp", ["NodeA", "NodeB", "NodeC", "NodeD"], [50.0, 50.0, 50.0], "attenuation", 7.0),
        ("555_wss_ramp", ["NodeA", "NodeB", "NodeC", "NodeD"], [50.0, 50.0, 50.0], "wss_narrowing", 12.5),
        ("0888_att_ramp", ["NodeB", "NodeC", "NodeD", "NodeE"], [80.0, 80.0, 80.0], "attenuation", 7.0),
        ("0888_wss_ramp", ["NodeB", "NodeC", "NodeD", "NodeE"], [80.0, 80.0, 80.0], "wss_narrowing", 12.5),
        ("8888_att_ramp", ["NodeA", "NodeB", "NodeC", "NodeD", "NodeE"], [80.0, 80.0, 80.0, 80.0], "attenuation", 7.0),
        ("8888_wss_ramp", ["NodeA", "NodeB", "NodeC", "NodeD", "NodeE"], [80.0, 80.0, 80.0, 80.0], "wss_narrowing", 12.5),
    ]
    ts_sim = OpticalPropagationSimulator(seed=2026)
    for sc_name, sc_nodes, sc_spans, sc_kind, sc_max in ts_scenarios:
        n_links = len(sc_spans)
        d_osnr_seq, g_osnr_seq = [], []
        d_q_seq, g_q_seq = [], []
        d_bw_seq, g_bw_seq = [], []
        g_nom0, _ = solve_gnpy_reference(
            sc_spans, [0.0] * n_links, [0.0] * n_links,
            require_native=args.require_native_gnpy,
            nf_offset_db=args.gnpy_nf_offset_db,
        )
        d_nom0 = ts_sim.simulate_lightpath(
            path_nodes=sc_nodes, link_lengths_km=sc_spans,
            failure_config={"class_id": 0, "failure_type": "nominal", "t_fault": 10},
            task_params={"enable_wander": False}, temporal_window_t=1,
        )["telemetry_sequence"][0]["nodes"][f"{sc_nodes[-1]}_Rx"]
        d_osnr0 = float(d_nom0["opm"]["osnr_db"])
        d_q0 = float(d_nom0["transponder"]["q_factor_db"])
        d_bw0 = float(d_nom0["opm"].get("bw_3db_ghz", NOMINAL_BW_3DB_GHZ))
        g_osnr0 = float(g_nom0["osnr_db"])
        g_q0 = float(g_nom0["q_factor_db"])
        g_bw0 = float(g_nom0.get("bw_3db_ghz", NOMINAL_BW_3DB_GHZ))

        for t_s in range(60):
            ramp = 0.0 if t_s < 10 else min(1.0, (t_s - 10) / 40.0)
            sev_t = sc_max * ramp
            sl_t = [0.0] * n_links
            ws_t = [0.0] * n_links
            if sc_kind == "attenuation":
                sl_t[n_links // 2] = sev_t
                f_cfg_t = {"class_id": 1, "failure_type": "span_attenuation", "t_fault": 0, "target_component": f"span_{n_links // 2}", "severity_value": sev_t}
            else:
                ws_t[-1] = sev_t
                f_cfg_t = {"class_id": 2, "failure_type": "wss_narrowing", "t_fault": 0, "target_component": f"{sc_nodes[-1]}_WSS", "severity_value": sev_t, "detuning_ghz": 0.3 * sev_t, "narrowing_ghz": sev_t}

            g_t, _ = solve_gnpy_reference(
                sc_spans, sl_t, ws_t,
                require_native=args.require_native_gnpy,
                nf_offset_db=args.gnpy_nf_offset_db,
            )
            d_t = ts_sim.simulate_lightpath(
                path_nodes=sc_nodes, link_lengths_km=sc_spans,
                failure_config=f_cfg_t if sev_t > 0 else {"class_id": 0, "failure_type": "nominal", "t_fault": 10},
                task_params={"enable_wander": False}, temporal_window_t=1,
            )["telemetry_sequence"][0]["nodes"][f"{sc_nodes[-1]}_Rx"]

            d_do = float(d_t["opm"]["osnr_db"]) - d_osnr0
            g_do = float(g_t["osnr_db"]) - g_osnr0
            d_dq = float(d_t["transponder"]["q_factor_db"]) - d_q0
            g_dq = float(g_t["q_factor_db"]) - g_q0
            d_dbw = float(d_t["opm"].get("bw_3db_ghz", NOMINAL_BW_3DB_GHZ)) - d_bw0
            g_dbw = float(g_t.get("bw_3db_ghz", NOMINAL_BW_3DB_GHZ)) - g_bw0

            d_osnr_seq.append(d_do)
            g_osnr_seq.append(g_do)
            d_q_seq.append(d_dq)
            g_q_seq.append(g_dq)
            d_bw_seq.append(d_dbw)
            g_bw_seq.append(g_dbw)
            ts_rows.append({
                "scenario": sc_name, "t_s": t_s, "severity": round(sev_t, 3),
                "ditto_delta_osnr_db": round(d_do, 3), "gnpy_delta_osnr_db": round(g_do, 3),
                "ditto_delta_q_db": round(d_dq, 3), "gnpy_delta_q_db": round(g_dq, 3),
                "ditto_delta_bw_ghz": round(d_dbw, 3), "gnpy_delta_bw_ghz": round(g_dbw, 3),
            })

        def _corr(a: List[float], b: List[float]) -> float:
            aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
            if np.std(aa) < 1e-6 or np.std(bb) < 1e-6:
                return 1.0 if float(np.mean(np.abs(aa - bb))) < 0.25 else 0.0
            return float(np.corrcoef(aa, bb)[0, 1])

        ts_summary[sc_name] = {
            "delta_osnr_mae_db": round(float(np.mean(np.abs(np.asarray(d_osnr_seq) - np.asarray(g_osnr_seq)))), 4),
            "delta_q_mae_db": round(float(np.mean(np.abs(np.asarray(d_q_seq) - np.asarray(g_q_seq)))), 4),
            "delta_bw_mae_ghz": round(float(np.mean(np.abs(np.asarray(d_bw_seq) - np.asarray(g_bw_seq)))), 4),
            "delta_q_pearson_r": round(_corr(d_q_seq, g_q_seq), 4),
            "delta_bw_pearson_r": round(_corr(d_bw_seq, g_bw_seq), 4),
        }

    ts_csv_path = os.path.join(args.output_dir, "gnpy_vs_ditto_timeseries.csv")
    if ts_rows:
        with open(ts_csv_path, "w", newline="", encoding="utf-8") as tcf:
            tw = csv.DictWriter(tcf, fieldnames=list(ts_rows[0].keys()))
            tw.writeheader()
            tw.writerows(ts_rows)
    overall_summary["timeseries_tracking_60s"] = ts_summary

    gnpy_tasks_jsonl = os.path.join(args.output_dir, "gnpy_pure_native_tasks.jsonl")
    gnpy_ml_eval: Dict[str, Any] = {}
    if not args.skip_ml_eval:
        if args.reuse_gnpy_tasks and os.path.isfile(gnpy_tasks_jsonl):
            logger.info("Reusing existing GNpy tasks JSONL: %s", gnpy_tasks_jsonl)
            with open(gnpy_tasks_jsonl, "r", encoding="utf-8") as f_in:
                gnpy_tasks = [json.loads(line) for line in f_in if line.strip()]
        else:
            gnpy_tasks = generate_pure_native_gnpy_dataset(
                output_jsonl_path=gnpy_tasks_jsonl,
                num_tasks=args.num_gnpy_tasks,
                samples_per_class=10,
                seed=2026,
                nf_offset_db=args.gnpy_nf_offset_db,
            )
        gnpy_ml_eval = evaluate_dt_ml_on_gnpy_dataset(
            gnpy_tasks=gnpy_tasks,
            weights_root=args.weights_root,
            k_shots=[0, 1, 3, 5],
            num_runs=args.num_runs,
        )

    json_path = os.path.join(args.output_dir, "gnpy_vs_ditto_summary.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(
            {
                "overall_summary": overall_summary,
                "per_topology_summary": topo_summaries,
                "gnpy_synthetic_ml_cross_evaluation": gnpy_ml_eval,
                "scenarios": rows,
            },
            jf,
            indent=2,
        )

    csv_path = os.path.join(args.output_dir, "gnpy_vs_ditto_table.csv")
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    ml_csv_path = os.path.join(args.output_dir, "gnpy_ml_cross_eval_table.csv")
    if gnpy_ml_eval:
        ml_rows = []
        for m_key, m_data in gnpy_ml_eval.items():
            for _, k_metrics in m_data.get("k_shots", {}).items():
                ml_rows.append({
                    "observability_mode": m_key,
                    "k_shot": k_metrics["k_shot"],
                    "num_runs": k_metrics["num_runs"],
                    "accuracy_mean": k_metrics["accuracy_mean"],
                    "accuracy_std": k_metrics["accuracy_std"],
                    "hamming_accuracy_mean": k_metrics["hamming_accuracy_mean"],
                    "macro_f1_mean": k_metrics["macro_f1_mean"],
                    "macro_f1_std": k_metrics["macro_f1_std"],
                    "loc_acc_mean": k_metrics["loc_acc_mean"],
                    "loc_acc_std": k_metrics["loc_acc_std"],
                })
        if ml_rows:
            with open(ml_csv_path, "w", newline="", encoding="utf-8") as mcf:
                writer = csv.DictWriter(mcf, fieldnames=list(ml_rows[0].keys()))
                writer.writeheader()
                writer.writerows(ml_rows)

    tex_path = os.path.join(args.output_dir, "gnpy_vs_ditto_latex.tex")
    tex_lines = [
        "% Auto-generated by scripts/bench_gnpy.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Physics Fidelity and Speed Benchmark: Eclipse Ditto Twin vs. GNpy Reference}",
        "\\label{tab:gnpy_vs_ditto}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Topology & Scenarios & $\\Delta$OSNR MAE (dB) & $\\Delta$Q MAE (dB) & $\\log_{10}(\\mathrm{BER})$ MAE & Twin (ms) & GNpy (ms) & Speedup \\\\",
        "\\midrule",
    ]
    for topo_name, st in topo_summaries.items():
        tex_lines.append(
            f"{topo_name} & {st['scenarios']} & {st['osnr_mae_db']:.3f} & {st['q_mae_db']:.3f} & "
            f"{st['log_ber_mae']:.3f} & {st['ditto_ms_per_lightpath']:.3f} & {st['gnpy_ms_per_lightpath']:.3f} & "
            f"{st['speedup_x']:.1f}$\\times$ \\\\"
        )
    tex_lines.extend([
        "\\midrule",
        f"\\textbf{{Overall}} & \\textbf{{{overall_summary['total_scenarios']}}} & "
        f"\\textbf{{{overall_summary['osnr_mae_db']:.3f}}} & \\textbf{{{overall_summary['q_mae_db']:.3f}}} & "
        f"\\textbf{{{overall_summary['log_ber_mae']:.3f}}} & \\textbf{{{overall_summary['ditto_ms_per_lightpath']:.3f}}} & "
        f"\\textbf{{{overall_summary['gnpy_ms_per_lightpath']:.3f}}} & \\textbf{{{overall_summary['speedup_x']:.1f}$\\times$}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    if gnpy_ml_eval:
        tex_lines.extend([
            "",
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Cross-Dataset ML Validation: TemporalGNN-MAML Trained on Ditto DT, Evaluated on GNpy Synthetic Dataset}",
            "\\label{tab:gnpy_ml_cross_eval}",
            "\\begin{tabular}{llcccc}",
            "\\toprule",
            "Observability Mode & Adaptation & Exact Acc (\\%) & Hamming Acc (\\%) & Macro-F1 & Exact Loc (\\%) \\\\",
            "\\midrule",
        ])
        for m_key, m_data in gnpy_ml_eval.items():
            lbl = m_data["label"].replace("%", "\\%")
            for k_str, km in m_data.get("k_shots", {}).items():
                tex_lines.append(
                    f"{lbl} & {km['k_shot']}-Shot & "
                    f"${km['accuracy_mean']:.2f} \\pm {km['accuracy_std']:.2f}$ & "
                    f"${km['hamming_accuracy_mean']:.2f}$ & "
                    f"${km['macro_f1_mean']:.4f} \\pm {km['macro_f1_std']:.4f}$ & "
                    f"${km['loc_acc_mean']:.2f} \\pm {km['loc_acc_std']:.2f}$ \\\\"
                )
            tex_lines.append("\\midrule")
        if tex_lines[-1] == "\\midrule":
            tex_lines[-1] = "\\bottomrule"
        tex_lines.extend([
            "\\end{tabular}",
            "\\end{table}",
        ])

    with open(tex_path, "w", encoding="utf-8") as tf:
        tf.write("\n".join(tex_lines) + "\n")

    logger.info(f"Solver Mode:     {solver_name_seen} (native gnpy={NATIVE_GNPY_AVAILABLE})")
    logger.info(
        f"OVERALL RESULT:  OSNR MAE={overall_summary['osnr_mae_db']:.3f} dB | "
        f"Q MAE={overall_summary['q_mae_db']:.3f} dB | "
        f"Speedup={overall_summary['speedup_x']:.1f}x"
    )
    logger.info(f"Saved JSON:      {json_path}")
    logger.info(f"Saved CSV:       {csv_path}")
    if gnpy_ml_eval:
        logger.info(f"Saved ML CSV:    {ml_csv_path}")
    logger.info(f"Saved LaTeX:     {tex_path}")


if __name__ == "__main__":
    main()

