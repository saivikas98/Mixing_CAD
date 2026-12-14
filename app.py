import dataclasses
from dataclasses import dataclass, replace
import inspect
import io
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import plotly.graph_objects as go
from scipy.integrate import solve_ivp
from scipy.special import erf
from scipy.stats.qmc import LatinHypercube
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import streamlit as st
import streamlit.components.v1 as components

from cad_cfd_bridge import (
    HAS_CADQUERY,
    IKA_UTE_PRESETS,
    NOVASEPTIC_GMP_PRESETS,
    BottomMixerVesselParams,
    build_ascii_stl,
    build_bottom_mixer_assembly,
    build_full_openfoam_cfd_zip,
    cad_to_cfd_kwargs,
    generate_block_mesh_dict,
    generate_control_dict_functions,
    generate_mrf_properties,
    generate_snappy_snippet,
    generate_transport_properties,
    generate_turbulence_properties,
    get_hs_preset,
    get_mag_preset,
    has_uploaded_stl_assets,
    load_uploaded_assembly,
)
from ns_2d_cfd import solve_2d_navier_stokes_cfd, shear_from_dissipation, dead_zone_velocity_metrics
from blade_2d_xy_cfd import solve_2d_xy_blade_cfd, _build_static_masks, _build_rotating_mask_bbox
from blade_3d_xyz_cfd import solve_3d_blade_meshed_cfd
from mixing_extensions import rotor_stator_gap_estimate, mixing_time_from_field, power_rheology_dispersion
from model_documentation import render_documentation_tab
from equations_assumptions_tab import render_equations_assumptions_tab
from verification_tests import render_verification_tab

# --- Optional External GitHub Backends (Graceful Degradation) ---
try:
    from fluids.geometry import TANK as FLUIDS_TANK
    from fluids.friction import friction_factor as fluids_friction_factor
    from fluids.drag import v_terminal as fluids_v_terminal
    HAS_FLUIDS = True
except ImportError:
    HAS_FLUIDS = False

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from pinnfactory import NeuralNetwork as PF_NeuralNetwork, PINN as PF_PINN
    HAS_PINNFACTORY = True
except ImportError:
    HAS_PINNFACTORY = False


# ==============================================================================
# GMP VESSEL PRESET LIBRARY (50, 100, 150, 200, 250, 300 L + 20 L & 1000 L)
# ==============================================================================
VESSEL_PRESETS = {
    "100 L (ZG3 + HS5)": {
        "V_L": 100.7, "T_tank": 0.535, "H_m": 0.48367, "bottom_type": "din28011_torispherical",
        "jacket_top_m": 0.421, "cad_assembly_id": "Vessel_1_100L_ZG3_HS5",
        "mag_preset": "Metenova Zero-g ZG3", "hs_preset": "Metenova HS5",
        "mag_offset_mm": -150.0, "hs_offset_mm": 160.0, "mag_tilt_deg": 16.0, "hs_tilt_deg": 17.0,
        "D_mag": 0.117, "blade_w": 0.0456, "D_rs": 0.105, "h_stator": 0.0282, "delta_gap": 0.0010,
        "t_wall_mm": 3.5, "m_dot_j": 0.28, "V_jacket": 0.015, "N_mag": 350, "N_rs": 3000,
        "mag_b": (120, 490), "rs_b": (1200, 3900),
    },
    "300 L (ZG5 + IKA UTE TP115/2)": {
        "V_L": 291.9, "T_tank": 0.745, "H_m": 0.71936, "bottom_type": "din28011_torispherical",
        "jacket_top_m": 0.595, "cad_assembly_id": "Vessel_2_300L_ZG5_UTE115",
        "mag_preset": "Metenova Zero-g ZG5", "hs_preset": "IKA UTE TP115/2",
        "mag_offset_mm": -140.0, "hs_offset_mm": 210.0, "mag_tilt_deg": 11.0, "hs_tilt_deg": 16.0,
        "D_mag": 0.148, "blade_w": 0.0498, "D_rs": 0.099, "h_stator": 0.0250, "delta_gap": 0.0010,
        "t_wall_mm": 4.5, "m_dot_j": 0.50, "V_jacket": 0.038, "N_mag": 300, "N_rs": 3000,
        "mag_b": (120, 490), "rs_b": (1200, 3000),
    },
    "50 L": {
        "V_L": 50.0, "T_tank": 0.44, "H_m": 0.36, "bottom_type": "elliptical",
        "jacket_top_m": 0.30, "cad_assembly_id": "Custom",
        "mag_preset": "GMP 50 (GM05)", "hs_preset": "IKA UTE 60",
        "mag_offset_mm": -95.0, "hs_offset_mm": 115.0, "mag_tilt_deg": 0.0, "hs_tilt_deg": 0.0,
        "D_mag": 0.096, "blade_w": 0.022, "D_rs": 0.048, "h_stator": 0.024, "delta_gap": 0.0020,
        "t_wall_mm": 3.0, "m_dot_j": 0.18, "V_jacket": 0.008, "N_mag": 350, "N_rs": 3000,
        "mag_b": (150, 490), "rs_b": (1500, 4500),
    },
    "200 L": {
        "V_L": 200.0, "T_tank": 0.68, "H_m": 0.61, "bottom_type": "elliptical",
        "jacket_top_m": 0.50, "cad_assembly_id": "Custom",
        "mag_preset": "GMP 500 (GM5)", "hs_preset": "IKA UTE 115",
        "mag_offset_mm": -140.0, "hs_offset_mm": 185.0, "mag_tilt_deg": 0.0, "hs_tilt_deg": 0.0,
        "D_mag": 0.142, "blade_w": 0.030, "D_rs": 0.096, "h_stator": 0.036, "delta_gap": 0.0025,
        "t_wall_mm": 4.0, "m_dot_j": 0.35, "V_jacket": 0.025, "N_mag": 300, "N_rs": 3000,
        "mag_b": (140, 490), "rs_b": (1500, 3600),
    },
    "1000 L (Commercial)": {
        "V_L": 1000.0, "T_tank": 0.95, "H_m": 1.49, "bottom_type": "elliptical",
        "jacket_top_m": 1.25, "cad_assembly_id": "Custom",
        "mag_preset": "GMP 1000 (GM10)", "hs_preset": "IKA UTE 150",
        "mag_offset_mm": -180.0, "hs_offset_mm": 230.0, "mag_tilt_deg": 0.0, "hs_tilt_deg": 0.0,
        "D_mag": 0.160, "blade_w": 0.030, "D_rs": 0.126, "h_stator": 0.045, "delta_gap": 0.0030,
        "t_wall_mm": 6.0, "m_dot_j": 0.90, "V_jacket": 0.085, "N_mag": 260, "N_rs": 2400,
        "mag_b": (100, 450), "rs_b": (1000, 3200),
    },
}

def btn_width_kw() -> dict:
    """Version-safe full-width button kwargs (Streamlit 1.35 - 1.55+)."""
    params = inspect.signature(st.button).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


def show_df(df: pd.DataFrame, container=None):
    target = container if container is not None else st
    if "width" in inspect.signature(st.dataframe).parameters:
        target.dataframe(df, width="stretch", hide_index=True)
    else:
        target.dataframe(df, use_container_width=True, hide_index=True)


def show_plotly(fig: go.Figure):
    if "width" in inspect.signature(st.plotly_chart).parameters:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


def safe_contour_levels(arr: np.ndarray, n_levels: int = 22, vmin: float = None, vmax: float = None) -> np.ndarray:
    lo = float(np.nanmin(arr)) if vmin is None else float(vmin)
    hi = float(np.nanmax(arr)) if vmax is None else float(vmax)
    if not np.isfinite(lo) or not np.isfinite(hi):
        lo, hi = 0.0, 1.0
    if abs(hi - lo) < 1e-9:
        hi = lo + 1e-3
    return np.linspace(lo, hi, n_levels + 1)


# ==============================================================================
# 1. CFD DATA MODEL (ALL INTERNAL UNITS IN SI)
# ==============================================================================
@dataclass(frozen=True)
class VisiMixExtendedParams:
    n_r: int = 8
    n_z: int = 12
    V_total: float = 0.2919
    T_tank: float = 0.745
    H_liq_override: float = 0.71936
    bottom_type: str = "din28011_torispherical"
    P_headspace: float = 101325.0
    n_baffles: int = 0
    baffle_width_ratio: float = 0.083
    off_center_ratio: float = 0.188
    blade_width_mag: float = 0.0498
    stator_open_frac: float = 0.52
    v_dead_crit: float = 0.05
    wall_roughness_m: float = 0.8e-6

    D_mag: float = 0.148
    N_mag_rpm: float = 300.0
    Np_mag_turb: float = 1.25
    C_L_mag: float = 45.0
    Nq_mag_turb: float = 0.72
    k_s_mag: float = 11.5

    D_rs: float = 0.099
    delta_gap: float = 0.0010
    h_stator: float = 0.025
    N_rs_rpm: float = 3000.0
    Np_rs_turb: float = 1.15
    C_L_rs: float = 120.0
    Nq_rs_turb: float = 0.22
    phi_rs_gap: float = 0.78
    hsm_swirl_coupling: float = 0.03
    K_suction_loss: float = 1.8

    rho: float = 1020.0
    cp: float = 3950.0
    k_therm: float = 0.58
    tau_y_ref: float = 1.5
    K_ref: float = 0.35
    n_flow: float = 0.72
    E_a: float = 18000.0
    T_ref: float = 298.15
    m_reg: float = 100.0

    ant_A: float = 8.07131
    ant_B: float = 1730.63
    ant_C: float = 233.426

    T_j_in: float = 288.15
    m_dot_j: float = 0.35
    cp_j: float = 4184.0
    V_jacket: float = 0.025
    rho_j: float = 1000.0
    h_jacket: float = 2200.0
    t_wall: float = 0.004
    k_wall: float = 16.0
    R_foul: float = 1.5e-4
    T_init: float = 298.15

    sigma_int: float = 0.015
    phi_disp: float = 0.10
    mu_disp: float = 0.030
    rho_solid: float = 1350.0
    d_particle: float = 100e-6
    w_solid_frac: float = 0.05
    D_AB: float = 6.5e-10
    S_zwietering: float = 6.2
    zeta_mV: float = -28.0
    hamaker_J: float = 1.2e-20
    ionic_strength_M: float = 0.01


# ==============================================================================
# 2. VECTORIZED HIGH-RESOLUTION (N_r x N_z + 1) MESH & DAE PHYSICS
# ==============================================================================
def vapor_pressure_antoine(T_K: float, p: VisiMixExtendedParams) -> float:
    T_C = float(np.clip(T_K - 273.15, -20.0, 200.0))
    return (10.0 ** (p.ant_A - p.ant_B / (T_C + p.ant_C))) * 133.322368


def apparent_viscosity_vec(gamma_dot: np.ndarray, T_K: np.ndarray, p: VisiMixExtendedParams) -> np.ndarray:
    R_gas = 8.3144626
    g = np.maximum(gamma_dot, 1e-4)
    T_safe = np.maximum(T_K, 250.0)
    arrh = np.exp(np.clip((p.E_a / R_gas) * (1.0 / T_safe - 1.0 / p.T_ref), -20.0, 20.0))
    tau = (p.tau_y_ref * arrh) * (1.0 - np.exp(-p.m_reg * g)) + (p.K_ref * arrh) * (g ** p.n_flow)
    return np.maximum(tau / g, 1e-4)


def power_number(Re: float, C_L: float, Np_turb: float) -> float:
    return ((C_L / max(Re, 1e-3)) ** 1.5 + Np_turb**1.5) ** (1.0 / 1.5)


def pumping_number(Re: float, Nq_turb: float) -> float:
    Re_s = max(Re, 1e-3)
    return Nq_turb * (Re_s / (Re_s + 45.0))


def fanning_friction(Re_w: float, p: VisiMixExtendedParams) -> float:
    Re_s = max(Re_w, 1.0)
    if HAS_FLUIDS:
        try:
            return float(fluids_friction_factor(Re=Re_s, eD=p.wall_roughness_m / max(p.T_tank, 1e-3))) / 4.0
        except Exception:
            pass
    return 16.0 / Re_s if Re_s < 2000.0 else 0.079 * (Re_s ** -0.25)


def build_compartment_mesh(p: VisiMixExtendedParams) -> dict:
    Nr, Nz = p.n_r, p.n_z
    N_comp = Nr * Nz + 1
    R = 0.5 * p.T_tank
    A_cross = np.pi * R**2

    used_fluids = False
    if p.H_liq_override > 0.0:
        H_liq = float(p.H_liq_override)
        if p.bottom_type == "flat":
            A_dish = A_cross
            A_cyl_total = np.pi * p.T_tank * H_liq
        elif p.bottom_type == "din28011_torispherical":
            dish_d = 0.1938 * p.T_tank
            A_dish = 1.175 * A_cross
            A_cyl_total = np.pi * p.T_tank * max(H_liq - dish_d, 0.0)
        else:
            dish_d = 0.25 * p.T_tank
            A_dish = 1.380173 * A_cross
            A_cyl_total = np.pi * p.T_tank * max(H_liq - dish_d, 0.0)
    else:
        if HAS_FLUIDS:
            try:
                tank = FLUIDS_TANK(
                    D=p.T_tank,
                    L=max(1.4 * p.T_tank, 1.8 * p.V_total / A_cross),
                    horizontal=False,
                    sideA="torispherical",
                    sideB="torispherical",
                )
                H_liq = float(tank.h_from_V(p.V_total))
                SA_tot = float(tank.SA_from_h(H_liq))
                A_dish = float(tank.SA_from_h(min(float(getattr(tank, "sideA_a", 0.25 * p.T_tank)), H_liq)))
                A_cyl_total = max(SA_tot - A_dish, 0.0)
                if H_liq > 0.0 and SA_tot > 0.0:
                    used_fluids = True
            except Exception:
                used_fluids = False

        if not used_fluids:
            H_liq = p.V_total / A_cross
            A_dish = 1.15 * A_cross
            A_cyl_total = np.pi * p.T_tank * H_liq

    r_edges = np.linspace(0.0, R, Nr + 1)
    z_edges = np.linspace(0.0, H_liq, Nz + 1)
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    dr, dz = R / Nr, H_liq / Nz

    V0 = min(max(np.pi * p.D_rs * (p.delta_gap * 4.0) * p.h_stator, 1e-4), 0.15 * p.V_total)
    A_ring = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    V_bulk_2d = np.outer(A_ring, np.full(Nz, dz))
    V_bulk_2d *= (p.V_total - V0) / np.sum(V_bulk_2d)

    V = np.empty(N_comp)
    V[0] = V0
    V[1:] = V_bulk_2d.ravel()

    A_jac_2d = np.zeros((Nr, Nz))
    A_jac_2d[-1, :] += A_cyl_total / Nz
    A_jac_2d[:, 0] += A_dish * (A_ring / np.sum(A_ring))
    A_jacket = np.zeros(N_comp)
    A_jacket[1:] = A_jac_2d.ravel()

    RR, ZZ = np.meshgrid(r_mid, z_mid, indexing="ij")
    r_cell, z_cell = RR.ravel(), ZZ.ravel()

    i_mag = int(np.clip(round(max(p.off_center_ratio, 0.15) * 2.0 * (Nr - 1)), 0, Nr - 1))
    idx_mag = 1 + i_mag * Nz
    i_rs_suc = int(np.clip(round(0.35 * (Nr - 1)), 0, max(Nr - 2, 0)))
    i_rs_jet = int(np.clip(round(0.75 * (Nr - 1)), min(i_rs_suc + 1, Nr - 1), Nr - 1))
    idx_rs_suc, idx_rs_jet = 1 + i_rs_suc * Nz, 1 + i_rs_jet * Nz
    idx_top_wall = 1 + (Nr - 1) * Nz + (Nz - 1)

    # Volume-weighted power density (eliminates unphysical 1/r centerline singularity at r -> 0)
    w_mag_raw = np.exp(-np.sqrt(((r_cell - r_mid[i_mag]) / (0.45 * R)) ** 2 + ((z_cell - z_mid[0]) / (0.38 * H_liq)) ** 2))
    w_rs_raw = np.exp(-np.sqrt(((r_cell - r_mid[i_rs_jet]) / (0.30 * R)) ** 2 + ((z_cell - z_mid[0]) / (0.25 * H_liq)) ** 2))
    V_bulk_flat = V[1:]
    w_mag_eps = (w_mag_raw * V_bulk_flat) / np.sum(w_mag_raw * V_bulk_flat)
    w_rs_eps = (w_rs_raw * V_bulk_flat) / np.sum(w_rs_raw * V_bulk_flat)

    ii_ax, jj_ax = np.meshgrid(np.arange(Nr), np.arange(Nz - 1), indexing="ij")
    ax_a, ax_b = (1 + ii_ax * Nz + jj_ax).ravel(), (1 + ii_ax * Nz + (jj_ax + 1)).ravel()
    A_ax_face, z_ax_norm = np.repeat(A_ring, Nz - 1), np.tile(z_edges[1:-1] / H_liq, Nr)

    ii_rad, jj_rad = np.meshgrid(np.arange(Nr - 1), np.arange(Nz), indexing="ij")
    rad_a, rad_b = (1 + ii_rad * Nz + jj_rad).ravel(), (1 + (ii_rad + 1) * Nz + jj_rad).ravel()
    A_rad_face = np.repeat(2.0 * np.pi * r_edges[1:-1] * dz, Nz)

    rs_loop_src, rs_loop_dst = [idx_rs_suc, 0], [0, idx_rs_jet]
    if i_rs_jet > i_rs_suc and Nz >= 2:
        rs_loop_src.append(1 + i_rs_jet * Nz)
        rs_loop_dst.append(1 + i_rs_jet * Nz + 1)
        for i_step in range(i_rs_jet, i_rs_suc, -1):
            rs_loop_src.append(1 + i_step * Nz + 1)
            rs_loop_dst.append(1 + (i_step - 1) * Nz + 1)
        rs_loop_src.append(1 + i_rs_suc * Nz + 1)
        rs_loop_dst.append(1 + i_rs_suc * Nz)
    elif i_rs_jet > i_rs_suc:
        for i_step in range(i_rs_jet, i_rs_suc, -1):
            rs_loop_src.append(1 + i_step * Nz)
            rs_loop_dst.append(1 + (i_step - 1) * Nz)
    else:
        rs_loop_src.append(idx_rs_jet)
        rs_loop_dst.append(idx_rs_suc)

    n_state = 2 * N_comp + 1
    S = lil_matrix((n_state, n_state), dtype=np.int8)
    nbrs = [set([k, 0, idx_mag]) for k in range(N_comp)]
    for a, b in zip(ax_a, ax_b):
        nbrs[a].add(b)
        nbrs[b].add(a)
    for a, b in zip(rad_a, rad_b):
        nbrs[a].add(b)
        nbrs[b].add(a)
    for a, b in zip(rs_loop_src, rs_loop_dst):
        nbrs[a].add(b)
        nbrs[b].add(a)

    for k in range(N_comp):
        for nb in nbrs[k]:
            S[k, nb] = 1
            S[N_comp + 1 + k, N_comp + 1 + nb] = 1
            S[N_comp + 1 + k, nb] = 1
        if A_jacket[k] > 0:
            S[k, N_comp] = 1
            S[N_comp, k] = 1
    S[N_comp, N_comp] = 1
    S[N_comp, 0] = 1
    S[N_comp, idx_mag] = 1

    RV, ZV = np.meshgrid(r_edges / R, z_edges / H_liq, indexing="ij")
    macro_map = np.zeros(N_comp, dtype=int)
    for i in range(Nr):
        for j in range(Nz):
            k = 1 + i * Nz + j
            macro_map[k] = (
                1
                if k == idx_mag
                else ((2 if i < max(Nr // 2, 1) else 3) if j < Nz // 2 else (4 if i < max(Nr // 2, 1) else 5))
            )

    return {
        "Nr": Nr, "Nz": Nz, "N_comp": N_comp, "R": R, "H_liq": H_liq, "dr": dr, "dz": dz,
        "r_mid": r_mid, "z_mid": z_mid, "r_cell": r_cell, "z_cell": z_cell,
        "V": V, "A_jacket": A_jacket, "idx_mag": idx_mag, "idx_top_wall": idx_top_wall,
        "w_mag_eps": w_mag_eps, "w_rs_eps": w_rs_eps,
        "ax_a": ax_a, "ax_b": ax_b, "A_ax_face": A_ax_face, "z_ax_norm": z_ax_norm,
        "rad_a": rad_a, "rad_b": rad_b, "A_rad_face": A_rad_face,
        "rs_loop_src": np.array(rs_loop_src, dtype=int), "rs_loop_dst": np.array(rs_loop_dst, dtype=int),
        "ZV": ZV, "sin_r2": np.sin(np.pi * (RV**2)), "sin_z": np.sin(np.pi * ZV),
        "jac_sparsity": S.tocsc(), "macro_map": macro_map, "used_fluids": used_fluids,
    }


def solve_algebraic_state(T_zones: np.ndarray, T_j: float, p: VisiMixExtendedParams, m: dict) -> dict:
    N_comp, V, A_jacket, H_liq, idx_mag = m["N_comp"], m["V"], m["A_jacket"], m["H_liq"], m["idx_mag"]
    N_mag, N_rs = p.N_mag_rpm / 60.0, p.N_rs_rpm / 60.0
    gamma_rs = (np.pi * N_rs * p.D_rs) / p.delta_gap if N_rs > 0 else 1e-2
    gamma_mag = p.k_s_mag * N_mag if N_mag > 0 else 1e-2

    mu = apparent_viscosity_vec(np.full(N_comp, 100.0), T_zones, p)
    for _ in range(12):
        mu_prev = mu.copy()
        mu[0] = float(apparent_viscosity_vec(np.array([gamma_rs]), np.array([T_zones[0]]), p)[0])
        Re_rs = p.rho * N_rs * (p.D_rs**2) / mu[0] if N_rs > 0 else 0.0
        P_rs = (power_number(Re_rs, p.C_L_rs, p.Np_rs_turb) * p.rho * (N_rs**3) * (p.D_rs**5)) if N_rs > 0 else 0.0
        Q_rs = (pumping_number(Re_rs, p.Nq_rs_turb) * N_rs * (p.D_rs**3)) if N_rs > 0 else 0.0

        mu[idx_mag] = float(apparent_viscosity_vec(np.array([gamma_mag]), np.array([T_zones[idx_mag]]), p)[0])
        Re_mag = p.rho * N_mag * (p.D_mag**2) / mu[idx_mag] if N_mag > 0 else 0.0
        P_mag = (power_number(Re_mag, p.C_L_mag, p.Np_mag_turb) * p.rho * (N_mag**3) * (p.D_mag**5)) if N_mag > 0 else 0.0
        Q_mag = (pumping_number(Re_mag, p.Nq_mag_turb) * N_mag * (p.D_mag**3)) if N_mag > 0 else 0.0

        P_zone = np.empty(N_comp)
        P_zone[0] = p.phi_rs_gap * P_rs
        P_zone[1:] = P_mag * m["w_mag_eps"] + (1.0 - p.phi_rs_gap) * P_rs * m["w_rs_eps"]
        eps = P_zone / (p.rho * V)

        gamma_all = np.sqrt(np.maximum(eps, 1e-9) / np.maximum(mu / p.rho, 1e-7))
        gamma_all[0] = gamma_rs if N_rs > 0 else 0.0
        gamma_all[idx_mag] = gamma_mag if N_mag > 0 else 0.0
        mu = 0.5 * mu + 0.5 * apparent_viscosity_vec(gamma_all, T_zones, p)
        if float(np.max(np.abs(mu - mu_prev) / np.maximum(mu, 1e-6))) < 1e-8:
            break

    # Remove inconsistent bulk MAG-cell override from the displayed NoZ field.
    # Gap shear is a separate Couette estimate, not a bulk dissipation shear.
    gamma_all = shear_from_dissipation(eps, T_zones, p, apparent_viscosity_vec)
    gamma_all[0] = gamma_rs if N_rs > 0 else 0.0
    mu = apparent_viscosity_vec(gamma_all, T_zones, p)
    upper_mask = m["z_cell"] >= 0.5 * H_liq
    T_upper = float(np.mean(T_zones[1:][upper_mask])) if np.any(upper_mask) else float(np.mean(T_zones[1:]))
    tau_y_up = p.tau_y_ref * np.exp(np.clip((p.E_a / 8.3144626) * (1.0 / max(T_upper, 250.0) - 1.0 / p.T_ref), -20.0, 20.0))

    # Elson-Cheesman-Nienow (1986) cavern height with wall-confinement axial growth when D_c > T
    if tau_y_up > 1e-4:
        F_mag = P_mag / max(np.pi * N_mag * p.D_mag, 1e-3) if N_mag > 0 else 0.0
        F_rs = 0.35 * (P_rs / max(np.pi * N_rs * p.D_rs, 1e-3)) if N_rs > 0 else 0.0
        D_c = p.D_mag * ((1.36 * (F_mag + F_rs)) / (np.pi * (p.D_mag**2) * tau_y_up)) ** (1.0 / 3.0)
        if D_c <= p.T_tank:
            H_c = 0.45 * D_c
        else:
            H_c = 0.45 * D_c * min((D_c / p.T_tank) ** 1.5, 4.0)
        H_c = min(H_c, H_liq * 1.2)
    else:
        H_c = H_liq * 1.2

    cav_ratio = H_c / H_liq
    alpha_cav = 0.02 + 0.98 / (1.0 + np.exp(-12.0 * (cav_ratio - 0.55)))

    f_cav_v = 0.02 + 0.98 / (1.0 + np.exp(12.0 * (m["ZV"] - cav_ratio)))
    psi = -Q_mag * m["sin_r2"] * m["sin_z"] * f_cav_v
    psi[0, :] = 0.0
    psi[-1, :] = 0.0
    psi[:, 0] = 0.0
    psi[:, -1] = 0.0

    qz = (psi[1:, 1:-1] - psi[:-1, 1:-1]).ravel()
    qr = -(psi[1:-1, 1:] - psi[1:-1, :-1]).ravel()

    L_char = p.T_tank * 0.25
    q_ex_ax = (
        (0.02 + 0.98 / (1.0 + np.exp(12.0 * (m["z_ax_norm"] - cav_ratio))))
        * (0.05 * (0.5 * (eps[m["ax_a"]] + eps[m["ax_b"]]) * (L_char**4)) ** (1.0 / 3.0))
        * m["A_ax_face"]
        / m["dz"]
    )
    q_ex_rad = (
        (0.05 * (0.5 * (eps[m["rad_a"]] + eps[m["rad_b"]]) * (L_char**4)) ** (1.0 / 3.0))
        * m["A_rad_face"]
        / m["dr"]
    )

    Q = np.zeros((N_comp, N_comp))
    Q[m["ax_a"], m["ax_b"]] += np.maximum(qz, 0.0) + q_ex_ax
    Q[m["ax_b"], m["ax_a"]] += np.maximum(-qz, 0.0) + q_ex_ax
    Q[m["rad_a"], m["rad_b"]] += np.maximum(qr, 0.0) + q_ex_rad
    Q[m["rad_b"], m["rad_a"]] += np.maximum(-qr, 0.0) + q_ex_rad
    np.add.at(Q, (m["rs_loop_src"], m["rs_loop_dst"]), Q_rs)

    U_zones = np.zeros(N_comp)
    jac_mask = A_jacket > 0.0
    if np.any(jac_mask):
        mu_w = mu[jac_mask]
        z_wn = m["z_cell"][jac_mask[1:]] / H_liq
        mu_f = apparent_viscosity_vec(np.full(np.sum(jac_mask), max(gamma_mag * 0.2, 1.0)), 0.5 * (T_zones[jac_mask] + T_j), p)
        Re_eff = (
            Re_mag * (mu[idx_mag] / mu_w) * (0.02 + 0.98 / (1.0 + np.exp(12.0 * (z_wn - cav_ratio))))
            + np.where(z_wn < 0.5, 0.3 * Re_rs * (mu[0] / mu_w), 0.0)
        )
        h_in = np.maximum(
            0.54 * (np.maximum(Re_eff, 1.0) ** 0.67) * ((p.cp * mu_w / p.k_therm) ** 0.33) * ((mu_w / mu_f) ** 0.14) * p.k_therm / p.T_tank,
            25.0,
        )
        U_zones[jac_mask] = 1.0 / (1.0 / h_in + p.t_wall / p.k_wall + 1.0 / p.h_jacket + p.R_foul)

    v_suc = Q_rs / max(0.25 * np.pi * (0.55 * p.D_rs) ** 2, 1e-8)
    cav_kPa = (
        p.P_headspace
        + p.rho * 9.81 * H_liq
        - 0.5 * p.rho * (v_suc**2) * (1.0 + p.K_suction_loss)
        - vapor_pressure_antoine(float(T_zones[0]), p)
    ) / 1000.0
    Q_wall_loss = U_zones * A_jacket * (T_zones - T_j)
    S_gen = float(
        np.sum(P_zone / np.maximum(T_zones, 250.0))
        + np.sum(Q_wall_loss * (1.0 / max(T_j, 250.0) - 1.0 / np.maximum(T_zones, 250.0)))
    )
    nu_0 = mu[0] / p.rho

    return {
        "Q": Q, "qz": qz, "qr": qr, "P_zone": P_zone, "P_mag": P_mag, "P_rs": P_rs,
        "Q_mag": Q_mag, "Q_rs": Q_rs, "eps": eps, "mu": mu, "gamma": gamma_all,
        "Re_mag": Re_mag, "Re_rs": Re_rs, "U_zones": U_zones, "Q_wall_loss": Q_wall_loss,
        "H_c": H_c, "cav_ratio": cav_ratio, "alpha_cav": alpha_cav,
        "dT_pass_rs": P_zone[0] / (p.rho * p.cp * max(Q_rs, 1e-7)) if N_rs > 0 else 0.0,
        "cavitation_margin_kPa": cav_kPa, "S_gen_total": S_gen,
        "tau_E_0_ms": 17.3 * np.sqrt(nu_0 / max(eps[0], 1e-6)) * 1000.0 if N_rs > 0 else np.nan,
        "eta_0_um": ((nu_0**3 / max(eps[0], 1e-6)) ** 0.25) * 1e6 if N_rs > 0 else np.nan,
    }


def dae_rhs(t, y, p: VisiMixExtendedParams, m: dict):
    N_comp, V = m["N_comp"], m["V"]
    T_z, T_j, C_z = y[0:N_comp], y[N_comp], y[N_comp + 1 :]
    alg = solve_algebraic_state(T_z, T_j, p, m)
    Q, Q_out = alg["Q"], np.sum(alg["Q"], axis=1)
    out = np.empty_like(y)
    out[0:N_comp] = (Q.T @ T_z - Q_out * T_z) / V + (alg["P_zone"] - alg["Q_wall_loss"]) / (p.rho * p.cp * V)
    out[N_comp] = (p.m_dot_j * p.cp_j * (p.T_j_in - T_j) + np.sum(alg["Q_wall_loss"])) / (p.rho_j * p.cp_j * p.V_jacket)
    out[N_comp + 1 :] = (Q.T @ C_z - Q_out * C_z) / V
    return out


def integrate_dae_safe(y0, t_span, t_eval, p, m, rtol=1e-6, atol=1e-8):
    sol = solve_ivp(dae_rhs, t_span, y0, method="BDF", t_eval=t_eval, args=(p, m), jac_sparsity=m["jac_sparsity"], rtol=rtol, atol=atol)
    if not sol.success or sol.y.shape[1] < 2:
        sol = solve_ivp(dae_rhs, t_span, y0, method="Radau", t_eval=t_eval, args=(p, m), jac_sparsity=m["jac_sparsity"], rtol=max(rtol, 1e-3), atol=max(atol, 1e-5))
    return sol


# ==============================================================================
# 3. VISIMIX + DLVO DIAGNOSTICS ENGINE
# ==============================================================================
def compute_dlvo_stability(p: VisiMixExtendedParams, T_K: float, gamma_avg: float, mu_avg: float) -> dict:
    k_B, e_ch, N_A, eps_0, eps_r = 1.380649e-23, 1.6021766e-19, 6.02214076e23, 8.8541878e-12, 78.4
    a_r, T_s = 0.5 * p.d_particle, max(T_K, 250.0)
    kappa = np.sqrt((2.0 * N_A * (e_ch**2) * max(p.ionic_strength_M, 1e-5) * 1000.0) / (eps_0 * eps_r * k_B * T_s))
    h = np.geomspace(5e-10, 40e-9, 100)
    V_kBT = (
        2.0 * np.pi * eps_0 * eps_r * a_r * ((abs(p.zeta_mV) * 1e-3) ** 2) * np.exp(-kappa * h)
        - (p.hamaker_J * a_r) / (12.0 * h)
    ) / (k_B * T_s)
    barrier = float(max(np.max(V_kBT), 0.0))
    alpha_agg = float(np.exp(-min(max(barrier - 0.15 * np.log1p((mu_avg * max(gamma_avg, 1e-3) * (a_r**3)) / (k_B * T_s)), 0.0), 35.0)))
    status = "ELECTROSTATICALLY STABLE" if (barrier > 20.0 and alpha_agg < 0.05) else ("METASTABLE" if barrier > 8.0 else "UNSTABLE (Agglomeration)")
    return {"debye_nm": float(1e9 / kappa), "barrier_kBT": barrier, "alpha_agg": alpha_agg, "status": status}


def solve_swirl_velocity(M_total: float, mu_wall: float, H_liq: float, p: VisiMixExtendedParams) -> float:
    if M_total <= 1e-9:
        return 0.0
    A_wet = np.pi * p.T_tank * H_liq + 1.15 * 0.25 * np.pi * (p.T_tank**2)
    W_b = p.baffle_width_ratio * p.T_tank
    C_off = 0.035 * (p.off_center_ratio / 0.15) if p.off_center_ratio > 0 else 0.0
    v_th = 0.5
    for _ in range(10):
        f_w = fanning_friction(p.rho * v_th * p.T_tank / max(mu_wall, 1e-4), p)
        drag = (f_w + C_off) * A_wet * (0.5 * p.T_tank) + p.n_baffles * 1.8 * (W_b * H_liq) * (0.5 * p.T_tank - 0.5 * W_b)
        v_th = 0.5 * v_th + 0.5 * np.sqrt(max(2.0 * M_total / (p.rho * max(drag, 1e-6)), 0.0))
    return float(min(v_th, max(0.85 * np.pi * (p.N_mag_rpm / 60.0) * p.D_mag, 0.25 * np.pi * (p.N_rs_rpm / 60.0) * p.D_rs, 0.05)))


def terminal_settling_velocity(p: VisiMixExtendedParams, mu_liq: float) -> float:
    delta_rho = abs(p.rho_solid - p.rho)
    if delta_rho < 1e-3:
        return 0.0
    if HAS_FLUIDS:
        try:
            return float(fluids_v_terminal(D=p.d_particle, rhop=p.rho_solid, rho=p.rho, mu=max(mu_liq, 1e-4)))
        except Exception:
            pass
    v_t = (9.81 * delta_rho * p.d_particle**2) / (18.0 * max(mu_liq, 1e-4))
    for _ in range(10):
        Re_p = max(p.rho * v_t * p.d_particle / max(mu_liq, 1e-4), 1e-6)
        C_D = (24.0 / Re_p) * (1.0 + 0.15 * (Re_p ** 0.687)) if Re_p < 1000 else 0.44
        v_t = 0.5 * v_t + 0.5 * np.sqrt((4.0 * 9.81 * p.d_particle * delta_rho) / (3.0 * p.rho * C_D))
    return v_t


def compute_visimix_diagnostics(t_arr, y_arr, p: VisiMixExtendedParams, m: dict, ns_override: dict = None) -> dict:
    N_comp, Nr, Nz, V, A_jacket, H_liq = m["N_comp"], m["Nr"], m["Nz"], m["V"], m["A_jacket"], m["H_liq"]
    T_end, Tj_end = y_arr[0:N_comp, -1], y_arr[N_comp, -1]
    alg = solve_algebraic_state(T_end, Tj_end, p, m)

    N_mag, N_rs, g = p.N_mag_rpm / 60.0, p.N_rs_rpm / 60.0, 9.81
    w_vol = V / p.V_total
    C_traj = y_arr[N_comp + 1 :, :]
    C_mean = np.sum(w_vol[:, None] * C_traj, axis=0)
    CoV = np.sqrt(np.sum(w_vol[:, None] * (C_traj - C_mean[None, :]) ** 2, axis=0)) / np.maximum(C_mean, 1e-12)

    def interp_blend(tc):
        idx = np.where(CoV <= tc)[0]
        if len(idx) == 0:
            return np.nan
        k = idx[0]
        return 0.0 if k == 0 else float(t_arr[k - 1] + ((CoV[k - 1] - tc) / max(CoV[k - 1] - CoV[k], 1e-12)) * (t_arr[k] - t_arr[k - 1]))

    P_mag, P_rs = alg["P_mag"], alg["P_rs"]
    P_tot = P_mag + P_rs
    M_mag = P_mag / max(2.0 * np.pi * N_mag, 1e-6) if N_mag > 0 else 0.0
    M_rs = P_rs / max(2.0 * np.pi * N_rs, 1e-6) if N_rs > 0 else 0.0

    v_jet_mag = alg["Q_mag"] / max(np.pi * p.D_mag * p.blade_width_mag, 1e-6)
    v_jet_rs = alg["Q_rs"] / max(np.pi * p.D_rs * p.h_stator * p.stator_open_frac, 1e-6)

    if ns_override is not None:
        vr_2d = ns_override["ur"]
        vz_2d = ns_override["uz"]
        v_theta_2d = ns_override["v_theta"]
        v_mag_2d = ns_override["v_mag"]
        w_bulk_2d = ns_override["w_bulk"]
        v_theta = float(np.sum(w_bulk_2d * np.abs(v_theta_2d)))
        v_theta_peak = float(np.max(np.abs(v_theta_2d)))
        eps = alg["eps"].copy()
        eps[1:] = ns_override["eps"].ravel()
        mu = alg["mu"].copy()
        mu[1:] = (p.rho * ns_override["nu_lam_int"]).ravel()
        gamma_z = alg["gamma"].copy()
        gamma_z[1:] = ns_override["gamma_dissipation_equivalent"].ravel()
        mass_balance_err = float(np.max(np.abs(np.sum(ns_override["Q_ns_mat"], axis=0) - np.sum(ns_override["Q_ns_mat"], axis=1))))
    else:
        vz_face = (alg["qz"] / np.maximum(m["A_ax_face"], 1e-9)).reshape((Nr, Nz - 1))
        vr_face = (alg["qr"] / np.maximum(m["A_rad_face"], 1e-9)).reshape((Nr - 1, Nz))
        vz_2d = np.zeros((Nr, Nz))
        vz_2d[:, 0] = 0.5 * vz_face[:, 0]
        vz_2d[:, -1] = 0.5 * vz_face[:, -1]
        if Nz > 2:
            vz_2d[:, 1:-1] = 0.5 * (vz_face[:, :-1] + vz_face[:, 1:])

        vr_2d = np.zeros((Nr, Nz))
        vr_2d[0, :] = 0.5 * vr_face[0, :]
        vr_2d[-1, :] = 0.5 * vr_face[-1, :]
        if Nr > 2:
            vr_2d[1:-1, :] = 0.5 * (vr_face[:-1, :] + vr_face[1:, :])

        mu_wall_init = float(np.mean(alg["mu"][1 + (Nr - 1) * Nz + np.arange(Nz)]))
        v_theta = solve_swirl_velocity(M_mag + p.hsm_swirl_coupling * M_rs, mu_wall_init, H_liq, p)

        # 2D Rankine-wall radial profile + Taylor-Proudman axial swirl decay (gentle when yielded & unbaffled)
        r_norm = m["r_mid"] / m["R"]
        z_norm = m["z_mid"] / H_liq
        f_r = (r_norm / 0.65) / np.sqrt(1.0 + (r_norm / 0.65) ** 4)
        lam_z = 0.15 + 1.40 * max(1.0 - min(alg["cav_ratio"], 1.0), 0.0) + 0.35 * p.n_baffles
        f_z = np.exp(-lam_z * np.maximum(z_norm - 0.10, 0.0))
        f_2d = np.outer(f_r, f_z)
        w_bulk_2d = V[1:].reshape((Nr, Nz)) / np.sum(V[1:])
        v_theta_2d = v_theta * f_2d / max(float(np.sum(w_bulk_2d * f_2d)), 1e-6)
        v_theta_peak = float(np.max(np.abs(v_theta_2d)))

        v_mag_2d = np.sqrt(vz_2d**2 + vr_2d**2 + v_theta_2d**2)
        eps, mu, gamma_z = alg["eps"], alg["mu"], alg["gamma"]
        mass_balance_err = float(np.max(np.abs(np.sum(alg["Q"], axis=0) - np.sum(alg["Q"], axis=1))))

    v_zones = np.empty(N_comp)
    v_zones[0] = v_jet_rs
    v_zones[1:] = v_mag_2d.ravel()

    mu_wall_avg = float(np.mean(mu[1 + (Nr - 1) * Nz + np.arange(Nz)]))
    v_ax_up, v_ax_down, v_rad_low = float(np.max(vz_2d[-1, :])), float(abs(np.min(vz_2d[0, :]))), float(np.max(np.abs(vr_2d[:, 0])))
    v_wall = float(np.sqrt(v_ax_up**2 + v_theta**2))
    v_surf = float(np.sqrt(np.mean(vr_2d[:, -1] ** 2) + np.mean(v_theta_2d[:, -1] ** 2)))
    nu, tau_z = mu / p.rho, mu * gamma_z
    eps_avg, eps_max = float(np.sum(w_vol * eps)), float(np.max(eps))
    gamma_avg, tau_avg = float(np.sum(w_vol * gamma_z)), float(np.sum(w_vol * tau_z))

    tau_wall = 0.5 * fanning_friction(p.rho * v_wall * p.T_tank / max(mu_wall_avg, 1e-4), p) * p.rho * (v_wall**2)
    eta_z = ((nu**3 / np.maximum(eps, 1e-9)) ** 0.25) * 1e6
    eta_min_um = float(np.min(eta_z))
    D_t_avg = 0.05 * (eps_avg * ((0.1 * p.D_mag) ** 4)) ** (1.0 / 3.0)

    H_c = alg["H_c"]
    V_cav = min(0.25 * np.pi * (min(H_c / 0.45, p.T_tank) ** 2) * H_c, p.V_total)
    dead_metrics_noz = dead_zone_velocity_metrics(vr_2d, vz_2d, v_theta_2d,
                                                   V[1:].reshape((Nr,Nz)), p.v_dead_crit)
    dead_zone_cavern_pct = max(0.0, (1.0 - V_cav / p.V_total) * 100.0) if (p.tau_y_ref > 1e-4 and alg["cav_ratio"] < 0.99) else 0.0
    if ns_override is not None:
        dead_zone_pct = float(ns_override["dead_zone_low_total_pct"])
        H_v = float(ns_override["H_v_ns_mm"]) / 1000.0
    else:
        dead_zone_pct = max(
            dead_zone_cavern_pct,
            float(np.sum(w_vol[v_zones < p.v_dead_crit]) * 100.0),
        )
        H_v = ((v_theta**2) / g) * (1.0 + np.log(max(p.T_tank / max(p.D_mag, 1e-3), 1.1)))
    air_entr = (
        "HIGH RISK (Vortex reaches bottom impeller)"
        if H_v >= 0.85 * H_liq
        else ("MODERATE (Surface dipping / micro-bubble risk)" if (H_v >= 0.45 * H_liq or v_surf > 0.65) else "LOW / SAFE")
    )

    U_avg = float(np.sum(alg["U_zones"] * A_jacket) / max(float(np.sum(A_jacket)), 1e-6))
    Q_jac = float(np.sum(alg["Q_wall_loss"]))
    h_in_avg = 1.0 / max((1.0 / max(U_avg, 1e-3)) - (p.t_wall / p.k_wall + 1.0 / p.h_jacket + p.R_foul), 1e-5)

    idx_em = 0 if N_rs > 0 else m["idx_mag"]
    d_in = 0.725 * ((p.sigma_int / p.rho) ** 0.6) * (max(eps[idx_em], 1e-6) ** -0.4)
    Ca_c = 0.5 * (1.0 + 0.1 * np.log10(max(p.mu_disp / max(mu[idx_em], 1e-5), 0.1)) ** 2)
    d_vi = (2.0 * p.sigma_int * Ca_c) / max(max(mu[idx_em], 1e-5) * max(gamma_z[idx_em], 1e-3), 1e-6)
    d_max_m = d_in if d_in * 1e6 > eta_min_um else min(d_in, d_vi)

    nu_b = float(np.sum(w_vol[1:] * nu[1:]) / np.sum(w_vol[1:]))
    d_rho = abs(p.rho_solid - p.rho) / p.rho
    if d_rho > 1e-4 and p.w_solid_frac > 0:
        N_js = (
            60.0
            * p.S_zwietering
            * (nu_b**0.1)
            * ((g * d_rho) ** 0.45)
            * ((100.0 * p.w_solid_frac / max(1.0 - p.w_solid_frac, 1e-6)) ** 0.13)
            * (p.d_particle**0.2)
            * (p.D_mag**-0.85)
        )
        N_rat = p.N_mag_rpm / max(N_js, 1e-3)
        susp = "SETTLED" if N_rat < 0.7 else ("PARTIAL" if N_rat < 1.0 else ("OFF-BOTTOM SUSPENDED" if N_rat < 1.35 else "UNIFORM SUSPENSION"))
    else:
        N_js, N_rat, susp = 0.0, np.inf, "NO SOLIDS"

    T_bulk_K = float(np.sum(w_vol * T_end))
    cre = lambda re: "Laminar" if re < 10 else ("Transitional" if re < 1e4 else "Turbulent")
    Sh_sl = 2.0 + 0.52 * (((eps_avg ** (1 / 3)) * (p.d_particle ** (4 / 3)) / max(nu_b, 1e-7)) ** 0.52) * ((nu_b / max(p.D_AB, 1e-12)) ** (1 / 3))

    return {
        "H_liq": H_liq, "V_zones": V, "CoV": CoV, "vz_2d": vz_2d, "vr_2d": vr_2d, "v_mag_2d": v_mag_2d,
        "v_theta_peak": v_theta_peak, "U_zones_2d": alg["U_zones"][1:].reshape((Nr, Nz)),
        "P_mag_W": P_mag, "P_rs_W": P_rs, "P_tot_W": P_tot, "M_mag_Nm": M_mag, "M_rs_Nm": M_rs,
        "P_per_V_kW_m3": (P_tot / 1000.0) / p.V_total, "P_per_m_W_kg": P_tot / (p.rho * p.V_total),
        "v_tip_mag": np.pi * N_mag * p.D_mag, "v_tip_rs": np.pi * N_rs * p.D_rs,
        "Re_mag": alg["Re_mag"], "Re_rs": alg["Re_rs"],
        "v_jet_mag": v_jet_mag, "v_jet_rs": v_jet_rs, "v_ax_up": v_ax_up, "v_ax_down": v_ax_down,
        "v_theta": v_theta, "v_wall": v_wall, "v_zones": v_zones,
        "t_turnover_rs_s": p.V_total / max(alg["Q_rs"], 1e-9) if N_rs > 0 else np.inf,
        "eps_zones": eps, "eps_max": eps_max, "eps_avg": eps_avg, "eps_ratio": eps_max / max(eps_avg, 1e-9),
        "D_t_avg": D_t_avg, "eta_min_um": eta_min_um, "eta_avg_um": float(np.sum(w_vol * eta_z)),
        "gamma_zones": gamma_z, "gamma_max": float(np.max(gamma_z)), "gamma_avg": gamma_avg, "gamma_wall": tau_wall / max(mu_wall_avg, 1e-4),
        "tau_max": float(np.max(tau_z)), "tau_avg": tau_avg, "tau_wall": tau_wall,
        "t_95_s": interp_blend(0.05), "t_99_s": interp_blend(0.01),
        "dead_zone_pct": dead_zone_pct,
        "dead_zone_low_total_pct": dead_metrics_noz["low_total_pct"],
        "dead_zone_low_meridional_pct": dead_metrics_noz["low_meridional_pct"],
        "dead_zone_cavern_pct": dead_zone_cavern_pct, "H_c_ratio": alg["cav_ratio"], "alpha_cav": alg["alpha_cav"],
        "H_v_mm": H_v * 1000.0, "air_entrainment": air_entr,
        "regime_mag": cre(alg["Re_mag"]), "regime_rs": cre(alg["Re_rs"]),
        "mixing_type": (
            "Tangential Swirl-Dominated (Unbaffled)"
            if v_theta > 1.5 * max(v_ax_up, v_rad_low)
            else ("Balanced Axial-Radial + High-Shear" if v_ax_up >= 0.7 * v_rad_low else "Radial Lower Loop + High-Shear")
        ),
        "U_avg": U_avg, "h_in_avg": h_in_avg, "Q_jacket_W": Q_jac, "net_heat_W": P_tot - Q_jac,
        "dT_pass_rs_C": alg["dT_pass_rs"], "T_bulk_C": T_bulk_K - 273.15,
        "cavitation_margin_kPa": alg["cavitation_margin_kPa"], "S_gen_W_K": alg["S_gen_total"],
        "d_max_um": d_max_m * 1e6, "d_32_um": 0.55 * d_max_m * 1e6,
        "breakup_regime": "Turbulent Inertial (Hinze)" if d_in * 1e6 > eta_min_um else "Viscous Shear (Taylor)",
        "N_js_rpm": N_js, "N_over_Njs": N_rat, "susp_quality": susp,
        "v_settling_mm_s": terminal_settling_velocity(p, nu_b * p.rho) * 1000.0,
        "Sh_sl": Sh_sl, "k_sl_mm_s": (Sh_sl * p.D_AB / max(p.d_particle, 1e-9)) * 1000.0,
        "dlvo": compute_dlvo_stability(p, T_bulk_K, gamma_avg, nu_b * p.rho),
        "mass_balance_err": mass_balance_err,
        "tracer_mass_err_pct": abs(float(C_mean[-1]) - 1.0) * 100.0,
    }


@st.cache_data(show_spinner=False)
def run_cached_dae(
    p_dict: dict,
    t_end_s: float,
    coupling_mode: str = "CFD-Driven Compartmental Model (NS -> NoZ, < 1e-5)",
    ns_mode: str = "Auto (Laminar / Turbulent RANS)",
    n_iter: int = 200,
    operating_case: str = "Both mixers",
):
    """
    Runs both the Compartment DAE and the Monolithic Anderson 2D Navier-Stokes solver
    under the exact same operating_case ('Both mixers' / 'MAG only' / 'HSM only').
    """
    p_base = VisiMixExtendedParams(**p_dict)
    if operating_case == "MAG only":
        p = replace(p_base, N_rs_rpm=0.0)
    elif operating_case == "HSM only":
        p = replace(p_base, N_mag_rpm=0.0)
    else:
        p = p_base

    m = build_compartment_mesh(p)
    N_comp, Nr, Nz = m["N_comp"], m["Nr"], m["Nz"]
    T0 = np.full(N_comp, p.T_init)
    C0 = np.zeros(N_comp)
    C0[m["idx_top_wall"]] = p.V_total / m["V"][m["idx_top_wall"]]
    y0 = np.concatenate([T0, [p.T_j_in], C0])
    t_eval = np.linspace(0.0, t_end_s, 120)

    is_cfd_cm = coupling_mode.startswith("CFD-Driven")
    if is_cfd_cm:
        alg0 = solve_algebraic_state(T0, p.T_j_in, p, m)
        N_mag, N_rs = p.N_mag_rpm / 60.0, p.N_rs_rpm / 60.0
        diag_sc0 = {
            "M_mag_Nm": alg0["P_mag"] / max(2.0 * np.pi * N_mag, 1e-6) if N_mag > 0 else 0.0,
            "M_rs_Nm": alg0["P_rs"] / max(2.0 * np.pi * N_rs, 1e-6) if N_rs > 0 else 0.0,
            "v_jet_mag": alg0["Q_mag"] / max(np.pi * p.D_mag * p.blade_width_mag, 1e-6),
            "v_jet_rs": alg0["Q_rs"] / max(np.pi * p.D_rs * p.h_stator * p.stator_open_frac, 1e-6),
            "Re_mag": alg0["Re_mag"], "Re_rs": alg0["Re_rs"],
            "v_tip_mag": np.pi * N_mag * p.D_mag, "v_tip_rs": np.pi * N_rs * p.D_rs,
            "P_tot_W": alg0["P_mag"] + alg0["P_rs"], "P_mag_W": alg0["P_mag"], "P_rs_W": alg0["P_rs"],
            "U_avg": float(np.sum(alg0["U_zones"] * m["A_jacket"]) / max(np.sum(m["A_jacket"]), 1e-6)),
            "T_bulk_C": p.T_init - 273.15,
        }
        ns = solve_2d_navier_stokes_cfd(
            p, m, diag_sc0, apparent_viscosity_vec,
            np.full((Nr, Nz), p.T_init - 273.15), float(t_end_s), p.T_j_in - 273.15,
            flow_mode=ns_mode, n_iter=n_iter, tol=1e-6,
            U_zones_2d=alg0["U_zones"][1:].reshape((Nr, Nz)),
            operating_case=operating_case,
        )

        # Integrate Compartment DAE using exact divergence-free projected NS FV fluxes (rtol=1e-8)
        Q_cm = ns["Q_ns_mat"]
        Q_out_cm = np.sum(Q_cm, axis=1)
        P_cm = np.empty(N_comp)
        P_cm[0] = ns["P_z0_W"]
        P_cm[1:] = ns["P_bulk_cell"].ravel()
        U_cm = np.zeros(N_comp)
        U_cm[1:] = ns["U_2d"].ravel()
        V, Aj = m["V"], m["A_jacket"]

        def dae_cm_rhs(t, y):
            Tz, Tj, Cz = y[0:N_comp], y[N_comp], y[N_comp + 1 :]
            Qw = U_cm * Aj * (Tz - Tj)
            out = np.empty_like(y)
            out[0:N_comp] = (Q_cm.T @ Tz - Q_out_cm * Tz) / V + (P_cm - Qw) / (p.rho * p.cp * V)
            out[N_comp] = (p.m_dot_j * p.cp_j * (p.T_j_in - Tj) + np.sum(Qw)) / (p.rho_j * p.cp_j * p.V_jacket)
            out[N_comp + 1 :] = (Q_cm.T @ Cz - Q_out_cm * Cz) / V
            return out

        sol = solve_ivp(dae_cm_rhs, (0.0, t_end_s), y0, method="BDF", t_eval=t_eval, jac_sparsity=m["jac_sparsity"], rtol=1e-8, atol=1e-10)
        diag = compute_visimix_diagnostics(sol.t, sol.y, p, m, ns_override=ns)
    else:
        sol = integrate_dae_safe(y0, (0.0, t_end_s), t_eval, p, m, rtol=1e-6, atol=1e-8)
        diag = compute_visimix_diagnostics(sol.t, sol.y, p, m, ns_override=None)
        t1_T = (sol.y[1:N_comp, -1] - 273.15).reshape((Nr, Nz))
        T_j_avg_C = float(np.mean(sol.y[N_comp, :]) - 273.15)
        diag_sc = {
            k: float(diag[k])
            for k in ["M_mag_Nm", "M_rs_Nm", "P_mag_W", "P_rs_W", "v_jet_mag", "v_jet_rs", "Re_mag", "Re_rs", "v_tip_mag", "v_tip_rs", "P_tot_W", "U_avg", "T_bulk_C"]
        }
        ns = solve_2d_navier_stokes_cfd(
            p, m, diag_sc, apparent_viscosity_vec, t1_T, float(t_end_s), T_j_avg_C,
            flow_mode=ns_mode, n_iter=n_iter, tol=1e-6,
            U_zones_2d=diag["U_zones_2d"],
            operating_case=operating_case,
        )

    idx_sub = np.linspace(0, len(sol.t) - 1, min(30, len(sol.t)), dtype=int)
    t_sub = sol.t[idx_sub]
    sg, cv, mg, mb = [], [], [], []
    for k in idx_sub:
        ak = solve_algebraic_state(sol.y[0:N_comp, k], sol.y[N_comp, k], p, m)
        sg.append(ak["S_gen_total"])
        cv.append(ak["cavitation_margin_kPa"])
        mg.append(ak["mu"][0] * 1000.0)
        mb.append(float(np.mean(ak["mu"][1:])) * 1000.0)

    m_cache = {k: v for k, v in m.items() if k != "jac_sparsity"}
    return sol.t, sol.y, t_sub, np.array(mg), np.array(mb), np.array(sg), np.array(cv), diag, m_cache, ns


@st.cache_data(show_spinner=False)
def run_cached_blade_2d_xy(
    cad_dict: dict,
    cfd_dict: dict,
    T_bulk_C: float,
    grid_n: int,
    n_steps: int,
    rotation_mode: str,
    domain_mode: str,
    flow_mode: str,
    operating_case: str,
    Re_eff_hint: float,
) -> dict:
    cad_p = BottomMixerVesselParams(**cad_dict)
    cfd_p = VisiMixExtendedParams(**cfd_dict)
    return solve_2d_xy_blade_cfd(
        cad_p=cad_p,
        cfd_p=cfd_p,
        apparent_viscosity_fn=apparent_viscosity_vec,
        T_bulk_C=T_bulk_C,
        grid_n=grid_n,
        n_steps=n_steps,
        rotation_mode=rotation_mode,
        domain_mode=domain_mode,
        flow_mode=flow_mode,
        operating_case=operating_case,
        Re_eff_hint=Re_eff_hint,
    )


@st.cache_data(show_spinner=False)
def run_cached_blade_3d_xyz(
    cad_dict: dict,
    cfd_dict: dict,
    grid_n: int,
    n_steps: int,
    flow_mode: str,
    operating_case: str,
    t_end_s: float,
) -> dict:
    cad_p = BottomMixerVesselParams(**cad_dict)
    cfd_p = VisiMixExtendedParams(**cfd_dict)
    return solve_3d_blade_meshed_cfd(
        cad_p=cad_p,
        cfd_p=cfd_p,
        apparent_viscosity_fn=apparent_viscosity_vec,
        grid_n=grid_n,
        n_steps=n_steps,
        flow_mode=flow_mode,
        operating_case=operating_case,
        t_end_s=t_end_s,
    )


# ==============================================================================
# 4. LIVE 2D PSEUDO-CFD SVG RENDERER (WITH VOLUME-CONSERVING RANKINE VORTEX)
# ==============================================================================
def render_highres_vessel_svg(
    p: VisiMixExtendedParams,
    m: dict,
    field_2d: np.ndarray,
    z0_val: float,
    T_j_C: float,
    diag: dict,
    t_cur: float,
    field_name: str,
    unit: str,
    cmap_name: str,
    mag_label: str = "Magnetic Mixer",
    hs_label: str = "High-Shear (Z0)",
) -> str:
    Nr, Nz = m["Nr"], m["Nz"]
    f_min, f_max = float(np.min(field_2d)), float(np.max(field_2d))
    f_span = max(f_max - f_min, 1e-6)
    cmap = plt.get_cmap(cmap_name)
    val_col = lambda v: mcolors.to_hex(cmap(np.clip((v - f_min) / f_span, 0.0, 1.0)))

    cx, W = 250.0, 260.0
    x_l, x_r = cx - W / 2.0, cx + W / 2.0
    y_top_head, y_surf, y_cyl_bot, y_dish_bot = 55.0, 115.0, 395.0, 445.0
    H_px, dx_half, dy_cell = y_dish_bot - y_surf, (W / 2.0) / Nr, (y_dish_bot - y_surf) / Nz

    cell_rects = []
    for i in range(Nr):
        for j in range(Nz):
            col = val_col(float(field_2d[i, j]))
            y_bot_c = y_dish_bot - j * dy_cell
            y_top_c = y_top_head if (j == Nz - 1) else (y_dish_bot - (j + 1) * dy_cell)
            h_c = (y_bot_c - y_top_c) + 0.5
            cell_rects.append(f'<rect x="{cx + i * dx_half:.2f}" y="{y_top_c:.2f}" width="{dx_half + 0.5:.2f}" height="{h_c:.2f}" fill="{col}"/>')
            cell_rects.append(f'<rect x="{cx - (i + 1) * dx_half:.2f}" y="{y_top_c:.2f}" width="{dx_half + 0.5:.2f}" height="{h_c:.2f}" fill="{col}"/>')
    cells_svg = "\n".join(cell_rects)

    vz_2d, vr_2d = diag["vz_2d"], diag["vr_2d"]
    v_scale = max(float(np.max(np.hypot(vz_2d, vr_2d))), 0.05)
    vec_lines = []
    for i in range(0, Nr, max(1, Nr // 4)):
        for j in range(0, Nz, max(1, Nz // 6)):
            vz, vr = float(vz_2d[i, j]), float(vr_2d[i, j])
            vm = np.hypot(vz, vr)
            if vm < 0.02 * v_scale:
                continue
            L_a = 8.0 + 16.0 * (vm / v_scale)
            ux, uy = (vr / vm) * L_a, -(vz / vm) * L_a
            yc, xrc, xlc = y_dish_bot - (j + 0.5) * dy_cell, cx + (i + 0.5) * dx_half, cx - (i + 0.5) * dx_half
            vec_lines.append(f'<line x1="{xrc:.1f}" y1="{yc:.1f}" x2="{xrc + ux:.1f}" y2="{yc + uy:.1f}" stroke="#0f172a" stroke-width="1.4" opacity="0.72" marker-end="url(#arrDark)"/>')
            vec_lines.append(f'<line x1="{xlc:.1f}" y1="{yc:.1f}" x2="{xlc - ux:.1f}" y2="{yc + uy:.1f}" stroke="#0f172a" stroke-width="1.4" opacity="0.72" marker-end="url(#arrDark)"/>')

    x_mag = cx - min(max(p.off_center_ratio, 0.12), 0.35) * W * 1.1
    x_rs = cx + 0.25 * W
    H_liq_m = max(diag["H_liq"], 0.05)
    vortex_frac = float(np.clip((diag["H_v_mm"] / 1000.0) / H_liq_m, 0.0, 0.94))
    Hv_px = vortex_frac * H_px
    y_wall_rise = max(y_surf - 0.25 * Hv_px, y_top_head + 36.0)
    y_vortex_tip = min(y_surf + 0.75 * Hv_px, y_dish_bot - 14.0)

    xs_v = np.linspace(x_l, x_r, 45)
    r_core_px = max(0.16 * W, 24.0)
    rk = 1.0 / (1.0 + (np.abs(xs_v - x_mag) / r_core_px) ** 2.2)
    ys_v = y_wall_rise + (y_vortex_tip - y_wall_rise) * ((rk - float(np.min(rk))) / max(1.0 - float(np.min(rk)), 1e-6))

    vortex_curve = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs_v, ys_v))
    headspace_poly = (
        f"M {x_l:.1f} {y_top_head + 35:.1f} Q {cx:.1f} {y_top_head - 25:.1f}, {x_r:.1f} {y_top_head + 35:.1f} "
        f"L {x_r:.1f} {ys_v[-1]:.1f} " + " ".join(f"L {x:.1f} {y:.1f}" for x, y in zip(xs_v[::-1], ys_v[::-1])) + " Z"
    )

    vortex_ov = (
        f'<line x1="{x_l:.1f}" y1="{y_surf:.1f}" x2="{x_r:.1f}" y2="{y_surf:.1f}" stroke="#64748b" stroke-width="1.1" stroke-dasharray="4,4" opacity="0.75"/>'
        f'<line x1="{x_mag:.1f}" y1="{y_wall_rise:.1f}" x2="{x_mag:.1f}" y2="{y_vortex_tip:.1f}" stroke="#0284c7" stroke-width="1.8"/>'
        f'<circle cx="{x_mag:.1f}" cy="{y_vortex_tip:.1f}" r="3.2" fill="#0284c7"/>'
    )
    if Hv_px > 10.0:
        for fr in (0.35, 0.65):
            rx_r = max(r_core_px * (1.15 - 0.70 * fr), 8.0)
            vortex_ov += (
                f'<ellipse cx="{x_mag:.1f}" cy="{y_wall_rise + fr * (y_vortex_tip - y_wall_rise):.1f}" '
                f'rx="{rx_r:.1f}" ry="{max(rx_r * 0.22, 3.0):.1f}" fill="none" stroke="#0284c7" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.7"/>'
            )

    cav_frac = float(np.clip(diag["H_c_ratio"], 0.12, 1.05))
    cavern_svg = (
        f'<path d="M {cx - W*0.48:.1f} {y_dish_bot - 10:.1f} A {W*0.48:.1f} {max(min(cav_frac, 1.0)*H_px*0.92, 24.0):.1f} 0 0 1 {cx + W*0.48:.1f} {y_dish_bot - 10:.1f}" '
        f'fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="7,4" clip-path="url(#vesselClip)"/>'
        if (p.tau_y_ref > 1e-4 or cav_frac < 0.98)
        else ""
    )

    bw = max(p.baffle_width_ratio * W, 10.0)
    baffles_svg = (
        f'<rect x="{x_l + 3:.1f}" y="{y_surf + 12:.1f}" width="{bw:.1f}" height="{y_cyl_bot - y_surf - 22:.1f}" fill="#64748b" stroke="#0f172a" opacity="0.88"/>'
        f'<rect x="{x_r - bw - 3:.1f}" y="{y_surf + 12:.1f}" width="{bw:.1f}" height="{y_cyl_bot - y_surf - 22:.1f}" fill="#64748b" stroke="#0f172a" opacity="0.88"/>'
        if p.n_baffles > 0
        else ""
    )

    cb_stops = "".join(f'<stop offset="{int(f * 100)}%" stop-color="{mcolors.to_hex(cmap(1.0 - f))}"/>' for f in np.linspace(0.0, 1.0, 9))
    vessel_path = f"M {x_l:.1f} {y_top_head + 35:.1f} Q {cx:.1f} {y_top_head - 25:.1f}, {x_r:.1f} {y_top_head + 35:.1f} L {x_r:.1f} {y_cyl_bot:.1f} Q {x_r:.1f} {y_dish_bot:.1f}, {cx:.1f} {y_dish_bot:.1f} Q {x_l:.1f} {y_dish_bot:.1f}, {x_l:.1f} {y_cyl_bot:.1f} Z"
    jp = 14.0
    jacket_path = (
        f"M {x_l - jp:.1f} {y_surf + 22:.1f} L {x_l - jp:.1f} {y_cyl_bot + 4:.1f} "
        f"Q {x_l - jp:.1f} {y_dish_bot + jp:.1f}, {cx:.1f} {y_dish_bot + jp:.1f} "
        f"Q {x_r + jp:.1f} {y_dish_bot + jp:.1f}, {x_r + jp:.1f} {y_cyl_bot + 4:.1f} "
        f"L {x_r + jp:.1f} {y_surf + 22:.1f} L {x_r:.1f} {y_surf + 22:.1f} L {x_r:.1f} {y_cyl_bot:.1f} "
        f"Q {x_r:.1f} {y_dish_bot:.1f}, {cx:.1f} {y_dish_bot:.1f} Q {x_l:.1f} {y_dish_bot:.1f}, {x_l:.1f} {y_cyl_bot:.1f} "
        f"L {x_l:.1f} {y_surf + 22:.1f} Z"
    )
    air_col = "#dc2626" if "HIGH" in diag["air_entrainment"] else ("#d97706" if "MODERATE" in diag["air_entrainment"] else "#16a34a")

    return f"""
    <div style="display:flex;justify-content:center;background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:8px;">
    <svg viewBox="0 0 720 515" width="100%" style="max-width:860px;font-family:Inter,system-ui,sans-serif;">
      <defs>
        <clipPath id="vesselClip"><path d="{vessel_path}"/></clipPath>
        <linearGradient id="fieldGrad" x1="0%" y1="0%" x2="0%" y2="100%">{cb_stops}</linearGradient>
        <marker id="arrDark" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#0f172a"/></marker>
      </defs>
      <text x="20" y="24" font-size="14" font-weight="700" fill="#0f172a">Live {Nr}×{Nz}+1 ({m['N_comp']}-Compartment) Pseudo-CFD: {field_name} (t = {t_cur:.1f} s)</text>
      <text x="20" y="41" font-size="11" fill="#475569">{p.V_total*1000:.0f} L | T={p.T_tank:.2f} m | H={H_liq_m:.2f} m | Baffles={p.n_baffles} | Mag={p.N_mag_rpm:.0f} RPM | R-S={p.N_rs_rpm:.0f} RPM</text>
      <path d="{jacket_path}" fill="#bae6fd" stroke="#334155" stroke-width="1.8"/>
      <text x="{x_l - jp - 6:.1f}" y="315" text-anchor="end" font-size="10" font-weight="600" fill="#334155">Jacket</text>
      <text x="{x_l - jp - 6:.1f}" y="328" text-anchor="end" font-size="10" fill="#475569">{T_j_C:.1f} °C</text>
      <g clip-path="url(#vesselClip)">{cells_svg}{''.join(vec_lines)}<path d="{headspace_poly}" fill="#e2e8f0" fill-opacity="0.95"/><path d="{vortex_curve}" fill="none" stroke="#0284c7" stroke-width="2.6"/>{vortex_ov}{baffles_svg}</g>
      {cavern_svg}
      <rect x="{x_mag - 5:.1f}" y="{y_cyl_bot + 26:.1f}" width="10" height="38" fill="#475569" stroke="#0f172a"/>
      <polygon points="{x_mag - 22:.1f},{y_cyl_bot + 16:.1f} {x_mag + 22:.1f},{y_cyl_bot + 16:.1f} {x_mag + 16:.1f},{y_cyl_bot + 24:.1f} {x_mag - 16:.1f},{y_cyl_bot + 24:.1f}" fill="#94a3b8" stroke="#0f172a"/>
      <rect x="{x_mag - 15:.1f}" y="{y_dish_bot + jp + 2:.1f}" width="30" height="20" rx="3" fill="#334155"/>
      <text x="{x_mag:.1f}" y="{y_dish_bot + jp + 35:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#1e293b">{mag_label}</text>
      <rect x="{x_rs - 5:.1f}" y="{y_cyl_bot + 22:.1f}" width="10" height="44" fill="#475569" stroke="#0f172a"/>
      <rect x="{x_rs - 16:.1f}" y="{y_cyl_bot + 4:.1f}" width="32" height="20" rx="3" fill="#fecaca" stroke="#dc2626" stroke-width="1.8"/>
      <rect x="{x_rs - 18:.1f}" y="{y_dish_bot + jp + 2:.1f}" width="36" height="22" rx="3" fill="#991b1b"/>
      <text x="{x_rs:.1f}" y="{y_dish_bot + jp + 35:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#991b1b">{hs_label}</text>
      <path d="{vessel_path}" fill="none" stroke="#1e293b" stroke-width="2.5"/>
      <text x="{cx:.1f}" y="{y_top_head + 28:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#0369a1">Vortex Hv = {diag['H_v_mm']:.0f} mm ({vortex_frac*100:.0f}% H) | Cavern Hc/H = {diag['H_c_ratio']:.2f}</text>
      <g transform="translate(430,75)">
        <text x="0" y="0" font-size="11.5" font-weight="700" fill="#0f172a">{field_name} [{unit}]</text>
        <rect x="0" y="10" width="18" height="145" rx="3" fill="url(#fieldGrad)" stroke="#64748b"/>
        <text x="26" y="20" font-size="10.5" font-weight="600" fill="#0f172a">{f_max:.2f} {unit} (Max)</text>
        <text x="26" y="85" font-size="10" fill="#475569">{0.5*(f_min+f_max):.2f} {unit}</text>
        <text x="26" y="154" font-size="10.5" font-weight="600" fill="#0f172a">{f_min:.2f} {unit} (Min)</text>
        <rect x="0" y="172" width="265" height="228" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
        <text x="12" y="192" font-size="11.5" font-weight="700" fill="#0f172a">Live Hydro-Thermal Telemetry</text>
        <line x1="12" y1="200" x2="253" y2="200" stroke="#e2e8f0"/>
        <text x="12" y="218" font-size="10.5" fill="#334155">Active Compartments:</text><text x="253" y="218" text-anchor="end" font-size="10.5" font-weight="700" fill="#0f172a">{m['N_comp']} ({Nr}r×{Nz}z+Z0)</text>
        <text x="12" y="237" font-size="10.5" fill="#334155">Z0 Shear Gap {field_name}:</text><text x="253" y="237" text-anchor="end" font-size="10.5" font-weight="700" fill="#dc2626">{z0_val:.2f} {unit}</text>
        <text x="12" y="256" font-size="10.5" fill="#334155">Shear-Gap Spike (ΔT_pass):</text><text x="253" y="256" text-anchor="end" font-size="10.5" font-weight="600" fill="#dc2626">+{diag['dT_pass_rs_C']:.2f} °C</text>
        <text x="12" y="275" font-size="10.5" fill="#334155">Axial Vel (Up / Down):</text><text x="253" y="275" text-anchor="end" font-size="10.5" font-weight="600" fill="#0f172a">{diag['v_ax_up']:.2f} / {diag['v_ax_down']:.2f} m/s</text>
        <text x="12" y="294" font-size="10.5" fill="#334155">Tangential Swirl (v_θ):</text><text x="253" y="294" text-anchor="end" font-size="10.5" font-weight="600" fill="#0369a1">{diag['v_theta']:.2f} m/s</text>
        <text x="12" y="313" font-size="10.5" fill="#334155">Vortex / Air Risk:</text><text x="253" y="313" text-anchor="end" font-size="10" font-weight="700" fill="{air_col}">{diag['air_entrainment'].split(' (')[0]}</text>
        <text x="12" y="332" font-size="10.5" fill="#334155">Dead Zone Volume:</text><text x="253" y="332" text-anchor="end" font-size="10.5" font-weight="700" fill="{'#dc2626' if diag['dead_zone_pct'] >= 5 else '#16a34a'}">{diag['dead_zone_pct']:.1f}%</text>
        <text x="12" y="351" font-size="10.5" fill="#334155">Mass Balance Residual:</text><text x="253" y="351" text-anchor="end" font-size="10" font-weight="700" fill="#16a34a">{diag['mass_balance_err']:.1e} m³/s</text>
        <line x1="12" y1="364" x2="253" y2="364" stroke="#e2e8f0"/>
        <text x="12" y="381" font-size="9.5" fill="#475569">Driven directly by Tab 1 CAD geometry.</text>
      </g>
    </svg></div>"""


# ==============================================================================
# 5. FLOWMLLAB-STYLE GP-UQ MULTI-SCALE OPTIMIZER
# ==============================================================================
def build_scale_params(
    base: VisiMixExtendedParams,
    scale_name: str,
    sw_nr: int,
    sw_nz: int,
    N_mag_override: float = None,
    N_rs_override: float = None,
) -> VisiMixExtendedParams:
    sp = VESSEL_PRESETS[scale_name]
    return replace(
        base,
        n_r=sw_nr,
        n_z=sw_nz,
        V_total=sp["V_L"] / 1000.0,
        T_tank=sp["T_tank"],
        H_liq_override=sp["H_m"],
        bottom_type=sp.get("bottom_type", "din28011_torispherical"),
        D_mag=sp["D_mag"],
        blade_width_mag=sp["blade_w"],
        D_rs=sp["D_rs"],
        delta_gap=sp.get("delta_gap", base.delta_gap),
        h_stator=sp["h_stator"],
        t_wall=sp["t_wall_mm"] / 1000.0,
        m_dot_j=sp["m_dot_j"],
        V_jacket=sp["V_jacket"],
        N_mag_rpm=float(sp["N_mag"] if N_mag_override is None else N_mag_override),
        N_rs_rpm=float(sp["N_rs"] if N_rs_override is None else N_rs_override),
    )


def evaluate_setpoint_fast(p_scale: VisiMixExtendedParams, N_mag_rpm: float, N_rs_rpm: float, t_h: float = 180.0) -> dict:
    p = replace(p_scale, N_mag_rpm=float(N_mag_rpm), N_rs_rpm=float(N_rs_rpm))
    m = build_compartment_mesh(p)
    N_comp = m["N_comp"]
    T0 = np.full(N_comp, p.T_init)
    C0 = np.zeros(N_comp)
    C0[m["idx_top_wall"]] = p.V_total / m["V"][m["idx_top_wall"]]
    sol = integrate_dae_safe(
        np.concatenate([T0, [p.T_j_in], C0]),
        (0.0, t_h),
        np.unique(np.concatenate([np.linspace(0, 30, 30), np.linspace(30, t_h, 30)])),
        p,
        m,
        rtol=1e-3,
        atol=1e-5,
    )
    diag = compute_visimix_diagnostics(sol.t, sol.y, p, m)
    t_95 = diag["t_95_s"] if not np.isnan(diag["t_95_s"]) else t_h * (1.0 + diag["CoV"][-1] / 0.05)
    alg_0 = solve_algebraic_state(sol.y[0:N_comp, 0], sol.y[N_comp, 0], p, m)
    return {
        "N_mag_rpm": float(N_mag_rpm), "N_rs_rpm": float(N_rs_rpm), "t_95": float(t_95),
        "dT_pass": float(diag["dT_pass_rs_C"]), "eta_0": float(diag["eta_min_um"]),
        "d_32_um": float(diag["d_32_um"]), "dead_zone_pct": float(diag["dead_zone_pct"]), "H_v_mm": float(diag["H_v_mm"]),
        "cav_margin_kPa": float(min(alg_0["cavitation_margin_kPa"], diag["cavitation_margin_kPa"])),
        "alpha_cav": float(diag["alpha_cav"]), "dT_bulk": float(np.sum((m["V"] / p.V_total) * sol.y[0:N_comp, -1]) - p.T_init),
        "P_total_kW": float(diag["P_tot_W"] / 1000.0), "turnover_s": float(diag["t_turnover_rs_s"]), "S_gen": float(diag["S_gen_W_K"]),
    }


def run_flowmllab_gp_scaleup(p_scale, targets, mag_b, rs_b, weights, constraints, n_lhs=14, progress_cb=None):
    u = LatinHypercube(d=2, seed=42).random(n=n_lhs)
    X = np.column_stack([mag_b[0] + u[:, 0] * (mag_b[1] - mag_b[0]), rs_b[0] + u[:, 1] * (rs_b[1] - rs_b[0])])
    records = []
    for k, (nm, nr) in enumerate(X):
        res = evaluate_setpoint_fast(p_scale, nm, nr)
        if np.isfinite(res["t_95"]) and res["S_gen"] >= -1e-9:
            records.append(res)
        if progress_cb:
            progress_cb((k + 1) / (n_lhs + 2))

    if len(records) == 0:
        records = [evaluate_setpoint_fast(p_scale, 0.5 * sum(mag_b), 0.5 * sum(rs_b))]

    mg, rg = np.linspace(*mag_b, 30), np.linspace(*rs_b, 30)
    M, R = np.meshgrid(mg, rg)
    X_dense = np.column_stack([M.ravel(), R.ravel()])
    X_tr = np.array([[r["N_mag_rpm"], r["N_rs_rpm"]] for r in records])
    kpis = ["t_95", "dT_pass", "eta_0", "cav_margin_kPa", "alpha_cav", "dT_bulk"]
    maps = {}

    if HAS_SKLEARN and len(records) >= 6:
        sc = StandardScaler().fit(X_tr)
        Xs_tr, Xs_de = sc.transform(X_tr), sc.transform(X_dense)
        for k in kpis:
            gp = GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * Matern(length_scale=[1.0, 1.0], nu=2.5) + WhiteKernel(1e-5),
                normalize_y=True,
                n_restarts_optimizer=2,
                random_state=42,
            )
            gp.fit(Xs_tr, np.array([r[k] for r in records]))
            mn, sd = gp.predict(Xs_de, return_std=True)
            maps[k], maps[f"{k}_std"] = mn.reshape(M.shape), sd.reshape(M.shape)
    else:
        from scipy.interpolate import griddata
        for k in kpis:
            y_vals = np.array([r[k] for r in records])
            maps[k] = np.full(M.shape, float(y_vals[0])) if len(records) == 1 else griddata(X_tr, y_vals, (M, R), method="nearest")
            maps[f"{k}_std"] = np.zeros_like(M)

    maps["loss"] = (
        weights["t_95"] * ((maps["t_95"] - targets["t_95"]) / max(targets["t_95"], 1e-3)) ** 2
        + weights["dT_pass"] * ((maps["dT_pass"] - targets["dT_pass"]) / max(targets["dT_pass"], 1e-3)) ** 2
        + weights["eta_0"] * ((maps["eta_0"] - targets["eta_0"]) / max(targets["eta_0"], 1e-3)) ** 2
    )
    maps["feasible"] = (
        (maps["cav_margin_kPa"] >= constraints["min_cav_kPa"])
        & (maps["alpha_cav"] >= constraints["min_alpha_cav"])
        & (maps["dT_bulk"] <= constraints["max_dT_bulk"])
    ).astype(float)
    masked = np.where(maps["feasible"] > 0.5, maps["loss"], np.inf)
    idx_b = np.unravel_index(np.argmin(maps["loss"] if np.all(np.isinf(masked)) else masked), maps["loss"].shape)

    opt = evaluate_setpoint_fast(p_scale, float(M[idx_b]), float(R[idx_b]))
    opt["gp_pred_t95"], opt["gp_2sigma_t95"] = float(maps["t_95"][idx_b]), float(2.0 * maps["t_95_std"][idx_b])
    opt["gp_err_pct"] = abs(opt["gp_pred_t95"] - opt["t_95"]) / max(opt["t_95"], 1e-6) * 100.0
    opt["X_lhs"] = X_tr
    if progress_cb:
        progress_cb(1.0)
    return opt, mg, rg, maps


# ==============================================================================
# 6. PBE (PBEPACK FIXED-PIVOT + PBM_SCHEMES KOREN TVD) & V&V BENCHMARK
# ==============================================================================
def build_pbe_grid(d_min_um: float = 0.5, d_max_um: float = 200.0, M: int = 22):
    d_um = np.geomspace(d_min_um, d_max_um, M)
    d_m = d_um * 1e-6
    v_m3 = (np.pi / 6.0) * (d_m ** 3)
    ratio = d_um[1] / d_um[0]
    d_edges = np.concatenate([[d_um[0] / np.sqrt(ratio)], d_um * np.sqrt(ratio)])

    W_break = np.zeros((M, M))
    for m in range(1, M):
        vp = v_m3[m]
        for prob, f1, f2 in [(0.60, 0.50, 0.50), (0.40, 0.25, 0.75)]:
            for frac in (f1, f2):
                vd = frac * vp
                if vd <= v_m3[0]:
                    W_break[0, m] += prob * (vd / vp)
                else:
                    j = int(np.clip(np.searchsorted(v_m3, vd) - 1, 0, M - 2))
                    W_break[j, m] += prob * ((v_m3[j + 1] - vd) / (v_m3[j + 1] - v_m3[j])) * v_m3[j] / vp
                    W_break[j + 1, m] += prob * ((vd - v_m3[j]) / (v_m3[j + 1] - v_m3[j])) * v_m3[j + 1] / vp

    pi, pj, sf, deq, gc, cols = [], [], [], [], [], []
    for i in range(M):
        for j in range(i, M):
            vs = v_m3[i] + v_m3[j]
            if vs > v_m3[-1]:
                continue
            k = int(np.clip(np.searchsorted(v_m3, vs) - 1, 0, M - 2))
            col = np.zeros(M)
            col[i] -= v_m3[i]
            col[j] -= v_m3[j]
            col[k] += ((v_m3[k + 1] - vs) / (v_m3[k + 1] - v_m3[k])) * v_m3[k]
            col[k + 1] += ((vs - v_m3[k]) / (v_m3[k + 1] - v_m3[k])) * v_m3[k + 1]
            pi.append(i)
            pj.append(j)
            sf.append(0.5 if i == j else 1.0)
            deq.append((d_m[i] * d_m[j]) / (d_m[i] + d_m[j]))
            gc.append(((d_m[i] + d_m[j]) ** 2) * np.sqrt(d_m[i] ** (2 / 3) + d_m[j] ** (2 / 3)))
            cols.append(col)

    return {
        "M": M, "d_um": d_um, "d_m": d_m, "v_m3": v_m3, "d_edges_um": d_edges, "W_break": W_break,
        "C_inc": np.column_stack(cols) if cols else np.zeros((M, 0)),
        "pair_i": np.array(pi, dtype=int), "pair_j": np.array(pj, dtype=int),
        "sym_fac": np.array(sf), "d_eq4": np.array(deq) ** 4, "geom_coll": np.array(gc),
    }


def compute_psd_stats(d_um: np.ndarray, d_edges_um: np.ndarray, phi_bins: np.ndarray) -> dict:
    w = np.maximum(phi_bins, 0.0)
    ws = float(np.sum(w))
    if ws <= 1e-15:
        return {"Dv10": np.nan, "Dv50": np.nan, "Dv90": np.nan, "Span": np.nan, "d32": np.nan}
    cdf = np.concatenate([[0.0], np.cumsum(w) / ws])
    d10, d50, d90 = 10.0 ** np.interp([0.10, 0.50, 0.90], cdf, np.log10(d_edges_um))
    return {"Dv10": float(d10), "Dv50": float(d50), "Dv90": float(d90), "Span": float((d90 - d10) / max(d50, 1e-9)), "d32": float(ws / np.sum(w / d_um))}


@st.cache_data(show_spinner=False)
def run_cached_pbe(
    p_dict: dict, t_dae: np.ndarray, y_dae: np.ndarray, dv50_init: float,
    gsd_init: float, M_bins: int, C_b1: float, C_b2: float, C_c1: float, C_c2: float,
    scheme: str, use_dlvo_coal: bool,
):
    p = VisiMixExtendedParams(**p_dict)
    m = build_compartment_mesh(p)
    N_comp, V, mmap = m["N_comp"], m["V"], m["macro_map"]
    grid = build_pbe_grid(0.5, max(250.0, dv50_init * 3.5), M_bins)
    M = grid["M"]

    G = np.zeros((6, N_comp))
    for z in range(6):
        G[z, mmap == z] = 1.0
    V_6_raw = G @ V
    act = V_6_raw > 0.0
    V_6 = np.where(act, V_6_raw, 1.0)
    w_6 = V_6_raw / np.sum(V_6_raw)

    k_idx = np.linspace(0, len(t_dae) - 1, min(18, len(t_dae)), dtype=int)
    t_k = t_dae[k_idx]
    Qk, ek, mk, gk = np.zeros((len(k_idx), 6, 6)), np.zeros((len(k_idx), 6)), np.zeros((len(k_idx), 6)), np.zeros((len(k_idx), 6))
    for ik, k in enumerate(k_idx):
        alg = solve_algebraic_state(y_dae[0:N_comp, k], y_dae[N_comp, k], p, m)
        Qm = G @ alg["Q"] @ G.T
        np.fill_diagonal(Qm, 0.0)
        Qk[ik] = Qm
        ek[ik] = np.where(act, (G @ (V * alg["eps"])) / V_6, 0.0)
        mk[ik] = np.where(act, (G @ (V * alg["mu"])) / V_6, 1e-3)
        gk[ik] = np.where(act, (G @ (V * alg["gamma"])) / V_6, 0.0)

    d_m, v_m3, W_b, C_inc = grid["d_m"], grid["v_m3"], grid["W_break"], grid["C_inc"]
    pi, pj, sf, deq4, gc = grid["pair_i"], grid["pair_j"], grid["sym_fac"], grid["d_eq4"], grid["geom_coll"]
    tau_s = 4.0 * p.sigma_int / d_m
    dlvo_f = (
        compute_dlvo_stability(p, float(np.mean(y_dae[0:N_comp, -1])), float(np.mean(gk[-1, act])), float(np.mean(mk[-1, act])))["alpha_agg"]
        if use_dlvo_coal
        else 1.0
    )
    is_tvd, dln_v = ("TVD" in scheme), np.log(v_m3[1] / v_m3[0])

    def pbe_rhs(t, y):
        phi = np.maximum(y.reshape((6, M)), 0.0)
        hi = int(np.clip(np.searchsorted(t_k, t), 1, len(t_k) - 1))
        lo = hi - 1
        f = float(np.clip((t - t_k[lo]) / max(t_k[hi] - t_k[lo], 1e-12), 0.0, 1.0))
        Q = Qk[lo] + f * (Qk[hi] - Qk[lo])
        eps = ek[lo] + f * (ek[hi] - ek[lo])
        mu = mk[lo] + f * (mk[hi] - mk[lo])
        gam = gk[lo] + f * (gk[hi] - gk[lo])

        ptz = np.sum(phi, axis=1, keepdims=True)
        d_tr = np.where(act[:, None], (Q.T @ phi - np.sum(Q, axis=1, keepdims=True) * phi) / V_6[:, None], 0.0)

        ec = np.maximum(eps[:, None], 1e-9)
        tt = p.rho * ((ec * d_m[None, :]) ** (2 / 3))
        sr = (tau_s[None, :] + 0.25 * p.mu_disp * np.sqrt(tt / p.rho) / d_m[None, :]) / np.maximum(tt + (mu * gam)[:, None], 1e-9)
        g_r = (C_b1 / (1.0 + ptz)) * ((ec ** (1 / 3)) / (d_m[None, :] ** (2 / 3)) + 0.05 * gam[:, None]) * np.exp(-np.minimum(C_b2 * sr, 60.0))
        g_r[:, 0] = 0.0
        g_r[~act, :] = 0.0

        if is_tvd:
            vel, flx = g_r * np.log(2.0), np.zeros((6, M + 1))
            for j in range(1, M):
                pU, pD, pUU = phi[:, j], phi[:, j - 1], (phi[:, j + 1] if j + 1 < M else np.zeros(6))
                r_g = (pU - pUU) / np.where(np.abs(pD - pU) > 1e-15, pD - pU, 1e-15)
                lim = np.maximum(0.0, np.minimum(2.0 * r_g, np.minimum((1.0 + 2.0 * r_g) / 3.0, 2.0)))
                flx[:, j] = vel[:, j] * np.clip(pU + 0.5 * lim * (pD - pU), 0.0, 2.0 * pU)
            d_br = (flx[:, 1:] - flx[:, :-1]) / dln_v
        else:
            db = g_r * phi
            d_br = (db @ W_b.T) - db

        if len(pi) > 0 and C_c1 > 0.0:
            Nn = phi / v_m3[None, :]
            om = (C_c1 * dlvo_f * (ec ** (1 / 3)) / (1.0 + ptz)) * gc[None, :]
            ea = (C_c2 * (mu[:, None] * p.rho * ec) / (max(p.sigma_int, 1e-6) ** 2 * ((1.0 + ptz) ** 3))) * deq4[None, :]
            d_co = (sf[None, :] * om * np.exp(-np.minimum(ea, 60.0)) * Nn[:, pi] * Nn[:, pj]) @ C_inc.T
            d_co[~act, :] = 0.0
        else:
            d_co = 0.0
        return (d_tr + d_br + d_co).ravel()

    cdf0 = 0.5 * (1.0 + erf((np.log(grid["d_edges_um"]) - np.log(dv50_init)) / (max(np.log(gsd_init), 0.08) * np.sqrt(2.0))))
    w0 = np.maximum(np.diff(cdf0), 1e-15)
    y0m = np.tile(p.phi_disp * (w0 / np.sum(w0)), (6, 1))
    y0m[~act, :] = 0.0
    sol = solve_ivp(pbe_rhs, (0.0, float(t_dae[-1])), y0m.ravel(), method="BDF", t_eval=np.linspace(0.0, float(t_dae[-1]), 90), rtol=1e-4, atol=1e-7)

    pt = np.maximum(sol.y.T.reshape((len(sol.t), 6, M)), 0.0)
    pb = np.tensordot(pt, w_6, axes=([1], [0]))
    d10, d50, d90, d32 = [np.zeros(len(sol.t)) for _ in range(4)]
    d50z = np.zeros((len(sol.t), 6))
    for k in range(len(sol.t)):
        sb = compute_psd_stats(grid["d_um"], grid["d_edges_um"], pb[k])
        d10[k], d50[k], d90[k], d32[k] = sb["Dv10"], sb["Dv50"], sb["Dv90"], sb["d32"]
        for z in range(6):
            d50z[k, z] = compute_psd_stats(grid["d_um"], grid["d_edges_um"], pt[k, z])["Dv50"] if act[z] else np.nan
    return {
        "t": sol.t, "d_um": grid["d_um"], "phi_bulk": pb, "Dv10": d10, "Dv50": d50, "Dv90": d90, "d32": d32, "Dv50_zones": d50z,
        "final_stats": compute_psd_stats(grid["d_um"], grid["d_edges_um"], pb[-1]),
        "vol_err_pct": abs(float(np.sum(pb[-1])) - p.phi_disp) / max(p.phi_disp, 1e-9) * 100.0,
    }


def run_pbepack_smoluchowski_benchmark() -> dict:
    grid = build_pbe_grid(1.0, 500.0, 24)
    v, Ci, pi, pj, sf = grid["v_m3"], grid["C_inc"], grid["pair_i"], grid["pair_j"], grid["sym_fac"]
    N0, b0 = 1e12, 1e-12
    phi0 = np.zeros(24)
    phi0[2] = N0 * v[2]
    sol = solve_ivp(
        lambda t, phi: Ci @ (sf * b0 * (np.maximum(phi, 0.0) / v)[pi] * (np.maximum(phi, 0.0) / v)[pj]),
        (0.0, 2.0), phi0, method="BDF", t_eval=np.linspace(0.0, 2.0, 40), rtol=1e-7, atol=1e-14,
    )
    Nn = np.sum(sol.y / v[:, None], axis=0)
    Ne = N0 / (1.0 + 0.5 * b0 * N0 * sol.t)
    return {
        "M1_err_pct": abs(float(np.sum(sol.y[:, -1])) - float(np.sum(phi0))) / float(np.sum(phi0)) * 100.0,
        "N_err_pct": float(np.max(np.abs(Nn - Ne) / Ne)) * 100.0,
    }


# ==============================================================================
# 7. 2D AXISYMMETRIC THERMAL FIELD: SPARSE FD + PINNFACTORY/PYTORCH PINN
# ==============================================================================
def solve_2d_axisymmetric_fd(p: VisiMixExtendedParams, diag: dict, nr: int = 24, nz: int = 32):
    R, H = 0.5 * p.T_tank, diag["H_liq"]
    r, z = np.linspace(0.0, R, nr), np.linspace(0.0, H, nz)
    dr, dz = r[1] - r[0], z[1] - z[0]
    k_eff = p.k_therm + p.rho * p.cp * diag["D_t_avg"] * 0.35
    RR, ZZ = np.meshgrid(r, z, indexing="ij")
    sr, sz = 0.14 * R, 0.10 * H
    g_rs = np.exp(-((RR - 0.48 * R) ** 2) / (2 * sr**2) - ((ZZ - 0.08 * H) ** 2) / (2 * sz**2))
    g_mg = np.exp(-((RR - 0.25 * R) ** 2) / (2 * sr**2) - ((ZZ - 0.08 * H) ** 2) / (2 * sz**2))
    dV = 2.0 * np.pi * np.maximum(RR, 0.25 * dr) * dr * dz

    q_v = np.zeros((nr, nz))
    q_v[1:-1, 1:-1] = (
        diag["P_rs_W"] * g_rs[1:-1, 1:-1] / max(float(np.sum(g_rs[1:-1, 1:-1] * dV[1:-1, 1:-1])), 1e-9)
        + diag["P_mag_W"] * g_mg[1:-1, 1:-1] / max(float(np.sum(g_mg[1:-1, 1:-1] * dV[1:-1, 1:-1])), 1e-9)
    )

    U_w, TjC = diag["U_avg"], p.T_j_in - 273.15
    A, b = lil_matrix((nr * nz, nr * nz)), np.zeros(nr * nz)
    idx = lambda i, j: i * nz + j
    for i in range(nr):
        for j in range(nz):
            k = idx(i, j)
            if i == nr - 1:
                A[k, k] = k_eff / dr + U_w
                A[k, idx(i - 1, j)] = -k_eff / dr
                b[k] = U_w * TjC
            elif j == 0:
                A[k, k] = k_eff / dz + U_w
                A[k, idx(i, j + 1)] = -k_eff / dz
                b[k] = U_w * TjC
            elif j == nz - 1:
                A[k, k] = 1.0
                A[k, idx(i, j - 1)] = -1.0
            elif i == 0:
                A[k, k] = 1.0
                A[k, idx(1, j)] = -1.0
            else:
                ri = r[i]
                crp = k_eff * (ri + 0.5 * dr) / (ri * dr**2)
                crm = k_eff * (ri - 0.5 * dr) / (ri * dr**2)
                cz = k_eff / (dz**2)
                A[k, k] = crp + crm + 2.0 * cz
                A[k, idx(i + 1, j)] = -crp
                A[k, idx(i - 1, j)] = -crm
                A[k, idx(i, j + 1)] = -cz
                A[k, idx(i, j - 1)] = -cz
                b[k] = q_v[i, j]
    return r, z, spsolve(A.tocsr(), b).reshape((nr, nz)), q_v, k_eff


def train_2d_axisymmetric_pinn(p: VisiMixExtendedParams, diag: dict, r, z, T_fd, q_v, k_eff, epochs: int = 350):
    if not HAS_TORCH:
        return None, None
    torch.manual_seed(42)
    R, H, TjC, U_w = float(r[-1]), float(z[-1]), p.T_j_in - 273.15, diag["U_avg"]
    T_sc = max(float(np.max(T_fd) - TjC), 1.0)
    model, backend = None, "PyTorch PINN"
    if HAS_PINNFACTORY:
        try:
            cand = PF_PINN(PF_NeuralNetwork(num_inputs=2, num_outputs=1, num_layers=3, num_neurons=32))
            if cand(torch.zeros((2, 2), dtype=torch.float32)).shape == (2, 1):
                model, backend = cand, "PINNeAPPle / pinnfactory"
        except Exception:
            model = None
    if model is None:
        model = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )

    RR, ZZ = np.meshgrid(r / R, z / H, indexing="ij")
    pi_t = torch.tensor(np.column_stack([RR[1:-1, 1:-1].ravel(), ZZ[1:-1, 1:-1].ravel()]), dtype=torch.float32, requires_grad=True)
    qi_t = torch.tensor(q_v[1:-1, 1:-1].ravel(), dtype=torch.float32).unsqueeze(1)
    rp_t = torch.clamp(pi_t[:, 0:1] * R, min=1e-4)
    pw = torch.tensor(np.column_stack([np.ones(len(z)), z / H]), dtype=torch.float32, requires_grad=True)
    pb = torch.tensor(np.column_stack([r / R, np.zeros(len(r))]), dtype=torch.float32, requires_grad=True)
    pt = torch.tensor(np.column_stack([r / R, np.ones(len(r))]), dtype=torch.float32, requires_grad=True)
    ps = torch.tensor(np.column_stack([np.zeros(len(z)), z / H]), dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam(model.parameters(), lr=8e-3)
    qn, bn = max(float(np.max(q_v)), 1.0), max(U_w * T_sc, 1.0)
    for _ in range(epochs):
        opt.zero_grad()
        T = TjC + T_sc * model(pi_t)
        g1 = torch.autograd.grad(T, pi_t, torch.ones_like(T), create_graph=True)[0]
        dr1, dz1 = g1[:, 0:1] / R, g1[:, 1:2] / H
        d2r = torch.autograd.grad(dr1, pi_t, torch.ones_like(dr1), create_graph=True)[0][:, 0:1] / R
        d2z = torch.autograd.grad(dz1, pi_t, torch.ones_like(dz1), create_graph=True)[0][:, 1:2] / H
        lp = torch.mean(((-k_eff * (d2r + dr1 / rp_t + d2z) - qi_t) / qn) ** 2)

        Tw = TjC + T_sc * model(pw)
        dTw = torch.autograd.grad(Tw, pw, torch.ones_like(Tw), create_graph=True)[0][:, 0:1] / R
        Tb = TjC + T_sc * model(pb)
        dTb = torch.autograd.grad(Tb, pb, torch.ones_like(Tb), create_graph=True)[0][:, 1:2] / H
        dTt = torch.autograd.grad(model(pt), pt, torch.ones((len(r), 1)), create_graph=True)[0][:, 1:2]
        dTs = torch.autograd.grad(model(ps), ps, torch.ones((len(z), 1)), create_graph=True)[0][:, 0:1]
        lb = (
            torch.mean(((k_eff * dTw + U_w * (Tw - TjC)) / bn) ** 2)
            + torch.mean(((-k_eff * dTb + U_w * (Tb - TjC)) / bn) ** 2)
            + torch.mean(dTt**2)
            + torch.mean(dTs**2)
        )
        (lp + 5.0 * lb).backward()
        opt.step()

    with torch.no_grad():
        Tp = (TjC + T_sc * model(torch.tensor(np.column_stack([RR.ravel(), ZZ.ravel()]), dtype=torch.float32))).numpy().reshape(RR.shape)
    return Tp, {"backend": backend, "rel_l2_pct": float(np.linalg.norm(Tp - T_fd) / max(np.linalg.norm(T_fd), 1e-6)) * 100.0}


def fmt_blend(val: float, t_end: float) -> str:
    return f"{val:.2f} s" if not np.isnan(val) else f"> {t_end:.0f} s"


def format_text_report(p: VisiMixExtendedParams, cad_p: BottomMixerVesselParams, d: dict, m: dict, t_end: float) -> str:
    dlvo = d["dlvo"]
    mx, my = cad_p.mag_xy()
    hx, hy = cad_p.hs_xy()
    return "\n".join([
        "=" * 78,
        "GMP DUAL BOTTOM-MOUNT MIXER - CAD + VISIMIX + 2D NAVIER-STOKES REPORT (v10.0)",
        "=" * 78,
        f"CAD    : {cad_p.mag_model_name} ({cad_p.mag_blade_style}) + {cad_p.hs_model_name} | Head={cad_p.bottom_type}",
        f"Origins: Mag=({mx*1000:.0f}, {my*1000:.0f}) mm | HS=({hx*1000:.0f}, {hy*1000:.0f}) mm",
        f"Mesh   : {m['N_comp']} compartments ({m['Nr']}r x {m['Nz']}z + Z0) | fluids={m['used_fluids']}",
        f"Vessel : {p.V_total*1000:.1f} L | T={p.T_tank:.3f} m | H={d['H_liq']:.3f} m | Baffles={p.n_baffles}",
        f"Speeds : Mag={p.N_mag_rpm:.0f} RPM | R-S={p.N_rs_rpm:.0f} RPM",
        f"Power  : {d['P_tot_W']:.1f} W ({d['P_per_V_kW_m3']:.2f} kW/m3) | Re_mag={d['Re_mag']:.0f} ({d['regime_mag']}) | Re_rs={d['Re_rs']:.0f} ({d['regime_rs']})",
        f"Mixing : {d['mixing_type']} | t_95={fmt_blend(d['t_95_s'], t_end)} | t_99={fmt_blend(d['t_99_s'], t_end)}",
        f"Vortex : Hv={d['H_v_mm']:.1f} mm ({d['air_entrainment']}) | Dead Zones={d['dead_zone_pct']:.1f}% | Hc/H={d['H_c_ratio']:.2f}",
        f"Shear  : Max={d['gamma_max']:.0f} s-1 | Avg={d['gamma_avg']:.1f} s-1 | Wall={d['gamma_wall']:.1f} s-1 | eta_min={d['eta_min_um']:.2f} um",
        f"Thermal: U={d['U_avg']:.1f} W/m2K | Q_jac={d['Q_jacket_W']:.1f} W | dT_pass=+{d['dT_pass_rs_C']:.2f} C | Cav={d['cavitation_margin_kPa']:.1f} kPa | S_gen={d['S_gen_W_K']:.4f} W/K",
        f"Multi  : d32={d['d_32_um']:.2f} um | N_js={d['N_js_rpm']:.0f} RPM ({d['susp_quality']}) | DLVO={dlvo['status']} ({dlvo['barrier_kBT']:.1f} kBT)",
        f"V&V    : Mass Residual={d['mass_balance_err']:.2e} m3/s | Tracer Error={d['tracer_mass_err_pct']:.4f} %",
        "=" * 78,
    ])


# ==============================================================================
# 8. STREAMLIT CAD + CFD UNIFIED SESSION STATE & SIDEBAR
# ==============================================================================
st.set_page_config(page_title="100 L (ZG3+HS5) & 300 L (ZG5+UTE TP115/2): 3D CAD & CFD", layout="wide")
st.title("Sterile Compounding Dual-Mixer CFD: 100 L (ZG3 + HS5) & 300 L (ZG5 + IKA UTE TP115/2) (v10.0)")
st.caption(
    "Single-Source 3D B-Rep CAD (OpenFOAM STLs/STEP) • 385-Compartment Pseudo-CFD DAE • "
    "2D Axisymmetric Navier-Stokes (Laminar & Turbulent RANS) • VisiMix + DLVO • GP-UQ Scale-Up • PBE • 2D PINN"
)


def _apply_mag_preset(preset_name: str, sync_vessel: bool = False) -> None:
    pre = get_mag_preset(preset_name)
    st.session_state["mag_D_mm"] = float(pre["mag_D_mm"])
    st.session_state["mag_h_head_mm"] = float(pre["mag_h_head_mm"])
    st.session_state["mag_d_hub_mm"] = float(pre["mag_d_hub_mm"])
    st.session_state["mag_base_d_mm"] = float(pre["mag_base_d_mm"])
    st.session_state["mag_base_h_mm"] = float(pre["mag_base_h_mm"])
    st.session_state["mag_clearance_mm"] = float(pre["mag_clearance_mm"])
    st.session_state["mag_n_blades"] = int(pre["mag_n_blades"])
    st.session_state["mag_pitch_deg"] = float(pre["mag_blade_angle_deg"])
    st.session_state["mag_t_blade_mm"] = float(pre["mag_t_blade_mm"])
    st.session_state["mag_tilt_deg"] = float(pre.get("mag_tilt_deg", 0.0))
    st.session_state["mag_rpm"] = float(pre["default_rpm"])
    if sync_vessel:
        hs_pre = get_hs_preset(st.session_state.get("hs_preset_name", "IKA UTE TP115/2"))
        T_rec = max(float(pre["recommended_T_mm"]), float(hs_pre["min_vessel_T_mm"]))
        H_rec = float(pre["recommended_H_mm"])
        st.session_state["T_mm"] = T_rec
        st.session_state["H_mm"] = H_rec
        st.session_state["mag_offset_mm"] = float(pre["recommended_mag_offset_mm"])
        st.session_state["mag_angle_deg"] = 0.0
        st.session_state["mag_x_mm"] = float(pre["recommended_mag_offset_mm"])
        st.session_state["mag_y_mm"] = 0.0
        st.session_state["hs_offset_mm"] = float(pre["recommended_hs_offset_mm"])
        st.session_state["hs_angle_deg"] = 0.0
        st.session_state["hs_x_mm"] = float(pre["recommended_hs_offset_mm"])
        st.session_state["hs_y_mm"] = 0.0


def _apply_hs_preset(preset_name: str) -> None:
    pre = get_hs_preset(preset_name)
    st.session_state["hs_d_rot_mm"] = float(pre["hs_d_rotor_mm"])
    st.session_state["hs_h_rot_mm"] = float(pre["hs_h_rotor_mm"])
    st.session_state["hs_n_rot_blades"] = int(pre["hs_n_rotor_blades"])
    st.session_state["hs_t_rot_blade_mm"] = float(pre["hs_t_rotor_blade_mm"])
    st.session_state["hs_gap_mm"] = float(pre["hs_gap_mm"])
    st.session_state["hs_stator_thick_mm"] = float(pre["hs_stator_thick_mm"])
    st.session_state["hs_n_slots"] = int(pre["hs_n_stator_slots"])
    st.session_state["hs_slot_ratio"] = float(pre["hs_slot_ratio"])
    st.session_state["hs_clearance_mm"] = float(pre["hs_clearance_mm"])
    st.session_state["hs_base_d_mm"] = float(pre["hs_base_d_mm"])
    st.session_state["hs_base_h_mm"] = float(pre["hs_base_h_mm"])
    st.session_state["hs_tilt_deg"] = float(pre.get("hs_tilt_deg", 0.0))
    st.session_state["hs_rpm"] = float(pre["default_rpm"])


def _apply_quick_volume(vol_label: str) -> None:
    sp = VESSEL_PRESETS[vol_label]
    st.session_state["active_vessel_preset"] = vol_label
    st.session_state["cad_assembly_id"] = sp.get("cad_assembly_id", "Custom")
    st.session_state["bottom_type"] = sp.get("bottom_type", "din28011_torispherical")
    st.session_state["jacket_top_mm"] = float(sp.get("jacket_top_m", 0.595) * 1000.0)
    st.session_state["mag_preset_name"] = sp["mag_preset"]
    st.session_state["hs_preset_name"] = sp["hs_preset"]
    _apply_mag_preset(sp["mag_preset"], sync_vessel=False)
    _apply_hs_preset(sp["hs_preset"])
    st.session_state["T_mm"] = float(round(sp["T_tank"] * 1000.0, 2))
    st.session_state["H_mm"] = float(round(sp["H_m"] * 1000.0, 2))
    st.session_state["mag_offset_mm"] = float(sp["mag_offset_mm"])
    st.session_state["mag_angle_deg"] = 0.0
    st.session_state["mag_x_mm"] = float(sp["mag_offset_mm"])
    st.session_state["mag_y_mm"] = 0.0
    st.session_state["mag_tilt_deg"] = float(sp["mag_tilt_deg"])
    st.session_state["hs_offset_mm"] = float(sp["hs_offset_mm"])
    st.session_state["hs_angle_deg"] = 0.0
    st.session_state["hs_x_mm"] = float(sp["hs_offset_mm"])
    st.session_state["hs_y_mm"] = 0.0
    st.session_state["hs_tilt_deg"] = float(sp["hs_tilt_deg"])
    st.session_state["m_dot_j_in"] = float(sp["m_dot_j"])


def _sync_coord_mode() -> None:
    """Bidirectional Polar <-> Cartesian coordinate sync on mode toggle."""
    new_mode = st.session_state["coord_mode"]
    if new_mode.startswith("Cartesian"):
        mr = math.radians(st.session_state.get("mag_angle_deg", 0.0))
        hr = math.radians(st.session_state.get("hs_angle_deg", 0.0))
        st.session_state["mag_x_mm"] = round(st.session_state.get("mag_offset_mm", -140.0) * math.cos(mr), 2)
        st.session_state["mag_y_mm"] = round(st.session_state.get("mag_offset_mm", -140.0) * math.sin(mr), 2)
        st.session_state["hs_x_mm"] = round(st.session_state.get("hs_offset_mm", 210.0) * math.cos(hr), 2)
        st.session_state["hs_y_mm"] = round(st.session_state.get("hs_offset_mm", 210.0) * math.sin(hr), 2)
    else:
        mx, my = st.session_state.get("mag_x_mm", -140.0), st.session_state.get("mag_y_mm", 0.0)
        hx, hy = st.session_state.get("hs_x_mm", 210.0), st.session_state.get("hs_y_mm", 0.0)
        st.session_state["mag_offset_mm"] = round((-1.0 if (mx < 0 and abs(my) < 1e-6) else 1.0) * math.hypot(mx, my), 2)
        st.session_state["mag_angle_deg"] = 0.0 if (mx < 0 and abs(my) < 1e-6) else round(math.degrees(math.atan2(my, mx)), 2)
        st.session_state["hs_offset_mm"] = round((-1.0 if (hx < 0 and abs(hy) < 1e-6) else 1.0) * math.hypot(hx, hy), 2)
        st.session_state["hs_angle_deg"] = 0.0 if (hx < 0 and abs(hy) < 1e-6) else round(math.degrees(math.atan2(hy, hx)), 2)


if "cad_cfd_init" not in st.session_state:
    st.session_state["cad_cfd_init"] = True
    st.session_state["m_dot_j_in"] = 0.50
    st.session_state["coord_mode"] = "Polar (R, θ)"
    _apply_quick_volume("300 L (ZG5 + IKA UTE TP115/2)")

with st.sidebar:
    st.header("1. Plant Vessel & OEM Mixers")
    st.caption("Exact DIN 28011 Torispherical CAD Assemblies")
    vb1, vb2 = st.columns(2)
    if vb1.button("Load 100 L\n(ZG3 + HS5)", type=("primary" if st.session_state.get("cad_assembly_id") == "Vessel_1_100L_ZG3_HS5" else "secondary"), **btn_width_kw()):
        _apply_quick_volume("100 L (ZG3 + HS5)")
        st.rerun()
    if vb2.button("Load 300 L\n(ZG5 + UTE115)", type=("primary" if st.session_state.get("cad_assembly_id") == "Vessel_2_300L_ZG5_UTE115" else "secondary"), **btn_width_kw()):
        _apply_quick_volume("300 L (ZG5 + IKA UTE TP115/2)")
        st.rerun()

    preset_keys = list(VESSEL_PRESETS.keys())
    cur_vp = st.session_state.get("active_vessel_preset", "300 L (ZG5 + IKA UTE TP115/2)")
    q_vol = st.selectbox("All Vessel Presets", preset_keys, index=preset_keys.index(cur_vp) if cur_vp in preset_keys else 1)
    if q_vol != cur_vp:
        _apply_quick_volume(q_vol)
        st.rerun()

    mag_list = list(NOVASEPTIC_GMP_PRESETS.keys())
    selected_mag = st.selectbox("Magnetic Mixer (Left / -X)", mag_list, index=mag_list.index(st.session_state["mag_preset_name"]))
    if selected_mag != st.session_state["mag_preset_name"]:
        st.session_state["mag_preset_name"] = selected_mag
        _apply_mag_preset(selected_mag, sync_vessel=False)

    hs_list = list(IKA_UTE_PRESETS.keys())
    selected_hs = st.selectbox("High-Shear Mixer (Right / +X)", hs_list, index=hs_list.index(st.session_state["hs_preset_name"]))
    if selected_hs != st.session_state["hs_preset_name"]:
        st.session_state["hs_preset_name"] = selected_hs
        _apply_hs_preset(selected_hs)

    with st.expander("Vessel & Positioning (+/-)", expanded=True):
        T_mm = st.number_input("Vessel ID T [mm]", 150.0, 6000.0, key="T_mm", step=5.0)
        H_mm = st.number_input("Liquid Depth H (Apex→WVL) [mm]", 150.0, 8000.0, key="H_mm", step=5.0)
        bt_opts = ["din28011_torispherical", "elliptical", "flat"]
        bottom_type = st.selectbox("Bottom Head", bt_opts, index=bt_opts.index(st.session_state.get("bottom_type", "din28011_torispherical")), key="bottom_type")
        jacket_top_mm = st.number_input("Jacket Top above TL [mm]", 50.0, 5000.0, key="jacket_top_mm", step=10.0)
        n_baffles = st.slider("Wall Baffles (CFD)", 0, 4, 0, step=1)
        coord_mode = st.radio("Position Mode", ["Polar (R, θ)", "Cartesian (X, Y)"], key="coord_mode", on_change=_sync_coord_mode, horizontal=True)

    with st.expander("Magnetic Mixer (Metenova ZG3 / ZG5)"):
        enable_mag = st.checkbox("Enable Magnetic Mixer", value=True)
        if coord_mode.startswith("Polar"):
            mag_offset_mm = st.number_input("Mag Radial Offset [mm] (+/-)", -2500.0, 2500.0, key="mag_offset_mm", step=5.0, disabled=not enable_mag)
            mag_angle_deg = st.number_input("Mag Angle [deg]", -360.0, 360.0, key="mag_angle_deg", step=5.0, disabled=not enable_mag)
        else:
            mag_x_mm = st.number_input("Mag X [mm] (+/-)", -2500.0, 2500.0, key="mag_x_mm", step=5.0, disabled=not enable_mag)
            mag_y_mm = st.number_input("Mag Y [mm] (+/-)", -2500.0, 2500.0, key="mag_y_mm", step=5.0, disabled=not enable_mag)
            mag_offset_mm = math.hypot(mag_x_mm, mag_y_mm)
            mag_angle_deg = math.degrees(math.atan2(mag_y_mm, mag_x_mm))
        mag_tilt_deg = st.number_input("Inward Shaft Tilt [deg]", 0.0, 30.0, key="mag_tilt_deg", step=1.0, disabled=not enable_mag)
        mag_blade_style = st.selectbox("Blade Style", ["swept_hydrofoil", "flat_pitched"], index=0, disabled=not enable_mag)
        mag_D_mm = st.number_input("Head OD Dia_A [mm]", 40.0, 800.0, key="mag_D_mm", step=1.0, disabled=not enable_mag)
        mag_h_head_mm = st.number_input("Head Height B [mm]", 20.0, 400.0, key="mag_h_head_mm", step=1.0, disabled=not enable_mag)
        mag_d_hub_mm = st.number_input("Magnet Skirt OD Dia_E [mm]", 20.0, 400.0, key="mag_d_hub_mm", step=1.0, disabled=not enable_mag)
        mag_base_d_mm = st.number_input("Tank Plate OD [mm]", 40.0, 500.0, key="mag_base_d_mm", step=2.0, disabled=not enable_mag)
        mag_base_h_mm = st.number_input("Tank Plate Height [mm]", 4.0, 60.0, key="mag_base_h_mm", step=1.0, disabled=not enable_mag)
        mag_clearance_mm = st.number_input("Bottom Clearance [mm]", 3.0, 50.0, key="mag_clearance_mm", step=0.5, disabled=not enable_mag)
        mag_n_blades = st.slider("Blades", 3, 6, key="mag_n_blades", disabled=not enable_mag)
        mag_pitch_deg = st.slider("Blade Pitch [deg]", 15.0, 60.0, key="mag_pitch_deg", step=1.0, disabled=not enable_mag)
        mag_t_blade_mm = st.number_input("Blade Thickness [mm]", 2.0, 20.0, key="mag_t_blade_mm", step=0.2, disabled=not enable_mag)
        mag_rpm = st.number_input("Magnetic Speed [RPM]", 0.0, 1000.0, key="mag_rpm", step=10.0, disabled=not enable_mag)

    with st.expander("High-Shear Mixer (Metenova HS5 / IKA UTE TP115/2)"):
        enable_hs = st.checkbox("Enable High-Shear Disperser", value=True)
        if coord_mode.startswith("Polar"):
            hs_offset_mm = st.number_input("HS Radial Offset [mm] (+/-)", -2500.0, 2500.0, key="hs_offset_mm", step=5.0, disabled=not enable_hs)
            hs_angle_deg = st.number_input("HS Angle [deg]", -360.0, 360.0, key="hs_angle_deg", step=5.0, disabled=not enable_hs)
        else:
            hs_x_mm = st.number_input("HS X [mm] (+/-)", -2500.0, 2500.0, key="hs_x_mm", step=5.0, disabled=not enable_hs)
            hs_y_mm = st.number_input("HS Y [mm] (+/-)", -2500.0, 2500.0, key="hs_y_mm", step=5.0, disabled=not enable_hs)
            hs_offset_mm = math.hypot(hs_x_mm, hs_y_mm)
            hs_angle_deg = math.degrees(math.atan2(hs_y_mm, hs_x_mm))
        hs_tilt_deg = st.number_input("HS Inward Shaft Tilt [deg]", 0.0, 30.0, key="hs_tilt_deg", step=1.0, disabled=not enable_hs)
        hs_d_rot_mm = st.number_input("Rotor OD [mm]", 25.0, 400.0, key="hs_d_rot_mm", step=1.0, disabled=not enable_hs)
        hs_gap_mm = st.number_input("Rotor-Stator Radial Gap [mm]", 0.5, 15.0, key="hs_gap_mm", step=0.25, disabled=not enable_hs)
        hs_stator_thick_mm = st.number_input("Stator Thickness [mm]", 2.0, 30.0, key="hs_stator_thick_mm", step=0.5, disabled=not enable_hs)
        hs_h_rot_mm = st.number_input("Active Tooth Height [mm]", 10.0, 150.0, key="hs_h_rot_mm", step=1.0, disabled=not enable_hs)
        hs_n_rot_blades = st.slider("Rotor Teeth", 4, 36, key="hs_n_rot_blades", disabled=not enable_hs)
        hs_t_rot_blade_mm = st.number_input("Rotor Tooth Thick [mm]", 1.5, 15.0, key="hs_t_rot_blade_mm", step=0.2, disabled=not enable_hs)
        hs_n_slots = st.slider("Stator Slots", 6, 40, key="hs_n_slots", disabled=not enable_hs)
        hs_slot_ratio = st.slider("Stator Slot Open Ratio", 0.20, 0.75, key="hs_slot_ratio", step=0.02, disabled=not enable_hs)
        hs_clearance_mm = st.number_input("Rotor Elevation [mm]", 4.0, 200.0, key="hs_clearance_mm", step=1.0, disabled=not enable_hs)
        hs_base_d_mm = st.number_input("Flange / Pedestal OD [mm]", 60.0, 500.0, key="hs_base_d_mm", step=2.0, disabled=not enable_hs)
        hs_base_h_mm = st.number_input("Flange Height [mm]", 4.0, 60.0, key="hs_base_h_mm", step=1.0, disabled=not enable_hs)
        hs_rpm = st.number_input("High-Shear Speed [RPM]", 0.0, 12000.0, key="hs_rpm", step=100.0, disabled=not enable_hs)
        lin_tol_mm = st.select_slider("STL Deflection [mm]", [0.1, 0.2, 0.5, 1.0], value=0.5)

    st.divider()
    st.header("2. CFD Solver, Mesh & Rheology")
    coupling_mode = st.selectbox(
        "NoZ / Navier-Stokes Coupling",
        [
            "CFD-Driven Compartmental Model (NS -> NoZ, < 1e-5)",
            "Independent Benchmark (Analytical NoZ vs. 2D NS)",
        ],
        help="CFD-CM projects exact converged (< 1e-6) Monolithic Anderson NS FV fluxes into the NoZ DAE so both models agree to < 1e-5. Switch to Independent Benchmark to compare empirical NoZ vs 2D NS side by side.",
    )
    operating_case = st.radio("Operating condition (NoZ & NS)", ["Both mixers", "MAG only", "HSM only"], horizontal=True)
    ns_mode = st.selectbox(
        "Navier-Stokes Turbulence Closure",
        [
            "Auto (Laminar / Turbulent RANS)",
            "Force Laminar (ν_t = 0)",
            "Force Turbulent (RANS Mixing-Length + Van Driest)",
        ],
    )
    ns_iters = st.slider("NS Max Anderson Iterations", 60, 260, 200, step=20)
    mesh_preset = st.selectbox(
        "CFD Compartment Mesh",
        [
            "Standard High-Res: 8 × 12 + 1 (97 zones)",
            "Ultra-Fine Pseudo-CFD: 12 × 18 + 1 (217 zones)",
            "Maximum Resolution: 16 × 24 + 1 (385 zones)",
            "Fast Coarse: 4 × 6 + 1 (25 zones)",
            "Custom (N_r × N_z)",
        ],
    )
    m_map = {
        "Fast Coarse: 4 × 6 + 1 (25 zones)": (4, 6),
        "Standard High-Res: 8 × 12 + 1 (97 zones)": (8, 12),
        "Ultra-Fine Pseudo-CFD: 12 × 18 + 1 (217 zones)": (12, 18),
        "Maximum Resolution: 16 × 24 + 1 (385 zones)": (16, 24),
    }
    if mesh_preset == "Custom (N_r × N_z)":
        n_r = st.slider("Radial Rings (N_r)", 2, 16, 8)
        n_z = st.slider("Axial Layers (N_z)", 3, 24, 12)
    else:
        n_r, n_z = m_map[mesh_preset]

    with st.expander("Fluid, Rheology & Thermal Control"):
        rho = st.number_input("Density [kg/m³]", 700.0, 1800.0, 1020.0, step=10.0)
        cp = st.number_input("Specific Heat cp [J/(kg·K)]", 1500.0, 4500.0, 3950.0, step=50.0)
        tau_y = st.slider("Yield Stress τ_y [Pa]", 0.0, 25.0, 1.5, step=0.25)
        K_ref = st.slider("Consistency K [Pa·sⁿ]", 0.001, 5.0, 0.35, step=0.05)
        n_flow = st.slider("Flow Index n [-]", 0.30, 1.20, 0.72, step=0.02)
        E_a_kJ = st.slider("Activation Energy E_a [kJ/mol]", 0.0, 50.0, 18.0, step=1.0)
        T_init_C = st.slider("Initial Batch Temp [°C]", 5.0, 70.0, 25.0, step=1.0)
        T_j_in_C = st.slider("Jacket Coolant Inlet [°C]", 0.0, 60.0, 15.0, step=1.0)
        m_dot_j = st.slider("Jacket Flow [kg/s]", 0.05, 2.00, step=0.01, key="m_dot_j_in")
        h_jacket = st.slider("Jacket Film Coeff h_j [W/(m²·K)]", 500.0, 5000.0, 2200.0, step=100.0)
        P_head_bar = st.slider("Headspace Pressure [bar abs]", 0.20, 3.00, 1.01, step=0.05)
        t_end_s = st.slider("Simulation Horizon [s]", 60, 600, 240, step=30)

    with st.expander("Power & Swirl Calibration (OEM / VFD)"):
        Np_rs_in = st.slider("Rotor-Stator Np_turb [-]", 0.50, 3.00, 1.15, step=0.05)
        hsm_swirl_in = st.slider("Stator Swirl Leakage (hsm_swirl_coupling)", 0.00, 0.35, 0.03, step=0.01,
                                 help="Fraction of rotor-stator torque that escapes the stationary stator cage as bulk swirl (typically 0.02–0.05 for slotted stators).")

    with st.expander("Multiphase & DLVO"):
        sigma_mN = st.slider("Interfacial Tension σ [mN/m]", 1.0, 60.0, 15.0, step=1.0)
        phi_disp = st.slider("Dispersed Fraction φ [-]", 0.01, 0.40, 0.10, step=0.01)
        mu_disp_cP = st.slider("Dispersed Viscosity [cP]", 1.0, 200.0, 30.0, step=5.0)
        d_part_um = st.slider("Mean Solid Size [μm]", 10.0, 500.0, 100.0, step=10.0)
        w_solid_pct = st.slider("Solid Loading [wt%]", 0.0, 30.0, 5.0, step=1.0)
        zeta_mV = st.slider("Zeta Potential ζ [mV]", -60.0, 60.0, -28.0, step=2.0)

    b1, b2 = st.columns(2)
    b1.markdown(f"{'✅' if has_uploaded_stl_assets('Vessel_2_300L_ZG5_UTE115') else '⚠️'} `100L/300L STLs`")
    b2.markdown(f"{'✅' if HAS_CADQUERY else '⚠️'} `cadquery`")
    b1.markdown(f"{'✅' if HAS_SKLEARN else '⚠️'} `GP-UQ`")
    b2.markdown(f"{'✅' if (HAS_PINNFACTORY or HAS_TORCH) else '⚠️'} `PINN`")

# ==============================================================================
# BUILD CAD PARAMS -> BRIDGE DIRECTLY TO CFD PARAMS
# ==============================================================================
active_asm_id = st.session_state.get("cad_assembly_id", "Vessel_2_300L_ZG5_UTE115")
cad_params = BottomMixerVesselParams(
    T=T_mm / 1000.0,
    H=H_mm / 1000.0,
    bottom_type=bottom_type,
    jacket_top_above_tl=jacket_top_mm / 1000.0,
    cad_assembly_id=active_asm_id,
    enable_mag=enable_mag,
    mag_model_name=selected_mag,
    mag_blade_style=mag_blade_style,
    mag_radial_offset=mag_offset_mm / 1000.0,
    mag_angle_deg=mag_angle_deg,
    mag_tilt_deg=mag_tilt_deg,
    mag_D=mag_D_mm / 1000.0,
    mag_h_head=mag_h_head_mm / 1000.0,
    mag_d_hub=mag_d_hub_mm / 1000.0,
    mag_n_blades=mag_n_blades,
    mag_blade_angle_deg=mag_pitch_deg,
    mag_t_blade=mag_t_blade_mm / 1000.0,
    mag_clearance=mag_clearance_mm / 1000.0,
    mag_base_d=mag_base_d_mm / 1000.0,
    mag_base_h=mag_base_h_mm / 1000.0,
    mag_rpm=mag_rpm,
    enable_hs=enable_hs,
    hs_model_name=selected_hs,
    hs_radial_offset=hs_offset_mm / 1000.0,
    hs_angle_deg=hs_angle_deg,
    hs_tilt_deg=hs_tilt_deg,
    hs_d_rotor=hs_d_rot_mm / 1000.0,
    hs_h_rotor=hs_h_rot_mm / 1000.0,
    hs_n_rotor_blades=hs_n_rot_blades,
    hs_t_rotor_blade=hs_t_rot_blade_mm / 1000.0,
    hs_gap=hs_gap_mm / 1000.0,
    hs_stator_thick=hs_stator_thick_mm / 1000.0,
    hs_n_stator_slots=hs_n_slots,
    hs_slot_ratio=hs_slot_ratio,
    hs_clearance=hs_clearance_mm / 1000.0,
    hs_base_d=hs_base_d_mm / 1000.0,
    hs_base_h=hs_base_h_mm / 1000.0,
    hs_rpm=hs_rpm,
    lin_tol=lin_tol_mm / 1000.0,
)

cad_result = None
cad_error = None
cache_key = cad_params.cache_key()
if has_uploaded_stl_assets(active_asm_id):
    if st.session_state.get("cad_key") != cache_key:
        try:
            cad_params.validate()
            with st.spinner(f"Loading exact watertight 3D CAD assembly ({active_asm_id})..."):
                st.session_state["cad_result"] = load_uploaded_assembly(active_asm_id, cad_params)
                st.session_state["cad_key"] = cache_key
                st.session_state["cad_error"] = None
        except Exception as exc:
            st.session_state["cad_error"] = str(exc)
            st.session_state["cad_result"] = None
    cad_result = st.session_state.get("cad_result")
    cad_error = st.session_state.get("cad_error")
elif HAS_CADQUERY:
    if st.session_state.get("cad_key") != cache_key:
        try:
            with st.spinner("Generating parametric 3D CAD and OpenFOAM STLs..."):
                st.session_state["cad_result"] = build_bottom_mixer_assembly(cad_params)
                st.session_state["cad_key"] = cache_key
                st.session_state["cad_error"] = None
        except Exception as exc:
            st.session_state["cad_error"] = str(exc)
            st.session_state["cad_result"] = None
    cad_result = st.session_state.get("cad_result")
    cad_error = st.session_state.get("cad_error")
else:
    try:
        cad_params.validate()
    except Exception as exc:
        cad_error = str(exc)

bridge_kw = cad_to_cfd_kwargs(cad_params, target_cls=VisiMixExtendedParams)
params = VisiMixExtendedParams(
    n_r=n_r,
    n_z=n_z,
    P_headspace=P_head_bar * 1e5,
    n_baffles=n_baffles,
    rho=rho,
    cp=cp,
    tau_y_ref=tau_y,
    K_ref=K_ref,
    n_flow=n_flow,
    E_a=E_a_kJ * 1000.0,
    T_init=T_init_C + 273.15,
    T_j_in=T_j_in_C + 273.15,
    m_dot_j=m_dot_j,
    h_jacket=h_jacket,
    sigma_int=sigma_mN / 1000.0,
    phi_disp=phi_disp,
    mu_disp=mu_disp_cP / 1000.0,
    d_particle=d_part_um * 1e-6,
    w_solid_frac=w_solid_pct / 100.0,
    Np_rs_turb=Np_rs_in,
    hsm_swirl_coupling=hsm_swirl_in,
    zeta_mV=zeta_mV,
    **bridge_kw,
)
V_L = params.V_total * 1000.0

with st.spinner(f"Solving Monolithic Anderson 2D NS (< 1e-6) & {n_r * n_z + 1}-zone DAE ({operating_case})..."):
    t_arr, y_arr, t_sub, mu_g_sub, mu_b_sub, s_gen_sub, cav_sub, diag, mesh, ns = run_cached_dae(
        dataclasses.asdict(params), float(t_end_s), coupling_mode, ns_mode, ns_iters, operating_case
    )

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("CAD Liquid Volume", f"{V_L:,.1f} L", delta=f"T={T_mm:.0f} mm")
c2.metric("95% Blend Time (t₉₅)", fmt_blend(diag["t_95_s"], float(t_end_s)))
c3.metric(
    "Rankine Vortex (Hᵥ)",
    f"{diag['H_v_mm']:.0f} mm",
    delta=diag["air_entrainment"].split(" (")[0],
    delta_color="normal" if "LOW" in diag["air_entrainment"] else "inverse",
)
c4.metric("IKA UTE Spike (ΔT)", f"+{diag['dT_pass_rs_C']:.2f} °C")
c5.metric(
    "Dead Zone Volume",
    f"{diag['dead_zone_pct']:.1f}%",
    delta="Safe" if diag["dead_zone_pct"] < 5 else "Stagnant",
    delta_color="normal" if diag["dead_zone_pct"] < 5 else "inverse",
)
c6.metric(
    "Cavitation Margin",
    f"{diag['cavitation_margin_kPa']:.1f} kPa",
    delta="Safe" if diag["cavitation_margin_kPa"] > 15 else "Risk",
    delta_color="normal" if diag["cavitation_margin_kPa"] > 15 else "inverse",
)

tab_cad, tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab_eq, tab_xy, tab_3d = st.tabs([
    "1. 3D CAD & OpenFOAM Export",
    "2. Live 2D Pseudo-CFD",
    "3. VisiMix + DLVO Report",
    "4. GP-UQ Scale-Up",
    "5. PBE (pbepack vs TVD)",
    "6. 2D PINN & V&V Gates",
    "7. 2D Navier-Stokes CFD",
    "8. Formulas & Discrepancy",
    "9. Automated 17-Test Suite",
    "10. Equations & Assumptions",
    "11. 2D x-y Blade-Resolved CFD",
    "12. 3D Blade-Meshed CFD (No OpenFOAM)",
])

# ==============================================================================
# TAB 1: 3D CAD PREVIEW, STL/STEP & FULL COUPLED OPENFOAM CASE BUNDLE
# ==============================================================================
with tab_cad:
    if cad_error:
        st.error(f"CAD Geometry Validation Warning: {cad_error}")
        st.info("Click **Load 100 L (ZG3 + HS5)** or **Load 300 L (ZG5 + UTE115)** in the sidebar to restore the exact validated vessel geometry.")
    elif cad_result is None:
        st.warning("Custom CAD geometry requires `cadquery>=2.4.0` to mesh on the fly. Select **100 L (ZG3 + HS5)** or **300 L (ZG5 + UTE115)** in the sidebar to view and export the exact embedded 3D STL assemblies directly.")
    else:
        meta = cad_result.metadata
        mx_mm, my_mm = meta["mag_xy_mm"]
        hx_mm, hy_mm = meta["hs_xy_mm"]
        if meta.get("source_type") == "exact_uploaded_stl":
            st.success(f"**Exact Embedded CAD Assembly Loaded:** {meta['assembly_label']}  |  **Head:** {meta['head_standard']}")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"{selected_mag} (X, Y)", f"({mx_mm:.0f}, {my_mm:.0f}) mm", delta=f"Tilt {cad_params.mag_tilt_deg:.0f}° | v_tip = {meta['mag_tip_speed']:.2f} m/s")
        k2.metric(f"{selected_hs} (X, Y)", f"({hx_mm:.0f}, {hy_mm:.0f}) mm", delta=f"Tilt {cad_params.hs_tilt_deg:.0f}° | v_tip = {meta['hs_tip_speed']:.2f} m/s")
        k3.metric("Center Separation", f"{meta['center_distance_mm']:.0f} mm", delta=f"Gap = {cad_params.hs_gap*1000:.1f} mm | Stator OD = {meta['hs_stator_od_mm']:.0f} mm")
        k4.metric("CFD Bridge Power", f"{diag['P_tot_W']:.0f} W", delta=f"V_WVL = {V_L:.1f} L")

        col_3d, col_dl = st.columns([2.1, 1.0])
        with col_3d:
            v1, v2, v3 = st.columns(3)
            ves_op = v1.slider("Vessel Opacity", 0.0, 1.0, 0.14, 0.05)
            mrf_op = v2.slider("MRF Zones Opacity", 0.0, 1.0, 0.25, 0.05)
            iso_mix = v3.checkbox("Isolate Mixers Only", value=False)

            fig3d = go.Figure()
            style_3d = {
                "vesselWall": ("#4A90E2", 0.0 if iso_mix else ves_op),
                "liquidSurface": ("#7ED6DF", 0.0 if iso_mix else max(ves_op, 0.22)),
                "magImpeller": ("#C0C6CC", 1.0),
                "magBase": ("#7F8C8D", 1.0),
                "rotatingZone_mag": ("#E74C3C", mrf_op),
                "hsRotor": ("#F1C40F", 1.0),
                "hsStator": ("#2C3E50", 0.85),
                "rotatingZone_hs": ("#9B59B6", mrf_op),
            }
            for fname, regions in cad_result.stl_parts.items():
                for patch_name, verts, tris in regions:
                    color, opacity = style_3d.get(patch_name, ("#95A5A6", 0.8))
                    if opacity <= 0.0 or len(tris) == 0:
                        continue
                    fig3d.add_trace(
                        go.Mesh3d(
                            x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                            i=tris[:, 0], j=tris[:, 1], k=tris[:, 2],
                            name=patch_name, color=color, opacity=opacity,
                            flatshading=True, showlegend=True,
                        )
                    )
            fig3d.update_layout(
                height=590,
                margin=dict(l=0, r=0, t=10, b=0),
                scene=dict(xaxis_title="X [m]", yaxis_title="Y [m]", zaxis_title="Z [m]", aspectmode="data"),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
            )
            show_plotly(fig3d)

        with col_dl:
            st.subheader("Export Coupled OpenFOAM Case")
            include_step = st.checkbox("Include STEP CAD files in ZIP", value=False)
            mag_tag = selected_mag.split("(")[0].strip().lower().replace(" ", "_").replace("/", "_")
            hs_tag = selected_hs.lower().replace(" ", "_")
            st.download_button(
                "Download Full OpenFOAM CAD + CFD Bundle (.zip)",
                data=build_full_openfoam_cfd_zip(cad_result, params, include_step=include_step),
                file_name=f"openfoam_{mag_tag}_{hs_tag}_T{int(T_mm)}mm.zip",
                mime="application/zip",
                type="primary",
            )
            st.caption(
                "Includes `constant/triSurface/*.stl`, `MRFProperties`, `transportProperties` (Herschel-Bulkley), "
                "`turbulenceProperties` (kOmegaSST), `blockMeshDict`, `surfaceFeatureExtractDict`, "
                "`snappyHexMesh_snippet.txt`, and `controlDict_functions_snippet.txt`."
            )
            st.divider()
            st.subheader("Individual STL Surfaces")
            for fname, regions in cad_result.stl_parts.items():
                st.download_button(
                    f"{fname} ({meta['triangle_counts'][fname]:,} tris)",
                    data=build_ascii_stl(regions),
                    file_name=fname,
                    mime="application/sla",
                    key=f"dl_{fname}",
                )

        with st.expander("Preview Synchronized OpenFOAM Dictionaries (MRF, Herschel-Bulkley, kOmegaSST, controlDict)"):
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**`constant/MRFProperties`**")
                st.code(generate_mrf_properties(meta), language="cpp")
                st.markdown("**`constant/transportProperties` (Herschel-Bulkley)**")
                st.code(generate_transport_properties(params), language="cpp")
            with d2:
                st.markdown("**`constant/turbulenceProperties` (kOmegaSST)**")
                st.code(generate_turbulence_properties(), language="cpp")
                st.markdown("**`system/controlDict` (`functionObjects`)**")
                st.code(generate_control_dict_functions(meta, params), language="cpp")
            st.markdown("**`system/snappyHexMeshDict` (Key Blocks)**")
            st.code(generate_snappy_snippet(meta), language="cpp")
            st.markdown("**`system/blockMeshDict`**")
            st.code(generate_block_mesh_dict(meta), language="cpp")

# ==============================================================================
# TAB 2: LIVE 2D PSEUDO-CFD SVG + TRAJECTORIES
# ==============================================================================
with tab1:
    c_f, c_t = st.columns([1, 2])
    field_choice = c_f.selectbox("2D Cross-Section Field", ["Temperature", "Tracer Concentration", "Fluid Velocity", "Shear Rate", "Energy Dissipation (log10)"])
    t_idx = c_t.select_slider("Scrub Batch Time [s]", options=list(range(len(t_arr))), value=len(t_arr) - 1, format_func=lambda idx: f"{t_arr[idx]:.1f} s")

    N_comp = mesh["N_comp"]
    t_cur = float(t_arr[t_idx])
    T_cur_C = y_arr[0:N_comp, t_idx] - 273.15
    T_j_cur_C = float(y_arr[N_comp, t_idx] - 273.15)
    C_cur = y_arr[N_comp + 1 :, t_idx]
    diag_cur = compute_visimix_diagnostics(t_arr[: t_idx + 1], y_arr[:, : t_idx + 1], params, mesh, ns_override=(ns if coupling_mode.startswith("CFD-Driven") else None))

    f_map = {
        "Temperature": (T_cur_C[1:].reshape((n_r, n_z)), float(T_cur_C[0]), "°C", "RdYlBu_r"),
        "Tracer Concentration": (C_cur[1:].reshape((n_r, n_z)), float(C_cur[0]), "C/C_eq", "viridis"),
        "Fluid Velocity": (diag_cur["v_mag_2d"], float(diag_cur["v_zones"][0]), "m/s", "plasma"),
        "Shear Rate": (diag_cur["gamma_zones"][1:].reshape((n_r, n_z)), float(diag_cur["gamma_zones"][0]), "1/s", "inferno"),
        "Energy Dissipation (log10)": (np.log10(np.maximum(diag_cur["eps_zones"][1:], 1e-6)).reshape((n_r, n_z)), float(np.log10(max(diag_cur["eps_zones"][0], 1e-6))), "log10 W/kg", "magma"),
    }
    f2d, z0_v, unit, cm = f_map[field_choice]
    components.html(render_highres_vessel_svg(params, mesh, f2d, z0_v, T_j_cur_C, diag_cur, t_cur, field_choice, unit, cm, mag_label=selected_mag.replace("Metenova Zero-g ", "Metenova "), hs_label=f"{selected_hs} (Z0)"), height=535, scrolling=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.0))
    Tb = y_arr[1:N_comp, :] - 273.15
    axes[0, 0].plot(t_arr, y_arr[0, :] - 273.15, "-r", lw=2.0, label="Z0: IKA UTE Gap")
    axes[0, 0].plot(t_arr, np.max(Tb, axis=0), "--", color="#f97316", label="Bulk Max")
    axes[0, 0].plot(t_arr, np.mean(Tb, axis=0), "-b", lw=1.8, label="Bulk Mean")
    axes[0, 0].plot(t_arr, y_arr[N_comp, :] - 273.15, "--k", label="Jacket Out")
    axes[0, 0].axvline(t_cur, color="#64748b", ls=":", lw=1.2)
    axes[0, 0].set_title(f"Thermal Envelope ({N_comp} Zones)")
    axes[0, 0].set_xlabel("Time [s]")
    axes[0, 0].set_ylabel("°C")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].semilogy(t_arr, np.maximum(diag["CoV"], 1e-4), "-b", lw=2.0, label="Global Volume CoV")
    axes[0, 1].axhline(0.05, color="r", ls="--", label="95% Mixed")
    axes[0, 1].axhline(0.01, color="g", ls=":", label="99% Mixed")
    axes[0, 1].set_title(f"Macro-Mixing Decay (t₉₅ = {fmt_blend(diag['t_95_s'], float(t_end_s))})")
    axes[0, 1].set_xlabel("Time [s]")
    axes[0, 1].set_ylabel("CoV")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, which="both", alpha=0.3)

    axes[1, 0].semilogy(t_sub, mu_g_sub, "-r", lw=1.8, label="Z0 Shear Gap")
    axes[1, 0].semilogy(t_sub, mu_b_sub, "-b", lw=1.8, label="Bulk Avg")
    axes[1, 0].set_title("Apparent Viscosity [cP]")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("cP")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    ax4r = ax4.twinx()
    l1 = ax4.plot(t_sub, s_gen_sub, "-r", label="Entropy Gen [W/K]")
    l2 = ax4r.plot(t_sub, cav_sub, "--b", label="Cav Margin [kPa]")
    ax4.set_title("2nd Law & Cavitation")
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("S_gen [W/K]", color="r")
    ax4r.set_ylabel("kPa", color="b")
    ax4.legend(l1 + l2, [l.get_label() for l in (l1 + l2)], fontsize=8)
    ax4.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ==============================================================================
# TAB 3: VISIMIX + DLVO REPORT
# ==============================================================================
with tab2:
    f1, f2, f3, f4 = st.columns(4)
    f1.info(f"**Mixing:** {diag['mixing_type']}")
    (f2.error if "HIGH" in diag["air_entrainment"] else f2.warning if "MODERATE" in diag["air_entrainment"] else f2.success)(
        f"**Vortex:** {diag['air_entrainment']} (Hv={diag['H_v_mm']:.0f} mm)"
    )
    (f3.warning if diag["N_over_Njs"] < 1.0 else f3.success)(
        f"**Solids:** {diag['susp_quality']} ({diag['N_over_Njs']:.2f}x Njs)"
    )
    (f4.success if "STABLE" in diag["dlvo"]["status"] and "UNSTABLE" not in diag["dlvo"]["status"] else f4.warning)(
        f"**DLVO:** {diag['dlvo']['status']} (α={diag['dlvo']['alpha_agg']:.3f})"
    )

    cl, cr = st.columns(2)
    show_df(pd.DataFrame([
        ("Active CAD Hardware", f"{selected_mag} ({mag_blade_style}) + {selected_hs}"),
        ("Mesh / Geometry", f"{mesh['N_comp']} zones | {'fluids Torispherical' if mesh['used_fluids'] else 'Fallback'}"),
        ("Total Power / P/V", f"{diag['P_tot_W']:.1f} W ({diag['P_per_V_kW_m3']:.2f} kW/m³)"),
        ("Mag Mixer (P / M / v_tip)", f"{diag['P_mag_W']:.1f} W | {diag['M_mag_Nm']:.2f} N·m | {diag['v_tip_mag']:.2f} m/s"),
        ("Rotor-Stator (P / M / v_tip)", f"{diag['P_rs_W']:.1f} W | {diag['M_rs_Nm']:.2f} N·m | {diag['v_tip_rs']:.2f} m/s"),
        ("Reynolds (Mag / R-S)", f"{diag['Re_mag']:.0f} ({diag['regime_mag']}) / {diag['Re_rs']:.0f} ({diag['regime_rs']})"),
        ("Jets (Mag / R-S) / Swirl v_θ", f"{diag['v_jet_mag']:.2f} / {diag['v_jet_rs']:.2f} / {diag['v_theta']:.2f} m/s"),
        ("Shear Rate (Max / Avg / Wall)", f"{diag['gamma_max']:.0f} / {diag['gamma_avg']:.1f} / {diag['gamma_wall']:.1f} s⁻¹"),
    ], columns=["Parameter", "Value"]), container=cl)

    show_df(pd.DataFrame([
        ("Blend Times (t₉₅ / t₉₉)", f"{fmt_blend(diag['t_95_s'], float(t_end_s))} / {fmt_blend(diag['t_99_s'], float(t_end_s))}"),
        ("Dissipation ε (Max / Avg)", f"{diag['eps_max']:.1f} / {diag['eps_avg']:.2f} W/kg ({diag['eps_ratio']:.0f}×)"),
        ("Kolmogorov η (Min / Avg)", f"{diag['eta_min_um']:.2f} / {diag['eta_avg_um']:.1f} μm"),
        ("Rankine Vortex / Cavern Hc/H", f"{diag['H_v_mm']:.1f} mm / {diag['H_c_ratio']:.2f}"),
        ("Overall U / Internal h_in", f"{diag['U_avg']:.1f} / {diag['h_in_avg']:.1f} W/(m²·K)"),
        ("Jacket Cooling / Net Heat", f"{diag['Q_jacket_W']:.1f} W / {diag['net_heat_W']:+.1f} W"),
        ("Emulsion d_max / Sauter d₃₂", f"{diag['d_max_um']:.2f} / {diag['d_32_um']:.2f} μm"),
        ("Zwietering N_js / Settling v_t", f"{diag['N_js_rpm']:.0f} RPM / {diag['v_settling_mm_s']:.2f} mm/s"),
    ], columns=["Parameter", "Value"]), container=cr)

    st.download_button(
        "Download Engineering Report (.txt)",
        format_text_report(params, cad_params, diag, mesh, float(t_end_s)),
        f"gmp_mixer_report_{int(V_L)}L.txt",
        "text/plain",
    )

# ==============================================================================
# TAB 4: FLOWMLLAB GP-UQ MULTI-SCALE OPTIMIZER
# ==============================================================================
with tab3:
    st.subheader("FlowMLLab-Style GP-UQ Multi-Scale Optimizer (100 L ZG3+HS5 → 300 L ZG5+UTE TP115/2)")
    scale_opts = list(VESSEL_PRESETS.keys())

    vs1, vs2, vs3 = st.columns(3)
    ref_scale = vs1.selectbox("Reference Baseline Vessel", scale_opts, index=scale_opts.index("100 L (ZG3 + HS5)"))
    tgt_1 = vs2.selectbox("Target Scale 1", scale_opts, index=scale_opts.index("300 L (ZG5 + IKA UTE TP115/2)"))
    tgt_2 = vs3.selectbox("Target Scale 2", scale_opts, index=scale_opts.index("200 L"))

    ref_sp = VESSEL_PRESETS[ref_scale]
    sc1, sc2, sc3 = st.columns(3)
    ref_mag = sc1.number_input(f"{ref_scale} Ref Mag Speed [RPM]", 100, 1000, int(ref_sp["N_mag"]), step=25, key=f"ref_m_{ref_scale}")
    ref_rs = sc1.number_input(f"{ref_scale} Ref R-S Speed [RPM]", 1000, 6000, int(ref_sp["N_rs"]), step=100, key=f"ref_r_{ref_scale}")
    n_lhs = sc1.slider("LHS DAE Samples / Scale", 10, 26, 14, step=2)
    w_t95 = sc2.slider("Weight: Match t₉₅", 0.0, 5.0, 1.0, step=0.5)
    w_dT = sc2.slider("Weight: Match ΔT_pass", 0.0, 5.0, 1.5, step=0.5)
    w_eta = sc2.slider("Weight: Match η₀", 0.0, 5.0, 2.0, step=0.5)
    sweep_res = sc3.selectbox("Sweep Mesh Density", ["Fast 4×6+1 (25 zones)", "Medium 6×9+1 (55 zones)"])
    min_cav = sc3.number_input("Min Cavitation Margin [kPa]", 0.0, 100.0, 15.0, step=5.0)
    max_dT_b = sc3.number_input("Max 3-min Bulk ΔT [°C]", 1.0, 20.0, 5.0, step=1.0)

    if tgt_1 == tgt_2:
        st.warning("Select two different vessels for Target Scale 1 and Target Scale 2.")
    elif st.button(f"Train GP-UQ Surrogates & Optimize {tgt_1} / {tgt_2}", type="primary"):
        sw_nr, sw_nz = (4, 6) if "4×6" in sweep_res else (6, 9)
        p_ref = build_scale_params(params, ref_scale, sw_nr, sw_nz, float(ref_mag), float(ref_rs))
        p_t1 = build_scale_params(params, tgt_1, sw_nr, sw_nz)
        p_t2 = build_scale_params(params, tgt_2, sw_nr, sw_nz)

        weights = {"t_95": w_t95, "dT_pass": w_dT, "eta_0": w_eta}
        constraints = {"min_cav_kPa": min_cav, "min_alpha_cav": 0.75, "max_dT_bulk": max_dT_b}
        prog = st.progress(0.0, text=f"Evaluating {ref_scale} Reference Baseline...")
        ref_res = evaluate_setpoint_fast(p_ref, float(ref_mag), float(ref_rs))
        targets = {"t_95": ref_res["t_95"], "dT_pass": ref_res["dT_pass"], "eta_0": ref_res["eta_0"]}

        results, surr_store = {ref_scale: ref_res}, {}
        for idx_s, (name, p_sc) in enumerate([(tgt_1, p_t1), (tgt_2, p_t2)]):
            bp = 0.05 + idx_s * 0.47
            mb, rb = VESSEL_PRESETS[name]["mag_b"], VESSEL_PRESETS[name]["rs_b"]
            opt_res, mg, rg, maps = run_flowmllab_gp_scaleup(
                p_sc, targets, mb, rb, weights, constraints, n_lhs=n_lhs,
                progress_cb=lambda f, b=bp, nm=name: prog.progress(min(b + f * 0.46, 0.99), text=f"Training {nm} GP-UQ ({int(f * 100)}%)..."),
            )
            results[name], surr_store[name] = opt_res, (mg, rg, maps)
        prog.progress(1.0, text="Complete!")

        show_df(pd.DataFrame([
            {
                "Metric": lbl,
                f"{ref_scale} (Ref)": fmt.format(results[ref_scale][k]),
                f"{tgt_1} (Opt)": fmt.format(results[tgt_1][k]),
                f"{tgt_2} (Opt)": fmt.format(results[tgt_2][k]),
            }
            for lbl, k, fmt in [
                ("Mag Speed [RPM]", "N_mag_rpm", "{:.0f}"), ("R-S Speed [RPM]", "N_rs_rpm", "{:.0f}"),
                ("Exact DAE t₉₅ [s]", "t_95", "{:.2f}"), ("Shear-Gap ΔT_pass [°C]", "dT_pass", "+{:.2f}"),
                ("Kolmogorov η₀ [μm]", "eta_0", "{:.2f}"), ("Rankine Vortex H_v [mm]", "H_v_mm", "{:.1f}"),
                ("Dead Zone [%]", "dead_zone_pct", "{:.1f}"), ("Cavitation [kPa]", "cav_margin_kPa", "{:.1f}"),
                ("Turnover [s/pass]", "turnover_s", "{:.1f}"), ("Shaft Power [kW]", "P_total_kW", "{:.2f}"),
            ]
        ]))
        st.info(
            f"**Surrogate Gate (Exact DAE Check):** "
            f"{tgt_1} Err = **{results[tgt_1]['gp_err_pct']:.2f}%** (±2σ={results[tgt_1]['gp_2sigma_t95']:.2f} s) | "
            f"{tgt_2} Err = **{results[tgt_2]['gp_err_pct']:.2f}%** (±2σ={results[tgt_2]['gp_2sigma_t95']:.2f} s)"
        )

        fig_s, ax_s = plt.subplots(2, 2, figsize=(13.5, 8.8))
        for ci, name in enumerate([tgt_1, tgt_2]):
            mg, rg, maps = surr_store[name]
            M, R = np.meshgrid(mg, rg)
            opt = results[name]
            ax = ax_s[0, ci]
            log_loss = np.log10(maps["loss"] + 1e-4)
            plt.colorbar(ax.contourf(M, R, log_loss, levels=safe_contour_levels(log_loss, 16), cmap="viridis_r", alpha=0.85), ax=ax, label="log10(Loss)")
            if np.any(maps["feasible"] < 0.5):
                ax.contourf(M, R, maps["feasible"], levels=[-0.1, 0.5], colors="none", hatches=["///"], alpha=0.0)
            ax.scatter(opt["X_lhs"][:, 0], opt["X_lhs"][:, 1], c="white", s=20, alpha=0.75)
            ax.scatter([opt["N_mag_rpm"]], [opt["N_rs_rpm"]], color="red", edgecolor="white", s=150, marker="*", zorder=10)
            ax.set_title(f"{name} GP Design Space")
            ax.set_xlabel("Mag [RPM]")
            ax.set_ylabel("R-S [RPM]")

            axu = ax_s[1, ci]
            uq_map = 2.0 * maps["t_95_std"]
            plt.colorbar(axu.contourf(M, R, uq_map, levels=safe_contour_levels(uq_map, 16), cmap="magma"), ax=axu, label="±2σ UQ in t₉₅ [s]")
            axu.scatter(opt["X_lhs"][:, 0], opt["X_lhs"][:, 1], c="cyan", s=18, alpha=0.8)
            axu.set_title(f"{name} Epistemic Uncertainty Map")
            axu.set_xlabel("Mag [RPM]")
            axu.set_ylabel("R-S [RPM]")
        plt.tight_layout()
        st.pyplot(fig_s)
        plt.close(fig_s)

# ==============================================================================
# TAB 5: PBE (COARSED FROM FULL N_r x N_z + 1 DAE)
# ==============================================================================
with tab4:
    st.subheader(f"Transient Particle / Droplet Size PBE (Driven by {mesh['N_comp']}-Zone DAE)")
    p1, p2, p3 = st.columns(3)
    pbe_scheme = p1.selectbox("Discretization Scheme", ["Fixed-Pivot (Kumar-Ramkrishna / pbepack)", "High-Res Koren TVD (PBM_Schemes)"])
    use_dlvo = p1.checkbox("Couple DLVO α_agg into Coalescence", value=True)
    dv50_init = p2.slider("Initial Feed Dv50 [μm]", 15.0, 200.0, 80.0, step=5.0)
    gsd_init = p2.slider("Initial Spread (GSD)", 1.2, 2.5, 1.6, step=0.1)
    C_b1 = p3.number_input("Breakup C_b1", 0.001, 2.0, 0.04, step=0.01, format="%.3f")
    C_b2 = p3.number_input("Breakup Barrier C_b2", 0.05, 2.0, 0.35, step=0.05, format="%.2f")
    C_c1 = p3.number_input("Coalescence C_c1", 0.0, 1.0, 0.02, step=0.005, format="%.3f")

    with st.spinner("Integrating PBE..."):
        pbe = run_cached_pbe(dataclasses.asdict(params), t_arr, y_arr, dv50_init, gsd_init, 22, C_b1, C_b2, C_c1, 2.0e9, pbe_scheme, use_dlvo)

    fs = pbe["final_stats"]
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Final Dv10", f"{fs['Dv10']:.2f} μm")
    k2.metric("Final Dv50", f"{fs['Dv50']:.2f} μm")
    k3.metric("Final Dv90", f"{fs['Dv90']:.2f} μm")
    k4.metric("Span", f"{fs['Span']:.2f}")
    k5.metric("Sauter d₃₂", f"{fs['d32']:.2f} μm")
    k6.metric("Volume Drift", f"{pbe['vol_err_pct']:.4f}%")

    fig_p, ax_p = plt.subplots(1, 3, figsize=(14, 4.2))
    ax_p[0].plot(pbe["t"], pbe["Dv90"], "--r", label="Dv90")
    ax_p[0].plot(pbe["t"], pbe["Dv50"], "-b", lw=2.2, label="Dv50")
    ax_p[0].plot(pbe["t"], pbe["Dv10"], ":g", label="Dv10")
    ax_p[0].fill_between(pbe["t"], pbe["Dv10"], pbe["Dv90"], color="#93c5fd", alpha=0.22)
    ax_p[0].set_yscale("log")
    ax_p[0].set_title("Transient Dv10 / Dv50 / Dv90")
    ax_p[0].set_xlabel("Time [s]")
    ax_p[0].set_ylabel("μm")
    ax_p[0].legend(fontsize=8)
    ax_p[0].grid(True, which="both", alpha=0.25)

    for it_s, lbl, col, ls in [(0, "t=0 s", "#94a3b8", "--"), (len(pbe["t"]) // 3, "Mid", "#f59e0b", "-."), (-1, "Final", "#2563eb", "-")]:
        ax_p[1].semilogx(pbe["d_um"], (pbe["phi_bulk"][it_s] / max(np.sum(pbe["phi_bulk"][it_s]), 1e-12)) * 100.0, ls=ls, color=col, lw=2.0, label=lbl)
    ax_p[1].set_title("Volume PSD")
    ax_p[1].set_xlabel("μm")
    ax_p[1].set_ylabel("Vol % / bin")
    ax_p[1].legend(fontsize=8)
    ax_p[1].grid(True, which="both", alpha=0.25)

    ax_p[2].plot(pbe["t"], pbe["Dv50_zones"][:, 0], "-r", lw=2.0, label="Z0 Gap")
    if not np.all(np.isnan(pbe["Dv50_zones"][:, 2])):
        ax_p[2].plot(pbe["t"], pbe["Dv50_zones"][:, 2], "-b", label="Lower Core")
    if not np.all(np.isnan(pbe["Dv50_zones"][:, 5])):
        ax_p[2].plot(pbe["t"], pbe["Dv50_zones"][:, 5], "--k", label="Upper Wall")
    ax_p[2].set_yscale("log")
    ax_p[2].set_title("Spatial Dv50 Lag")
    ax_p[2].set_xlabel("Time [s]")
    ax_p[2].set_ylabel("μm")
    ax_p[2].legend(fontsize=8)
    ax_p[2].grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig_p)
    plt.close(fig_p)

    pbe_df = pd.DataFrame({
        "Time_s": np.round(pbe["t"], 2), "Dv10_um": np.round(pbe["Dv10"], 3),
        "Dv50_um": np.round(pbe["Dv50"], 3), "Dv90_um": np.round(pbe["Dv90"], 3),
        "Sauter_d32_um": np.round(pbe["d32"], 3),
    })
    st.download_button("Download Dv10/Dv50/Dv90 Trajectory (.csv)", pbe_df.to_csv(index=False), f"pbe_psd_{int(V_L)}L.csv", "text/csv")

# ==============================================================================
# TAB 6: 2D PINN FIELD & AUTOMATED V&V GATES
# ==============================================================================
with tab5:
    st.subheader("2D Axisymmetric Continuous Thermal Field (Sparse FD vs. PINNeAPPle/PyTorch PINN)")
    r_fd, z_fd, T_fd, q_v_fd, k_eff_fd = solve_2d_axisymmetric_fd(params, diag)
    pinn_epochs = st.slider("PINN Training Epochs (CPU)", 150, 800, 350, step=50)
    run_pinn = st.button("Train 2D Axisymmetric PINN & Compare to FD Reference", type="primary", disabled=not HAS_TORCH)
    if not HAS_TORCH:
        st.info("Install `torch` (and optionally `pinnfactory`) to enable live PINN training. The Sparse FD 2D field is active below.")
    T_pinn, pinn_meta = train_2d_axisymmetric_pinn(params, diag, r_fd, z_fd, T_fd, q_v_fd, k_eff_fd, epochs=pinn_epochs) if (run_pinn and HAS_TORCH) else (None, None)

    ncols = 3 if T_pinn is not None else 1
    fig_2d, ax_2d = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.3))
    if ncols == 1:
        ax_2d = [ax_2d]
    RR2, ZZ2 = np.meshgrid(r_fd * 1000.0, z_fd * 1000.0, indexing="ij")
    plt.colorbar(ax_2d[0].contourf(RR2, ZZ2, T_fd, levels=safe_contour_levels(T_fd, 22), cmap="RdYlBu_r"), ax=ax_2d[0], label="°C")
    ax_2d[0].set_title(f"Sparse FD Reference (k_eff={k_eff_fd:.2f})")
    ax_2d[0].set_xlabel("r [mm]")
    ax_2d[0].set_ylabel("z [mm]")
    if T_pinn is not None:
        plt.colorbar(ax_2d[1].contourf(RR2, ZZ2, T_pinn, levels=safe_contour_levels(T_pinn, 22), cmap="RdYlBu_r"), ax=ax_2d[1], label="°C")
        ax_2d[1].set_title(f"{pinn_meta['backend']} (L2={pinn_meta['rel_l2_pct']:.2f}%)")
        ax_2d[1].set_xlabel("r [mm]")
        err_2d = np.abs(T_pinn - T_fd)
        plt.colorbar(ax_2d[2].contourf(RR2, ZZ2, err_2d, levels=safe_contour_levels(err_2d, 18), cmap="inferno"), ax=ax_2d[2], label="|Err| °C")
        ax_2d[2].set_title("Absolute Field Error")
        ax_2d[2].set_xlabel("r [mm]")
    plt.tight_layout()
    st.pyplot(fig_2d)
    plt.close(fig_2d)

    st.subheader(f"Automated Physical V&V Gates ({mesh['N_comp']}-Compartment Mesh)")
    smol = run_pbepack_smoluchowski_benchmark()
    vv_rows = [
        ("1. Stokes Streamfunction Mass Conservation", f"{diag['mass_balance_err']:.2e} m³/s", "PASS" if diag["mass_balance_err"] < 1e-12 else "FAIL"),
        ("2. Global Tracer Mass Conservation Error", f"{diag['tracer_mass_err_pct']:.4f} %", "PASS" if diag["tracer_mass_err_pct"] < 0.1 else "FAIL"),
        ("3. Second Law Thermodynamic Feasibility (S_gen >= 0)", f"{diag['S_gen_W_K']:.4f} W/K", "PASS" if diag["S_gen_W_K"] >= -1e-9 else "FAIL"),
        ("4. pbepack / Kumar-Ramkrishna Analytical Volume Drift", f"{smol['M1_err_pct']:.6f} %", "PASS" if smol["M1_err_pct"] < 1e-3 else "FAIL"),
        ("5. pbepack Analytical Smoluchowski N(t) Error", f"{smol['N_err_pct']:.3f} %", "PASS" if smol["N_err_pct"] < 1.5 else "WARN"),
    ]
    if pinn_meta is not None:
        vv_rows.append(("6. PINNeAPPle 2D Field vs Sparse FD Relative L2 Error", f"{pinn_meta['rel_l2_pct']:.2f} %", "PASS" if pinn_meta["rel_l2_pct"] < 5.0 else "WARN"))
    show_df(pd.DataFrame(vv_rows, columns=["Physical V&V Gate", "Measured Value", "Status"]))

# ==============================================================================
# TAB 7: 2D AXISYMMETRIC NAVIER-STOKES CFD (LAMINAR & TURBULENT) VS TAB 2
# ==============================================================================
with tab6:
    st.subheader(f"2D Navier-Stokes CFD ({n_r}×{n_z} Compartments) vs. Tab 2 Pseudo-CFD")
    st.caption("Coupled cylindrical Navier-Stokes (ψ–ω–v_θ) + Herschel-Bulkley viscosity + Laminar/Turbulent RANS + Transient 2D Energy at t = t_end.")

    st.caption("Engineering 2.5D: solves an axisymmetric r-z flow with tangential swirl. "
               "HSM discharge and unresolved rotor-stator shear are modeled as subgrid sources; "
               "off-axis 3D structures are not resolved.")
    st.caption(f"**Active Coupling:** {coupling_mode}  |  **Operating Case:** {operating_case}  |  **Closure:** {ns_mode}  |  *Tip: Open **Tab 11 (2D x-y Blade-Resolved CFD)** to solve directly on meshed rotating blades, stator slots & wall baffles.*")
    c_cf1, c_cf2 = st.columns([2.2, 1.0])
    cmp_field = c_cf1.selectbox(
        "Compare 2D CFD Field",
        [
            "Velocity Magnitude [m/s]",
            "Temperature [°C]",
            "Shear Rate [1/s]",
            "Common Source Shear (input consistency) [1/s]",
            "NS Resolved Shear (no NoZ counterpart) [1/s]",
            "Energy Dissipation (log10 W/kg)",
            "NS Eddy Viscosity Ratio (ν_t / ν_lam)",
        ],
    )
    ns_use_log = c_cf2.checkbox("Log10 Color Scale (Velocity / Shear / ν_t)", value=False, key="ns_use_log")
    t1_T = (y_arr[1 : mesh["N_comp"], -1] - 273.15).reshape((n_r, n_z))

    st.markdown("#### Rotor-stator gap: physics-based subgrid estimates")
    st.caption("Couette estimate assumes a cylindrical rotating surface and stationary stator; "
               "slot jets, tooth impacts, cavitation and gap-scale turbulence are not resolved.")
    effective_hsm_rpm = params.N_rs_rpm if operating_case != "MAG only" else 0.0
    gap_mu = float(apparent_viscosity_vec(np.array([max(np.pi * params.D_rs * effective_hsm_rpm / 60 / max(params.delta_gap, 1e-9), 1e-3)]),
                                         np.array([float(np.mean(ns["T_C"])) + 273.15]), params)[0])
    gap_model = rotor_stator_gap_estimate(params.D_rs, params.delta_gap, effective_hsm_rpm,
                                          params.rho, gap_mu, ns["P_rs_gap_unresolved_W"], params.h_stator)
    show_df(pd.DataFrame([
        {"Gap metric": "Rotor tip speed [m/s]", "Estimate": gap_model["tip_speed_m_s"]},
        {"Gap metric": "Nominal Couette shear [1/s]", "Estimate": gap_model["couette_shear_s"]},
        {"Gap metric": "Gap shear stress [Pa]", "Estimate": gap_model["shear_stress_pa"]},
        {"Gap metric": "Power-equivalent gap shear [1/s]", "Estimate": gap_model["power_equivalent_shear_s"]},
        {"Gap metric": "Couette viscous power demand [W]", "Estimate": gap_model["couette_gap_power_w"]},
        {"Gap metric": "Assigned HSM gap power [W]", "Estimate": ns["P_rs_gap_unresolved_W"]},
    ]))
    if gap_model["couette_gap_power_w"] and ns["P_rs_gap_unresolved_W"] > 0 and gap_model["couette_gap_power_w"] > 2*ns["P_rs_gap_unresolved_W"]:
        st.warning("Nominal Couette power exceeds the assigned gap-power budget by more than 2x. "
                   "Check gap dimensions, apparent viscosity, rotor wetted area and shaft-power assumptions.")

    st.markdown("#### Mixing-time prediction: passive tracer")
    st.caption("Conservative ring-cell advection/diffusion using the computed r-z velocity field. "
               "A single initial tracer pulse is injected into a selected cell. "
               "t95 means all compartments are within +/-5% of the final mean. "
               "No fitted universal mixing-time constant is used.")
    st.caption("Power-based turbulent dispersion uses local MAG + HSM dissipation, "
               "Herschel-Bulkley viscosity, Reynolds damping and yield-stress damping. "
               "The coefficient is an adjustable calibration parameter until measured tracer data are supplied.")
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        dispersion_mode = st.selectbox("Dispersion model", ["Power + non-Newtonian rheology", "Manual effective diffusivity"])
        c_disp = st.number_input("Power-to-dispersion coefficient", min_value=0.001,max_value=2.0,value=0.09,step=0.01)
        sc_t = st.number_input("Turbulent Schmidt number",min_value=0.2,max_value=5.0,value=0.7,step=0.1)
    with mc2:
        mix_len_factor = st.slider("Mixing length / cell width",0.1,2.0,0.5,0.1)
        d_manual = st.number_input("Manual D_eff [m²/s]",min_value=1e-10,max_value=0.1,value=1e-5,format="%.2e")
        t_limit = st.number_input("Maximum mixing time [s]",min_value=10.0,max_value=7200.0,value=600.0,step=30.0)
    with mc3:
        inj_loc = st.selectbox("Tracer injection",["Bottom-center","Bottom-wall","Top-center","Top-wall"])
        st.caption("Default dispersion constants are provisional, not calibrated to your equipment.")
    mixing_length = mix_len_factor*min(mesh["R"]/n_r,mesh["H_liq"]/n_z)
    disp_shear = ns.get("gamma_rheo", ns["gamma_mean"])
    disp = power_rheology_dispersion(ns["eps_combined_source"], disp_shear, ns["T_C"] + 273.15,
             params.rho, params.tau_y_ref, params.K_ref, params.n_flow, params.E_a, params.T_ref,
             mixing_length, sc_t, c_disp)
    d_eff = disp["D_eff"] if dispersion_mode == "Power + non-Newtonian rheology" else d_manual
    st.write(f"Predicted local apparent viscosity: {np.min(disp['mu_app']):.3g} to {np.max(disp['mu_app']):.3g} Pa.s; "
             f"power-based D_eff: {np.min(disp['D_eff']):.2e} to {np.max(disp['D_eff']):.2e} m²/s")
    if st.button("Calculate tracer mixing time", key="calc_mix_25d"):
        inj_map = {"Bottom-center": (0, 0), "Bottom-wall": (n_r - 1, 0),
                   "Top-center": (0, n_z - 1), "Top-wall": (n_r - 1, n_z - 1)}
        try:
            tr = mixing_time_from_field(ns["ur"], ns["uz"],
                                        np.asarray(mesh["V"][1:]).reshape((n_r, n_z)),
                                        mesh["R"], mesh["H_liq"], d_eff,
                                        max_time_s=t_limit, n_samples=70, injection=inj_map[inj_loc],
                                        qr_faces=ns.get("qr_f"), qz_faces=ns.get("qz_f"))
            if tr["reached"]:
                st.success(f"Estimated t95 = {tr['t_mix_s']:.1f} s (fixed 2.5D flow)")
            else:
                st.warning(f"t95 not reached within {t_limit:.0f} s. Do not report this as zero mixing time.")
            st.write(f"Tracer mass conservation error: {tr['mass_error']:.2e}")
            fig_mix, ax_mix = plt.subplots(figsize=(8,3.5))
            ax_mix.semilogy(tr["times_s"], np.maximum(tr["max_relative_deviation"]*100, 1e-2), label="Maximum local deviation")
            ax_mix.axhline(5, color="red", ls="--", label="5% threshold")
            ax_mix.set(xlabel="Time [s]", ylabel="Deviation from final mean [%] (log)")
            ax_mix.grid(True, which="both", alpha=0.3)
            ax_mix.legend(); st.pyplot(fig_mix); plt.close(fig_mix)
            st.download_button("Download tracer mixing curve CSV",
                pd.DataFrame({"time_s":tr["times_s"],"max_relative_deviation":tr["max_relative_deviation"],
                              "coefficient_of_variation":tr["cv"]}).to_csv(index=False),
                file_name="tracer_mixing_curve.csv",mime="text/csv")
            if ns["max_div"] > 0.01:
                st.warning("Velocity-field divergence is appreciable. Tracer transport conserves total tracer "
                           "but a non-solenoidal input velocity can bias local concentrations and t95.")
        except Exception as exc:
            st.error(f"Tracer calculation could not complete: {exc}")

    st.markdown("#### Approximate 3D-equivalent engineering diagnostics")
    st.caption("These quantities are reconstructed from the axisymmetric velocity components "
               "and are not independent 3D simulation results.")
    volw = np.asarray(mesh["V"][1:]).reshape((n_r, n_z))
    volw = volw / max(float(np.sum(volw)), 1e-12)
    metrics = {
        "Bulk RMS 3-component velocity [m/s]": float(np.sqrt(np.sum(volw * ns["v_mag"]**2))),
        "Volume-average resolved shear [1/s]": float(np.sum(volw * ns["gamma_mean"])),
        "Volume-average temperature [°C]": float(np.sum(volw * ns["T_C"])),
        "Peak resolved shear [1/s]": float(np.max(ns["gamma_mean"])),
        "Peak equivalent HSM bulk-source shear [1/s]": float(np.max(ns["gamma_rs_source"])),
        "Peak equivalent MAG source shear [1/s]": float(np.max(ns["gamma_mag_source"])),
        "Max continuity residual [1/s]": float(ns["max_div"]),
        "Thermal power accounting error [%]": float(ns["power_err_pct"]),
        "Torque accounting error [%]": float(ns["torque_err_pct"]),
    }
    show_df(pd.DataFrame([{"Metric": k, "Predicted": v} for k,v in metrics.items()]))
    st.download_button("Download 2.5D engineering diagnostics CSV",
                       pd.DataFrame([{"Metric": k, "Predicted": v} for k,v in metrics.items()]).to_csv(index=False),
                       file_name="dual_mixer_25d_diagnostics.csv", mime="text/csv")

    st.info(
        f"**Active NS Closure:** {ns['active_regime']}  |  **Anderson Iters:** {len(ns['res_hist'])}  |  "
        f"**True PDE Residual:** {ns['res_hist'][-1]:.2e}  |  **max |∇·u|:** {ns['max_div']:.2e} s⁻¹  |  "
        f"**Torque Err:** {ns.get('torque_err_pct', 0.0):.2e}%  |  **1st-Law Power Err:** {ns.get('power_err_pct', 0.0):.2e}%"
    )

    t1_v, t1_g = diag["v_mag_2d"], diag["gamma_zones"][1:].reshape((n_r, n_z))
    t1_eps = np.log10(np.maximum(diag["eps_zones"][1:].reshape((n_r, n_z)), 1e-6))
    ns_v, ns_T = ns["v_mag"], ns["T_C"]
    # NoZ gamma is inferred from epsilon/nu, whereas NS["gamma"] is
    # sqrt(2*S:S), the resolved velocity-gradient shear. Those quantities
    # must not be presented as like-for-like CFD results.
    ns_g = ns["gamma_dissipation_equivalent"]
    # Handle older cached solver payloads safely during rolling deployments.
    if "gamma_source_consistent" in ns:
        ns_g_source = ns["gamma_source_consistent"]
    else:
        st.warning("The NS result lacks the new common-source shear field. "
                   "Replace ns_2d_cfd.py together with app.py and clear Streamlit cache. "
                   "The common-source option is temporarily unavailable.")
        ns_g_source = ns_g
    ns_g_resolved = ns["gamma_mean"]
    st.warning("Shear comparison uses dissipation-equivalent shear in BOTH models "
               "(sqrt(epsilon/nu)). This is a model-consistency comparison, NOT "
               "a resolved local shear comparison. The NS resolved strain-rate "
               "field is available separately. Large remaining differences "
               "indicate different dissipation distributions or viscosity fields.")
    st.caption("The common-source option uses the same assigned MAG/HSM bulk power maps "
               "and an implicit Herschel-Bulkley shear solution. It tests inputs, not independent NS physics. "
               "The standard shear comparison uses independently redistributed NS bulk power.")
    ns_eps = np.log10(np.maximum(ns["eps"], 1e-6))

    with st.expander("Mixer-resolved subgrid shear source attribution (MAG / HSM / combined)", expanded=True):
        st.caption("Power-budget-derived equivalent shear proxies, not independently solved shear fields. "
                   "The resolved velocity-gradient shear is a single coupled flow field; "
                   "the rotor-stator gap contribution is unresolved in the tank grid.")
        source_fields = [
            ("Magnetic mixer source", ns["gamma_mag_source"]),
            ("High-shear mixer bulk source", ns["gamma_rs_source"]),
            ("Combined bulk source", ns["gamma_combined_source"]),
        ]
        fig_src, axs_src = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
        src_max = max(float(np.max(field)) for _, field in source_fields)
        for ax_src, (title_src, field_src) in zip(axs_src, source_fields):
            im_src = ax_src.contourf(np.concatenate([-ns["r_int"][::-1], ns["r_int"]]) * 1000,
                                      ns["z_int"] * 1000,
                                      np.vstack([field_src[::-1, :], field_src]).T,
                                      levels=np.linspace(0, max(src_max, 1e-6), 21), cmap="inferno")
            ax_src.set_title(title_src)
            ax_src.set_xlabel("r [mm]")
            ax_src.set_ylabel("z [mm]")
        fig_src.colorbar(im_src, ax=axs_src, label="Equivalent source shear [1/s]", shrink=0.8)
        st.pyplot(fig_src)
        plt.close(fig_src)
        st.write(f"MAG source: {ns['P_mag_source_W']:.2f} W | HSM bulk source: "
                 f"{ns['P_rs_bulk_source_W']:.2f} W | HSM unresolved gap: "
                 f"{ns['P_rs_gap_unresolved_W']:.2f} W")
        st.warning("Do not add MAG and HSM shear rates arithmetically. "
                   "Only the modeled dissipation-source terms add; local shear fields interact nonlinearly.")

    is_ns_only = cmp_field in ("NS Eddy Viscosity Ratio (ν_t / ν_lam)",
                               "NS Resolved Shear (no NoZ counterpart) [1/s]")
    fld_map = {
        "Velocity Magnitude [m/s]": (t1_v, ns_v, "m/s", "plasma"),
        "Temperature [°C]": (t1_T, ns_T, "°C", "RdYlBu_r"),
        "Shear Rate [1/s]": (t1_g, ns_g, "1/s", "inferno"),
        "Common Source Shear (input consistency) [1/s]": (t1_g, ns_g_source, "1/s", "inferno"),
        "NS Resolved Shear (no NoZ counterpart) [1/s]": (np.zeros_like(ns_g_resolved), ns_g_resolved, "1/s", "inferno"),
        "Energy Dissipation (log10 W/kg)": (t1_eps, ns_eps, "log10 W/kg", "magma"),
        "NS Eddy Viscosity Ratio (ν_t / ν_lam)": (np.zeros_like(ns["nu_ratio"]), ns["nu_ratio"], "ν_t / ν_lam", "viridis"),
    }
    f_t1, f_ns, unit_c, cm_c = fld_map[cmp_field]

    r_mm, z_mm = ns["r_int"] * 1000.0, ns["z_int"] * 1000.0
    RR_m, ZZ_m = np.meshgrid(np.concatenate([-r_mm[::-1], r_mm]), z_mm, indexing="ij")
    mir = lambda a: np.vstack([a[::-1, :], a])
    ns_log_ok = ns_use_log and cmp_field not in ("Temperature [°C]", "Energy Dissipation (log10 W/kg)")
    if ns_log_ok:
        M_t1 = np.log10(np.maximum(mir(f_t1), 1e-4))
        M_ns = np.log10(np.maximum(mir(f_ns), 1e-4))
        unit_c = f"log10({unit_c})"
    else:
        M_t1, M_ns = mir(f_t1), mir(f_ns)
    vr_t1_m, vz_t1_m = np.vstack([-diag["vr_2d"][::-1, :], diag["vr_2d"]]), mir(diag["vz_2d"])
    vr_ns_m, vz_ns_m = np.vstack([-ns["ur"][::-1, :], ns["ur"]]), mir(ns["uz"])

    r_v_mm = np.concatenate([-ns["r_full"][::-1], ns["r_full"]]) * 1000.0
    z_v_mm = (mesh["H_liq"] + np.concatenate([ns["h_vortex_m"][::-1], ns["h_vortex_m"]])) * 1000.0
    y_top_lim = max(mesh["H_liq"] * 1020.0, float(np.max(z_v_mm)) + 15.0)
    sr, sz = max(1, (2 * n_r) // 8), max(1, n_z // 8)

    if is_ns_only:
        fig_cmp, ax_o = plt.subplots(figsize=(6.8, 5.2))
        im_o = ax_o.contourf(RR_m, ZZ_m, M_ns, levels=safe_contour_levels(M_ns, 22), cmap=cm_c)
        ax_o.quiver(RR_m[::sr, ::sz], ZZ_m[::sr, ::sz], vr_ns_m[::sr, ::sz], vz_ns_m[::sr, ::sz], color="white", alpha=0.8)
        ax_o.plot(r_v_mm, np.maximum(z_v_mm, 0.0), color="cyan", lw=2.2, ls="--", label=f"NS Vortex (Hv={ns['H_v_ns_mm']:.0f} mm)")
        ax_o.set_ylim(0, y_top_lim)
        plt.colorbar(im_o, ax=ax_o, label=unit_c)
        ax_o.set_title(f"2D Navier-Stokes: {cmp_field}\n({ns_mode.split(' (')[0]})")
        ax_o.set_xlabel("Radial Position r [mm]")
        ax_o.set_ylabel("Axial Height z [mm]")
        ax_o.legend(loc="upper center", fontsize=8)
    else:
        vmin_s, vmax_s = float(min(np.min(M_t1), np.min(M_ns))), float(max(np.max(M_t1), np.max(M_ns)))
        sh_levels = safe_contour_levels(M_ns, 22, vmin_s, vmax_s)
        fig_cmp, ax_c = plt.subplots(1, 3, figsize=(15.5, 5.4))

        im0 = ax_c[0].contourf(RR_m, ZZ_m, M_t1, levels=sh_levels, cmap=cm_c)
        ax_c[0].quiver(RR_m[::sr, ::sz], ZZ_m[::sr, ::sz], vr_t1_m[::sr, ::sz], vz_t1_m[::sr, ::sz], color="white", alpha=0.8)
        ax_c[0].set_ylim(0, y_top_lim)
        plt.colorbar(im0, ax=ax_c[0], label=unit_c)
        lbl_t2 = "Tab 2: CFD-CM Compartment DAE" if coupling_mode.startswith("CFD-Driven") else "Tab 2: Analytical NoZ Pseudo-CFD"
        ax_c[0].set_title(f"{lbl_t2}\n({cmp_field})")
        ax_c[0].set_xlabel("r [mm]")
        ax_c[0].set_ylabel("z [mm]")

        im1 = ax_c[1].contourf(RR_m, ZZ_m, M_ns, levels=sh_levels, cmap=cm_c)
        ax_c[1].quiver(RR_m[::sr, ::sz], ZZ_m[::sr, ::sz], vr_ns_m[::sr, ::sz], vz_ns_m[::sr, ::sz], color="white", alpha=0.8)
        ax_c[1].plot(r_v_mm, np.maximum(z_v_mm, 0.0), color="cyan", lw=2.2, ls="--", label=f"NS Vortex (Hv={ns['H_v_ns_mm']:.0f} mm)")
        ax_c[1].set_ylim(0, y_top_lim)
        plt.colorbar(im1, ax=ax_c[1], label=unit_c)
        ax_c[1].set_title(f"Tab 7: 2D Navier-Stokes CFD\n({ns_mode.split(' (')[0]})")
        ax_c[1].set_xlabel("r [mm]")
        ax_c[1].legend(loc="upper center", fontsize=8)

        M_diff = M_ns - M_t1
        d_abs = max(float(np.max(np.abs(M_diff))), 1e-4)
        im2 = ax_c[2].contourf(RR_m, ZZ_m, M_diff, levels=safe_contour_levels(M_diff, 22, -d_abs, d_abs), cmap="coolwarm")
        ax_c[2].set_ylim(0, y_top_lim)
        plt.colorbar(im2, ax=ax_c[2], label=f"NS − NoZ [{unit_c}]")
        # Relative L2 of the spatial variation: absolute Kelvin/Celsius offsets
        # must not conceal a mismatched temperature pattern.
        cmp_ref, cmp_pred = np.asarray(f_t1, dtype=float), np.asarray(f_ns, dtype=float)
        if cmp_field == "Temperature [°C]":
            cmp_ref = cmp_ref - np.mean(cmp_ref)
            cmp_pred = cmp_pred - np.mean(cmp_pred)
        ref_norm = float(np.linalg.norm(cmp_ref))
        rel_l2_frac = float(np.linalg.norm(cmp_pred - cmp_ref) / ref_norm) if ref_norm > 1e-12 else 0.0
        rel_l2_str = f"{rel_l2_frac:.2e}" if rel_l2_frac < 1e-3 else f"{rel_l2_frac * 100.0:.1f}%"
        corr = float(np.corrcoef(f_t1.ravel(), f_ns.ravel())[0, 1]) if (np.std(f_t1) > 1e-12 and np.std(f_ns) > 1e-12) else 1.0
        ax_c[2].set_title(f"Difference (NS − NoZ)\n{'Anomaly L2' if cmp_field == 'Temperature [°C]' else 'Rel L2'} = {rel_l2_str} | Corr r = {corr:.4f}")
        ax_c[2].set_xlabel("r [mm]")

    plt.tight_layout()
    st.pyplot(fig_cmp)
    buf_png = io.BytesIO()
    fig_cmp.savefig(buf_png, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig_cmp)
    st.download_button(
        "Download 2D Navier-Stokes vs. Pseudo-CFD Image (.png)",
        buf_png.getvalue(),
        f"ns_vs_noz_cfd_{int(V_L)}L_{n_r}x{n_z}.png",
        "image/png",
    )

    col_tbl, col_conv = st.columns([1.4, 1.0])
    wb = ns["w_bulk"]
    with col_tbl:
        st.markdown("#### Head-to-Head Benchmark: NoZ Pseudo-CFD vs. 2D Navier-Stokes")
        show_df(pd.DataFrame([
            ("Volume-Avg Velocity [m/s]", f"{np.sum(wb * t1_v):.3f}", f"{np.sum(wb * ns_v):.3f}"),
            ("Peak Bulk Velocity [m/s]", f"{np.max(t1_v):.3f}", f"{np.max(ns_v):.3f}"),
            ("Peak Swirl Velocity v_θ [m/s]", f"{diag['v_theta_peak']:.3f}", f"{np.max(np.abs(ns['v_theta'])):.3f}"),
            ("Bulk Avg Temp at t_end [°C]", f"{np.sum(wb * t1_T):.2f}", f"{np.sum(wb * ns_T):.2f}"),
            ("Max Bulk Temp at t_end [°C]", f"{np.max(t1_T):.2f}", f"{np.max(ns_T):.2f}"),
            ("Volume-Avg Dissipation-Equivalent Shear [1/s]", f"{np.sum(wb * t1_g):.1f}", f"{np.sum(wb * ns_g):.1f}"),
            ("Volume-Avg Resolved Strain Shear [1/s]", "N/A (NoZ has no resolved gradients)", f"{np.sum(wb * ns_g_resolved):.1f}"),
            ("Low Total-Speed Volume [%] (same threshold)", f"{diag['dead_zone_low_total_pct']:.1f}%", f"{ns['dead_zone_low_total_pct']:.1f}%"),
            ("Low Circulation Volume [%] (r-z only)", f"{diag['dead_zone_low_meridional_pct']:.1f}%", f"{ns['dead_zone_low_meridional_pct']:.1f}%"),
            ("NoZ Cavern Exclusion [%] (separate heuristic)", f"{diag['dead_zone_cavern_pct']:.1f}%", "N/A"),
            ("Free-Surface Vortex H_v [mm]", f"{diag['H_v_mm']:.1f}", f"{ns['H_v_ns_mm']:.1f}"),
            ("Max Eddy Viscosity (ν_t / ν)", "Coupled (CFD-CM)" if coupling_mode.startswith("CFD-Driven") else "N/A (Correlation)", f"{np.max(ns['nu_ratio']):.1f}×"),
        ], columns=["Metric", "NoZ Pseudo-CFD", "2D Navier-Stokes"]), container=col_tbl)

    with col_conv:
        st.markdown("#### NS Solver Convergence")
        fig_r, ax_r = plt.subplots(figsize=(5.5, 3.6))
        ax_r.semilogy(np.arange(1, len(ns["res_hist"]) + 1), np.maximum(ns["res_hist"], 1e-14), "-b", lw=1.8, label="True PDE Residual")
        ax_r.axhline(1e-5, color="r", ls="--", lw=1.2, label="1e-5 Target")
        ax_r.legend(fontsize=8)
        ax_r.set_title(f"Monolithic Anderson Residual (max |∇·u| = {ns['max_div']:.1e} s⁻¹)")
        ax_r.set_xlabel("Iteration")
        ax_r.set_ylabel("Rel Velocity Residual")
        ax_r.grid(True, which="both", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_r)
        plt.close(fig_r)

# ==============================================================================
# TAB 8: FORMULAS, CONSTANTS, SOLVING STEPS & LIVE DISCREPANCY DIAGNOSTICS
# ==============================================================================
with tab7:
    render_documentation_tab(
        params,
        mesh,
        diag,
        float(t_end_s),
        show_df,
        ns=ns,
        t1_T=t1_T,
        ns_mode=ns_mode,
    )

# ==============================================================================
# TAB 9: AUTOMATED 15-TEST BUG, EDGE-CASE & PHYSICS VERIFICATION SUITE
# ==============================================================================
with tab8:
    render_verification_tab(
        {
            "ParamsCls": VisiMixExtendedParams,
            "build_mesh": build_compartment_mesh,
            "solve_alg": solve_algebraic_state,
            "integrate_dae": integrate_dae_safe,
            "compute_diag": compute_visimix_diagnostics,
            "app_visc": apparent_viscosity_vec,
            "run_pbe": run_cached_pbe,
            "run_smol": run_pbepack_smoluchowski_benchmark,
            "solve_fd": solve_2d_axisymmetric_fd,
        },
        show_df,
    )

# Dedicated model transparency tab
with tab_eq:
    render_equations_assumptions_tab(params, ns=ns)


# ==============================================================================
# TAB 11: 2D HORIZONTAL (x-y) BLADE-RESOLVED IMMERSED-BOUNDARY CFD
# ==============================================================================
with tab_xy:
    st.subheader("2D Horizontal (x-y) Blade-Resolved CFD — Meshed Rotating Blades, Stator Slots & Baffles")
    st.caption(
        "Directly resolves the actual rotating Metenova ZG3/ZG5 blades, rotating Metenova HS5 / IKA UTE TP115/2 toothed rotor, "
        "stationary slotted stator cage, off-center shaft coordinates, circular tank wall, and wall baffles "
        "using Volume-Penalized Immersed-Boundary Navier-Stokes + Herschel-Bulkley + 2D Smagorinsky LES "
        "with exact DCT-II incompressible pressure projection (max |∇·u| ~ 1e-12 s⁻¹)."
    )
    st.info(
        "**2D Planar Scope:** Captures real blade wakes, stator-slot shear jets, baffle wakes, and "
        "off-center dual-mixer interference in the horizontal impeller plane. It does **not** resolve "
        "3D vertical axial pumping ($u_z$) from blade pitch angle — pair with **Tab 7 (2.5D r-z)** for "
        "axial turnover or **Tab 1 (3D OpenFOAM MRF)** for full 3D blade-resolved CFD."
    )

    xc1, xc2, xc3, xc4 = st.columns([1.4, 1.4, 0.9, 1.0])
    xy_domain = xc1.selectbox(
        "Blade-Resolved Domain",
        [
            "Full Vessel (Dual Off-Center Mixers)",
            "Zoom: High-Shear Rotor-Stator Head",
            "Zoom: Magnetic Impeller Head",
        ],
        key="xy_domain",
    )
    xy_rot_mode = xc2.selectbox(
        "Blade Rotation Method",
        [
            "Transient Rotating Blades (Moving IBM)",
            "Frozen Rotor Snapshot (Instantaneous)",
        ],
        key="xy_rot_mode",
    )
    xy_grid_n = xc3.select_slider("Grid (N × N)", options=[96, 128, 160, 192], value=128, key="xy_grid_n")
    xy_steps = xc4.slider("Time Steps", 60, 320, 160, step=20, key="xy_steps")

    xb1, xb2, xb3, xb4 = st.columns([1.3, 1.2, 0.9, 0.9])
    xy_field = xb1.selectbox(
        "2D Field to Display",
        [
            "Velocity Magnitude [m/s]",
            "Vorticity ω_z [1/s]",
            "Resolved Shear Rate γ̇_xy [1/s]",
            "Gauge Pressure [Pa]",
            "Apparent Viscosity [cP]",
            "Eddy Viscosity Ratio (ν_t / ν_lam)",
            "Solid Mesh / Immersed Boundary Map",
        ],
        key="xy_field",
    )
    xy_auto = xb2.checkbox("Auto-solve on parameter change", value=False, key="xy_auto")
    xy_show_vec = xb3.checkbox("Velocity Vectors", value=True, key="xy_vec")
    xy_show_stream = xb4.checkbox("Streamlines", value=False, key="xy_stream")
    xy_use_log = st.checkbox("Log10 Color Scale (Velocity / Shear / Viscosity / ν_t)", value=True, key="xy_use_log")

    run_xy_click = st.button("Solve 2D x-y Blade-Resolved Navier-Stokes CFD", type="primary", key="run_xy_btn", **btn_width_kw())

    xy_Re_hint = max(float(diag["Re_mag"]), 0.35 * float(diag["Re_rs"]))
    xy_sig = (
        cad_params.cache_key(),
        dataclasses.asdict(params),
        round(float(diag["T_bulk_C"]), 2),
        int(xy_grid_n),
        int(xy_steps),
        xy_rot_mode,
        xy_domain,
        ns_mode,
        operating_case,
    )

    if run_xy_click or xy_auto:
        with st.spinner(f"Solving {xy_grid_n}×{xy_grid_n} 2D x-y blade-resolved Navier-Stokes ({xy_steps} steps)..."):
            xy_res = run_cached_blade_2d_xy(
                dataclasses.asdict(cad_params),
                dataclasses.asdict(params),
                float(diag["T_bulk_C"]),
                int(xy_grid_n),
                int(xy_steps),
                xy_rot_mode,
                xy_domain,
                ns_mode,
                operating_case,
                xy_Re_hint,
            )
            st.session_state["xy_blade_res"] = xy_res
            st.session_state["xy_blade_sig"] = xy_sig

    xy_res = st.session_state.get("xy_blade_res")
    xy_stale = (xy_res is not None) and (st.session_state.get("xy_blade_sig") != xy_sig)

    if xy_res is None:
        # Instant lightweight geometry/mesh preview before first solve
        st.info("Click **Solve 2D x-y Blade-Resolved Navier-Stokes CFD** above (~2–5 s) to compute the blade-resolved flow field. Below is your live 2D x-y blade, stator & baffle mesh preview.")
        prev_n = 128
        R_tk = 0.5 * float(cad_params.T)
        mx_p, my_p = cad_params.mag_xy()
        hx_p, hy_p = cad_params.hs_xy()
        if xy_domain == "Zoom: High-Shear Rotor-Stator Head" and cad_params.enable_hs:
            Lh_p, cx_p, cy_p = 0.5 * cad_params.hs_stator_od() * 1.65, hx_p, hy_p
            hm_p, hh_p, nb_p = False, True, 0
        elif xy_domain == "Zoom: Magnetic Impeller Head" and cad_params.enable_mag:
            Lh_p, cx_p, cy_p = 0.5 * float(cad_params.mag_D) * 1.85, mx_p, my_p
            hm_p, hh_p, nb_p = True, False, 0
        else:
            Lh_p, cx_p, cy_p = R_tk * 1.04, 0.0, 0.0
            hm_p, hh_p, nb_p = bool(cad_params.enable_mag), bool(cad_params.enable_hs), int(params.n_baffles)
        dx_p = (2.0 * Lh_p) / prev_n
        xp = np.linspace(cx_p - Lh_p + 0.5 * dx_p, cx_p + Lh_p - 0.5 * dx_p, prev_n)
        yp = np.linspace(cy_p - Lh_p + 0.5 * dx_p, cy_p + Lh_p - 0.5 * dx_p, prev_n)
        Xp, Yp = np.meshgrid(xp, yp, indexing="ij")
        _, cw_p, cb_p, cs_p, ge_p, _, _ = _build_static_masks(
            Xp, Yp, R_tk, nb_p, float(params.baffle_width_ratio),
            hh_p, hx_p, hy_p, float(cad_params.hs_d_rotor), float(cad_params.hs_gap),
            float(cad_params.hs_stator_thick), int(cad_params.hs_n_stator_slots), float(cad_params.hs_slot_ratio), dx_p,
        )
        cm_p = _build_rotating_mask_bbox(
            Xp, Yp, mx_p, my_p, 0.5 * float(cad_params.mag_d_hub), 0.5 * float(cad_params.mag_D),
            int(cad_params.mag_n_blades), float(cad_params.mag_t_blade), str(cad_params.mag_blade_style), 0.0, dx_p,
        ) if hm_p else np.zeros_like(Xp)
        chr_p = _build_rotating_mask_bbox(
            Xp, Yp, hx_p, hy_p, 0.26 * float(cad_params.hs_d_rotor), 0.5 * float(cad_params.hs_d_rotor),
            int(cad_params.hs_n_rotor_blades), float(cad_params.hs_t_rotor_blade), "flat_pitched", 0.0, dx_p,
        ) if hh_p else np.zeros_like(Xp)

        fig_pr, ax_pr = plt.subplots(figsize=(6.2, 5.8))
        Xp_mm, Yp_mm = Xp * 1000.0, Yp * 1000.0
        bg_p = np.where(cw_p < 0.5, 0.0, 1.0)
        ax_pr.contourf(Xp_mm, Yp_mm, bg_p, levels=[-0.5, 0.5, 1.5], colors=["#eff6ff", "#cbd5e1"])
        if np.any(cb_p > 0.5):
            ax_pr.contourf(Xp_mm, Yp_mm, cb_p, levels=[0.5, 1.5], colors=["#475569"])
        if np.any(cs_p > 0.5):
            ax_pr.contourf(Xp_mm, Yp_mm, cs_p, levels=[0.5, 1.5], colors=["#1e293b"])
        if np.any(cm_p > 0.5):
            ax_pr.contourf(Xp_mm, Yp_mm, cm_p, levels=[0.5, 1.5], colors=["#0284c7"])
        if np.any(chr_p > 0.5):
            ax_pr.contourf(Xp_mm, Yp_mm, chr_p, levels=[0.5, 1.5], colors=["#d97706"])
        ax_pr.set_aspect("equal")
        ax_pr.set_xlabel("x [mm]")
        ax_pr.set_ylabel("y [mm]")
        ax_pr.set_title(f"2D x-y Blade/Stator Mesh Preview ({xy_domain})\nΔx = {dx_p*1000:.2f} mm | Mag: Blue | HS Rotor: Gold | Stator: Dark")
        ax_pr.grid(True, alpha=0.25)
        st.pyplot(fig_pr)
        plt.close(fig_pr)
    else:
        if xy_stale:
            st.warning("Sidebar or Tab 11 settings changed since the last 2D x-y solve. Click **Solve 2D x-y Blade-Resolved Navier-Stokes CFD** to refresh.")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Cell Size Δx", f"{xy_res['dx_mm']:.2f} mm", delta=f"{xy_res['grid_n']}×{xy_res['grid_n']} MAC")
        m2.metric("max |∇·u|", f"{xy_res['max_div']:.2e} s⁻¹", delta="Exact DCT" if xy_res["max_div"] < 1e-9 else "Check")
        m3.metric("Blade No-Slip Err", f"{xy_res['noslip_err_pct']:.2f}%", delta="Brinkman IBM")
        m4.metric("Peak Fluid Speed", f"{xy_res['v_max_fluid']:.2f} m/s", delta=f"Avg {xy_res['v_avg_fluid']:.2f} m/s")
        m5.metric("Peak Resolved Shear", f"{xy_res['gamma_max_fluid']:.0f} s⁻¹", delta=f"Avg {xy_res['gamma_avg_fluid']:.1f} s⁻¹")
        m6.metric("2D Planar Dead Zone", f"{xy_res['dead_zone_pct']:.1f}%", delta=f"t = {xy_res['t_sim_s']*1000:.1f} ms")

        if xy_res["gap_cells"] > 0 and xy_res["gap_resolved_mm"] > 1.05 * xy_res["gap_nominal_mm"]:
            st.info(
                f"Full-vessel cell size (Δx = {xy_res['dx_mm']:.2f} mm) widens the modeled rotor-stator clearance "
                f"from {xy_res['gap_nominal_mm']:.2f} mm to {xy_res['gap_resolved_mm']:.2f} mm ({xy_res['gap_cells']:.1f} cells). "
                "Switch **Blade-Resolved Domain** to **Zoom: High-Shear Rotor-Stator Head** (160×160 or 192×192) to resolve the exact physical gap with > 2 cells."
            )

        col_plot, col_diag = st.columns([1.55, 1.0])
        X_mm, Y_mm = np.meshgrid(xy_res["x_mm"], xy_res["y_mm"], indexing="ij")
        wall_mask = xy_res["chi_wall"] >= 0.5

        xy_map = {
            "Velocity Magnitude [m/s]": (xy_res["v_mag"], "m/s", "plasma", False),
            "Vorticity ω_z [1/s]": (xy_res["omega_z"], "1/s", "RdBu_r", True),
            "Resolved Shear Rate γ̇_xy [1/s]": (xy_res["gamma_xy"], "1/s", "inferno", False),
            "Gauge Pressure [Pa]": (xy_res["p_pa"], "Pa", "coolwarm", True),
            "Apparent Viscosity [cP]": (xy_res["mu_pa_s"] * 1000.0, "cP", "viridis", False),
            "Eddy Viscosity Ratio (ν_t / ν_lam)": (xy_res["nu_ratio"], "ν_t / ν_lam", "magma", False),
            "Solid Mesh / Immersed Boundary Map": (xy_res["chi_tot"], "Solid Fraction χ", "Greys", False),
        }
        f_xy, u_xy, cm_xy, sym_xy = xy_map[xy_field]

        with col_plot:
            fig_xy, ax_xy = plt.subplots(figsize=(7.6, 6.8))
            xy_log_ok = xy_use_log and (not sym_xy) and xy_field != "Solid Mesh / Immersed Boundary Map"
            if xy_log_ok:
                f_disp_xy = np.log10(np.maximum(f_xy, 1e-4))
                u_xy = f"log10({u_xy})"
            else:
                f_disp_xy = f_xy
            f_plot = np.ma.array(f_disp_xy, mask=wall_mask) if xy_field != "Solid Mesh / Immersed Boundary Map" else f_disp_xy
            f_xy = f_disp_xy
            if sym_xy:
                fl_vals = f_xy[~wall_mask]
                vmax_s = max(float(np.percentile(np.abs(fl_vals), 99.0)) if len(fl_vals) > 0 else 1.0, 1e-4)
                lvls = safe_contour_levels(f_xy, 24, -vmax_s, vmax_s)
            else:
                fl_vals = f_xy[~wall_mask] if xy_field != "Solid Mesh / Immersed Boundary Map" else f_xy.ravel()
                vmin_s = float(np.min(fl_vals)) if len(fl_vals) > 0 else 0.0
                vmax_s = float(np.percentile(fl_vals, 99.5)) if len(fl_vals) > 0 else 1.0
                lvls = safe_contour_levels(f_xy, 24, vmin_s, max(vmax_s, vmin_s + 1e-4))

            ax_xy.set_facecolor("#cbd5e1")
            im_xy = ax_xy.contourf(X_mm, Y_mm, f_plot, levels=lvls, cmap=cm_xy, extend="both")
            plt.colorbar(im_xy, ax=ax_xy, label=u_xy, fraction=0.046, pad=0.04)

            # Overlay solid hardware masks clearly
            if np.any(xy_res["chi_baff"] > 0.5):
                ax_xy.contourf(X_mm, Y_mm, xy_res["chi_baff"], levels=[0.5, 1.5], colors=["#334155"])
            if np.any(xy_res["chi_hs_stat"] > 0.5):
                ax_xy.contourf(X_mm, Y_mm, xy_res["chi_hs_stat"], levels=[0.5, 1.5], colors=["#0f172a"])
            if np.any(xy_res["chi_mag"] > 0.5):
                ax_xy.contourf(X_mm, Y_mm, xy_res["chi_mag"], levels=[0.5, 1.5], colors=["#e2e8f0"])
                ax_xy.contour(X_mm, Y_mm, xy_res["chi_mag"], levels=[0.5], colors=["#0284c7"], linewidths=1.0)
            if np.any(xy_res["chi_hs_rot"] > 0.5):
                ax_xy.contourf(X_mm, Y_mm, xy_res["chi_hs_rot"], levels=[0.5, 1.5], colors=["#fde047"])
                ax_xy.contour(X_mm, Y_mm, xy_res["chi_hs_rot"], levels=[0.5], colors=["#854d0e"], linewidths=0.8)

            # Vessel circle outline
            th_c = np.linspace(0.0, 2.0 * np.pi, 200)
            ax_xy.plot(0.5 * cad_params.T * 1000.0 * np.cos(th_c), 0.5 * cad_params.T * 1000.0 * np.sin(th_c), color="#0f172a", lw=2.0)

            if xy_show_vec and xy_res["v_max_fluid"] > 1e-6:
                st_q = max(1, xy_res["grid_n"] // 22)
                u_q = np.where(xy_res["fluid_mask"], xy_res["u"], np.nan)
                v_q = np.where(xy_res["fluid_mask"], xy_res["v"], np.nan)
                ax_xy.quiver(X_mm[::st_q, ::st_q], Y_mm[::st_q, ::st_q], u_q[::st_q, ::st_q], v_q[::st_q, ::st_q], color="white", alpha=0.85, scale=None)

            if xy_show_stream and xy_res["v_max_fluid"] > 1e-6:
                ax_xy.streamplot(
                    xy_res["x_mm"], xy_res["y_mm"],
                    np.where(xy_res["fluid_mask"], xy_res["u"], 0.0).T,
                    np.where(xy_res["fluid_mask"], xy_res["v"], 0.0).T,
                    color="white", density=1.3, linewidth=0.75, arrowsize=0.8,
                )

            ax_xy.set_xlim(float(xy_res["x_mm"][0]), float(xy_res["x_mm"][-1]))
            ax_xy.set_ylim(float(xy_res["y_mm"][0]), float(xy_res["y_mm"][-1]))
            ax_xy.set_aspect("equal")
            ax_xy.set_xlabel("x [mm]")
            ax_xy.set_ylabel("y [mm]")
            ax_xy.set_title(
                f"2D x-y Blade-Resolved CFD: {xy_field}\n"
                f"{xy_res['domain_mode']} | {xy_res['active_closure']}"
            )
            plt.tight_layout()
            st.pyplot(fig_xy)
            buf_xy = io.BytesIO()
            fig_xy.savefig(buf_xy, format="png", dpi=200, bbox_inches="tight")
            plt.close(fig_xy)
            st.download_button(
                "Download 2D x-y Blade-Resolved CFD Image (.png)",
                buf_xy.getvalue(),
                f"blade_2d_xy_cfd_{xy_res['grid_n']}x{xy_res['grid_n']}.png",
                "image/png",
            )

        with col_diag:
            st.markdown("#### Blade-Resolved Hydrodynamic Diagnostics")
            xy_diag_rows = [
                ("Active Operating Case", xy_res["operating_case"]),
                ("Rotation Mode", xy_res["rotation_mode"].split(" (")[0]),
                ("Simulated Time / dt", f"{xy_res['t_sim_s']*1000:.2f} ms (dt = {xy_res['dt_s']*1e6:.0f} μs)"),
                ("Impeller Revolutions (Mag / HS)", f"{xy_res['mag_revs']:.3f} / {xy_res['hs_revs']:.2f} rev"),
                ("Resolved HS Gap (Nominal / Grid)", f"{xy_res['gap_nominal_mm']:.2f} / {xy_res['gap_resolved_mm']:.2f} mm ({xy_res['gap_cells']:.1f} cells)"),
                ("Mag Blade Torque / 2D Power Est.", f"{xy_res['M_mag_per_m']:.2f} N·m/m  |  {xy_res['P_mag_2d_W']:.1f} W"),
                ("HS Rotor Torque / 2D Power Est.", f"{xy_res['M_hs_per_m']:.2f} N·m/m  |  {xy_res['P_hs_2d_W']:.1f} W"),
                ("Tab 2 Empirical 3D Power (Mag / HS)", f"{diag['P_mag_W']:.1f} W  |  {diag['P_rs_W']:.1f} W"),
                ("Max Continuity Residual |∇·u|", f"{xy_res['max_div']:.2e} s⁻¹"),
                ("Blade Solid No-Slip Error", f"{xy_res['noslip_err_pct']:.2f}%"),
            ]
            xy_diag_df = pd.DataFrame(xy_diag_rows, columns=["2D x-y Metric", "Value"])
            show_df(xy_diag_df, container=col_diag)
            st.download_button(
                "Download 2D x-y Blade Diagnostics (.csv)",
                xy_diag_df.to_csv(index=False),
                f"blade_2d_xy_diagnostics_{xy_res['grid_n']}.csv",
                "text/csv",
            )

            st.markdown("#### Transient Blade Torque & Kinetic Energy")
            fig_th, (ax_t1, ax_t2) = plt.subplots(2, 1, figsize=(5.4, 4.4), sharex=True)
            ax_t1.plot(xy_res["t_hist_ms"], xy_res["M_mag_hist"], "-b", lw=1.6, label="Mag Torque/m [N·m/m]")
            ax_t1.plot(xy_res["t_hist_ms"], xy_res["M_hs_hist"], "-r", lw=1.6, label="HS Torque/m [N·m/m]")
            ax_t1.set_ylabel("Torque/m")
            ax_t1.legend(fontsize=7.5)
            ax_t1.grid(True, alpha=0.3)

            ax_t2.plot(xy_res["t_hist_ms"], xy_res["ke_hist"], "-g", lw=1.6, label="Fluid KE/m [J/m]")
            ax_t2.set_xlabel("Simulated Time [ms]")
            ax_t2.set_ylabel("KE/m [J/m]")
            ax_t2.legend(fontsize=7.5)
            ax_t2.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_th)
            plt.close(fig_th)


# ==============================================================================
# TAB 12: PURE-PYTHON 3D BLADE-MESHED NAVIER-STOKES + ENERGY CFD (NO OPENFOAM)
# ==============================================================================
with tab_3d:
    st.subheader("3D Blade-Meshed Navier-Stokes + Thermal Energy CFD (Pure Python — Zero OpenFOAM)")
    st.caption(
        "Directly voxelizes the watertight 3D CAD STL surfaces (DIN 28011 vessel fluid domain, "
        "tilted Metenova ZG3/ZG5 mixing head, stationary plate/post, tilted HS5 / IKA UTE TP115/2 rotor, "
        "and slotted stator cage) onto a 3D staggered MAC grid and solves 3D Mass, 3D Momentum, and 3D Energy "
        "conservation laws from first principles with ZERO empirical mixing constants."
    )
    st.success(
        "**Zero Empirical Mixing Assumptions:** Does NOT use $N_p$, $N_q$, `hsm_swirl_coupling`, `C_off`, "
        "`phi_rs_gap`, cavern correlations, or Rankine vortex formulas. Shaft torque, 3D surface velocity at WVL, "
        "and hydrostatic surface deflection $H_v$ emerge directly from the 3D Navier–Stokes solution on your STL blades."
    )

    c3_1, c3_2, c3_3, c3_4 = st.columns([1.1, 1.1, 1.3, 1.3])
    grid3d_n = c3_1.select_slider("3D Grid (Nx × Ny)", options=[36, 44, 48, 56, 64], value=48, key="grid3d_n")
    steps3d_n = c3_2.slider("Spin-Up Steps", 45, 150, 90, step=15, key="steps3d_n")
    mode3d = c3_3.selectbox(
        "3D Viscous / LES Closure",
        [
            "Auto (Laminar / LES Smagorinsky)",
            "Force Laminar (ν_t = 0)",
            "Force 3D Smagorinsky LES",
        ],
        key="mode3d",
    )
    field3d = c3_4.selectbox(
        "3D Field to Visualize",
        [
            "3D Velocity Magnitude |u| [m/s]",
            "3D Resolved Strain Rate γ̇ [1/s]",
            "3D Apparent Viscosity μ [cP]",
            "3D Temperature T [°C]",
            "3D Gauge Pressure p [Pa]",
            "3D LES Eddy Viscosity Ratio (ν_t / ν_lam)",
        ],
        key="field3d",
    )

    b3_1, b3_2, b3_3 = st.columns([1.4, 1.0, 1.0])
    run3d_btn = b3_1.button("Solve 3D Blade-Meshed Navier-Stokes + Energy (Pure Python)", type="primary", key="run3d_btn", **btn_width_kw())
    log3d_scale = b3_2.checkbox("Log10 Color Scale (Velocity / Shear / μ / ν_t)", value=True, key="log3d_scale")
    auto3d_run = b3_3.checkbox("Auto-run on sidebar change", value=False, key="auto3d_run")

    sig3d = (
        cad_params.cache_key(),
        dataclasses.asdict(params),
        int(grid3d_n),
        int(steps3d_n),
        mode3d,
        operating_case,
        float(t_end_s),
    )

    if run3d_btn or auto3d_run:
        with st.spinner(f"Voxelizing 3D CAD STLs & solving {grid3d_n}×{grid3d_n} 3D Navier-Stokes + Energy in pure Python (~7–14 s)..."):
            res3d = run_cached_blade_3d_xyz(
                dataclasses.asdict(cad_params),
                dataclasses.asdict(params),
                int(grid3d_n),
                int(steps3d_n),
                mode3d,
                operating_case,
                float(t_end_s),
            )
            st.session_state["res3d_payload"] = res3d
            st.session_state["res3d_sig"] = sig3d

    res3d = st.session_state.get("res3d_payload")
    stale3d = (res3d is not None) and (st.session_state.get("res3d_sig") != sig3d)

    if res3d is None:
        st.info(
            "Click **Solve 3D Blade-Meshed Navier-Stokes + Energy (Pure Python)** above (~7–14 s) to solve the full 3D "
            "conservation laws directly on your meshed STL geometry—works both in VS Code and on Streamlit without OpenFOAM."
        )
    else:
        if stale3d:
            st.warning("Sidebar or Tab 12 settings changed since the last 3D solve. Click **Solve 3D Blade-Meshed Navier-Stokes + Energy** to refresh.")

        nx3, ny3, nz3 = res3d["grid_shape"]
        st.caption(
            f"**Geometry Source:** {'Exact Watertight 3D STL Meshes' if res3d['use_exact_stl'] else 'Parametric 3D Tilted CAD'}  |  "
            f"**3D Mesh:** {nx3}×{ny3}×{nz3} ({nx3*ny3*nz3:,} cells, Δx={res3d['dx_mm']:.1f} mm, Δz={res3d['dz_mm']:.1f} mm)  |  "
            f"**Closure:** {res3d['active_closure']}  |  **max |∇·u|:** {res3d['max_div']:.2e} s⁻¹"
        )

        k3_1, k3_2, k3_3, k3_4, k3_5, k3_6 = st.columns(6)
        k3_1.metric("3D Surface Speed (Avg)", f"{res3d['v_surf_avg']*1000:.1f} mm/s", delta=f"Max {res3d['v_surf_max']*1000:.1f} mm/s")
        k3_2.metric("3D Surface Deflection Hᵥ", f"{res3d['Hv_3d_mm']:.2f} mm", delta="Flat Surface" if res3d["Hv_3d_mm"] < 15.0 else "Vortex Dip")
        k3_3.metric("3D Bulk Speed (Avg)", f"{res3d['v_bulk_avg']:.3f} m/s", delta=f"Max {res3d['v_bulk_max']:.2f} m/s")
        k3_4.metric("3D Mag Shaft Power", f"{res3d['P_mag_3d_W']:.1f} W", delta=f"Np_3D = {res3d['Np_mag_3d']:.2f}")
        k3_5.metric("3D HS Shaft Power", f"{res3d['P_hs_3d_W']:.0f} W", delta=f"Np_3D = {res3d['Np_hs_3d']:.2f}")
        k3_6.metric("3D Apparent Viscosity", f"{res3d['mu_bulk_min_cP']:.0f} cP min", delta=f"Surf {res3d['mu_surf_avg_cP']:.0f} cP")

        f3_map = {
            "3D Velocity Magnitude |u| [m/s]": (res3d["v_mag"], "m/s", "plasma", False),
            "3D Resolved Strain Rate γ̇ [1/s]": (res3d["gamma_3d"], "1/s", "inferno", False),
            "3D Apparent Viscosity μ [cP]": (res3d["mu_pa_s"] * 1000.0, "cP", "viridis", False),
            "3D Temperature T [°C]": (res3d["T_C"], "°C", "RdYlBu_r", False),
            "3D Gauge Pressure p [Pa]": (res3d["p_pa"], "Pa", "coolwarm", True),
            "3D LES Eddy Viscosity Ratio (ν_t / ν_lam)": (res3d["nu_ratio"], "ν_t / ν_lam", "magma", False),
        }
        arr3, unit3, cm3, sym3 = f3_map[field3d]
        use_log3 = log3d_scale and (not sym3) and (field3d != "3D Temperature T [°C]")
        if use_log3:
            arr3_disp = np.log10(np.maximum(arr3, 1e-4))
            unit3_disp = f"log10({unit3})"
        else:
            arr3_disp = arr3
            unit3_disp = unit3

        fluid3 = res3d["fluid_mask"]
        fl_vals3 = arr3_disp[fluid3]
        if sym3:
            vmax3 = max(float(np.percentile(np.abs(fl_vals3), 99.0)) if len(fl_vals3) else 1.0, 1e-4)
            vmin3 = -vmax3
        else:
            vmin3 = float(np.min(fl_vals3)) if len(fl_vals3) else 0.0
            vmax3 = float(np.percentile(fl_vals3, 99.5)) if len(fl_vals3) else 1.0
            vmax3 = max(vmax3, vmin3 + 1e-4)
        lvls3 = safe_contour_levels(arr3_disp, 24, vmin3, vmax3)

        x3, y3, z3 = res3d["x_mm"], res3d["y_mm"], res3d["z_mm"]
        j_mid = ny3 // 2
        i_hs = int(np.argmin(np.abs(x3 - res3d["Oh_mm"][0])))
        k_imp = int(np.argmin(np.abs(z3 - max(res3d["Om_mm"][2] + 45.0, z3[0] + 0.15 * (z3[-1] - z3[0])))))

        fig3, ax3 = plt.subplots(1, 3, figsize=(16.2, 5.4))

        # Slice 1: Front Vertical Plane (x-z at y = 0) showing BOTH tilted off-center mixers!
        X_xz, Z_xz = np.meshgrid(x3, z3, indexing="ij")
        sl_xz = np.ma.array(arr3_disp[:, j_mid, :], mask=(res3d["chi_wall"][:, j_mid, :] >= 0.5))
        ax3[0].set_facecolor("#cbd5e1")
        im3_0 = ax3[0].contourf(X_xz, Z_xz, sl_xz, levels=lvls3, cmap=cm3, extend="both")
        # Overlay stationary & rotating 3D solid cross-sections
        st_xz = np.clip(res3d["chi_mag_stat"][:, j_mid, :] + res3d["chi_hs_stat"][:, j_mid, :], 0.0, 1.0)
        if np.any(st_xz > 0.4):
            ax3[0].contourf(X_xz, Z_xz, st_xz, levels=[0.4, 1.5], colors=["#1e293b"])
        mr_xz = res3d["chi_mag_rot"][:, j_mid, :]
        if np.any(mr_xz > 0.4):
            ax3[0].contourf(X_xz, Z_xz, mr_xz, levels=[0.4, 1.5], colors=["#38bdf8"])
        hr_xz = res3d["chi_hs_rot"][:, j_mid, :]
        if np.any(hr_xz > 0.4):
            ax3[0].contourf(X_xz, Z_xz, hr_xz, levels=[0.4, 1.5], colors=["#fde047"])
        # Overlay 3D hydrostatic free-surface profile at WVL
        z_surf_line = res3d["z_wvl_mm"] + res3d["h_surf_mm"][:, j_mid]
        ax3[0].plot(x3, z_surf_line, color="cyan", lw=2.0, ls="--", label=f"3D Surface (Hv={res3d['Hv_3d_mm']:.1f} mm)")
        sx3, sz3 = max(1, nx3 // 14), max(1, nz3 // 14)
        uq_xz = np.where(fluid3[:, j_mid, :], res3d["u"][:, j_mid, :], np.nan)
        wq_xz = np.where(fluid3[:, j_mid, :], res3d["w"][:, j_mid, :], np.nan)
        ax3[0].quiver(X_xz[::sx3, ::sz3], Z_xz[::sx3, ::sz3], uq_xz[::sx3, ::sz3], wq_xz[::sx3, ::sz3], color="white", alpha=0.82)
        ax3[0].set_title(f"Front Vertical Plane (x–z, y = 0 mm)\nBoth Tilted Mixers + WVL Surface")
        ax3[0].set_xlabel("x [mm]")
        ax3[0].set_ylabel("z from TL [mm]")
        ax3[0].legend(loc="upper right", fontsize=7.5)

        # Slice 2: Side Vertical Plane (y-z at x = x_HS)
        Y_yz, Z_yz = np.meshgrid(y3, z3, indexing="ij")
        sl_yz = np.ma.array(arr3_disp[i_hs, :, :], mask=(res3d["chi_wall"][i_hs, :, :] >= 0.5))
        ax3[1].set_facecolor("#cbd5e1")
        ax3[1].contourf(Y_yz, Z_yz, sl_yz, levels=lvls3, cmap=cm3, extend="both")
        st_yz = np.clip(res3d["chi_mag_stat"][i_hs, :, :] + res3d["chi_hs_stat"][i_hs, :, :], 0.0, 1.0)
        if np.any(st_yz > 0.4):
            ax3[1].contourf(Y_yz, Z_yz, st_yz, levels=[0.4, 1.5], colors=["#1e293b"])
        hr_yz = res3d["chi_hs_rot"][i_hs, :, :]
        if np.any(hr_yz > 0.4):
            ax3[1].contourf(Y_yz, Z_yz, hr_yz, levels=[0.4, 1.5], colors=["#fde047"])
        sy3 = max(1, ny3 // 14)
        vq_yz = np.where(fluid3[i_hs, :, :], res3d["v"][i_hs, :, :], np.nan)
        wq_yz = np.where(fluid3[i_hs, :, :], res3d["w"][i_hs, :, :], np.nan)
        ax3[1].quiver(Y_yz[::sy3, ::sz3], Z_yz[::sy3, ::sz3], vq_yz[::sy3, ::sz3], wq_yz[::sy3, ::sz3], color="white", alpha=0.82)
        ax3[1].set_title(f"Side Vertical Plane (y–z, x = {x3[i_hs]:.0f} mm)\nAxial Decay to Surface")
        ax3[1].set_xlabel("y [mm]")
        ax3[1].set_ylabel("z from TL [mm]")

        # Slice 3: Horizontal Impeller Plane (x-y at z = z_imp)
        X_xy, Y_xy = np.meshgrid(x3, y3, indexing="ij")
        sl_xy = np.ma.array(arr3_disp[:, :, k_imp], mask=(res3d["chi_wall"][:, :, k_imp] >= 0.5))
        ax3[2].set_facecolor("#cbd5e1")
        ax3[2].contourf(X_xy, Y_xy, sl_xy, levels=lvls3, cmap=cm3, extend="both")
        st_xy = np.clip(res3d["chi_mag_stat"][:, :, k_imp] + res3d["chi_hs_stat"][:, :, k_imp], 0.0, 1.0)
        if np.any(st_xy > 0.4):
            ax3[2].contourf(X_xy, Y_xy, st_xy, levels=[0.4, 1.5], colors=["#1e293b"])
        mr_xy = res3d["chi_mag_rot"][:, :, k_imp]
        if np.any(mr_xy > 0.4):
            ax3[2].contourf(X_xy, Y_xy, mr_xy, levels=[0.4, 1.5], colors=["#38bdf8"])
        hr_xy = res3d["chi_hs_rot"][:, :, k_imp]
        if np.any(hr_xy > 0.4):
            ax3[2].contourf(X_xy, Y_xy, hr_xy, levels=[0.4, 1.5], colors=["#fde047"])
        uq_xy = np.where(fluid3[:, :, k_imp], res3d["u"][:, :, k_imp], np.nan)
        vq_xy = np.where(fluid3[:, :, k_imp], res3d["v"][:, :, k_imp], np.nan)
        ax3[2].quiver(X_xy[::sx3, ::sy3], Y_xy[::sx3, ::sy3], uq_xy[::sx3, ::sy3], vq_xy[::sx3, ::sy3], color="white", alpha=0.82)
        ax3[2].set_aspect("equal")
        ax3[2].set_title(f"Horizontal Impeller Plane (x–y, z = {z3[k_imp]:.0f} mm)\nMeshed 3D Blades & Stator")
        ax3[2].set_xlabel("x [mm]")
        ax3[2].set_ylabel("y [mm]")

        fig3.colorbar(im3_0, ax=ax3, label=unit3_disp, shrink=0.86, pad=0.02)
        st.pyplot(fig3)
        buf3d = io.BytesIO()
        fig3.savefig(buf3d, format="png", dpi=200, bbox_inches="tight")
        plt.close(fig3)

        c3_tbl, c3_plt = st.columns([1.35, 1.0])
        with c3_tbl:
            st.markdown("#### First-Principles 3D Conservation Law Diagnostics")
            df3d = pd.DataFrame([
                ("3D Continuity Residual max |∇·u|", f"{res3d['max_div']:.2e} s⁻¹ (Exact 3D DCT-II)"),
                ("3D Surface Velocity at WVL (Avg / Max)", f"{res3d['v_surf_avg']:.4f} / {res3d['v_surf_max']:.4f} m/s"),
                ("3D Hydrostatic Vortex Deflection Hᵥ", f"{res3d['Hv_3d_mm']:.2f} mm (from 3D surface pressure)"),
                ("3D Bulk Velocity (Avg / Max)", f"{res3d['v_bulk_avg']:.3f} / {res3d['v_bulk_max']:.2f} m/s"),
                ("3D Resolved Strain Rate γ̇ (Avg / Max)", f"{res3d['gamma_bulk_avg']:.1f} / {res3d['gamma_bulk_max']:.0f} s⁻¹"),
                ("3D Apparent Viscosity (Bulk Min / Surface Avg)", f"{res3d['mu_bulk_min_cP']:.0f} cP / {res3d['mu_surf_avg_cP']:.0f} cP"),
                ("3D Magnetic Shaft Torque / Power (No Np assumed)", f"{res3d['M_mag_Nm']:.3f} N·m  |  {res3d['P_mag_3d_W']:.1f} W (Np={res3d['Np_mag_3d']:.2f})"),
                ("3D High-Shear Shaft Torque / Power (No Np assumed)", f"{res3d['M_hs_Nm']:.3f} N·m  |  {res3d['P_hs_3d_W']:.1f} W (Np={res3d['Np_hs_3d']:.2f})"),
                ("3D Temperature Range at t_end (First Law)", f"{float(np.min(res3d['T_C'][fluid3])):.2f} to {float(np.max(res3d['T_C'][fluid3])):.2f} °C"),
                ("3D Low-Velocity Volume (< v_dead_crit)", f"{res3d['dead_zone_pct']:.1f}%"),
            ], columns=["3D First-Principles Quantity", "Computed Value"])
            show_df(df3d, container=c3_tbl)
            st.download_button(
                "Download 3D Slices Image (.png)",
                buf3d.getvalue(),
                f"blade_3d_cfd_{nx3}x{ny3}x{nz3}.png",
                "image/png",
            )
            st.download_button(
                "Download 3D Diagnostics (.csv)",
                df3d.to_csv(index=False),
                f"blade_3d_cfd_diagnostics_{nx3}x{ny3}x{nz3}.csv",
                "text/csv",
            )

        with c3_plt:
            st.markdown("#### 3D Spin-Up Torque & Kinetic Energy")
            fig_3h, (ax_3a, ax_3b) = plt.subplots(2, 1, figsize=(5.4, 4.3), sharex=True)
            ax_3a.plot(res3d["t_hist_s"], res3d["M_mag_hist"], "-b", lw=1.6, label="Mag Torque [N·m]")
            ax_3a.plot(res3d["t_hist_s"], res3d["M_hs_hist"], "-r", lw=1.6, label="HS Torque [N·m]")
            ax_3a.set_ylabel("Torque [N·m]")
            ax_3a.legend(fontsize=7.5)
            ax_3a.grid(True, alpha=0.3)

            ax_3b.plot(res3d["t_hist_s"], res3d["ke_hist"], "-g", lw=1.6, label="3D Fluid KE [J]")
            ax_3b.set_xlabel("Physical Spin-Up Time [s]")
            ax_3b.set_ylabel("Kinetic Energy [J]")
            ax_3b.legend(fontsize=7.5)
            ax_3b.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_3h)
            plt.close(fig_3h)
