"""Standalone verification suite for Pure-Python 3D Blade-Meshed CFD (No OpenFOAM)."""
import time
from dataclasses import replace
from types import SimpleNamespace
import numpy as np

from vessel_cad.params import BottomMixerVesselParams
from vessel_cad.presets import get_mag_preset, get_hs_preset
from blade_3d_xyz_cfd import solve_3d_blade_meshed_cfd


def app_visc(gamma_dot, T_K, p):
    g = np.maximum(gamma_dot, 1e-4)
    T_s = np.maximum(T_K, 250.0)
    arrh = np.exp(np.clip((p.E_a / 8.3144626) * (1.0 / T_s - 1.0 / p.T_ref), -20.0, 20.0))
    tau = (p.tau_y_ref * arrh) * (1.0 - np.exp(-p.m_reg * g)) + (p.K_ref * arrh) * (g ** p.n_flow)
    return np.maximum(tau / g, 1e-4)


def make_cfd_p(**kw):
    base = dict(
        rho=1020.0, cp=3950.0, k_therm=0.58,
        tau_y_ref=0.0, K_ref=5.0, n_flow=0.38, E_a=18000.0,
        T_ref=298.15, m_reg=100.0, T_init=323.15, T_j_in=328.15,
        h_jacket=2200.0, v_dead_crit=0.05,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def run():
    # 1. Exact 100 L (ZG3 + HS5) STL Assembly with user's viscous batch (K=5.0, n=0.38, 50 C)
    mp1 = get_mag_preset("Metenova Zero-g ZG3")
    hp1 = get_hs_preset("Metenova HS5")
    cad100 = BottomMixerVesselParams(
        T=0.535, H=0.48367, bottom_type="din28011_torispherical", cad_assembly_id="Vessel_1_100L_ZG3_HS5",
        mag_model_name="Metenova Zero-g ZG3", mag_radial_offset=-0.150, mag_tilt_deg=16.0,
        mag_D=mp1["mag_D_mm"]/1000.0, mag_h_head=mp1["mag_h_head_mm"]/1000.0, mag_d_hub=mp1["mag_d_hub_mm"]/1000.0,
        mag_base_d=mp1["mag_base_d_mm"]/1000.0, mag_rpm=350.0,
        hs_model_name="Metenova HS5", hs_radial_offset=0.160, hs_tilt_deg=17.0,
        hs_d_rotor=hp1["hs_d_rotor_mm"]/1000.0, hs_h_rotor=hp1["hs_h_rotor_mm"]/1000.0,
        hs_gap=hp1["hs_gap_mm"]/1000.0, hs_stator_thick=hp1["hs_stator_thick_mm"]/1000.0,
        hs_n_rotor_blades=hp1["hs_n_rotor_blades"], hs_n_stator_slots=hp1["hs_n_stator_slots"],
        hs_clearance=hp1["hs_clearance_mm"]/1000.0, hs_base_d=hp1["hs_base_d_mm"]/1000.0, hs_rpm=3000.0,
    )
    t0 = time.perf_counter()
    r100 = solve_3d_blade_meshed_cfd(cad100, make_cfd_p(), app_visc, grid_n=40, n_steps=65)
    dt1 = time.perf_counter() - t0
    assert r100["use_exact_stl"] is True
    assert r100["max_div"] < 1e-10
    assert r100["Hv_3d_mm"] < 15.0 and r100["v_surf_avg"] < 0.05
    assert r100["P_mag_3d_W"] > 0.0 and r100["P_hs_3d_W"] > 0.0
    print(f"PASS 1. 100 L (ZG3+HS5 STL, K=5.0, n=0.38, 50C): {dt1:.2f}s | div={r100['max_div']:.2e} | v_surf={r100['v_surf_avg']:.4f} m/s | Hv={r100['Hv_3d_mm']:.2f} mm | P=({r100['P_mag_3d_W']:.1f}, {r100['P_hs_3d_W']:.0f}) W")

    # 2. Exact 300 L (ZG5 + IKA UTE TP115/2) STL Assembly
    cad300 = BottomMixerVesselParams()
    t0 = time.perf_counter()
    r300 = solve_3d_blade_meshed_cfd(cad300, make_cfd_p(tau_y_ref=1.5, K_ref=0.35, n_flow=0.72), app_visc, grid_n=40, n_steps=60)
    dt2 = time.perf_counter() - t0
    assert r300["use_exact_stl"] is True and r300["max_div"] < 1e-10
    assert r300["P_mag_3d_W"] > 0.0 and r300["P_hs_3d_W"] > 0.0
    print(f"PASS 2. 300 L (ZG5+UTE TP115/2 STL): {dt2:.2f}s | div={r300['max_div']:.2e} | v_surf={r300['v_surf_avg']:.4f} m/s | Hv={r300['Hv_3d_mm']:.2f} mm | P=({r300['P_mag_3d_W']:.1f}, {r300['P_hs_3d_W']:.0f}) W")

    # 3. Single-mixer isolation & Zero-RPM fast exit
    r_mag = solve_3d_blade_meshed_cfd(cad100, make_cfd_p(), app_visc, grid_n=32, n_steps=30, operating_case="MAG only")
    assert r_mag["P_hs_3d_W"] == 0.0 and r_mag["P_mag_3d_W"] > 0.0
    r_zero = solve_3d_blade_meshed_cfd(replace(cad100, mag_rpm=0.0, hs_rpm=0.0), make_cfd_p(), app_visc, grid_n=32, n_steps=30)
    assert r_zero["v_bulk_max"] == 0.0 and r_zero["Hv_3d_mm"] == 0.0
    print("PASS 3. Single-mixer isolation & Zero-RPM fast exit")
    print("ALL 3/3 3D BLADE-MESHED (NO OPENFOAM) TESTS PASSED!")


if __name__ == "__main__":
    run()
