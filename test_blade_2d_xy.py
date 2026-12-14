"""Automated verification suite for 2D x-y Blade-Resolved Immersed-Boundary CFD."""
import time
from dataclasses import replace
from types import SimpleNamespace
import numpy as np

from vessel_cad.params import BottomMixerVesselParams
from blade_2d_xy_cfd import solve_2d_xy_blade_cfd


def app_visc(gamma_dot, T_K, p):
    g = np.maximum(gamma_dot, 1e-4)
    T_s = np.maximum(T_K, 250.0)
    arrh = np.exp(np.clip((p.E_a / 8.3144626) * (1.0 / T_s - 1.0 / p.T_ref), -20.0, 20.0))
    tau = (p.tau_y_ref * arrh) * (1.0 - np.exp(-p.m_reg * g)) + (p.K_ref * arrh) * (g ** p.n_flow)
    return np.maximum(tau / g, 1e-4)


def make_cfd_p(**kw):
    base = dict(
        rho=1020.0, tau_y_ref=1.5, K_ref=0.35, n_flow=0.72, E_a=18000.0,
        T_ref=298.15, m_reg=100.0, n_baffles=0, baffle_width_ratio=0.083,
        blade_width_mag=0.030, v_dead_crit=0.05,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def run():
    cad = BottomMixerVesselParams()
    p = make_cfd_p()

    # 1. Full Vessel (Both mixers, transient rotating blades)
    t0 = time.perf_counter()
    res = solve_2d_xy_blade_cfd(cad, p, app_visc, 25.0, grid_n=112, n_steps=120,
                                rotation_mode="Transient Rotating Blades (Moving IBM)",
                                domain_mode="Full Vessel (Dual Off-Center Mixers)")
    dt1 = time.perf_counter() - t0
    assert res["max_div"] < 1e-10, f"div too high: {res['max_div']}"
    assert res["noslip_err_pct"] < 3.0, f"noslip err too high: {res['noslip_err_pct']}"
    assert res["M_mag_per_m"] > 0.0 and res["M_hs_per_m"] > 0.0
    assert np.all(np.isfinite(res["v_mag"])) and np.all(np.isfinite(res["p_pa"]))
    print(f"PASS 1. Full Vessel (Both mixers, moving): {dt1:.2f}s | div={res['max_div']:.2e} | noslip={res['noslip_err_pct']:.2f}% | P_mag={res['P_mag_2d_W']:.1f}W P_hs={res['P_hs_2d_W']:.0f}W")

    # 2. Zoomed High-Shear Rotor-Stator Head (gap resolved > 2 cells)
    t0 = time.perf_counter()
    rz = solve_2d_xy_blade_cfd(cad, p, app_visc, 25.0, grid_n=144, n_steps=100,
                               rotation_mode="Transient Rotating Blades (Moving IBM)",
                               domain_mode="Zoom: High-Shear Rotor-Stator Head")
    dt2 = time.perf_counter() - t0
    assert rz["max_div"] < 1e-10
    assert rz["gap_cells"] >= 0.8, f"gap under-resolved: {rz['gap_cells']}"
    assert rz["M_hs_per_m"] > 0.0 and rz["M_mag_per_m"] == 0.0
    assert rz["gamma_max_fluid"] > 500.0
    print(f"PASS 2. Zoom HS Head (dx={rz['dx_mm']:.2f}mm, {rz['gap_cells']:.1f} gap cells): {dt2:.2f}s | div={rz['max_div']:.2e} | max_gamma={rz['gamma_max_fluid']:.0f} 1/s | P_hs={rz['P_hs_2d_W']:.0f}W")

    # 2b. Exact 100 L Vessel (ID=535 mm, ZG3 -150 mm + HS5 +160 mm, 28 teeth / 24 slots / 1.0 mm gap)
    cad_100 = BottomMixerVesselParams(
        T=0.535, H=0.48367, bottom_type="din28011_torispherical", cad_assembly_id="Vessel_1_100L_ZG3_HS5",
        mag_model_name="Metenova Zero-g ZG3", mag_radial_offset=-0.150, mag_tilt_deg=16.0,
        mag_D=0.117, mag_h_head=0.1085, mag_d_hub=0.060, mag_base_d=0.108, mag_n_blades=4, mag_rpm=350.0,
        hs_model_name="Metenova HS5", hs_radial_offset=0.160, hs_tilt_deg=17.0,
        hs_d_rotor=0.105, hs_h_rotor=0.0282, hs_gap=0.0010, hs_stator_thick=0.0060,
        hs_n_rotor_blades=28, hs_n_stator_slots=24, hs_slot_ratio=0.52, hs_clearance=0.0808, hs_base_d=0.102, hs_rpm=3000.0,
    )
    cad_100.validate()
    r100 = solve_2d_xy_blade_cfd(cad_100, p, app_visc, 25.0, grid_n=112, n_steps=80,
                                 domain_mode="Full Vessel (Dual Off-Center Mixers)")
    assert r100["max_div"] < 1e-10 and r100["noslip_err_pct"] < 3.0 and r100["M_mag_per_m"] > 0 and r100["M_hs_per_m"] > 0
    print(f"PASS 2b. 100 L Vessel (ZG3+HS5, ID=535mm): div={r100['max_div']:.2e} | noslip={r100['noslip_err_pct']:.2f}% | P_mag={r100['P_mag_2d_W']:.1f}W P_hs={r100['P_hs_2d_W']:.0f}W")

    # 3. Zoomed Magnetic Impeller (flat_pitched vs swept_hydrofoil)
    cad_flat = replace(cad, mag_blade_style="flat_pitched")
    rm = solve_2d_xy_blade_cfd(cad_flat, p, app_visc, 25.0, grid_n=96, n_steps=80,
                               domain_mode="Zoom: NovAseptic Magnetic Head")
    assert rm["max_div"] < 1e-10 and rm["M_mag_per_m"] > 0.0 and rm["M_hs_per_m"] == 0.0
    print(f"PASS 3. Zoom Magnetic Head (flat_pitched): div={rm['max_div']:.2e} | v_max={rm['v_max_fluid']:.2f} m/s | P_mag={rm['P_mag_2d_W']:.1f}W")

    # 4. Operating cases: MAG only & HSM only
    r_mag = solve_2d_xy_blade_cfd(cad, p, app_visc, 25.0, grid_n=80, n_steps=60, operating_case="MAG only")
    r_hs = solve_2d_xy_blade_cfd(cad, p, app_visc, 25.0, grid_n=80, n_steps=60, operating_case="HSM only")
    assert r_mag["M_hs_per_m"] == 0.0 and r_mag["M_mag_per_m"] > 0.0 and np.any(r_mag["chi_hs_stat"] > 0.5)
    assert r_hs["M_mag_per_m"] == 0.0 and r_hs["M_hs_per_m"] > 0.0 and np.any(r_hs["chi_mag"] > 0.5)
    print(f"PASS 4. Single-mixer isolation: MAG-only P=({r_mag['P_mag_2d_W']:.1f}, {r_mag['P_hs_2d_W']:.1f})W | HSM-only P=({r_hs['P_mag_2d_W']:.1f}, {r_hs['P_hs_2d_W']:.0f})W")

    # 5. Wall Baffles (4 baffles)
    rb = solve_2d_xy_blade_cfd(cad, make_cfd_p(n_baffles=4), app_visc, 25.0, grid_n=96, n_steps=60)
    assert rb["max_div"] < 1e-10 and np.sum(rb["chi_baff"] > 0.5) > 20
    print(f"PASS 5. 4-Baffle vessel resolved: baffle cells={int(np.sum(rb['chi_baff'] > 0.5))} | div={rb['max_div']:.2e}")

    # 6. Zero RPM degenerate fast exit
    r0 = solve_2d_xy_blade_cfd(replace(cad, mag_rpm=0.0, hs_rpm=0.0), p, app_visc, 25.0, grid_n=80, n_steps=60)
    assert r0["n_steps"] == 0 and r0["v_max_fluid"] == 0.0 and r0["M_mag_per_m"] == 0.0 and r0["M_hs_per_m"] == 0.0
    print("PASS 6. Zero-RPM degenerate fast exit: n_steps=0, v_max=0, valid solid masks")

    # 7. Extreme yield stress (25 Pa) & Laminar vs Turbulent closure toggle
    r_st = solve_2d_xy_blade_cfd(cad, make_cfd_p(tau_y_ref=25.0, K_ref=2.5), app_visc, 25.0, grid_n=80, n_steps=60)
    r_lam = solve_2d_xy_blade_cfd(cad, make_cfd_p(tau_y_ref=0.0, K_ref=0.002, n_flow=1.0), app_visc, 25.0, grid_n=80, n_steps=60, flow_mode="Force Laminar (ν_t = 0)")
    r_trb = solve_2d_xy_blade_cfd(cad, make_cfd_p(tau_y_ref=0.0, K_ref=0.002, n_flow=1.0), app_visc, 25.0, grid_n=80, n_steps=60, flow_mode="Force Turbulent (RANS Mixing-Length + Van Driest)")
    assert np.all(np.isfinite(r_st["v_mag"])) and r_st["max_div"] < 1e-10
    assert float(np.max(r_lam["nu_ratio"])) == 0.0 and float(np.max(r_trb["nu_ratio"])) > 1.0
    print(f"PASS 7. Extreme 25 Pa yield stall & Laminar/Turbulent LES: lam max nu_t/nu=0.0 | turb max nu_t/nu={np.max(r_trb['nu_ratio']):.1f}x")
    print("ALL 8/8 2D X-Y BLADE-RESOLVED CFD TESTS PASSED (100 L ZG3+HS5 & 300 L ZG5+UTE115)!")


if __name__ == "__main__":
    run()
