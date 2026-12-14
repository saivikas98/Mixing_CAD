import dataclasses
from dataclasses import replace
import time
import numpy as np
import pandas as pd
import streamlit as st

from cad_cfd_bridge import (
    BottomMixerVesselParams,
    cad_to_cfd_kwargs,
    generate_transport_properties,
    get_hs_preset,
    get_mag_preset,
    has_uploaded_stl_assets,
    load_uploaded_assembly,
    generate_mrf_properties,
)
from ns_2d_cfd import solve_2d_navier_stokes_cfd
from blade_2d_xy_cfd import solve_2d_xy_blade_cfd
from blade_3d_xyz_cfd import solve_3d_blade_meshed_cfd


def run_all_verification_tests(solvers: dict) -> tuple:
    """
    Executes 17 automated physical conservation, circulation-direction, 1st-Law thermal,
    CAD-bridge, and edge-case stress tests across all solvers.
    """
    ParamsCls = solvers["ParamsCls"]
    build_mesh = solvers["build_mesh"]
    integrate_dae = solvers["integrate_dae"]
    compute_diag = solvers["compute_diag"]
    app_visc = solvers["app_visc"]
    run_pbe = solvers["run_pbe"]
    run_smol = solvers["run_smol"]
    solve_fd = solvers["solve_fd"]

    results = []

    def run_case(name: str, fn):
        t0 = time.perf_counter()
        try:
            ok, detail = fn()
            status = "PASS" if ok else "FAIL"
        except Exception as exc:
            status = "CRASH"
            detail = f"{type(exc).__name__}: {exc}"
        dt_ms = (time.perf_counter() - t0) * 1000.0
        results.append((name, status, detail, f"{dt_ms:.0f} ms"))

    def quick_dae(p, t_end=60.0):
        m = build_mesh(p)
        N = m["N_comp"]
        T0 = np.full(N, p.T_init)
        C0 = np.zeros(N)
        C0[m["idx_top_wall"]] = p.V_total / m["V"][m["idx_top_wall"]]
        y0 = np.concatenate([T0, [p.T_j_in], C0])
        sol = integrate_dae(y0, (0.0, t_end), np.linspace(0.0, t_end, 25), p, m, rtol=1e-5, atol=1e-7)
        d = compute_diag(sol.t, sol.y, p, m)
        return m, sol, d

    def quick_ns(p, m, sol, d, mode="Auto (Laminar / Turbulent RANS)", n_iter=60):
        t1_T = (sol.y[1 : m["N_comp"], -1] - 273.15).reshape((p.n_r, p.n_z))
        Tj_avg = float(np.mean(sol.y[m["N_comp"], :]) - 273.15)
        sc = {k: float(d[k]) for k in ["M_mag_Nm", "M_rs_Nm", "P_mag_W", "P_rs_W", "v_jet_mag", "v_jet_rs", "Re_mag", "Re_rs", "v_tip_mag", "v_tip_rs", "P_tot_W", "U_avg", "T_bulk_C"]}
        return solve_2d_navier_stokes_cfd(p, m, sc, app_visc, t1_T, float(sol.t[-1]), Tj_avg, flow_mode=mode, n_iter=max(n_iter, 150), tol=1e-6, U_zones_2d=d.get('U_zones_2d'))

    def test_mesh_volumes():
        errs = []
        for nr, nz, vol in [(2, 3, 0.005), (4, 6, 0.020), (8, 12, 0.200), (16, 24, 1.000)]:
            p = ParamsCls(n_r=nr, n_z=nz, V_total=vol, T_tank=max(0.22, (vol * 4 / np.pi) ** (1 / 3)))
            m = build_mesh(p)
            errs.append(abs(float(np.sum(m["V"])) - vol) / vol)
            assert m["V"][0] <= 0.15 * vol + 1e-12, "V0 exceeded 15% clamp"
        max_e = max(errs)
        return max_e < 1e-12, f"max rel vol err = {max_e:.2e} across 2×3..16×24 & 5 L"

    def test_stokes_mass():
        p = ParamsCls(n_r=6, n_z=9)
        m, sol, d = quick_dae(p, 40.0)
        ok = d["mass_balance_err"] < 1e-12 and d["tracer_mass_err_pct"] < 0.05
        return ok, f"max|ΣQin-ΣQout| = {d['mass_balance_err']:.2e} m³/s | tracer err = {d['tracer_mass_err_pct']:.4f}%"

    def test_zero_rpm():
        p = ParamsCls(n_r=4, n_z=6, N_mag_rpm=0.0, N_rs_rpm=0.0)
        m, sol, d = quick_dae(p, 40.0)
        ns = quick_ns(p, m, sol, d, n_iter=20)
        ok = (
            np.all(np.isfinite(sol.y))
            and np.all(np.isfinite(ns["T_C"]))
            and d["P_tot_W"] == 0.0
            and ns["H_v_ns_mm"] == 0.0
            and len(ns["res_hist"]) <= 2
        )
        return ok, f"P_tot=0 W, early-exit iters={len(ns['res_hist'])}, T_ns={np.mean(ns['T_C']):.2f} °C"

    def test_single_mixers():
        p_mag = ParamsCls(n_r=4, n_z=6, N_mag_rpm=400.0, N_rs_rpm=0.0)
        m1, s1, d1 = quick_dae(p_mag, 40.0)
        ns1 = quick_ns(p_mag, m1, s1, d1, n_iter=35)
        p_rs = ParamsCls(n_r=4, n_z=6, N_mag_rpm=0.0, N_rs_rpm=3000.0)
        m2, s2, d2 = quick_dae(p_rs, 40.0)
        ns2 = quick_ns(p_rs, m2, s2, d2, n_iter=35)
        ok = np.isfinite(d1["d_32_um"]) and np.isfinite(d2["d_32_um"]) and np.all(np.isfinite(ns1["v_mag"])) and np.all(np.isfinite(ns2["v_mag"]))
        return ok, f"Mag-only d32={d1['d_32_um']:.1f} μm | R-S-only d32={d2['d_32_um']:.1f} μm"

    def test_cavern_stall():
        p = ParamsCls(n_r=4, n_z=6, tau_y_ref=25.0, K_ref=2.5, N_mag_rpm=180.0, N_rs_rpm=1500.0)
        m, sol, d = quick_dae(p, 40.0)
        ok = sol.success and d["H_c_ratio"] < 0.85 and d["dead_zone_pct"] > 5.0
        return ok, f"H_c/H = {d['H_c_ratio']:.2f}, dead zone = {d['dead_zone_pct']:.1f}%"

    def test_second_law():
        p_cool = ParamsCls(n_r=4, n_z=6, T_init=313.15, T_j_in=283.15)
        _, _, d_c = quick_dae(p_cool, 30.0)
        p_heat = ParamsCls(n_r=4, n_z=6, T_init=283.15, T_j_in=323.15)
        _, _, d_h = quick_dae(p_heat, 30.0)
        ok = d_c["S_gen_W_K"] > 0.0 and d_h["S_gen_W_K"] > 0.0
        return ok, f"Cooling S_gen = {d_c['S_gen_W_K']:.3f} W/K | Heating S_gen = {d_h['S_gen_W_K']:.3f} W/K"

    def test_baffle_vortex():
        p0 = ParamsCls(n_r=4, n_z=6, n_baffles=0, N_mag_rpm=450.0, tau_y_ref=0.0, K_ref=0.01, n_flow=1.0)
        m0, s0, d0 = quick_dae(p0, 30.0)
        ns0 = quick_ns(p0, m0, s0, d0, n_iter=60)
        p4 = replace(p0, n_baffles=4)
        m4, s4, d4 = quick_dae(p4, 30.0)
        ns4 = quick_ns(p4, m4, s4, d4, n_iter=60)
        ok = (d4["H_v_mm"] < d0["H_v_mm"]) and (ns4["H_v_ns_mm"] < ns0["H_v_ns_mm"])
        return ok, f"NoZ Hv: {d0['H_v_mm']:.1f}→{d4['H_v_mm']:.1f} mm | NS Hv (4×6): {ns0['H_v_ns_mm']:.1f}→{ns4['H_v_ns_mm']:.1f} mm"

    def test_ns_min_grid():
        p = ParamsCls(n_r=2, n_z=3)
        m, sol, d = quick_dae(p, 30.0)
        ns = quick_ns(p, m, sol, d, n_iter=35)
        ok = ns["v_mag"].shape == (2, 3) and ns["T_C"].shape == (2, 3) and np.all(np.isfinite(ns["v_mag"]))
        return ok, f"shape={ns['v_mag'].shape}, residual={ns['res_hist'][-1]:.2e}"

    def test_ns_laminar_vs_turb():
        p = ParamsCls(n_r=5, n_z=7, tau_y_ref=0.0, K_ref=0.005, n_flow=1.0)
        m, sol, d = quick_dae(p, 40.0)
        ns_lam = quick_ns(p, m, sol, d, mode="Force Laminar (ν_t = 0)", n_iter=45)
        ns_trb = quick_ns(p, m, sol, d, mode="Force Turbulent (RANS Mixing-Length + Van Driest)", n_iter=45)
        ok = (
            float(np.max(ns_lam["nu_ratio"])) == 0.0
            and float(np.max(ns_trb["nu_ratio"])) > 1.0
            and ns_trb["power_err_pct"] < 1e-6
        )
        return ok, f"Lam max νt/ν={np.max(ns_lam['nu_ratio']):.1f} | Turb max νt/ν={np.max(ns_trb['nu_ratio']):.1f}× | 1st-Law err={ns_trb['power_err_pct']:.2e}%"

    def test_pbe_schemes():
        p = ParamsCls(n_r=4, n_z=6)
        m, sol, _ = quick_dae(p, 60.0)
        p_dict = dataclasses.asdict(p)
        r_fp = run_pbe(p_dict, sol.t, sol.y, 80.0, 1.6, 20, 0.04, 0.35, 0.02, 2.0e9, "Fixed-Pivot (Kumar-Ramkrishna / pbepack)", True)
        r_tv = run_pbe(p_dict, sol.t, sol.y, 80.0, 1.6, 20, 0.04, 0.35, 0.02, 2.0e9, "High-Res Koren TVD (PBM_Schemes)", True)
        fs1, fs2 = r_fp["final_stats"], r_tv["final_stats"]
        mono = (fs1["Dv10"] <= fs1["Dv50"] <= fs1["Dv90"]) and (fs2["Dv10"] <= fs2["Dv50"] <= fs2["Dv90"])
        ok = mono and r_fp["vol_err_pct"] < 0.05 and r_tv["vol_err_pct"] < 0.25
        return ok, f"FP drift={r_fp['vol_err_pct']:.4f}% (Dv50={fs1['Dv50']:.1f}μm) | TVD drift={r_tv['vol_err_pct']:.4f}% (Dv50={fs2['Dv50']:.1f}μm)"

    def test_smoluchowski():
        sm = run_smol()
        ok = sm["M1_err_pct"] < 1e-3 and sm["N_err_pct"] < 1.5
        return ok, f"M1 drift = {sm['M1_err_pct']:.6f}% | N(t) max err = {sm['N_err_pct']:.3f}%"

    def test_fd_thermal():
        p0 = ParamsCls(n_r=4, n_z=6, N_mag_rpm=0.0, N_rs_rpm=0.0)
        _, _, d0 = quick_dae(p0, 20.0)
        _, _, T0_fd, _, _ = solve_fd(p0, d0, nr=12, nz=16)
        TjC = p0.T_j_in - 273.15
        err0 = float(np.max(np.abs(T0_fd - TjC)))
        p1 = ParamsCls(n_r=4, n_z=6)
        _, _, d1 = quick_dae(p1, 20.0)
        _, _, T1_fd, _, _ = solve_fd(p1, d1, nr=12, nz=16)
        ok = err0 < 1e-6 and float(np.min(T1_fd)) >= TjC - 1e-4 and float(np.max(T1_fd)) > TjC
        return ok, f"0-RPM equil err = {err0:.1e} °C | Active range = [{np.min(T1_fd):.2f}, {np.max(T1_fd):.2f}] °C"

    def test_ns_circulation_direction():
        p = ParamsCls(n_r=6, n_z=8, tau_y_ref=0.5, K_ref=0.10, n_flow=0.85, N_mag_rpm=350.0, N_rs_rpm=2500.0)
        m, sol, d = quick_dae(p, 40.0)
        ns = quick_ns(p, m, sol, d, n_iter=70)
        uz_axis = float(np.mean(ns["uz"][0, :]))
        uz_wall = float(np.mean(ns["uz"][-1, :]))
        ok = uz_axis < 0.0 and uz_wall > 0.0
        return ok, f"uz(axis)={uz_axis:+.4f} m/s (down) | uz(wall)={uz_wall:+.4f} m/s (up)"

    def test_ns_vs_noz_thermal_1st_law():
        p = ParamsCls(n_r=5, n_z=7, tau_y_ref=1.5, K_ref=0.35, N_mag_rpm=350.0, N_rs_rpm=3000.0)
        m, sol, d = quick_dae(p, 90.0)
        ns = quick_ns(p, m, sol, d, n_iter=60)
        wb = ns["w_bulk"]
        t1_T = (sol.y[1 : m["N_comp"], -1] - 273.15).reshape((p.n_r, p.n_z))
        T_noz = float(np.sum(wb * t1_T))
        T_ns = float(np.sum(wb * ns["T_C"]))
        dT = abs(T_ns - T_noz)
        ok = dT < 1.5
        return ok, f"NoZ T_avg={T_noz:.2f} °C vs NS FV T_avg={T_ns:.2f} °C (|ΔT|={dT:.2f} °C)"

    def test_cad_presets_and_openfoam_nu0():
        specs = [
            ("Vessel_1_100L_ZG3_HS5", 100.7, 0.535, 0.48367, "din28011_torispherical", "Metenova Zero-g ZG3", "Metenova HS5", -0.150, 0.160, 16.0, 17.0),
            ("Vessel_2_300L_ZG5_UTE115", 291.9, 0.745, 0.71936, "din28011_torispherical", "Metenova Zero-g ZG5", "IKA UTE TP115/2", -0.140, 0.210, 11.0, 16.0),
        ]
        max_vol_err = 0.0
        for asm_id, v_L, T_m, H_m, btype, mp_n, hp_n, m_off, h_off, m_tilt, h_tilt in specs:
            mp, hp = get_mag_preset(mp_n), get_hs_preset(hp_n)
            cad_p = BottomMixerVesselParams(
                T=T_m, H=H_m, bottom_type=btype, cad_assembly_id=asm_id,
                mag_model_name=mp_n, mag_radial_offset=m_off, mag_tilt_deg=m_tilt,
                mag_D=mp["mag_D_mm"] / 1000.0, mag_h_head=mp["mag_h_head_mm"] / 1000.0,
                mag_d_hub=mp["mag_d_hub_mm"] / 1000.0, mag_base_d=mp["mag_base_d_mm"] / 1000.0,
                mag_base_h=mp["mag_base_h_mm"] / 1000.0, mag_clearance=mp["mag_clearance_mm"] / 1000.0,
                mag_rpm=mp["default_rpm"],
                hs_model_name=hp_n, hs_radial_offset=h_off, hs_tilt_deg=h_tilt,
                hs_d_rotor=hp["hs_d_rotor_mm"] / 1000.0, hs_h_rotor=hp["hs_h_rotor_mm"] / 1000.0,
                hs_gap=hp["hs_gap_mm"] / 1000.0, hs_stator_thick=hp["hs_stator_thick_mm"] / 1000.0,
                hs_n_rotor_blades=hp["hs_n_rotor_blades"], hs_n_stator_slots=hp["hs_n_stator_slots"],
                hs_clearance=hp["hs_clearance_mm"] / 1000.0, hs_base_d=hp["hs_base_d_mm"] / 1000.0,
                hs_base_h=hp["hs_base_h_mm"] / 1000.0, hs_rpm=hp["default_rpm"],
            )
            cad_p.validate()
            kw = cad_to_cfd_kwargs(cad_p, target_cls=ParamsCls)
            assert kw["V_total"] > 0 and kw["D_mag"] > 0 and kw["D_rs"] > 0 and abs(kw["delta_gap"] - 0.001) < 1e-9
            max_vol_err = max(max_vol_err, abs(cad_p.liquid_volume_m3() * 1000.0 - v_L) / v_L * 100.0)
            assert has_uploaded_stl_assets(asm_id), f"Missing STL assets for {asm_id}"
            stl_res = load_uploaded_assembly(asm_id, cad_p)
            mrf_txt = generate_mrf_properties(stl_res.metadata)
            assert "MRFZone_mag" in mrf_txt and "MRFZone_hs" in mrf_txt and "0.961262" in mrf_txt

        # Verify OpenFOAM nu0 does not clip viscous Newtonian fluids (tau_y = 0, K = 2.0)
        p_visc = ParamsCls(tau_y_ref=0.0, K_ref=2.0, n_flow=1.0, rho=1000.0)
        tp_txt = generate_transport_properties(p_visc)
        nu0_val = float([ln for ln in tp_txt.splitlines() if "nu0" in ln and "[" in ln][0].split("]")[1].split(";")[0])
        ok = max_vol_err < 0.5 and nu0_val > (p_visc.K_ref / p_visc.rho)
        return ok, f"100 L (ZG3+HS5) & 300 L (ZG5+UTE115) STLs + tilted MRF valid (vol err={max_vol_err:.2f}%) | nu0={nu0_val:.4f}"

    def test_blade_2d_xy_ibm():
        cad_p = BottomMixerVesselParams()
        p_xy = ParamsCls(n_r=4, n_z=6)
        r_full = solve_2d_xy_blade_cfd(
            cad_p, p_xy, app_visc, 25.0, grid_n=80, n_steps=45,
            rotation_mode="Transient Rotating Blades (Moving IBM)",
            domain_mode="Full Vessel (Dual Off-Center Mixers)",
        )
        r_zoom = solve_2d_xy_blade_cfd(
            cad_p, p_xy, app_visc, 25.0, grid_n=128, n_steps=40,
            rotation_mode="Transient Rotating Blades (Moving IBM)",
            domain_mode="Zoom: High-Shear Rotor-Stator Head",
        )
        ok = (
            r_full["max_div"] < 1e-10
            and r_zoom["max_div"] < 1e-10
            and r_full["noslip_err_pct"] < 3.0
            and r_full["M_mag_per_m"] > 0.0
            and r_zoom["M_hs_per_m"] > 0.0
            and r_zoom["gap_cells"] >= 0.8
        )
        return ok, (
            f"Full div={r_full['max_div']:.1e}, noslip={r_full['noslip_err_pct']:.2f}% | "
            f"Zoom HS dx={r_zoom['dx_mm']:.2f}mm ({r_zoom['gap_cells']:.1f} gap cells), max γ̇={r_zoom['gamma_max_fluid']:.0f} s⁻¹"
        )

    def test_blade_3d_xyz_first_principles():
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
        p_visc = ParamsCls(tau_y_ref=0.0, K_ref=5.0, n_flow=0.38, T_init=323.15, T_j_in=328.15)
        r3 = solve_3d_blade_meshed_cfd(cad100, p_visc, app_visc, grid_n=36, n_steps=45, t_end_s=120.0)
        ok = (
            r3["use_exact_stl"] is True
            and r3["max_div"] < 1e-10
            and r3["Hv_3d_mm"] < 15.0
            and r3["v_surf_avg"] < 0.05
            and r3["P_mag_3d_W"] > 0.0
            and r3["P_hs_3d_W"] > 0.0
        )
        return ok, f"3D STL div={r3['max_div']:.1e} | v_surf={r3['v_surf_avg']*1000:.1f} mm/s | Hv={r3['Hv_3d_mm']:.2f} mm | P=({r3['P_mag_3d_W']:.1f}, {r3['P_hs_3d_W']:.0f}) W"

    for label, fn in [
        ("1. Mesh Volume Conservation & 5 L V0 Clamp", test_mesh_volumes),
        ("2. Stokes Streamfunction Mass & Tracer Conservation", test_stokes_mass),
        ("3. Degenerate Zero-RPM Edge Case (Both Mixers Off)", test_zero_rpm),
        ("4. Single-Mixer Edge Cases (Mag-Only & R-S-Only)", test_single_mixers),
        ("5. Extreme Yield-Stress Cavern Stall (τ_y = 25 Pa)", test_cavern_stall),
        ("6. Second Law Positivity (Cooling & Heating Modes)", test_second_law),
        ("7. Baffle Vortex Suppression (0 vs 4 Baffles on Coarse Mesh)", test_baffle_vortex),
        ("8. 2D NS Minimum Grid (2×3) & Array Shapes", test_ns_min_grid),
        ("9. 2D NS Laminar/Turbulent Closure & 1st-Law Power", test_ns_laminar_vs_turb),
        ("10. PBE Conservation & Monotonicity (Fixed-Pivot & TVD)", test_pbe_schemes),
        ("11. Analytical Smoluchowski Aggregation (pbepack)", test_smoluchowski),
        ("12. 2D Sparse FD Thermal Equilibrium & Bounds", test_fd_thermal),
        ("13. 2D NS Circulation Direction (Down Axis / Up Wall)", test_ns_circulation_direction),
        ("14. 2D NS FV vs NoZ 1st-Law Bulk Thermal Agreement", test_ns_vs_noz_thermal_1st_law),
        ("15. 100 L (ZG3+HS5) & 300 L (ZG5+UTE115) STLs, Tilted MRF & nu0", test_cad_presets_and_openfoam_nu0),
        ("16. 2D x-y Blade-Resolved IBM CFD (div, No-Slip, Torque & Gap)", test_blade_2d_xy_ibm),
        ("17. 3D Blade-Meshed STL CFD (No OpenFOAM: Mass, Momentum, Energy)", test_blade_3d_xyz_first_principles),
    ]:
        run_case(label, fn)

    n_pass = sum(1 for r in results if r[1] == "PASS")
    return results, n_pass, len(results)


def render_verification_tab(solvers: dict, show_df_fn):
    """Renders Tab 9: One-Click Automated Bug, Edge-Case & Physics Verification Suite."""
    st.subheader("Automated Bug Audit, Edge-Case Stress Tests & Physics Verification (17 Tests)")
    st.caption(
        "Runs live end-to-end tests across CAD presets, OpenFOAM dictionaries, DAE hydrodynamics, "
        "2D Navier–Stokes (Laminar & Turbulent, circulation direction, FV energy), PBE, and 2D FD thermal balance."
    )

    if st.button("Run Full 17-Test Automated Bug & Physics Suite", type="primary"):
        with st.spinner("Executing 17 automated numerical, conservation & CAD-CFD tests..."):
            rows, n_pass, n_tot = run_all_verification_tests(solvers)

        if n_pass == n_tot:
            st.success(f"ALL {n_pass} / {n_tot} TESTS PASSED — All implemented checks passed; this does not establish experimental CFD validation.")
        else:
            st.error(f"{n_pass} / {n_tot} tests passed — inspect failed or crashed rows below.")

        df = pd.DataFrame(rows, columns=["Test Case", "Status", "Measured Verification Detail", "Runtime"])
        show_df_fn(df)
    else:
        st.info("Click the button above to execute all 17 runtime tests on this environment (~4–8 seconds).")
