import numpy as np
import pandas as pd
import streamlit as st


def _fmt_num(val: float, fmt: str = "{:.3f}", fallback: str = "N/A") -> str:
    if val is None or not np.isfinite(val):
        return fallback
    return fmt.format(val)


def _compute_live_discrepancy(m: dict, d: dict, ns: dict, t1_T: np.ndarray) -> dict:
    """
    Computes scalar and 2D field-level quantitative discrepancies between
    Tab 2 (Network-of-Zones DAE) and Tab 7 (2D Axisymmetric Navier-Stokes / RANS).
    """
    Nr, Nz = m["Nr"], m["Nz"]
    wb = ns["w_bulk"]

    t1_v = d["v_mag_2d"]
    t1_g = d["gamma_zones"][1:].reshape((Nr, Nz))
    t1_eps_log = np.log10(np.maximum(d["eps_zones"][1:].reshape((Nr, Nz)), 1e-6))

    ns_v = ns["v_mag"]
    ns_T = ns["T_C"]
    ns_g = ns["gamma_dissipation_equivalent"]
    ns_eps_log = np.log10(np.maximum(ns["eps"], 1e-6))

    def rel_pct(v_t1: float, v_ns: float, floor: float = 1e-6) -> float:
        denom = max(abs(v_t1), abs(v_ns))
        if denom < floor:
            return 0.0
        return abs(v_ns - v_t1) / denom * 100.0

    def status_pct(pct: float) -> str:
        if pct <= 15.0:
            return "✅ Aligned"
        if pct <= 35.0:
            return "⚠️ Moderate"
        return "🔶 Divergent"

    def field_metrics(f1: np.ndarray, f2: np.ndarray):
        rel_l2 = float(np.linalg.norm(f2 - f1) / max(np.linalg.norm(f2), np.linalg.norm(f1), 1e-6)) * 100.0
        corr = (
            float(np.corrcoef(f1.ravel(), f2.ravel())[0, 1])
            if (np.std(f1) > 1e-9 and np.std(f2) > 1e-9)
            else np.nan
        )
        return rel_l2, corr

    # --- Scalar Comparisons ---
    v_avg_t1, v_avg_ns = float(np.sum(wb * t1_v)), float(np.sum(wb * ns_v))
    v_max_t1, v_max_ns = float(np.max(t1_v)), float(np.max(ns_v))
    vth_t1, vth_ns = float(d.get("v_theta_peak", d["v_theta"])), float(np.max(np.abs(ns["v_theta"])))
    T_avg_t1, T_avg_ns = float(np.sum(wb * t1_T)), float(np.sum(wb * ns_T))
    T_max_t1, T_max_ns = float(np.max(t1_T)), float(np.max(ns_T))
    g_avg_t1, g_avg_ns = float(np.sum(wb * t1_g)), float(np.sum(wb * ns_g))
    dz_t1, dz_ns = float(d.get("dead_zone_low_total_pct", d["dead_zone_pct"])), float(ns.get("dead_zone_low_total_pct", ns["dead_zone_pct"]))
    hv_t1, hv_ns = float(d["H_v_mm"]), float(ns["H_v_ns_mm"])

    p_vavg = rel_pct(v_avg_t1, v_avg_ns, 1e-4)
    p_vmax = rel_pct(v_max_t1, v_max_ns, 1e-4)
    p_vth = rel_pct(vth_t1, vth_ns, 1e-4)
    dT_avg = T_avg_ns - T_avg_t1
    dT_max = T_max_ns - T_max_t1
    p_Tavg_K = abs(dT_avg) / max(T_avg_t1 + 273.15, 250.0) * 100.0
    p_Tmax_K = abs(dT_max) / max(T_max_t1 + 273.15, 250.0) * 100.0
    p_gavg = rel_pct(g_avg_t1, g_avg_ns, 1e-2)
    ddz_pp = dz_ns - dz_t1
    p_hv = rel_pct(hv_t1, hv_ns, 0.5)

    def status_temp(dt_c: float) -> str:
        ad = abs(dt_c)
        return "✅ Aligned" if ad <= 1.0 else ("⚠️ Moderate" if ad <= 3.0 else "🔶 Divergent")

    def status_pp(dpp: float) -> str:
        ad = abs(dpp)
        return "✅ Aligned" if ad <= 5.0 else ("⚠️ Moderate" if ad <= 15.0 else "🔶 Divergent")

    scalar_rows = [
        (
            "Volume-Avg Bulk Velocity [m/s]",
            f"{v_avg_t1:.3f}",
            f"{v_avg_ns:.3f}",
            f"{v_avg_ns - v_avg_t1:+.3f}",
            f"{p_vavg:.1f}%",
            status_pct(p_vavg),
            "Tab 7 resolves wall drag & secondary eddies" if p_vavg > 15 else "Strong bulk momentum agreement",
        ),
        (
            "Peak Bulk Velocity [m/s]",
            f"{v_max_t1:.3f}",
            f"{v_max_ns:.3f}",
            f"{v_max_ns - v_max_t1:+.3f}",
            f"{p_vmax:.1f}%",
            status_pct(p_vmax),
            "NS jet peaking vs smooth Stokes profile" if p_vmax > 15 else "Discharge speeds match well",
        ),
        (
            "Peak Swirl Velocity v_θ [m/s]",
            f"{vth_t1:.3f}",
            f"{vth_ns:.3f}",
            f"{vth_ns - vth_t1:+.3f}",
            f"{p_vth:.1f}%",
            status_pct(p_vth),
            "2D axial/wall swirl decay vs 1D torque balance" if p_vth > 15 else "Swirl torque balance consistent",
        ),
        (
            "Bulk Avg Temp at t_end [°C]",
            f"{T_avg_t1:.2f}",
            f"{T_avg_ns:.2f}",
            f"{dT_avg:+.2f} °C",
            f"{p_Tavg_K:.2f}% (K)",
            status_temp(dT_avg),
            "Two-way μ(T)/jacket DAE vs fixed-power NS energy" if abs(dT_avg) > 1.0 else "1st Law energy balance aligned",
        ),
        (
            "Max Bulk Temp at t_end [°C]",
            f"{T_max_t1:.2f}",
            f"{T_max_ns:.2f}",
            f"{dT_max:+.2f} °C",
            f"{p_Tmax_K:.2f}% (K)",
            status_temp(dT_max),
            "Advective hot-spot spreading vs compartment average" if abs(dT_max) > 1.0 else "Peak bulk temperatures match",
        ),
        (
            "Volume-Avg Bulk Shear Rate [1/s]",
            f"{g_avg_t1:.1f}",
            f"{g_avg_ns:.1f}",
            f"{g_avg_ns - g_avg_t1:+.1f}",
            f"{p_gavg:.1f}%",
            status_pct(p_gavg),
            "Both models use implicit dissipation-equivalent shear √(ε/ν)",
        ),
        (
            "Dead Zone Volume [%]",
            f"{dz_t1:.1f}%",
            f"{dz_ns:.1f}%",
            f"{ddz_pp:+.1f} pp",
            f"{rel_pct(dz_t1, dz_ns, 0.5):.1f}%",
            status_pp(ddz_pp),
            "NS no-slip corner stagnation vs Elson-Solomon cavern" if abs(ddz_pp) > 5.0 else "Stagnation risk consistent",
        ),
        (
            "Free-Surface Vortex H_v [mm]",
            f"{hv_t1:.1f}",
            f"{hv_ns:.1f}",
            f"{hv_ns - hv_t1:+.1f} mm",
            f"{p_hv:.1f}%",
            status_pct(p_hv),
            "Tab 2 Rankine conservative bound vs NS surface swirl" if p_hv > 15 else "Vortex depth predictions agree",
        ),
    ]

    # --- 2D Field-Level Comparison ---
    l2_v, r_v = field_metrics(t1_v, ns_v)
    l2_T, r_T = field_metrics(t1_T, ns_T)
    l2_g, r_g = field_metrics(t1_g, ns_g)
    l2_e, r_e = field_metrics(t1_eps_log, ns_eps_log)

    field_rows = [
        ("Velocity Magnitude (2D Field)", f"{l2_v:.1f}%", _fmt_num(r_v, "{:.2f}"), status_pct(l2_v)),
        ("Temperature at t_end (2D Field)", f"{l2_T:.2f}%", _fmt_num(r_T, "{:.2f}"), "✅ Aligned" if l2_T <= 5.0 else ("⚠️ Moderate" if l2_T <= 15.0 else "🔶 Divergent")),
        ("Bulk Shear Rate (2D Field)", f"{l2_g:.1f}%", _fmt_num(r_g, "{:.2f}"), status_pct(l2_g)),
        ("Log10 Energy Dissipation (2D Field)", f"{l2_e:.1f}%", _fmt_num(r_e, "{:.2f}"), status_pct(l2_e)),
    ]

    return {
        "scalar_rows": scalar_rows,
        "field_rows": field_rows,
        "l2_v": l2_v,
        "r_v": r_v,
        "dT_avg": dT_avg,
        "ddz_pp": ddz_pp,
        "p_hv": p_hv,
        "hv_diff": hv_ns - hv_t1,
        "p_vavg": p_vavg,
    }


def _build_markdown_spec(p, m: dict, d: dict, t_end_s: float, live_cmp: dict = None, ns: dict = None) -> str:
    """Builds an exportable Markdown/LaTeX technical basis document populated with live values."""
    lines = [
        "# GMP Dual Bottom-Mount Mixer Simulator — Mathematical Basis, Discrepancies & Assumptions",
        "",
        "## 1. Active Run Summary",
        f"- **Mesh:** {m['N_comp']} compartments ({m['Nr']} radial × {m['Nz']} axial + Z0 shear gap)",
        f"- **Vessel:** V = {p.V_total*1000:.1f} L, T = {p.T_tank:.3f} m, H_liq = {d['H_liq']:.3f} m, Baffles = {p.n_baffles}",
        f"- **Mixers:** Magnetic = {p.N_mag_rpm:.0f} RPM (D = {p.D_mag:.3f} m) | Rotor-Stator = {p.N_rs_rpm:.0f} RPM (D = {p.D_rs:.3f} m, gap = {p.delta_gap*1000:.2f} mm)",
        f"- **Rheology:** tau_y = {p.tau_y_ref:.2f} Pa, K = {p.K_ref:.3f} Pa·s^n, n = {p.n_flow:.2f}, E_a = {p.E_a/1000:.1f} kJ/mol",
        f"- **Horizon:** t_end = {t_end_s:.0f} s | T_init = {p.T_init-273.15:.1f} °C | T_j,in = {p.T_j_in-273.15:.1f} °C",
        "",
        "## 2. Core Governing Equations",
        "1. **Herschel-Bulkley-Arrhenius + Papanastasiou Viscosity:**",
        "   `mu(gamma_dot, T) = [tau_y(T)*(1 - exp(-m_reg*gamma_dot)) + K(T)*gamma_dot^n] / gamma_dot`",
        "2. **Reynolds-Blended Power & Pumping:**",
        "   `Np(Re) = ((C_L/Re)^1.5 + Np_turb^1.5)^(1/1.5)`, `Nq(Re) = Nq_turb * Re / (Re + 45)`",
        "3. **Discrete Stokes Streamfunction (Exact Divergence-Free Flow):**",
        "   `psi(r,z) = -Q_mag * sin(pi*(r/R)^2) * sin(pi*z/H) * f_cav(z)`",
        "4. **Coupled Compartment DAE (Temperature, Jacket, Tracer):**",
        "   `dT_i/dt = (sum_j Q_{ji} T_j - Q_out,i T_i)/V_i + (P_i - U_i A_i (T_i - T_j))/(rho cp V_i)`",
        "5. **Second Law Entropy Generation:**",
        "   `S_gen = sum_i (P_i / T_i) + sum_i Q_wall,i * (1/T_j - 1/T_i) >= 0`",
        "6. **2D Axisymmetric Navier-Stokes (psi-omega-v_theta) + RANS:**",
        "   `nu_eff = nu_HB(gamma_dot, T) + f_turb(Re) * (C_smag * min(0.41*d_wall, 0.085*T))^2 * gamma_dot`",
        "7. **Population Balance Equation (Fixed-Pivot & Koren TVD):**",
        "   `d(phi_{z,k})/dt = Transport + Breakup(tau_turb + tau_shear vs 4*sigma/d) + Coalescence(Coulaloglou-Tavlarides * alpha_DLVO)`",
        "",
        "## 3. Live Verification Outputs (Tab 2 NoZ DAE)",
        f"- **Total Shaft Power:** {d['P_tot_W']:.1f} W (Mag = {d['P_mag_W']:.1f} W, R-S = {d['P_rs_W']:.1f} W)",
        f"- **95% Blend Time (t_95):** {_fmt_num(d['t_95_s'], '{:.2f} s', f'> {t_end_s:.0f} s')}",
        f"- **Shear-Gap Single-Pass Spike (dT_pass):** +{d['dT_pass_rs_C']:.2f} °C",
        f"- **Rankine Vortex Depth (H_v):** {d['H_v_mm']:.1f} mm ({d['air_entrainment']})",
        f"- **Dead Zone Volume / Cavern Ratio:** {d['dead_zone_pct']:.1f}% / H_c/H = {d['H_c_ratio']:.2f}",
        f"- **Cavitation Margin / 2nd Law S_gen:** {d['cavitation_margin_kPa']:.1f} kPa / {d['S_gen_W_K']:.4f} W/K",
        f"- **Mass Balance Residual:** {d['mass_balance_err']:.2e} m^3/s",
    ]

    if live_cmp is not None and ns is not None:
        lines.extend([
            "",
            f"## 4. Live Quantitative Comparison: Tab 2 (NoZ) vs Tab 7 (2D Navier-Stokes — {ns['active_regime']})",
            "| Metric | Tab 2 (NoZ) | Tab 7 (2D NS) | Diff (NS - Tab 2) | % Diff | Status |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for row in live_cmp["scalar_rows"]:
            lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} |")

    lines.extend([
        "",
        "## 5. Model Selection & Accuracy Guidance",
        "- **Tab 2 (NoZ DAE):** Authoritative for 1st/2nd Law thermodynamics, two-way thermo-rheology, dynamic jacket cooling, Z0 shear-gap spike (dT_pass), cavitation margin, Kolmogorov scale (eta_0), and blend time (t_95).",
        "- **Tab 7 (2D Navier-Stokes / RANS):** Authoritative for bulk momentum conservation, no-slip wall boundary layers, secondary centrifugal eddies, corner dead zones, laminar-vs-turbulent transition, and swirl decay.",
        "- **Tab 6 (Sparse FD / PINN):** Steady-state (t -> inf) effective-conduction ceiling, not finite-time batch temperature.",
        "- **Tab 5 (PBE) vs Tab 3 (Hinze/Taylor):** Tab 3 gives the infinite-pass physical limit; Tab 5 gives finite-time Dv10/Dv50/Dv90 with pass count and coalescence.",
        "",
        "## 6. Key Engineering Assumptions",
        "- Axisymmetric 2D cylindrical flow field (off-center magnetic mounting & baffles represented via azimuthally averaged drag).",
        "- Incompressible continuous phase (constant rho, cp, k_therm); one-way multiphase coupling.",
        "- Well-mixed jacket holdup (uniform T_j(t)).",
        "- Power and pumping numbers (Np_turb, Nq_turb) require OEM curve or water-trial VFD calibration for <10% plant accuracy.",
    ])
    return "\n".join(lines)


def render_documentation_tab(
    p,
    m: dict,
    d: dict,
    t_end_s: float,
    show_df_fn,
    ns: dict = None,
    t1_T: np.ndarray = None,
    ns_mode: str = None,
):
    """Renders Tab 8: Constants, Formulas, Solving Steps, Live Tab 2 vs Tab 7 % Diagnostics & Assumptions."""
    st.subheader("Complete Mathematical Basis, Constants, Result Reconciliation & Assumptions")
    st.caption(
        "Full white-box audit of every physical constant, governing PDE/ODE, solving pipeline, "
        "live quantitative % discrepancy between Tab 2 and Tab 7, and engineering assumptions."
    )

    has_live_ns = ns is not None and t1_T is not None and t1_T.shape == ns["T_C"].shape
    live_cmp = _compute_live_discrepancy(m, d, ns, t1_T) if has_live_ns else None

    st.download_button(
        label="Download Technical Basis & Live Discrepancy Report (.md)",
        data=_build_markdown_spec(p, m, d, t_end_s, live_cmp=live_cmp, ns=ns),
        file_name=f"gmp_mixer_math_basis_{int(p.V_total*1000)}L.md",
        mime="text/markdown",
    )

    # ==========================================================================
    # SECTION 1: CONSTANTS REGISTRY
    # ==========================================================================
    with st.expander("1. Complete Registry of Constants (Universal, Equipment & Empirical)", expanded=False):
        c_col1, c_col2 = st.columns(2)

        with c_col1:
            st.markdown("#### A. Universal & Thermophysical Constants")
            univ_df = pd.DataFrame([
                ("Universal Gas Constant", "R_gas", "8.3144626", "J/(mol·K)", "Arrhenius viscosity law"),
                ("Gravitational Acceleration", "g", "9.81", "m/s²", "Hydrostatic head, Fr, vortex, N_js"),
                ("Boltzmann Constant", "k_B", "1.380649e-23", "J/K", "DLVO barrier & shear energy"),
                ("Elementary Charge", "e", "1.6021766e-19", "C", "Inverse Debye length κ"),
                ("Avogadro Number", "N_A", "6.02214076e23", "1/mol", "Ionic strength conversion"),
                ("Vacuum Permittivity", "ε_0", "8.8541878e-12", "F/m", "DLVO electrostatic repulsion"),
                ("Aqueous Dielectric Const", "ε_r", "78.4", "—", "Water-basis continuous phase"),
                ("Antoine Constants (Water)", "A / B / C", f"{p.ant_A} / {p.ant_B} / {p.ant_C}", "mmHg, °C", "Vapor pressure P_vap(T)"),
                ("Fluid Thermal Conductivity", "k_therm", f"{p.k_therm:.2f}", "W/(m·K)", "Nusselt, Prandtl, 2D Energy"),
                ("SS316L Wall Conductivity", "k_wall", f"{p.k_wall:.1f}", "W/(m·K)", "Vessel wall conduction"),
                ("GMP Wall Roughness", "R_a", f"{p.wall_roughness_m*1e6:.2f}", "μm", "Electropolished SS316L friction"),
                ("Fouling Resistance", "R_foul", f"{p.R_foul:.1e}", "m²·K/W", "Overall U_zones resistance"),
                ("Jacket Coolant (ρ_j / c_pj)", "ρ_j / c_p,j", f"{p.rho_j:.0f} / {p.cp_j:.0f}", "kg/m³, J/(kg·K)", "Jacket holdup energy balance"),
            ], columns=["Constant", "Symbol", "Value", "Units", "Used In"])
            show_df_fn(univ_df, container=c_col1)

        with c_col2:
            st.markdown("#### B. Equipment & Semi-Empirical Model Constants")
            emp_df = pd.DataFrame([
                ("Mag Mixer Power / Lam", "Np_mag / C_L", f"{p.Np_mag_turb:.2f} / {p.C_L_mag:.1f}", "—", "Churchill-blended power curve"),
                ("Mag Pumping / Shear", "Nq_mag / k_s", f"{p.Nq_mag_turb:.2f} / {p.k_s_mag:.1f}", "—", "Primary flow & Metzner-Otto"),
                ("R-S Power / Lam", "Np_rs / C_L", f"{p.Np_rs_turb:.2f} / {p.C_L_rs:.1f}", "—", "Rotor-stator shaft power"),
                ("R-S Pumping / Gap Frac", "Nq_rs / φ_gap", f"{p.Nq_rs_turb:.2f} / {p.phi_rs_gap:.2f}", "—", "Screen flow & Z0 dissipation"),
                ("R-S Suction Loss / Open", "K_suc / f_open", f"{p.K_suction_loss:.1f} / {p.stator_open_frac:.2f}", "—", "Cavitation & stator slot jet"),
                ("Papanastasiou Reg.", "m_reg / T_ref", f"{p.m_reg:.0f} s / {p.T_ref:.2f} K", "s, K", "Yield-stress regularization"),
                ("Elson-Solomon Cavern", "C_cav / H_c/D_c", "1.36 / 0.45", "—", "Non-Newtonian cavern dome"),
                ("Baffle / Offset Drag", "C_D,b / C_off", f"1.8 / {0.008*(p.off_center_ratio/0.15):.4f}", "—", "Swirl velocity v_θ balance"),
                ("Wall Nusselt Prefactor", "C_Nu / a / b", "0.54 / 0.67 / 0.33", "—", "Internal wall h_in (Sieder-Tate 0.14)"),
                ("Hinze / Sauter Factors", "C_H / d32/dmax", "0.725 / 0.55", "—", "Inertial droplet size limit"),
                ("Zwietering / Sherwood", "S / C_Sh", f"{p.S_zwietering:.1f} / 0.52", "—", "Off-bottom N_js & k_sl"),
                ("RANS Mixing Length", "κ / C_s / Pr_t", "0.41 / 0.20 / 0.85", "—", "Tab 7 turbulent ν_t & k_eff"),
                ("Dead-Zone Threshold", "v_crit", f"{p.v_dead_crit:.2f}", "m/s", "Low-velocity stagnation flag"),
            ], columns=["Constant", "Symbol", "Value", "Units", "Used In"])
            show_df_fn(emp_df, container=c_col2)

    # ==========================================================================
    # SECTION 2: GOVERNING FORMULAS & EQUATIONS
    # ==========================================================================
    with st.expander("2. Governing Formulas & Mathematical Equations (All Modules)", expanded=False):
        st.markdown("### 2.1 Vessel Geometry & Axisymmetric Compartment Mesh")
        st.markdown(
            "When `CalebBell/fluids` is installed, liquid height $H_{liq}$ and wetted dish/cylinder areas are solved "
            "exactly on an ASME torispherical head; otherwise $H_{liq} = V_{total} / (\pi R^2)$ and $A_{dish} = 1.15\,\pi R^2$."
        )
        st.latex(r"N_{comp} = N_r \cdot N_z + 1, \qquad V_0 = \min\!\left(\max\!\left(4\pi D_{rs}\delta_{gap}h_{stator},\;10^{-4}\right),\;0.15\,V_{total}\right)")
        st.latex(r"V_{i,j} = \pi\!\left(r_{i+1}^2 - r_i^2\right)\Delta z \cdot \frac{V_{total} - V_0}{\sum_{i,j} \pi(r_{i+1}^2 - r_i^2)\Delta z}, \qquad \Delta r = \frac{R}{N_r},\; \Delta z = \frac{H_{liq}}{N_z}")

        st.markdown("### 2.2 Non-Newtonian Rheology (Herschel–Bulkley–Arrhenius + Papanastasiou)")
        st.latex(r"\alpha_T(T) = \exp\!\left[\frac{E_a}{R_{gas}}\left(\frac{1}{T} - \frac{1}{T_{ref}}\right)\right]")
        st.latex(r"\mu(\dot{\gamma}, T) = \frac{\tau_{y,ref}\,\alpha_T(T)\left(1 - e^{-m_{reg}\dot{\gamma}}\right) + K_{ref}\,\alpha_T(T)\,\dot{\gamma}^{\,n}}{\dot{\gamma}}")

        st.markdown("### 2.3 Impeller & Rotor-Stator Hydrodynamics + Energy Partitioning")
        st.latex(r"Re_m = \frac{\rho N_m D_m^2}{\mu_m}, \qquad N_p(Re) = \left[\left(\frac{C_L}{Re}\right)^{1.5} + N_{p,turb}^{1.5}\right]^{1/1.5}, \qquad N_q(Re) = N_{q,turb}\frac{Re}{Re + 45}")
        st.latex(r"P_m = N_p\,\rho N_m^3 D_m^5, \qquad Q_m = N_q N_m D_m^3, \qquad M_m = \frac{P_m}{2\pi N_m}")
        st.latex(r"\dot{\gamma}_{rs} = \frac{\pi N_{rs} D_{rs}}{\delta_{gap}}, \qquad \dot{\gamma}_{mag} = k_s N_{mag}, \qquad \dot{\gamma}_{bulk,k} = \sqrt{\frac{\varepsilon_k}{\nu_k}}, \qquad \varepsilon_k = \frac{P_k}{\rho V_k}")
        st.latex(r"P_0 = \phi_{gap} P_{rs}, \qquad P_{k \ge 1} = w_{mag,k}\,P_{mag} + w_{rs,k}\,(1 - \phi_{gap})P_{rs}, \qquad \sum_{k=1}^{N_r N_z} w_k = 1")

        st.markdown("### 2.4 Cavern Force Balance & Divergence-Free Stokes Streamfunction")
        st.latex(r"F_{ax} = \frac{P_{mag}}{\pi N_{mag} D_{mag}} + 0.35\,\frac{P_{rs}}{\pi N_{rs} D_{rs}}, \qquad D_c = D_{mag}\left(\frac{1.36\,F_{ax}}{\pi D_{mag}^2\,\tau_y(T_{up})}\right)^{1/3}, \qquad H_c = \min(0.45\,D_c,\;1.2\,H_{liq})")
        st.latex(r"f_{cav}(z) = 0.02 + \frac{0.98}{1 + \exp\!\left[12\left(\frac{z}{H_{liq}} - \frac{H_c}{H_{liq}}\right)\right]}, \qquad \psi(r, z) = -Q_{mag}\sin\!\left(\pi\frac{r^2}{R^2}\right)\sin\!\left(\pi\frac{z}{H_{liq}}\right) f_{cav}(z)")
        st.latex(r"q_{z,\,(i,j+\frac{1}{2})} = \psi_{i+1,j+1} - \psi_{i,j+1}, \qquad q_{r,\,(i+\frac{1}{2},j)} = -\left(\psi_{i+1,j+1} - \psi_{i+1,j}\right)")
        st.latex(r"Q_{ex,\,ab} = D_t \frac{A_{ab}}{\Delta s}, \qquad D_t = 0.05\left(\bar{\varepsilon}_{ab}\,L_{char}^4\right)^{1/3}, \qquad L_{char} = 0.25\,T")

        st.markdown("### 2.5 Coupled Multi-Zone Thermal, Jacket & Tracer DAE (2N + 1 States)")
        st.latex(r"\frac{dT_i}{dt} = \frac{\sum_j Q_{j\to i}T_j - (\sum_j Q_{i\to j})T_i}{V_i} + \frac{P_i - U_i A_{jac,i}(T_i - T_j)}{\rho c_p V_i}")
        st.latex(r"\frac{dT_j}{dt} = \frac{\dot{m}_j c_{p,j}(T_{j,in} - T_j) + \sum_i U_i A_{jac,i}(T_i - T_j)}{\rho_j c_{p,j} V_{jacket}}")
        st.latex(r"\frac{dC_i}{dt} = \frac{\sum_j Q_{j\to i}C_j - (\sum_j Q_{i\to j})C_i}{V_i}, \qquad \mathrm{CoV}(t) = \frac{\sqrt{\sum_i w_i (C_i - \bar{C})^2}}{\bar{C}}")
        st.latex(r"Nu_i = 0.54\,Re_{eff,i}^{0.67}\,Pr_i^{0.33}\left(\frac{\mu_i}{\mu_{film,i}}\right)^{0.14}, \qquad U_i = \left(\frac{1}{h_{in,i}} + \frac{t_{wall}}{k_{wall}} + \frac{1}{h_{jacket}} + R_{foul}\right)^{-1}")

        st.markdown("### 2.6 Thermodynamic Feasibility (1st Law, 2nd Law & Cavitation)")
        st.latex(r"\Delta T_{pass,\,rs} = \frac{\phi_{gap} P_{rs}}{\rho c_p Q_{rs}}, \qquad \dot{S}_{gen} = \sum_{i=0}^{N-1}\frac{P_i}{T_i} + \sum_{i=0}^{N-1} \dot{Q}_{wall,i}\left(\frac{1}{T_j} - \frac{1}{T_i}\right) \ge 0")
        st.latex(r"P_{static,\,eye} = P_{head} + \rho g H_{liq} - \frac{1}{2}\rho v_{suc}^2(1 + K_{suc}), \qquad \Delta P_{cav} = P_{static,\,eye} - P_{vap}(T_0)")
        st.latex(r"\log_{10}\!\left(P_{vap,\,mmHg}\right) = A - \frac{B}{T_{^\circ C} + C}, \qquad \eta_i = \left(\frac{\nu_i^3}{\varepsilon_i}\right)^{1/4}, \qquad \tau_{E,i} = 17.3\sqrt{\frac{\nu_i}{\varepsilon_i}}")

        st.markdown("### 2.7 Swirl Velocity, Rankine Vortex, Multiphase & DLVO Stability")
        st.latex(r"M_{tot} = \frac{1}{2}\rho v_\theta^2\left[(f_w + C_{off})A_{wet}\frac{T}{2} + n_b C_{D,b} A_{baf} r_{baf}\right], \qquad H_v = \frac{v_\theta^2}{g}\left(1 + \ln\frac{T}{D_{mag}}\right)")
        st.latex(r"d_{max,\,inert} = 0.725\left(\frac{\sigma}{\rho}\right)^{3/5}\varepsilon^{-2/5}, \qquad d_{max,\,visc} = \frac{2\sigma\,Ca_{crit}}{\mu\dot{\gamma}}, \qquad d_{32} = 0.55\,d_{max}")
        st.latex(r"N_{js} = S\,\nu^{0.1}\left(g\frac{\Delta\rho}{\rho}\right)^{0.45} X^{0.13}\,d_p^{0.2}\,D_{mag}^{-0.85}, \qquad Sh = 2 + 0.52\,Re_{\varepsilon,p}^{0.52}\,Sc^{1/3}")
        st.latex(r"V_{DLVO}(h) = 2\pi\varepsilon_0\varepsilon_r a_p \zeta^2 e^{-\kappa h} - \frac{A_H a_p}{12 h}, \qquad \kappa = \sqrt{\frac{2 N_A e^2 I}{\varepsilon_0 \varepsilon_r k_B T}}")

        st.markdown("### 2.8 Population Balance Equation (Fixed-Pivot & Koren TVD)")
        st.latex(r"\frac{d\phi_{z,k}}{dt} = \frac{1}{V_z}\left(\sum_{j} Q_{j\to z}\phi_{j,k} - Q_{out,z}\phi_{z,k}\right) + \left(\mathcal{B}_{break} - \mathcal{D}_{break}\right)_{z,k} + \left(\mathcal{B}_{coal} - \mathcal{D}_{coal}\right)_{z,k}")
        st.latex(r"g_k = \frac{C_{b1}}{1+\phi_z}\left(\frac{\varepsilon_z^{1/3}}{d_k^{2/3}} + 0.05\,\dot{\gamma}_z\right)\exp\!\left(-C_{b2}\frac{4\sigma/d_k + 0.25\tau_{visc,d}}{\rho(\varepsilon_z d_k)^{2/3} + \mu_z\dot{\gamma}_z}\right)")
        st.latex(r"\Phi_{Koren}(r) = \max\!\left(0,\;\min\!\left(2r,\;\frac{1+2r}{3},\;2\right)\right)")

        st.markdown("### 2.9 2D Axisymmetric Navier–Stokes / RANS CFD (Tab 7) & 2D PINN (Tab 6)")
        st.latex(r"-\frac{\partial}{\partial r}\!\left(\frac{1}{r}\frac{\partial \psi}{\partial r}\right) - \frac{1}{r}\frac{\partial^2\psi}{\partial z^2} = \omega_\theta, \qquad u_r = -\frac{1}{r}\frac{\partial\psi}{\partial z}, \qquad u_z = \frac{1}{r}\frac{\partial\psi}{\partial r}")
        st.latex(r"\frac{\partial v_\theta}{\partial t} + u_r\frac{\partial v_\theta}{\partial r} + u_z\frac{\partial v_\theta}{\partial z} + \frac{u_r v_\theta}{r} = \frac{1}{r}\frac{\partial}{\partial r}\!\left(r\nu_{eff}\frac{\partial v_\theta}{\partial r}\right) + \frac{\partial}{\partial z}\!\left(\nu_{eff}\frac{\partial v_\theta}{\partial z}\right) - \frac{\nu_{eff}v_\theta}{r^2} + S_\theta - C_{drag}|v_\theta|v_\theta")
        st.latex(r"\frac{\partial \omega_\theta}{\partial t} + u_r\frac{\partial \omega_\theta}{\partial r} + u_z\frac{\partial \omega_\theta}{\partial z} - \frac{u_r\omega_\theta}{r} = \frac{1}{r}\frac{\partial(v_\theta^2)}{\partial z} + \mathcal{D}_{cyl}(\nu_{eff},\omega_\theta) + \frac{\partial f_{r,imp}}{\partial z}")
        st.latex(r"\nu_{eff} = \nu_{HB}(\dot{\gamma}, T) + f_{turb}(Re)\left(C_s\min(0.41\,d_{wall},\;0.085\,T)\right)^2\dot{\gamma}, \qquad \dot{\gamma} = \sqrt{2\,\mathbf{S}:\mathbf{S}}")
        st.latex(r"\rho c_p\!\left(\frac{\partial T}{\partial t} + u_r\frac{\partial T}{\partial r} + u_z\frac{\partial T}{\partial z}\right) = \frac{1}{r}\frac{\partial}{\partial r}\!\left(r k_{eff}\frac{\partial T}{\partial r}\right) + \frac{\partial}{\partial z}\!\left(k_{eff}\frac{\partial T}{\partial z}\right) + \rho\varepsilon_{NS}, \qquad \frac{dh}{dr} = \frac{v_\theta(r, H)^2}{g r}")

    # ==========================================================================
    # SECTION 3: STEP-BY-STEP SOLVING ALGORITHMS
    # ==========================================================================
    with st.expander("3. Step-by-Step Calculation & Solving Algorithms (Tabs 1–6)", expanded=False):
        st.markdown("""
#### Pipeline A — Tab 2 & Tab 3 (High-Res Compartment DAE + VisiMix Diagnostics)
1. **Mesh Construction (`build_compartment_mesh`):** Compute liquid height $H_{liq}$ and dish/cylinder jacket areas (via `fluids.TANK` ASME torispherical geometry when available). Partition $V_{total} - V_0$ into $N_r \times N_z$ cylindrical rings, map hardware cells (`idx_mag`, `idx_rs_suc`, `idx_rs_jet`, `idx_top_wall`), and precompute the 5-point sparse Jacobian graph `jac_sparsity`.
2. **Inner Algebraic Loop (`solve_algebraic_state`):** At every ODE timestep, run 6 damped fixed-point iterations coupling $T_i \to \mu_i(\dot{\gamma}_i, T_i) \to Re \to (N_p, N_q) \to (P_i, \varepsilon_i) \to \dot{\gamma}_{bulk,i} = \sqrt{\varepsilon_i/\nu_i}$ until rheology and shaft power are mutually self-consistent.
3. **Divergence-Free Flow Assembly:** Compute Elson–Solomon cavern height $H_c$, evaluate the discrete vertex streamfunction $\psi_{i,j}$, take finite differences to obtain strictly divergence-free convective face flows $(q_z, q_r)$, superimpose symmetric turbulent exchange $Q_{ex}$ and the closed rotor-stator loop $Q_{rs}$.
4. **Stiff ODE Integration (`integrate_dae_safe`):** Integrate $2N_{comp} + 1$ coupled states ($T_0\dots T_{N-1}, T_j, C_0\dots C_{N-1}$) using `scipy.integrate.solve_ivp(..., method="BDF", jac_sparsity=S)` with automatic `Radau` fallback.
5. **Diagnostics & Rankine Vortex (`compute_visimix_diagnostics`):** Interpolate exact $t_{95}$ ($\mathrm{CoV} \le 0.05$) and $t_{99}$ ($\mathrm{CoV} \le 0.01$), solve the 1D angular momentum balance iteratively for $v_\theta$ and Rankine vortex depth $H_v$, evaluate wall heat transfer, Hinze/Taylor droplet limits, Zwietering $N_{js}$, and DLVO stability.

#### Pipeline B — Tab 4 (FlowMLLab-Style GP-UQ Multi-Scale Optimizer)
1. **20 L Baseline:** Evaluate the 20 L reference vessel to lock in target $(t_{95}^*, \Delta T_{pass}^*, \eta_0^*)$.
2. **Latin Hypercube DoE:** Draw $N_{LHS}$ space-filling $(N_{mag}, N_{rs})$ samples across commercial VFD bounds for 200 L and 1000 L and evaluate each via the full DAE, rejecting any sample failing the Second Law gate ($\dot{S}_{gen} < 0$).
3. **Gaussian Process Surrogate + UQ:** Fit a Matérn-5/2 + WhiteKernel Gaussian Process per KPI on standardized inputs, predicting a $30 \times 30$ dense mean surface and $\pm 2\sigma$ epistemic uncertainty map.
4. **Constrained Optimum & Exact Verification Gate:** Mask out points violating cavitation, cavern, or thermal drift constraints, pick the minimum weighted loss point on the GP surface, and run the **exact DAE** at that setpoint to report the true held-out GP error.

#### Pipeline C — Tab 5 (6-Zone Coarse-Grained Fixed-Pivot / Koren TVD PBE)
1. **Conservative Coarse-Graining:** Aggregate the full $N_r \times N_z + 1$ DAE flow matrix $Q(t)$ and volume-averaged $(\varepsilon, \mu, \dot{\gamma})$ into 6 macro-zones via $Q_{macro} = G Q G^T$ at 18 time knots.
2. **Grid & Pivot Matrices:** Build a 22-bin geometric diameter grid ($0.5\text{–}250\,\mu\text{m}$) and precompute Kumar–Ramkrishna Fixed-Pivot breakup ($W_{break}$) and coalescence ($C_{inc}$) matrices whose columns conserve dispersed volume identically.
3. **Time Integration & Quantiles:** Integrate 132 coupled volume-fraction ODEs via `BDF` (selecting either Fixed-Pivot or flux-limited Koren TVD breakup, optionally scaling coalescence by DLVO $\alpha_{agg}$), then interpolate log-scale CDFs for $D_{v10}, D_{v50}, D_{v90}$, Span, and Sauter $d_{32}$.

#### Pipeline D — Tab 6 (2D Axisymmetric Thermal Field: Sparse FD vs. PINN & V&V)
1. **Sparse FD Reference:** Assemble the steady 2D cylindrical Laplacian with Gaussian bottom-mixer heat sources and Robin jacket cooling and solve via sparse direct elimination (`spsolve`).
2. **PINN Training:** Minimize $\mathcal{L} = \mathcal{L}_{PDE} + 5\,\mathcal{L}_{BC}$ using automatic differentiation (`torch.autograd.grad`) on normalized $(r/R, z/H)$ collocation points, then compute exact relative $L_2$ error against the Sparse FD field.
3. **Analytical V&V Gates:** Check Stokes mass residual, tracer conservation, Second Law positivity, and run the analytical Smoluchowski constant-kernel aggregation benchmark ($N(t) = N_0 / (1 + \frac{1}{2}\beta_0 N_0 t)$).

#### Pipeline E — Tab 7 (Embedded 2D Axisymmetric Navier–Stokes / RANS CFD)
1. **Pre-Factorization:** Build and LU-factorize the cylindrical streamfunction Poisson operator once (`splu`) on an $(N_r+2)\times(N_z+2)$ mesh whose interior nodes align 1-to-1 with Tab 2's compartments.
2. **Picard Momentum Loop:** Each iteration computes the full cylindrical strain-rate invariant $\dot{\gamma} = \sqrt{2\mathbf{S}:\mathbf{S}}$, updates $\nu_{eff} = \nu_{HB} + \nu_t$, solves strictly diagonally dominant upwind M-matrices for $v_\theta$ and $\omega_\theta$ (with Thom's no-slip wall vorticity and baffle drag), solves $\psi$ via `splu`, and recovers divergence-free $(u_r, u_z)$ until relative residual $< 10^{-4}$.
3. **Transient 2D Energy & Free Surface:** Advance $T_{NS}(r, z, t)$ from $T_{init}$ to $t_{end}$ over 16 implicit Backward Euler steps using pre-factorized `splu`, integrate $dh/dr = v_\theta^2/(g r)$ for exact NS vortex depth, and map interior nodes directly against Tab 2.
""")

    # ==========================================================================
    # SECTION 4: LIVE NUMERICAL VERIFICATION TRACE
    # ==========================================================================
    with st.expander("4. Live Numerical Trace (Current Sidebar Settings)", expanded=False):
        st.caption("Exact intermediate & output values calculated for the active sidebar parameters — useful for independent hand verification.")
        trace_df = pd.DataFrame([
            ("Liquid Height H_liq", "V_total / (π R²) or fluids.TANK", f"{d['H_liq']:.4f} m"),
            ("Shear Gap Volume V0", "4 π D_rs δ_gap h_stator (clamped)", f"{m['V'][0]*1e6:.1f} mL ({m['V'][0]/p.V_total*100:.3f}%)"),
            ("Magnetic Tip Speed / Re", "π N_mag D_mag  |  ρ N D² / μ_1", f"{d['v_tip_mag']:.2f} m/s  |  Re = {d['Re_mag']:.0f}"),
            ("Rotor-Stator Tip Speed / Re", "π N_rs D_rs  |  ρ N D² / μ_0", f"{d['v_tip_rs']:.2f} m/s  |  Re = {d['Re_rs']:.0f}"),
            ("Shaft Power (Mag / R-S / Total)", "Np ρ N³ D⁵", f"{d['P_mag_W']:.1f} W / {d['P_rs_W']:.1f} W / {d['P_tot_W']:.1f} W"),
            ("Shaft Torque (Mag / R-S)", "P / (2 π N)", f"{d['M_mag_Nm']:.3f} N·m / {d['M_rs_Nm']:.3f} N·m"),
            ("Local Dissipation (Max Z0 / Bulk Avg)", "P_k / (ρ V_k)", f"{d['eps_max']:.1f} W/kg / {d['eps_avg']:.2f} W/kg ({d['eps_ratio']:.0f}×)"),
            ("Single-Pass Shear-Gap ΔT_pass", "φ_gap P_rs / (ρ cp Q_rs)", f"+{d['dT_pass_rs_C']:.3f} °C"),
            ("Kolmogorov Microscale (Min / Avg)", "(ν³ / ε)^(1/4)", f"{d['eta_min_um']:.2f} μm / {d['eta_avg_um']:.1f} μm"),
            ("Cavern Height Ratio (H_c / H_liq)", "0.45 D_c / H_liq", f"{d['H_c_ratio']:.3f} (α_cav = {d['alpha_cav']:.3f})"),
            ("Tangential Swirl / Rankine Vortex H_v", "v_θ  |  (v_θ²/g)(1 + ln(T/D_mag))", f"{d['v_theta']:.3f} m/s  |  {d['H_v_mm']:.1f} mm"),
            ("Macro Blend Times (t_95 / t_99)", "CoV(t) ≤ 0.05 / 0.01", f"{_fmt_num(d['t_95_s'], '{:.2f} s', f'> {t_end_s:.0f} s')} / {_fmt_num(d['t_99_s'], '{:.2f} s', f'> {t_end_s:.0f} s')}"),
            ("Wall Heat Transfer (h_in / U_avg)", "Nu k / T  |  Series resistance", f"{d['h_in_avg']:.1f} / {d['U_avg']:.1f} W/(m²·K)"),
            ("Jacket Heat Removal / Net Drift", "Σ U_i A_i (T_i - T_j)  |  P - Q_jac", f"{d['Q_jacket_W']:.1f} W / {d['net_heat_W']:+.1f} W"),
            ("Cavitation Margin / 2nd Law S_gen", "P_eye - P_vap(T0)  |  S_visc + S_ht", f"{d['cavitation_margin_kPa']:.1f} kPa / {d['S_gen_W_K']:.4f} W/K"),
            ("Emulsion d_max / Sauter d_32", "Hinze-Kolmogorov / Taylor", f"{d['d_max_um']:.2f} μm / {d['d_32_um']:.2f} μm"),
            ("Solid Suspension N_js / Settling v_t", "Zwietering / fluids.v_terminal", f"{d['N_js_rpm']:.0f} RPM ({d['N_over_Njs']:.2f}×) / {d['v_settling_mm_s']:.2f} mm/s"),
            ("DLVO Debye / Barrier / α_agg", "V_edl + V_vdw vs shear energy", f"{d['dlvo']['debye_nm']:.1f} nm / {d['dlvo']['barrier_kBT']:.1f} kBT / {d['dlvo']['alpha_agg']:.3f}"),
        ], columns=["Quantity", "Formula Basis", "Live Computed Value"])
        show_df_fn(trace_df)

    # ==========================================================================
    # SECTION 5: MODELING ASSUMPTIONS & CALIBRATION BOUNDARIES
    # ==========================================================================
    with st.expander("5. Modeling Assumptions, Validity Limits & Plant Calibration Guide", expanded=False):
        assump_df = pd.DataFrame([
            (
                "2D Axisymmetric Flow Field",
                "Both Tab 2 (NoZ) and Tab 7 (2D NS) solve on cylindrical (r, z) coordinates; off-center mounting & baffles enter as azimuthally averaged swirl drag.",
                "Cannot resolve asymmetric 3D jet-to-jet wake collisions between the magnetic mixer and rotor-stator, or local vortex eccentricity.",
                "Verify exact 3D baffle wake dead zones only if placing dip tubes/probes directly behind a baffle.",
            ),
            (
                "Incompressible Continuous Phase",
                "Constant ρ, c_p, and k_therm; thermal buoyancy (natural convection) and gas-phase volume fraction expansion are neglected.",
                "Valid for liquids and dilute-to-moderate dispersions/slurries without boiling or heavy aeration (>5% gas holdup).",
                "Treat cavitation margin < 15 kPa or HIGH air-entrainment flag as a hard operating limit.",
            ),
            (
                "Generic Impeller N_p & N_q Curves",
                "Default Np_mag=1.6, Nq_mag=0.65, Np_rs=2.4, Nq_rs=0.22 represent typical GMP bottom magnetic & fine-screen rotor-stator heads.",
                "Unverified N_p/N_q can bias shaft power, ΔT_pass, and blend time by ±15–30% for specialized proprietary stator screens.",
                "Measure VFD shaft power during a 10-min water trial at 2–3 speeds and back-calculate Np = P_shaft/(ρ N³ D⁵).",
            ),
            (
                "One-Way Multiphase Coupling",
                "Continuous-phase hydrodynamics drive emulsion PBE, solid suspension (N_js), and DLVO, without feeding droplet-size changes back into viscosity.",
                "Accurate for φ ≤ 0.25–0.30; concentrated high-internal-phase emulsions (φ > 0.5) exhibit strong droplet-size-dependent viscosity.",
                "Measure rheology directly on the pre-emulsion and final emulsion at two temperatures to bound K_ref, n, and E_a.",
            ),
            (
                "Lumped Well-Mixed Jacket Holdup",
                "Jacket fluid is modeled as a single mixed thermal mass T_j(t) rather than a distributed spiral/half-pipe coil temperature profile.",
                "Accurate when coolant ΔT across the jacket is small (< 3–5 °C) at normal utility flow rates.",
                "Verify jacket-side h_jacket and R_foul with a simple water heating/cooling batch test (high-shear off).",
            ),
            (
                "Algebraic Mixing-Length RANS (Tab 7)",
                "Tab 7 uses Prandtl mixing-length with Van Driest wall damping (l_mix = min(0.41 d_wall, 0.085 T)) instead of a 2-equation k-ε/k-ω transport model.",
                "Fast, unconditionally stable, and accurate for wall-bounded stirred circulation, but does not advect turbulent kinetic energy k downstream.",
                "Use Tab 7 to verify Tab 2 circulation patterns, baffle swirl damping, and Laminar vs. Turbulent regimes.",
            ),
            (
                "PBE Kernel Calibration (Tab 5)",
                "Coulaloglou–Tavlarides breakup/coalescence constants (C_b1, C_b2, C_c1, C_c2) use literature defaults.",
                "Absolute Dv50 depends strongly on surfactant adsorption kinetics and formulation chemistry.",
                "Fit C_b2 to asymptotic equilibrium Dv50 and C_b1 to initial pass-count slope using 20 L Malvern laser-diffraction samples.",
            ),
        ], columns=["Assumption", "Implementation Detail", "Physical Boundary / Limitation", "GMP Calibration Action"])
        show_df_fn(assump_df)

    # ==========================================================================
    # SECTION 6: LIVE TAB 1 VS TAB 6 % DISCREPANCY + WHY RESULTS DIFFER
    # ==========================================================================
    with st.expander("6. Live Quantitative % Discrepancy (Tab 2 vs Tab 7), Root Causes & Most Accurate Model", expanded=True):
        st.markdown("### 6.1 Automatic Live Quantitative Comparison: Tab 2 (NoZ DAE) vs. Tab 7 (2D Navier–Stokes)")

        if has_live_ns and live_cmp is not None:
            st.caption(
                f"Active Tab 7 Closure: **{ns['active_regime']}**  |  "
                f"Mesh: **{m['Nr']}×{m['Nz']}** interior cells  |  "
                f"NS Continuity Residual: **{ns['max_div']:.2e} s⁻¹**  |  "
                f"Symmetric % Diff = |NS − Tab 2| / max(|Tab 2|, |NS|)."
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Avg Velocity % Diff", f"{live_cmp['p_vavg']:.1f}%", delta=f"2D L2 = {live_cmp['l2_v']:.1f}%")
            m2.metric("Bulk Avg Temp ΔT", f"{live_cmp['dT_avg']:+.2f} °C", delta="Aligned" if abs(live_cmp["dT_avg"]) <= 1.0 else "Thermal Split", delta_color="normal" if abs(live_cmp["dT_avg"]) <= 1.0 else "inverse")
            m3.metric("Dead Zone Δ (NS − T1)", f"{live_cmp['ddz_pp']:+.1f} pp", delta="Aligned" if abs(live_cmp["ddz_pp"]) <= 5.0 else "Check Corners", delta_color="normal" if abs(live_cmp["ddz_pp"]) <= 5.0 else "inverse")
            m4.metric("Vortex Depth ΔH_v", f"{live_cmp['hv_diff']:+.1f} mm", delta=f"{live_cmp['p_hv']:.1f}% diff")

            scalar_df = pd.DataFrame(
                live_cmp["scalar_rows"],
                columns=["Metric", "Tab 2 (NoZ)", "Tab 7 (2D NS)", "Diff (NS − T2)", "% Diff", "Status", "Live Physical Interpretation"],
            )
            show_df_fn(scalar_df)

            st.markdown("#### 2D Spatial Field Agreement (Cell-by-Cell Across All Interior Compartments)")
            field_df = pd.DataFrame(
                live_cmp["field_rows"],
                columns=["2D Spatial Field", "Relative L2 Error", "Pearson Corr (r)", "Agreement"],
            )
            show_df_fn(field_df)
        else:
            st.info(
                "Pass `ns=ns, t1_T=t1_T, ns_mode=ns_mode` to `render_documentation_tab(...)` in `app.py` "
                "to enable the live Tab 2 vs. Tab 7 quantitative % discrepancy table."
            )

        st.markdown("### 6.2 Root Causes & Engineering Significance of Inter-Tab Differences")
        diff_df = pd.DataFrame([
            (
                "Velocity Field & Dead Zones\n(Tab 2 NoZ vs. Tab 7 2D NS)",
                "Tab 2 prescribes a single analytical Stokes circulation loop modulated by cavern height H_c. Tab 7 solves the full cylindrical momentum PDEs (ω_θ, ψ, v_θ) with no-slip walls (Thom BC), local Herschel–Bulkley viscosity, turbulent eddy viscosity ν_t, and centrifugal secondary flows (∂v_θ²/∂z).",
                "Exposes wall boundary-layer slowdown, corner stagnation pockets, and secondary counter-rotating eddies that a prescribed Stokes loop smooths over. Large divergence flags transitional/viscous flow instability.",
                "Tab 7 (2D Navier–Stokes / RANS) — strictly solves conservation of linear & angular momentum with no-slip walls.",
            ),
            (
                "Swirl (v_θ) & Vortex Depth (H_v)\n(Tab 2 Rankine vs. Tab 7 NS)",
                "Tab 2 computes a lumped 1D torque balance and applies the classical Rankine combined vortex formula. Tab 7 solves the 2D v_θ transport PDE with wall/baffle friction and integrates dh/dr = v_θ(r, H)²/(g·r) at the free surface.",
                "Tab 7 captures axial decay of swirl between the bottom impeller and liquid surface (critical in viscous or tall vessels). Tab 2's Rankine formula acts as a conservative worst-case air-entrainment bound.",
                "Tab 7 for physical surface shape; use Tab 2 as conservative GMP safety bound against air draw-down.",
            ),
            (
                "Bulk Shear Rate & Dissipation\n(Tab 2 Z0+Micro vs. Tab 7 NS)",
                "Tab 2 partitions shaft power across an explicit milliliter-scale Z0 shear gap (γ̇_rs = π N D / δ_gap) and computes bulk micro-shear √(ε/ν). Tab 7 computes macroscopic resolved mean-flow strain rate √(2 S:S) on the bulk grid without resolving the 0.5 mm stator slots.",
                "Macro-grid CFD always underpredicts sub-grid rotor-stator shear by 10–100× unless the 0.5 mm slot is meshed with millions of cells. Conversely, Tab 2 cannot resolve exact wall-shear boundary layers.",
                "Tab 2 for Z0 shear-gap physics (η_0, τ_E, ΔT_pass); Tab 7 for bulk wall-shear gradients.",
            ),
            (
                "Temperature Distribution\n(Tab 2 vs. Tab 7 vs. Tab 6 FD/PINN)",
                "Tab 2 solves two-way coupled transient thermal–rheology–jacket DAE (updating μ(T) -> P(t) and T_j(t)). Tab 7 solves transient 2D advection–diffusion up to t_end with turbulent k_eff and fixed power/avg T_j. Tab 6 solves steady-state (t → ∞) effective conduction only.",
                "Tab 2 tracks true transient batch heat-up and single-pass Z0 thermal spikes; Tab 7 maps realistic 2D advective hot-spot spreading; Tab 6 gives the asymptotic thermal runaway ceiling if run indefinitely.",
                "Tab 2 for exact global First/Second Law energy & Z0 spikes; Tab 7 for 2D spatial gradients; Tab 6 for t → ∞ ceiling.",
            ),
            (
                "Droplet / Particle Size\n(Tab 3 Hinze vs. Tab 5 PBE)",
                "Tab 3 evaluates steady-state Hinze–Kolmogorov / Taylor limits (infinite passes, zero coalescence). Tab 5 integrates the transient 6-zone PBE over finite rotor-stator passes (t·Q_rs/V) with competing DLVO-weighted coalescence.",
                "Tab 3 reveals the physical equipment limit (smallest droplet achievable at your RPM & σ); Tab 5 reveals actual batch duration needed, circulation lag (Z0 vs Z5), and PSD width (Span).",
                "Tab 5 (PBE) for real batch Dv10/Dv50/Dv90 predictions once C_b1/C_b2 are fitted to lab laser-diffraction data.",
            ),
            (
                "Scale-Up Optimum\n(Tab 4 GP-UQ vs. Exact DAE)",
                "Tab 4 interpolates a Matérn-5/2 Gaussian Process across N_LHS Latin-Hypercube points to map the continuous 2D speed space rapidly.",
                "Smooths nonlinear cavern/cavitation cliffs between sparse samples, which is why Tab 4 reports ±2σ uncertainty maps and runs an automatic exact-DAE verification gate at the chosen optimum.",
                "Always rely on the Exact-DAE verified table numbers in Tab 4 (and increase N_LHS if GP error > 5%).",
            ),
        ], columns=[
            "Comparison Pair",
            "Why the Difference Occurs (Physics & Numerics)",
            "Engineering Significance",
            "More Accurate Model for Real Case",
        ])
        show_df_fn(diff_df)

        st.markdown("### 6.3 Fundamental Conservation & Thermodynamic Law Compliance Matrix")
        law_df = pd.DataFrame([
            ("Mass Conservation (Continuity ∇·u = 0)", "✅ Exact (Stokes ψ, ~1e-16 m³/s)", "✅ Exact (Poisson ψ–ω, ~1e-4 s⁻¹)", "N/A (Thermal PDE)", "✅ Exact (Fixed-Pivot vol drift ~0%)"),
            ("Momentum Conservation (Navier–Stokes)", "⚠️ Semi-empirical (Np, Nq, Elson–Solomon)", "✅ Full 2D Axisymmetric NS + RANS", "❌ Not solved (k_eff only)", "Uses DAE Q(t) & ε(t)"),
            ("No-Slip Wall Boundary Layers", "❌ Free-slip compartment faces", "✅ Thom no-slip vorticity + Van Driest", "Robin thermal BC only", "N/A"),
            ("1st Law Energy Conservation", "✅ Exact two-way transient + dynamic jacket", "✅ Transient 2D advection–diffusion", "✅ Steady-state (t → ∞) limit", "Isothermal / coupled via μ(T)"),
            ("2nd Law Thermodynamics (S_gen ≥ 0)", "✅ Verified live every timestep", "⚠️ Implied via positive ν_eff & k_eff", "⚠️ Steady conduction only", "N/A"),
            ("Two-Way Thermo-Rheology Feedback", "✅ μ(T, γ̇) updates Re, Np, P, U live", "⚠️ Seeded from T_1; fixed P_tot", "❌ Fixed k_eff & P_tot", "✅ Reads live μ(t) from Tab 2"),
            ("Phase Stability / Cavitation (Antoine)", "✅ Checked live at R-S suction eye", "❌ Single-phase incompressible", "❌ Not modeled", "✅ Interfacial tension + DLVO"),
            ("Sub-Grid 0.5 mm Shear-Gap Resolution", "✅ Explicit Z0 control volume (ΔT_pass)", "❌ Sub-grid (cannot mesh 0.5 mm gap)", "❌ Gaussian smeared heat source", "✅ Explicit Z0 breakup zone"),
        ], columns=[
            "Fundamental Physical Law",
            "Tab 2 (NoZ DAE)",
            "Tab 7 (2D NS / RANS)",
            "Tab 6 (2D FD / PINN)",
            "Tab 5 (Coupled PBE)",
        ])
        show_df_fn(law_df)

        st.markdown("### 6.4 Real-Case Verdict & Live Diagnostic for Your Current Settings")

        advisories = []
        if d["Re_mag"] < 200.0 or p.tau_y_ref >= 3.0:
            advisories.append(
                f"**Viscous / Yield-Stress Regime Active (`Re_mag = {d['Re_mag']:.0f}`, `τ_y = {p.tau_y_ref:.1f} Pa`):** "
                "Tab 2 and Tab 7 diverge more on dead zones because Tab 7 resolves viscous wall drag and local yield-stress "
                "stagnation directly from Navier–Stokes, whereas Tab 2 uses the Elson–Solomon cavern correlation. "
                "Trust **Tab 7** for dead-zone mapping and **Tab 2** for shaft power & thermal spike."
            )
        else:
            advisories.append(
                f"**Inertial / Turbulent Regime Active (`Re_mag = {d['Re_mag']:.0f}`):** "
                "Tab 2 and Tab 7 track bulk circulation and average temperature closely. Toggle Tab 7 between "
                "`Force Laminar` and `Force Turbulent (RANS)` to inspect how eddy viscosity ν_t drives bulk mixing."
            )

        if has_live_ns and live_cmp is not None and abs(live_cmp["ddz_pp"]) > 10.0:
            more_cons = "Tab 7 (2D NS)" if live_cmp["ddz_pp"] > 0 else "Tab 2 (NoZ)"
            advisories.append(
                f"**Live Dead-Zone Divergence Detected (`Δ = {live_cmp['ddz_pp']:+.1f} pp`):** "
                f"**{more_cons}** predicts higher stagnation for your current rheology/RPM. Size your minimum magnetic "
                "mixer speed to the more conservative prediction until validated on water/placebo trials."
            )

        if p.n_baffles == 0 and d["H_v_mm"] > 40.0:
            advisories.append(
                f"**Unbaffled Swirl Vortex (`n_baffles = 0`, Tab 2 `H_v = {d['H_v_mm']:.0f} mm`):** "
                "Tab 2's Rankine vortex is typically deeper than Tab 7's NS free-surface curve because Tab 7 accounts for "
                "axial momentum dissipation before swirl reaches the liquid surface. Use **Tab 2** as your conservative GMP "
                "anti-foaming limit and **Tab 7** for the realistic surface profile."
            )

        if p.N_rs_rpm > 0:
            advisories.append(
                f"**High-Shear Rotor-Stator Active (`{p.N_rs_rpm:.0f} RPM`, `ΔT_pass = +{d['dT_pass_rs_C']:.2f} °C`):** "
                "Only **Tab 2** (and **Tab 5 PBE** coupled to it) resolves the 0.5 mm stator clearance (Z0). Never use Tab 7's "
                "bulk grid shear rate to size emulsion droplets or evaluate API thermal degradation inside the rotor-stator head."
            )

        for msg in advisories:
            st.info(msg)

        st.success(
            "**Master Engineering Rule (No-CFD GMP Workflow):** No single reduced-order model captures every length scale simultaneously. "
            "Pair the solvers as a dual physics check:\n"
            "1. **Tab 2 (NoZ DAE):** Authoritative for **First/Second Law thermodynamics, global energy balance, dynamic jacket cooling, Z0 single-pass ΔT_pass, cavitation margin, and macro blend time (t₉₅)**.\n"
            "2. **Tab 7 (2D Navier–Stokes / RANS):** Authoritative for **bulk momentum conservation, no-slip wall shear, laminar/turbulent transition, secondary eddies, and corner dead zones**.\n"
            "3. **Tab 5 (PBE):** Authoritative for **finite-time Dv10/Dv50/Dv90 particle/droplet evolution**, and **Tab 6 (FD/PINN)** strictly for the **long-term (t → ∞) thermal ceiling**.\n"
            "4. Whenever Tab 2 and Tab 7 disagree by > 25% on a critical safety metric (dead zones, vortex depth, or peak temperature), design to the **more conservative value** and calibrate `Np_mag_turb` / `Np_rs_turb` with a 10-minute water-trial VFD power measurement."
        )
