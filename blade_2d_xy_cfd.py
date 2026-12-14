"""
2D Horizontal (x-y) Blade-Resolved Immersed-Boundary Navier-Stokes CFD Solver.

Directly meshes and resolves on a uniform staggered MAC Cartesian grid:
  - Circular vessel wall (r = T / 2) and optional radial wall baffles
  - Off-center NovAseptic-style magnetic mixer hub and discrete blades
    (swept hydrofoil or flat pitched) at exact CAD coordinates (mx, my)
  - Off-center IKA UTE-style toothed rotor and stationary slotted stator cage
    at exact CAD coordinates (hx, hy)

Governing Equations (2D Incompressible Volume-Penalized Navier-Stokes):
  du/dt + (u . grad)u = -(1/rho) grad(p) + div(nu_eff (grad u + grad u^T))
                        - (chi(x, t) / eta) * (u - u_solid(x, t))
  div(u) = 0

Numerics:
  - 3x3 sub-cell supersampled solid volume fraction chi in [0, 1]
  - Upwind advection on staggered MAC faces
  - Implicit ADI variable-viscosity diffusion (Herschel-Bulkley-Arrhenius + 2D Smagorinsky LES)
    coupled with implicit Brinkman volume penalization
  - Exact Discrete Cosine Transform (DCT-II) pressure projection guaranteeing
    discrete max|div(u)| ~ 1e-12 s^-1 at every time step
  - Pre-projection Brinkman hydrodynamic torque integration per unit blade height [N*m/m]

Scope & Limitations:
  - Resolves horizontal (x-y) blade wakes, stator-slot jets, baffle wakes, and
    off-center dual-mixer jet interference directly on the grid.
  - Does NOT resolve 3D axial pumping (u_z) from blade pitch angle or vertical
    dish recirculation (use Tab 7 2.5D r-z solver or Tab 1 3D OpenFOAM MRF export for 3D flow).
"""
import math
import numpy as np
from scipy.fft import dctn, idctn


def _thomas_batch(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Vectorized tridiagonal Thomas solver along axis=0 for 2D arrays (M, K)."""
    M = b.shape[0]
    c_p = np.empty_like(c)
    d_p = np.empty_like(d)
    inv_b0 = 1.0 / b[0]
    c_p[0] = c[0] * inv_b0
    d_p[0] = d[0] * inv_b0
    for i in range(1, M):
        inv_d = 1.0 / (b[i] - a[i] * c_p[i - 1])
        c_p[i] = c[i] * inv_d
        d_p[i] = (d[i] - a[i] * d_p[i - 1]) * inv_d
    x = np.empty_like(d)
    x[-1] = d_p[-1]
    for i in range(M - 2, -1, -1):
        x[i] = d_p[i] - c_p[i] * x[i + 1]
    return x


def _build_static_masks(
    X: np.ndarray,
    Y: np.ndarray,
    R_tank: float,
    n_baffles: int,
    baffle_width_ratio: float,
    enable_hs: bool,
    hx: float,
    hy: float,
    hs_d_rot: float,
    hs_gap: float,
    hs_stator_thick: float,
    hs_n_slots: int,
    hs_slot_ratio: float,
    dx: float,
):
    """Computes stationary 3x3 supersampled solid masks once: vessel wall, baffles, and stator ring."""
    sub = np.array([-1.0 / 3.0, 0.0, 1.0 / 3.0]) * dx
    chi_wall = np.zeros_like(X)
    chi_baff = np.zeros_like(X)
    chi_hs_stat = np.zeros_like(X)

    W_b = baffle_width_ratio * (2.0 * R_tank)
    t_baf_eff = max(0.012 * R_tank, 1.35 * dx)
    r_baf_in = R_tank - W_b

    r_hs_rot = 0.5 * hs_d_rot
    gap_eff = max(hs_gap, 0.85 * dx) if hs_gap > 0.0 else 0.0
    r_stat_in = r_hs_rot + gap_eff
    t_stat_eff = max(hs_stator_thick, 1.30 * dx)
    r_stat_out = r_stat_in + t_stat_eff

    baff_trig = []
    if n_baffles > 0:
        for kb in range(n_baffles):
            ab = (2.0 * np.pi * kb) / n_baffles + (np.pi / 4.0)
            baff_trig.append((math.cos(ab), math.sin(ab)))

    for ox in sub:
        for oy in sub:
            xs = X + ox
            ys = Y + oy
            chi_wall += (np.hypot(xs, ys) >= R_tank).astype(float)

            if baff_trig:
                b_hit = np.zeros_like(X, dtype=bool)
                for cb, sb in baff_trig:
                    xb = xs * cb + ys * sb
                    yb = -xs * sb + ys * cb
                    b_hit |= (xb >= r_baf_in) & (xb <= R_tank) & (np.abs(yb) <= 0.5 * t_baf_eff)
                chi_baff += b_hit.astype(float)

            if enable_hs:
                dxh = xs - hx
                dyh = ys - hy
                rh = np.hypot(dxh, dyh)
                in_stat = (rh >= r_stat_in) & (rh <= r_stat_out)
                if np.any(in_stat):
                    ang_s = np.arctan2(dyh[in_stat], dxh[in_stat])
                    sec_s = 2.0 * np.pi / max(hs_n_slots, 1)
                    phase_s = (ang_s % sec_s) / sec_s
                    chi_hs_stat[in_stat] += (phase_s >= hs_slot_ratio).astype(float)

    inv9 = 1.0 / 9.0
    chi_wall *= inv9
    chi_baff *= inv9
    chi_hs_stat *= inv9
    chi_stat = np.clip(chi_wall + chi_baff + chi_hs_stat, 0.0, 1.0)
    return chi_stat, chi_wall, chi_baff, chi_hs_stat, gap_eff, r_stat_in, r_stat_out


def _build_rotating_mask_bbox(
    X: np.ndarray,
    Y: np.ndarray,
    cx: float,
    cy: float,
    r_hub: float,
    r_out: float,
    n_blades: int,
    t_blade: float,
    blade_style: str,
    theta: float,
    dx: float,
) -> np.ndarray:
    """Fast 3x3 supersampled rotating blade+hub mask evaluated strictly inside local bounding box."""
    chi = np.zeros_like(X)
    if r_out <= 0.0:
        return chi

    pad = r_out + 1.5 * dx
    ix = np.where((X[:, 0] >= cx - pad) & (X[:, 0] <= cx + pad))[0]
    iy = np.where((Y[0, :] >= cy - pad) & (Y[0, :] <= cy + pad))[0]
    if len(ix) == 0 or len(iy) == 0:
        return chi

    i0, i1 = int(ix[0]), int(ix[-1]) + 1
    j0, j1 = int(iy[0]), int(iy[-1]) + 1
    Xb = X[i0:i1, j0:j1]
    Yb = Y[i0:i1, j0:j1]

    sub = np.array([-1.0 / 3.0, 0.0, 1.0 / 3.0]) * dx
    t_eff = max(t_blade, 0.95 * dx if n_blades >= 16 else 1.25 * dx)
    sec = 2.0 * np.pi / max(n_blades, 1)
    acc = np.zeros_like(Xb)

    for ox in sub:
        for oy in sub:
            dx_b = Xb + ox - cx
            dy_b = Yb + oy - cy
            rb = np.hypot(dx_b, dy_b)
            hit = rb <= r_hub
            in_ann = (rb > r_hub) & (rb <= r_out)
            if np.any(in_ann):
                ang = np.arctan2(dy_b[in_ann], dx_b[in_ann]) - theta
                r_ann = rb[in_ann]
                if blade_style == "swept_hydrofoil":
                    r_frac = np.clip((r_ann - r_hub) / max(r_out - r_hub, 1e-6), 0.0, 1.0)
                    sweep = -0.55 * (r_frac ** 1.35)
                else:
                    sweep = 0.0
                d_ang = ((ang - sweep + 0.5 * sec) % sec) - 0.5 * sec
                hit[in_ann] = (np.abs(d_ang) * np.maximum(r_ann, 1e-6)) <= (0.5 * t_eff)
            acc += hit.astype(float)

    chi[i0:i1, j0:j1] = acc / 9.0
    return chi


def solve_2d_xy_blade_cfd(
    cad_p,
    cfd_p,
    apparent_viscosity_fn,
    T_bulk_C: float = 25.0,
    grid_n: int = 128,
    n_steps: int = 180,
    rotation_mode: str = "Transient Rotating Blades (Moving IBM)",
    domain_mode: str = "Full Vessel (Dual Off-Center Mixers)",
    flow_mode: str = "Auto (Laminar / Turbulent RANS)",
    operating_case: str = "Both mixers",
    Re_eff_hint: float = None,
) -> dict:
    """
    Solves 2D horizontal (x-y) blade-resolved incompressible non-Newtonian Navier-Stokes
    directly on a staggered MAC grid with Brinkman immersed-boundary blades, stator slots,
    and wall baffles.
    """
    N = int(np.clip(grid_n, 48, 224))
    n_steps = max(int(n_steps), 1)
    moving = "Rotating" in rotation_mode or "Moving" in rotation_mode

    R_tank = 0.5 * float(cad_p.T)
    mx, my = cad_p.mag_xy()
    hx, hy = cad_p.hs_xy()

    # Physical presence vs active rotation
    has_mag_geom = bool(cad_p.enable_mag) and (domain_mode != "Zoom: High-Shear Rotor-Stator Head")
    has_hs_geom = bool(cad_p.enable_hs) and (domain_mode not in ("Zoom: Magnetic Impeller Head", "Zoom: NovAseptic Magnetic Head"))

    mag_rpm_eff = float(cad_p.mag_rpm) if (has_mag_geom and operating_case != "HSM only") else 0.0
    hs_rpm_eff = float(cad_p.hs_rpm) if (has_hs_geom and operating_case != "MAG only") else 0.0
    omega_mag = 2.0 * math.pi * (mag_rpm_eff / 60.0)
    omega_hs = 2.0 * math.pi * (hs_rpm_eff / 60.0)

    # Domain bounds
    if domain_mode == "Zoom: High-Shear Rotor-Stator Head" and cad_p.enable_hs:
        L_half = 0.5 * cad_p.hs_stator_od() * 1.65
        cx_dom, cy_dom = hx, hy
        is_zoom = True
    elif domain_mode in ("Zoom: Magnetic Impeller Head", "Zoom: NovAseptic Magnetic Head") and cad_p.enable_mag:
        L_half = 0.5 * float(cad_p.mag_D) * 1.85
        cx_dom, cy_dom = mx, my
        is_zoom = True
    else:
        L_half = R_tank * 1.04
        cx_dom, cy_dom = 0.0, 0.0
        is_zoom = False

    dx = (2.0 * L_half) / N
    xc = np.linspace(cx_dom - L_half + 0.5 * dx, cx_dom + L_half - 0.5 * dx, N)
    yc = np.linspace(cy_dom - L_half + 0.5 * dx, cy_dom + L_half - 0.5 * dx, N)
    xf = np.linspace(cx_dom - L_half, cx_dom + L_half, N + 1)
    yf = np.linspace(cy_dom - L_half, cy_dom + L_half, N + 1)

    Xc, Yc = np.meshgrid(xc, yc, indexing="ij")
    Xu, Yu = np.meshgrid(xf, yc, indexing="ij")
    Xv, Yv = np.meshgrid(xc, yf, indexing="ij")

    # Precompute stationary masks (vessel wall, baffles, stator cage)
    n_baf = int(cfd_p.n_baffles) if not is_zoom else 0
    chi_stat_u, _, _, _, gap_eff, r_stat_in, r_stat_out = _build_static_masks(
        Xu, Yu, R_tank, n_baf, float(cfd_p.baffle_width_ratio),
        has_hs_geom, hx, hy, float(cad_p.hs_d_rotor), float(cad_p.hs_gap),
        float(cad_p.hs_stator_thick), int(cad_p.hs_n_stator_slots), float(cad_p.hs_slot_ratio), dx,
    )
    chi_stat_v, _, _, _, _, _, _ = _build_static_masks(
        Xv, Yv, R_tank, n_baf, float(cfd_p.baffle_width_ratio),
        has_hs_geom, hx, hy, float(cad_p.hs_d_rotor), float(cad_p.hs_gap),
        float(cad_p.hs_stator_thick), int(cad_p.hs_n_stator_slots), float(cad_p.hs_slot_ratio), dx,
    )
    chi_stat_c, chi_wall_c, chi_baff_c, chi_hs_stat_c, _, _, _ = _build_static_masks(
        Xc, Yc, R_tank, n_baf, float(cfd_p.baffle_width_ratio),
        has_hs_geom, hx, hy, float(cad_p.hs_d_rotor), float(cad_p.hs_gap),
        float(cad_p.hs_stator_thick), int(cad_p.hs_n_stator_slots), float(cad_p.hs_slot_ratio), dx,
    )

    # Precompute solid rigid-body rotation velocity fields on MAC faces
    u_mag_f = -omega_mag * (Yu - my)
    v_mag_f = omega_mag * (Xv - mx)
    u_hs_f = -omega_hs * (Yu - hy)
    v_hs_f = omega_hs * (Xv - hx)

    # Turbulence closure activation factor
    T_K_field = np.full((N, N), float(T_bulk_C) + 273.15)
    if Re_eff_hint is None:
        mu_ref = float(apparent_viscosity_fn(np.array([50.0]), np.array([float(T_bulk_C) + 273.15]), cfd_p)[0])
        Re_m = cfd_p.rho * (mag_rpm_eff / 60.0) * (cad_p.mag_D**2) / max(mu_ref, 1e-5)
        Re_h = cfd_p.rho * (hs_rpm_eff / 60.0) * (cad_p.hs_d_rotor**2) / max(mu_ref, 1e-5)
        Re_eff = max(Re_m, 0.35 * Re_h)
    else:
        Re_eff = float(Re_eff_hint)

    if "Laminar" in flow_mode and "Auto" not in flow_mode:
        f_turb = 0.0
        active_closure = "Forced Laminar (ν_t = 0)"
    elif "Turbulent" in flow_mode and "Auto" not in flow_mode:
        f_turb = 1.0
        active_closure = "Forced 2D Smagorinsky LES (C_s = 0.17)"
    else:
        f_turb = float((Re_eff**2) / (Re_eff**2 + 200.0**2))
        if Re_eff < 10.0:
            active_closure = f"Auto: Laminar (Re = {Re_eff:.1f}, f_turb = {f_turb:.3f})"
        elif Re_eff < 1e4:
            active_closure = f"Auto: Transitional 2D Smagorinsky (Re = {Re_eff:.0f}, f_turb = {f_turb:.2f})"
        else:
            active_closure = f"Auto: Turbulent 2D Smagorinsky (Re = {Re_eff:.0f}, f_turb = {f_turb:.2f})"

    # Precompute DCT-II eigenvalues for exact Neumann pressure Poisson solve
    kx = np.arange(N)[:, None]
    ky = np.arange(N)[None, :]
    lam_p = (2.0 * np.cos(np.pi * kx / N) - 2.0 + 2.0 * np.cos(np.pi * ky / N) - 2.0) / (dx * dx)
    lam_p[0, 0] = 1.0

    u = np.zeros((N + 1, N))
    v = np.zeros((N, N + 1))
    phi = np.zeros((N, N))

    v_tip_mag = 0.5 * float(cad_p.mag_D) * omega_mag
    v_tip_hs = 0.5 * float(cad_p.hs_d_rotor) * omega_hs
    v_tip_max = max(v_tip_mag, v_tip_hs)

    def get_rotating_masks(tm: float, th: float):
        cm_u = _build_rotating_mask_bbox(
            Xu, Yu, mx, my, 0.5 * float(cad_p.mag_d_hub), 0.5 * float(cad_p.mag_D),
            int(cad_p.mag_n_blades), float(cad_p.mag_t_blade), str(cad_p.mag_blade_style), tm, dx,
        ) if has_mag_geom else np.zeros_like(Xu)
        cm_v = _build_rotating_mask_bbox(
            Xv, Yv, mx, my, 0.5 * float(cad_p.mag_d_hub), 0.5 * float(cad_p.mag_D),
            int(cad_p.mag_n_blades), float(cad_p.mag_t_blade), str(cad_p.mag_blade_style), tm, dx,
        ) if has_mag_geom else np.zeros_like(Xv)
        ch_u = _build_rotating_mask_bbox(
            Xu, Yu, hx, hy, 0.26 * float(cad_p.hs_d_rotor), 0.5 * float(cad_p.hs_d_rotor),
            int(cad_p.hs_n_rotor_blades), float(cad_p.hs_t_rotor_blade), "flat_pitched", th, dx,
        ) if has_hs_geom else np.zeros_like(Xu)
        ch_v = _build_rotating_mask_bbox(
            Xv, Yv, hx, hy, 0.26 * float(cad_p.hs_d_rotor), 0.5 * float(cad_p.hs_d_rotor),
            int(cad_p.hs_n_rotor_blades), float(cad_p.hs_t_rotor_blade), "flat_pitched", th, dx,
        ) if has_hs_geom else np.zeros_like(Xv)

        cu = np.clip(chi_stat_u + cm_u + ch_u, 0.0, 1.0)
        cv = np.clip(chi_stat_v + cm_v + ch_v, 0.0, 1.0)
        usu = (cm_u * u_mag_f + ch_u * u_hs_f) / np.maximum(chi_stat_u + cm_u + ch_u, 1e-12)
        vsv = (cm_v * v_mag_f + ch_v * v_hs_f) / np.maximum(chi_stat_v + cm_v + ch_v, 1e-12)
        return cu, cv, cm_u, cm_v, ch_u, ch_v, usu, vsv

    # Degenerate zero-RPM fast exit (preserves exact geometry preview with zero flow)
    if v_tip_max < 1e-9:
        chi_mag_c = _build_rotating_mask_bbox(
            Xc, Yc, mx, my, 0.5 * float(cad_p.mag_d_hub), 0.5 * float(cad_p.mag_D),
            int(cad_p.mag_n_blades), float(cad_p.mag_t_blade), str(cad_p.mag_blade_style), 0.0, dx,
        ) if has_mag_geom else np.zeros_like(Xc)
        chi_hsr_c = _build_rotating_mask_bbox(
            Xc, Yc, hx, hy, 0.26 * float(cad_p.hs_d_rotor), 0.5 * float(cad_p.hs_d_rotor),
            int(cad_p.hs_n_rotor_blades), float(cad_p.hs_t_rotor_blade), "flat_pitched", 0.0, dx,
        ) if has_hs_geom else np.zeros_like(Xc)
        chi_tot_c = np.clip(chi_stat_c + chi_mag_c + chi_hsr_c, 0.0, 1.0)
        mu0 = apparent_viscosity_fn(np.full((N, N), 1e-3), T_K_field, cfd_p)
        zeros = np.zeros((N, N))
        return {
            "x_mm": xc * 1000.0, "y_mm": yc * 1000.0, "dx_mm": dx * 1000.0,
            "u": zeros, "v": zeros, "v_mag": zeros, "omega_z": zeros,
            "gamma_xy": zeros, "p_pa": zeros, "mu_pa_s": mu0, "nu_ratio": zeros,
            "chi_tot": chi_tot_c, "chi_wall": chi_wall_c, "chi_baff": chi_baff_c,
            "chi_mag": chi_mag_c, "chi_hs_rot": chi_hsr_c, "chi_hs_stat": chi_hs_stat_c,
            "fluid_mask": chi_tot_c < 0.5,
            "t_hist_ms": np.array([0.0]), "ke_hist": np.array([0.0]),
            "M_mag_hist": np.array([0.0]), "M_hs_hist": np.array([0.0]),
            "M_mag_per_m": 0.0, "M_hs_per_m": 0.0, "P_mag_2d_W": 0.0, "P_hs_2d_W": 0.0,
            "max_div": 0.0, "noslip_err_pct": 0.0, "dead_zone_pct": 100.0,
            "v_avg_fluid": 0.0, "v_max_fluid": 0.0, "gamma_max_fluid": 0.0, "gamma_avg_fluid": 0.0,
            "t_sim_s": 0.0, "mag_revs": 0.0, "hs_revs": 0.0, "dt_s": 0.0,
            "gap_nominal_mm": float(cad_p.hs_gap) * 1000.0, "gap_resolved_mm": gap_eff * 1000.0,
            "gap_cells": (gap_eff / dx) if has_hs_geom else 0.0,
            "active_closure": active_closure, "domain_mode": domain_mode, "rotation_mode": rotation_mode,
            "operating_case": operating_case, "n_steps": 0, "grid_n": N,
        }

    # CFL-stable time step sized to peak blade tip speed
    dt = min(0.35 * dx / v_tip_max, 0.004)
    eta = 0.12 * dt
    theta_mag, theta_hs, t_sim = 0.0, 0.0, 0.0
    rho = float(cfd_p.rho)

    cu, cv, cm_u, cm_v, ch_u, ch_v, usu, vsv = get_rotating_masks(0.0, 0.0)
    t_hist_ms, ke_hist, M_mag_hist, M_hs_hist = [], [], [], []
    fluid_static = chi_wall_c < 0.5

    for step in range(n_steps):
        if moving and step > 0:
            cu, cv, cm_u, cm_v, ch_u, ch_v, usu, vsv = get_rotating_masks(theta_mag, theta_hs)

        # Cell-center 2D strain rate & variable Herschel-Bulkley + Smagorinsky eddy viscosity
        uc = 0.5 * (u[:-1, :] + u[1:, :])
        vc = 0.5 * (v[:, :-1] + v[:, 1:])
        du_dx = (u[1:, :] - u[:-1, :]) / dx
        dv_dy = (v[:, 1:] - v[:, :-1]) / dx
        du_dy = np.gradient(uc, dx, axis=1)
        dv_dx = np.gradient(vc, dx, axis=0)
        gamma_c = np.sqrt(np.maximum(2.0 * (du_dx**2 + dv_dy**2) + (du_dy + dv_dx) ** 2, 1e-8))
        nu_lam = apparent_viscosity_fn(gamma_c, T_K_field, cfd_p) / rho
        nu_t = f_turb * ((0.17 * dx) ** 2) * gamma_c
        nu_c = np.minimum(nu_lam + nu_t, 0.5)

        # 1. Conservative Upwind Advection on staggered MAC faces
        u_int = u[1:-1, 1:-1]
        v_at_u = 0.25 * (v[:-1, 1:-2] + v[1:, 1:-2] + v[:-1, 2:-1] + v[1:, 2:-1])
        adv_u = (
            np.maximum(u_int, 0.0) * (u_int - u[:-2, 1:-1]) / dx
            + np.minimum(u_int, 0.0) * (u[2:, 1:-1] - u_int) / dx
            + np.maximum(v_at_u, 0.0) * (u_int - u[1:-1, :-2]) / dx
            + np.minimum(v_at_u, 0.0) * (u[1:-1, 2:] - u_int) / dx
        )

        v_int = v[1:-1, 1:-1]
        u_at_v = 0.25 * (u[1:-2, :-1] + u[1:-2, 1:] + u[2:-1, :-1] + u[2:-1, 1:])
        adv_v = (
            np.maximum(u_at_v, 0.0) * (v_int - v[:-2, 1:-1]) / dx
            + np.minimum(u_at_v, 0.0) * (v[2:, 1:-1] - v_int) / dx
            + np.maximum(v_int, 0.0) * (v_int - v[1:-1, :-2]) / dx
            + np.minimum(v_int, 0.0) * (v[1:-1, 2:] - v_int) / dx
        )

        u_star = u.copy()
        v_star = v.copy()
        u_star[1:-1, 1:-1] -= dt * adv_u
        v_star[1:-1, 1:-1] -= dt * adv_v

        # 2. Implicit ADI variable-viscosity diffusion + implicit Brinkman volume penalization
        nu_u = 0.5 * (nu_c[:-1, 1:-1] + nu_c[1:, 1:-1])
        rx_u = (dt / (dx * dx)) * nu_u
        pen_u = (dt / eta) * cu[1:-1, 1:-1]
        u_mid = _thomas_batch(
            -rx_u, 1.0 + 2.0 * rx_u + 0.5 * pen_u, -rx_u,
            u_star[1:-1, 1:-1] + 0.5 * pen_u * usu[1:-1, 1:-1],
        )
        ry_u = rx_u.T
        pen_uy = pen_u.T
        u_star[1:-1, 1:-1] = _thomas_batch(
            -ry_u, 1.0 + 2.0 * ry_u + 0.5 * pen_uy, -ry_u,
            u_mid.T + 0.5 * pen_uy * usu[1:-1, 1:-1].T,
        ).T

        nu_v = 0.5 * (nu_c[1:-1, :-1] + nu_c[1:-1, 1:])
        rx_v = (dt / (dx * dx)) * nu_v
        pen_v = (dt / eta) * cv[1:-1, 1:-1]
        v_mid = _thomas_batch(
            -rx_v, 1.0 + 2.0 * rx_v + 0.5 * pen_v, -rx_v,
            v_star[1:-1, 1:-1] + 0.5 * pen_v * vsv[1:-1, 1:-1],
        )
        ry_v = rx_v.T
        pen_vy = pen_v.T
        v_star[1:-1, 1:-1] = _thomas_batch(
            -ry_v, 1.0 + 2.0 * ry_v + 0.5 * pen_vy, -ry_v,
            v_mid.T + 0.5 * pen_vy * vsv[1:-1, 1:-1].T,
        ).T

        # Zero normal velocity on outer box; free-slip on tangential outer boundaries of zoomed window
        u_star[0, :] = 0.0
        u_star[-1, :] = 0.0
        v_star[:, 0] = 0.0
        v_star[:, -1] = 0.0
        if is_zoom:
            u_star[:, 0] = u_star[:, 1]
            u_star[:, -1] = u_star[:, -2]
            v_star[0, :] = v_star[1, :]
            v_star[-1, :] = v_star[-2, :]
        else:
            u_star[:, 0] = 0.0
            u_star[:, -1] = 0.0
            v_star[0, :] = 0.0
            v_star[-1, :] = 0.0

        # Pre-projection Brinkman hydrodynamic torque per unit blade height [N*m/m]
        m_mag = float(
            rho * np.sum((cm_u / eta) * (-(Yu - my) * (usu - u_star)) * dx * dx)
            + rho * np.sum((cm_v / eta) * ((Xv - mx) * (vsv - v_star)) * dx * dx)
        ) if (has_mag_geom and omega_mag > 0.0) else 0.0
        m_hs = float(
            rho * np.sum((ch_u / eta) * (-(Yu - hy) * (usu - u_star)) * dx * dx)
            + rho * np.sum((ch_v / eta) * ((Xv - hx) * (vsv - v_star)) * dx * dx)
        ) if (has_hs_geom and omega_hs > 0.0) else 0.0

        # 3. Exact DCT-II Pressure Projection (discrete div(u) == 0 to machine precision)
        div_star = (u_star[1:, :] - u_star[:-1, :]) / dx + (v_star[:, 1:] - v_star[:, :-1]) / dx
        phi_hat = dctn(div_star / dt, type=2, norm="ortho") / lam_p
        phi_hat[0, 0] = 0.0
        phi = idctn(phi_hat, type=2, norm="ortho")

        u[1:-1, :] = u_star[1:-1, :] - dt * (phi[1:, :] - phi[:-1, :]) / dx
        v[:, 1:-1] = v_star[:, 1:-1] - dt * (phi[:, 1:] - phi[:, :-1]) / dx
        u[0, :] = 0.0
        u[-1, :] = 0.0
        v[:, 0] = 0.0
        v[:, -1] = 0.0

        t_sim += dt
        if moving:
            theta_mag += omega_mag * dt
            theta_hs += omega_hs * dt

        if (step % 4 == 0) or (step == n_steps - 1):
            uc_s = 0.5 * (u[:-1, :] + u[1:, :])
            vc_s = 0.5 * (v[:, :-1] + v[:, 1:])
            t_hist_ms.append(t_sim * 1000.0)
            ke_hist.append(float(0.5 * rho * np.sum((uc_s**2 + vc_s**2) * fluid_static) * dx * dx))
            M_mag_hist.append(m_mag)
            M_hs_hist.append(m_hs)

    # Final post-processing at cell centers
    uc = 0.5 * (u[:-1, :] + u[1:, :])
    vc = 0.5 * (v[:, :-1] + v[:, 1:])
    vmag = np.hypot(uc, vc)

    du_dx = (u[1:, :] - u[:-1, :]) / dx
    dv_dy = (v[:, 1:] - v[:, :-1]) / dx
    du_dy = np.gradient(uc, dx, axis=1)
    dv_dx = np.gradient(vc, dx, axis=0)
    omega_z = dv_dx - du_dy
    gamma_xy = np.sqrt(np.maximum(2.0 * (du_dx**2 + dv_dy**2) + (du_dy + dv_dx) ** 2, 0.0))
    mu_app = apparent_viscosity_fn(np.maximum(gamma_xy, 1e-4), T_K_field, cfd_p)
    nu_lam_fin = mu_app / rho
    nu_t_fin = f_turb * ((0.17 * dx) ** 2) * gamma_xy
    nu_ratio = nu_t_fin / np.maximum(nu_lam_fin, 1e-9)

    # Final cell-center solid masks for visualization & fluid-only metrics
    theta_mag_end = theta_mag - (omega_mag * dt if moving else 0.0)
    theta_hs_end = theta_hs - (omega_hs * dt if moving else 0.0)
    chi_mag_c = _build_rotating_mask_bbox(
        Xc, Yc, mx, my, 0.5 * float(cad_p.mag_d_hub), 0.5 * float(cad_p.mag_D),
        int(cad_p.mag_n_blades), float(cad_p.mag_t_blade), str(cad_p.mag_blade_style), theta_mag_end, dx,
    ) if has_mag_geom else np.zeros_like(Xc)
    chi_hsr_c = _build_rotating_mask_bbox(
        Xc, Yc, hx, hy, 0.26 * float(cad_p.hs_d_rotor), 0.5 * float(cad_p.hs_d_rotor),
        int(cad_p.hs_n_rotor_blades), float(cad_p.hs_t_rotor_blade), "flat_pitched", theta_hs_end, dx,
    ) if has_hs_geom else np.zeros_like(Xc)
    chi_tot_c = np.clip(chi_stat_c + chi_mag_c + chi_hsr_c, 0.0, 1.0)
    fluid_mask = chi_tot_c < 0.5

    # Zero-mean gauge pressure inside fluid
    p_pa = rho * phi
    if np.any(fluid_mask):
        p_pa = p_pa - float(np.mean(p_pa[fluid_mask]))

    # Blade no-slip verification inside active solid rotor cores
    err_list = []
    if has_mag_geom and omega_mag > 0.0:
        m_sol = chi_mag_c > 0.85
        if np.any(m_sol):
            us_m = -omega_mag * (Yc[m_sol] - my)
            vs_m = omega_mag * (Xc[m_sol] - mx)
            err_list.append(float(np.mean(np.hypot(uc[m_sol] - us_m, vc[m_sol] - vs_m)) / max(v_tip_mag, 1e-6)))
    if has_hs_geom and omega_hs > 0.0:
        h_sol = chi_hsr_c > 0.85
        if np.any(h_sol):
            us_h = -omega_hs * (Yc[h_sol] - hy)
            vs_h = omega_hs * (Xc[h_sol] - hx)
            err_list.append(float(np.mean(np.hypot(uc[h_sol] - us_h, vc[h_sol] - vs_h)) / max(v_tip_hs, 1e-6)))
    noslip_err_pct = 100.0 * (max(err_list) if err_list else 0.0)

    div_max = float(np.max(np.abs(du_dx + dv_dy)))

    tail = max(len(M_mag_hist) // 5, 1)
    M_mag_avg = float(np.mean(M_mag_hist[-tail:]))
    M_hs_avg = float(np.mean(M_hs_hist[-tail:]))
    h_mag_eff = float(cfd_p.blade_width_mag)
    h_hs_eff = float(cad_p.hs_h_rotor)
    P_mag_2d = max(M_mag_avg * h_mag_eff * omega_mag, 0.0)
    P_hs_2d = max(M_hs_avg * h_hs_eff * omega_hs, 0.0)

    v_fl = vmag[fluid_mask]
    g_fl = gamma_xy[fluid_mask]
    dead_pct = float(100.0 * np.mean(v_fl < float(cfd_p.v_dead_crit))) if len(v_fl) > 0 else 100.0

    return {
        "x_mm": xc * 1000.0,
        "y_mm": yc * 1000.0,
        "dx_mm": dx * 1000.0,
        "u": uc,
        "v": vc,
        "v_mag": vmag,
        "omega_z": omega_z,
        "gamma_xy": gamma_xy,
        "p_pa": p_pa,
        "mu_pa_s": mu_app,
        "nu_ratio": nu_ratio,
        "chi_tot": chi_tot_c,
        "chi_wall": chi_wall_c,
        "chi_baff": chi_baff_c,
        "chi_mag": chi_mag_c,
        "chi_hs_rot": chi_hsr_c,
        "chi_hs_stat": chi_hs_stat_c,
        "fluid_mask": fluid_mask,
        "t_hist_ms": np.array(t_hist_ms),
        "ke_hist": np.array(ke_hist),
        "M_mag_hist": np.array(M_mag_hist),
        "M_hs_hist": np.array(M_hs_hist),
        "M_mag_per_m": M_mag_avg,
        "M_hs_per_m": M_hs_avg,
        "P_mag_2d_W": P_mag_2d,
        "P_hs_2d_W": P_hs_2d,
        "max_div": div_max,
        "noslip_err_pct": noslip_err_pct,
        "dead_zone_pct": dead_pct,
        "v_avg_fluid": float(np.mean(v_fl)) if len(v_fl) > 0 else 0.0,
        "v_max_fluid": float(np.max(v_fl)) if len(v_fl) > 0 else 0.0,
        "gamma_max_fluid": float(np.max(g_fl)) if len(g_fl) > 0 else 0.0,
        "gamma_avg_fluid": float(np.mean(g_fl)) if len(g_fl) > 0 else 0.0,
        "t_sim_s": t_sim,
        "mag_revs": (omega_mag * t_sim) / (2.0 * math.pi),
        "hs_revs": (omega_hs * t_sim) / (2.0 * math.pi),
        "dt_s": dt,
        "gap_nominal_mm": float(cad_p.hs_gap) * 1000.0,
        "gap_resolved_mm": gap_eff * 1000.0,
        "gap_cells": (gap_eff / dx) if has_hs_geom else 0.0,
        "active_closure": active_closure,
        "domain_mode": domain_mode,
        "rotation_mode": rotation_mode,
        "operating_case": operating_case,
        "n_steps": n_steps,
        "grid_n": N,
    }
