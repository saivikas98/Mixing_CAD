from dataclasses import dataclass
import math
from typing import Any

import cadquery as cq
import numpy as np

from .params import BottomMixerVesselParams


@dataclass
class BuildResult:
    params: BottomMixerVesselParams
    shapes: dict[str, Any]
    stl_parts: dict[str, list[tuple[str, np.ndarray, np.ndarray]]]
    metadata: dict[str, Any]


def _tessellate_np(shape_obj: Any, lin_tol: float, ang_tol: float) -> tuple[np.ndarray, np.ndarray]:
    shape = shape_obj.val() if hasattr(shape_obj, "val") else shape_obj
    verts, tris = shape.tessellate(lin_tol, ang_tol)
    v_arr = np.array([(v.x, v.y, v.z) for v in verts], dtype=np.float64)
    t_arr = np.array(tris, dtype=np.int32)
    return v_arr, t_arr


def _split_vessel_patches(
    verts: np.ndarray, tris: np.ndarray, liquid_height: float
) -> tuple[np.ndarray, np.ndarray]:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    z_avg = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    normals = np.cross(v1 - v0, v2 - v0)
    mags = np.linalg.norm(normals, axis=1)
    valid = mags > 1e-18
    nz = np.zeros_like(mags)
    nz[valid] = normals[valid, 2] / mags[valid]
    is_top = valid & (z_avg > liquid_height - 1e-5) & (nz > 0.9)
    return tris[valid & ~is_top], tris[is_top]


def _build_swept_hydrofoil_blade(p: BottomMixerVesselParams, z_blade_mid: float) -> cq.Workplane:
    """4-station multi-section loft forming a NovAseptic-style swept, twisted hydrofoil blade."""
    r_hub = p.mag_d_hub / 2.0
    r_tip = p.mag_D / 2.0
    r_root = 0.78 * r_hub
    span = r_tip - r_root

    max_chord = min(0.68 * p.mag_h_head, 0.42 * p.mag_D)
    t0 = max(p.mag_t_blade, 0.002)

    stations = [
        (0.00, 0.56, 1.25, +12.0,  0.00, -0.02),
        (0.38, 0.88, 1.05,  +4.0, -0.08,  0.00),
        (0.76, 1.00, 0.90,  -4.0, -0.18, +0.02),
        (1.00, 0.58, 0.75,  -9.0, -0.24, +0.03),
    ]

    wires = []
    for frac, c_rat, t_rat, dpitch, sw_rat, z_rat in stations:
        r_i = r_root + frac * span
        chord_i = max(t0 * 2.2, c_rat * max_chord)
        thick_i = max(0.0018, t_rat * t0)
        pitch_i = max(10.0, min(75.0, p.mag_blade_angle_deg + dpitch))
        sweep_y = sw_rat * max_chord
        z_i = z_blade_mid + z_rat * p.mag_h_head

        wire = (
            cq.Workplane("YZ")
            .transformed(offset=(sweep_y, z_i, r_i), rotate=(0.0, 0.0, pitch_i))
            .slot2D(chord_i, thick_i)
            .val()
        )
        wires.append(wire)

    blade_solid = cq.Solid.makeLoft(wires, ruled=False)
    return cq.Workplane("XY").newObject([blade_solid])


def _build_novaseptic_magnetic_mixer(p: BottomMixerVesselParams):
    """Builds NovAseptic GMP bottom-mount magnetic mixer + MRF zone at (cx, cy)."""
    cx, cy = p.mag_xy()
    z_local = p.z_dish_at_r(abs(p.mag_radial_offset))

    # 1. Stationary welded tank plate (GM#/33) + inner bearing pedestal
    z_base_bot = z_local - 0.02 * p.T
    z_base_top = z_local + p.mag_base_h
    tank_plate = (
        cq.Workplane("XY")
        .circle(p.mag_base_d / 2.0)
        .extrude(z_base_top - z_base_bot)
        .translate((cx, cy, z_base_bot))
    )
    pedestal_r = min(0.40 * (p.mag_d_hub / 2.0), 0.35 * (p.mag_base_d / 2.0))
    pedestal_top = z_base_top + p.mag_clearance + 0.15 * p.mag_h_head
    pedestal = (
        cq.Workplane("XY")
        .circle(pedestal_r)
        .extrude(pedestal_top - z_base_bot)
        .translate((cx, cy, z_base_bot))
    )
    mag_base = tank_plate.union(pedestal)

    # 2. Stepped conical magnet rotor hub + central retention nose cap
    z_head_bot = z_base_top + p.mag_clearance
    H_h = p.mag_h_head
    r_hub = p.mag_d_hub / 2.0

    profile_pts = [
        (0.0, 0.0),
        (r_hub, 0.0),
        (r_hub, 0.36 * H_h),
        (0.88 * r_hub, 0.42 * H_h),
        (0.88 * r_hub, 0.56 * H_h),
        (0.56 * r_hub, 0.76 * H_h),
        (0.36 * r_hub, 0.79 * H_h),
        (0.32 * r_hub, 0.88 * H_h),
        (0.16 * r_hub, 0.97 * H_h),
        (0.0, H_h),
    ]
    hub_wp = cq.Workplane("XZ").moveTo(*profile_pts[0])
    for pt in profile_pts[1:]:
        hub_wp = hub_wp.lineTo(*pt)
    hub = hub_wp.close().revolve(360, (0, 0), (0, 1))

    # 3. Blades
    z_blade_mid = 0.44 * H_h
    if p.mag_blade_style == "swept_hydrofoil":
        base_blade = _build_swept_hydrofoil_blade(p, z_blade_mid)
    else:
        r_start = 0.78 * r_hub
        blade_len = (p.mag_D / 2.0) - r_start
        w_blade = 0.42 * H_h
        base_blade = (
            cq.Workplane("XY")
            .box(blade_len, p.mag_t_blade, w_blade, centered=(False, True, True))
            .rotate((0, 0, 0), (1, 0, 0), p.mag_blade_angle_deg)
            .translate((r_start, 0, z_blade_mid))
        )

    impeller = hub
    for i in range(p.mag_n_blades):
        ang = i * (360.0 / p.mag_n_blades)
        impeller = impeller.union(base_blade.rotate((0, 0, 0), (0, 0, 1), ang))

    impeller = impeller.translate((cx, cy, z_head_bot))

    # 4. MRF / AMI Rotating Zone
    r_mrf = (p.mag_D / 2.0) + max(0.008, 0.08 * p.mag_D)
    z_mrf_bot = z_base_top + max(0.002, 0.35 * p.mag_clearance)
    z_mrf_top = z_head_bot + H_h + max(0.008, 0.12 * H_h)

    mrf = (
        cq.Workplane("XY")
        .circle(r_mrf)
        .extrude(z_mrf_top - z_mrf_bot)
        .translate((cx, cy, z_mrf_bot))
    )

    info = {
        "model": p.mag_model_name,
        "origin": (cx, cy, z_head_bot + z_blade_mid),
        "axis": (0.0, 0.0, 1.0),
        "omega": p.mag_rpm * 2.0 * math.pi / 60.0,
        "rpm": p.mag_rpm,
        "tip_speed": p.mag_tip_speed(),
        "r_mrf": r_mrf,
        "z_mrf": (z_mrf_bot, z_mrf_top),
    }
    return impeller, mag_base, mrf, info


def _build_ika_ute_high_shear_mixer(p: BottomMixerVesselParams):
    """Builds an IKA ULTRA-TURRAX® UTE bottom-entry rotor-stator disperser at (cx, cy)."""
    cx, cy = p.hs_xy()
    z_local = p.z_dish_at_r(abs(p.hs_radial_offset))
    z_rot_bot = z_local + p.hs_clearance
    z_rot_top = z_rot_bot + p.hs_h_rotor
    z_rot_center = 0.5 * (z_rot_bot + z_rot_top)

    r_rot = p.hs_d_rotor / 2.0
    r_stat_in = r_rot + p.hs_gap
    r_stat_out = r_stat_in + p.hs_stator_thick

    # 1. Rotating inner toothed rotor
    r_hub = 0.42 * r_rot
    rotor = (
        cq.Workplane("XY")
        .circle(r_hub)
        .extrude(p.hs_h_rotor)
        .translate((0, 0, -p.hs_h_rotor / 2.0))
    )
    r_start = 0.82 * r_hub
    blade_len = r_rot - r_start
    base_blade = (
        cq.Workplane("XY")
        .box(blade_len, p.hs_t_rotor_blade, p.hs_h_rotor, centered=(False, True, True))
        .translate((r_start, 0, 0))
    )
    for i in range(p.hs_n_rotor_blades):
        rotor = rotor.union(
            base_blade.rotate((0, 0, 0), (0, 0, 1), i * (360.0 / p.hs_n_rotor_blades))
        )
    rotor = rotor.translate((cx, cy, z_rot_center))

    # 2. Stationary bottom mounting flange + seal neck column + slotted stator cage
    z_base_bot = z_local - 0.02 * p.T
    z_base_top = z_local + p.hs_base_h
    flange = (
        cq.Workplane("XY")
        .circle(max(p.hs_base_d / 2.0, r_stat_out))
        .extrude(z_base_top - z_base_bot)
        .translate((0, 0, z_base_bot))
    )

    z_stator_base = z_rot_bot - 0.004
    neck_r = min(r_stat_out * 0.82, max(r_hub * 1.15, r_stat_in * 0.72))
    neck = (
        cq.Workplane("XY")
        .circle(neck_r)
        .extrude(z_stator_base - z_base_bot)
        .translate((0, 0, z_base_bot))
    )

    stator_floor = (
        cq.Workplane("XY")
        .circle(r_stat_out)
        .extrude(0.005)
        .translate((0, 0, z_stator_base - 0.003))
    )

    h_stator_ring = (z_rot_top + 0.005) - z_stator_base
    stator_ring = (
        cq.Workplane("XY")
        .circle(r_stat_out)
        .circle(r_stat_in)
        .extrude(h_stator_ring)
        .translate((0, 0, z_stator_base))
    )

    slot_h = max(0.006, p.hs_h_rotor * 0.86)
    slot_z_bot = z_rot_center - slot_h / 2.0
    circ_in = 2.0 * math.pi * r_stat_in
    slot_w = (circ_in / p.hs_n_stator_slots) * p.hs_slot_ratio
    cut_radial = p.hs_stator_thick + 0.010

    slot_cutter = (
        cq.Workplane("XY")
        .box(cut_radial, slot_w, slot_h, centered=(False, True, False))
        .translate((r_stat_in - 0.005, 0, slot_z_bot))
    )
    for i in range(p.hs_n_stator_slots):
        ang = i * (360.0 / p.hs_n_stator_slots)
        stator_ring = stator_ring.cut(slot_cutter.rotate((0, 0, 0), (0, 0, 1), ang))

    top_shroud = (
        cq.Workplane("XY")
        .circle(r_stat_out)
        .circle(r_rot * 0.72)
        .extrude(0.005)
        .translate((0, 0, z_stator_base + h_stator_ring))
    )

    stator = (
        flange.union(neck)
        .union(stator_floor)
        .union(stator_ring)
        .union(top_shroud)
        .translate((cx, cy, 0))
    )

    # 3. Precision MRF / AMI rotating zone strictly inside the rotor-stator shear gap
    r_mrf = r_rot + 0.5 * p.hs_gap
    z_mrf_bot = max(z_stator_base + 0.0025, z_rot_bot - 0.001)
    z_mrf_top = z_rot_top + 0.002

    mrf = (
        cq.Workplane("XY")
        .circle(r_mrf)
        .extrude(z_mrf_top - z_mrf_bot)
        .translate((cx, cy, z_mrf_bot))
    )

    info = {
        "model": p.hs_model_name,
        "origin": (cx, cy, z_rot_center),
        "axis": (0.0, 0.0, 1.0),
        "omega": p.hs_rpm * 2.0 * math.pi / 60.0,
        "rpm": p.hs_rpm,
        "tip_speed": p.hs_tip_speed(),
        "r_mrf": r_mrf,
        "z_mrf": (z_mrf_bot, z_mrf_top),
        "stator_od": 2.0 * r_stat_out,
    }
    return rotor, stator, mrf, info


def build_bottom_mixer_assembly(p: BottomMixerVesselParams) -> BuildResult:
    p.validate()
    R = p.R
    dish_depth = p.dish_depth

    if p.bottom_type == "flat":
        vessel = cq.Workplane("XY").circle(R).extrude(p.H)
    else:
        vessel = (
            cq.Workplane("XZ")
            .moveTo(0, 0)
            .ellipseArc(R, dish_depth, angle1=270, angle2=360, startAtCurrent=True)
            .lineTo(R, p.H)
            .lineTo(0, p.H)
            .close()
            .revolve(360, (0, 0), (0, 1))
        )

    shapes: dict[str, Any] = {"vessel": vessel}
    stl_parts: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}

    v_ves, t_ves = _tessellate_np(vessel, p.lin_tol, p.ang_tol)
    wall_tris, top_tris = _split_vessel_patches(v_ves, t_ves, p.H)
    stl_parts["vessel.stl"] = [
        ("vesselWall", v_ves, wall_tris),
        ("liquidSurface", v_ves, top_tris),
    ]

    mrf_zones: dict[str, dict[str, Any]] = {}

    if p.enable_mag:
        mag_imp, mag_base, mag_mrf, mag_info = _build_novaseptic_magnetic_mixer(p)
        shapes["magImpeller"] = mag_imp
        shapes["magBase"] = mag_base
        shapes["rotatingZone_mag"] = mag_mrf

        v_mi, t_mi = _tessellate_np(mag_imp, p.lin_tol, p.ang_tol)
        v_mb, t_mb = _tessellate_np(mag_base, p.lin_tol, p.ang_tol)
        v_mm, t_mm = _tessellate_np(mag_mrf, p.lin_tol, p.ang_tol)
        stl_parts["magImpeller.stl"] = [("magImpeller", v_mi, t_mi)]
        stl_parts["magBase.stl"] = [("magBase", v_mb, t_mb)]
        stl_parts["rotatingZone_mag.stl"] = [("rotatingZone_mag", v_mm, t_mm)]
        mrf_zones["MRFZone_mag"] = mag_info

    if p.enable_hs:
        hs_rotor, hs_stator, hs_mrf, hs_info = _build_ika_ute_high_shear_mixer(p)
        shapes["hsRotor"] = hs_rotor
        shapes["hsStator"] = hs_stator
        shapes["rotatingZone_hs"] = hs_mrf

        v_hr, t_hr = _tessellate_np(hs_rotor, p.lin_tol, p.ang_tol)
        v_hs, t_hs = _tessellate_np(hs_stator, p.lin_tol, p.ang_tol)
        v_hm, t_hm = _tessellate_np(hs_mrf, p.lin_tol, p.ang_tol)
        stl_parts["hsRotor.stl"] = [("hsRotor", v_hr, t_hr)]
        stl_parts["hsStator.stl"] = [("hsStator", v_hs, t_hs)]
        stl_parts["rotatingZone_hs.stl"] = [("rotatingZone_hs", v_hm, t_hm)]
        mrf_zones["MRFZone_hs"] = hs_info

    location_in_mesh = (0.0, 0.0, 0.72 * p.H)
    tri_counts = {
        fname: sum(len(tris) for _, _, tris in regions)
        for fname, regions in stl_parts.items()
    }

    mx, my = p.mag_xy()
    hx, hy = p.hs_xy()

    metadata = {
        "volume_m3": p.liquid_volume_m3(),
        "volume_L": p.liquid_volume_m3() * 1000.0,
        "location_in_mesh": location_in_mesh,
        "mrf_zones": mrf_zones,
        "mag_xy_mm": (mx * 1000.0, my * 1000.0),
        "hs_xy_mm": (hx * 1000.0, hy * 1000.0),
        "center_distance_mm": math.hypot(mx - hx, my - hy) * 1000.0,
        "block_bounds": {
            "xmin": -R * 1.15,
            "xmax": R * 1.15,
            "ymin": -R * 1.15,
            "ymax": R * 1.15,
            "zmin": -0.05 * p.T,
            "zmax": p.H * 1.15,
        },
        "triangle_counts": tri_counts,
        "enable_mag": p.enable_mag,
        "enable_hs": p.enable_hs,
        "mag_model_name": p.mag_model_name,
        "hs_model_name": p.hs_model_name,
        "mag_tip_speed": p.mag_tip_speed() if p.enable_mag else 0.0,
        "hs_tip_speed": p.hs_tip_speed() if p.enable_hs else 0.0,
        "hs_stator_od_mm": p.hs_stator_od() * 1000.0,
    }

    return BuildResult(params=p, shapes=shapes, stl_parts=stl_parts, metadata=metadata)

