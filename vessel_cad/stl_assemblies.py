"""
Zero-CadQuery native loader for the exact uploaded watertight 3D CAD assemblies:
  1. Vessel_1_100L_ZG3_HS5    — 100 L DIN 28011 (535 mm ID) + Metenova ZG3 (-150 mm, 16 deg) + Metenova HS5 (+160 mm, 17 deg)
  2. Vessel_2_300L_ZG5_UTE115 — 300 L DIN 28011 (745 mm ID) + Metenova ZG5 (-140 mm, 11 deg) + IKA UTE TP115/2 (+210 mm, 16 deg)

Loads binary STL meshes (mm -> m), builds exact tilted cylindrical MRF enclosure zones
around each rotating head, and produces a BuildResult-compatible object for interactive
Plotly 3D visualization and OpenFOAM case export without requiring CadQuery.
"""
from dataclasses import dataclass
import json
import math
import os
import struct
from typing import Any

import numpy as np

from .params import BottomMixerVesselParams

_ASSET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "stl_assets"))

UPLOADED_ASSEMBLY_FILES = {
    "Vessel_1_100L_ZG3_HS5": {
        "label": "100 L Vessel (DIN 28011, 535 mm ID) + Metenova ZG3 + Metenova HS5",
        "vessel": "V1_100L_Vessel_100L_Inner_Fluid_Domain.stl",
        "mag_rot": "V1_100L_Metenova_ZG3_Rotating_MixHead.stl",
        "mag_stat": "V1_100L_Metenova_ZG3_Stationary_Plate_Post.stl",
        "hs_rot": "V1_100L_Metenova_HS5_Rotating_Rotor.stl",
        "hs_stat": "V1_100L_Metenova_HS5_Stationary_Stator_Pedestal.stl",
        "mag_key": "ZG3_Left",
        "hs_key": "HS5_Right",
        "wvl_key": "Working_Volume_Level_WVL_100L",
    },
    "Vessel_2_300L_ZG5_UTE115": {
        "label": "300 L Vessel (DIN 28011, 745 mm ID) + Metenova ZG5 + IKA UTE TP115/2",
        "vessel": "V2_300L_Vessel_300L_Inner_Fluid_Domain.stl",
        "mag_rot": "V2_300L_Metenova_ZG5_Rotating_MixHead.stl",
        "mag_stat": "V2_300L_Metenova_ZG5_Stationary_Plate_Post.stl",
        "hs_rot": "V2_300L_IKA_UTE_TP115_2_Rotating_Rotor.stl",
        "hs_stat": "V2_300L_IKA_UTE_TP115_2_Stationary_Stator_Flange.stl",
        "mag_key": "ZG5_Left",
        "hs_key": "IKA_UTE_TP115_2_Right",
        "wvl_key": "Working_Volume_Level_WVL_300L",
    },
}


@dataclass
class STLAssemblyResult:
    stl_parts: dict[str, list[tuple[str, np.ndarray, np.ndarray]]]
    shapes: dict[str, Any]
    metadata: dict[str, Any]


def has_uploaded_stl_assets(assembly_id: str) -> bool:
    if assembly_id not in UPLOADED_ASSEMBLY_FILES:
        return False
    spec_path = os.path.join(_ASSET_DIR, "CFD_Geometry_and_MRF_Coordinate_Specs.json")
    if not os.path.isfile(spec_path):
        return False
    cfg = UPLOADED_ASSEMBLY_FILES[assembly_id]
    return all(os.path.isfile(os.path.join(_ASSET_DIR, cfg[k])) for k in ("vessel", "mag_rot", "mag_stat", "hs_rot", "hs_stat"))


def load_uploaded_specs() -> dict[str, Any]:
    spec_path = os.path.join(_ASSET_DIR, "CFD_Geometry_and_MRF_Coordinate_Specs.json")
    if not os.path.isfile(spec_path):
        return {}
    with open(spec_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_binary_stl_indexed(path: str, scale: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    """Reads binary STL into deduplicated (verts [m], tris) arrays for fast Plotly/OpenFOAM export."""
    with open(path, "rb") as f:
        data = f.read()
    n_tris = struct.unpack_from("<I", data, 80)[0]
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(data, dtype=dt, offset=84, count=n_tris)
    raw = arr["v"].reshape(-1, 3).astype(np.float64) * scale
    # Deduplicate vertices to 1e-6 m for clean compact mesh
    rounded = np.round(raw, 6)
    _, idx_u, inv = np.unique(rounded, axis=0, return_index=True, return_inverse=True)
    verts = raw[idx_u]
    tris = inv.reshape(-1, 3).astype(np.int32)
    return verts, tris


def _make_tilted_cylinder_mesh(
    origin_m: np.ndarray,
    axis_vec: np.ndarray,
    z0_local: float,
    z1_local: float,
    radius_m: float,
    n_seg: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    """Generates a closed watertight tilted cylindrical MRF zone mesh around a mixer axis."""
    k = axis_vec / np.linalg.norm(axis_vec)
    ref = np.array([0.0, 1.0, 0.0]) if abs(k[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, k)
    u /= np.linalg.norm(u)
    v = np.cross(k, u)

    ang = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    ring = radius_m * (ca[:, None] * u[None, :] + sa[:, None] * v[None, :])

    c0 = origin_m + z0_local * k
    c1 = origin_m + z1_local * k
    bot_ring = c0[None, :] + ring
    top_ring = c1[None, :] + ring
    verts = np.vstack([c0[None, :], c1[None, :], bot_ring, top_ring])

    tris = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        b_i, b_j = 2 + i, 2 + j
        t_i, t_j = 2 + n_seg + i, 2 + n_seg + j
        tris.append([0, b_j, b_i])
        tris.append([1, t_i, t_j])
        tris.append([b_i, b_j, t_j])
        tris.append([b_i, t_j, t_i])
    return verts, np.array(tris, dtype=np.int32)


def _make_disk_mesh(z_m: float, radius_m: float, n_seg: int = 64) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    pts = np.column_stack([radius_m * np.cos(ang), radius_m * np.sin(ang), np.full(n_seg, z_m)])
    verts = np.vstack([[[0.0, 0.0, z_m]], pts])
    tris = np.array([[0, 1 + i, 1 + (i + 1) % n_seg] for i in range(n_seg)], dtype=np.int32)
    return verts, tris


def load_uploaded_assembly(assembly_id: str, cad_p: BottomMixerVesselParams) -> STLAssemblyResult:
    """Loads the exact uploaded 100 L or 300 L watertight STL assembly with live RPMs and MRF zones."""
    specs = load_uploaded_specs()
    cfg = UPLOADED_ASSEMBLY_FILES[assembly_id]
    v_spec = specs[assembly_id]
    mixers = v_spec["Mixers"]
    datums = v_spec["datums_Z_mm"]

    v_verts, v_tris = _read_binary_stl_indexed(os.path.join(_ASSET_DIR, cfg["vessel"]))
    z_wvl_m = datums[cfg["wvl_key"]] / 1000.0
    z_apex_m = datums["Bottom_Inner_Apex_0L"] / 1000.0
    R_m = (v_spec["vessel_ID_mm"] / 1000.0) / 2.0
    surf_verts, surf_tris = _make_disk_mesh(z_wvl_m, R_m * 0.998)

    stl_parts: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {
        "vessel.stl": [
            ("vesselWall", v_verts, v_tris),
            ("liquidSurface", surf_verts, surf_tris),
        ]
    }
    mrf_zones: dict[str, Any] = {}

    mag_spec = mixers[cfg["mag_key"]]
    hs_spec = mixers[cfg["hs_key"]]
    O_mag = np.array(mag_spec["origin_mm"], dtype=float) / 1000.0
    A_mag = np.array(mag_spec["shaft_axis_unit_vec"], dtype=float)
    A_mag /= np.linalg.norm(A_mag)

    O_hs = np.array(hs_spec["origin_mm"], dtype=float) / 1000.0
    A_hs = np.array(hs_spec["shaft_axis_unit_vec"], dtype=float)
    A_hs /= np.linalg.norm(A_hs)

    if cad_p.enable_mag:
        mr_v, mr_t = _read_binary_stl_indexed(os.path.join(_ASSET_DIR, cfg["mag_rot"]))
        ms_v, ms_t = _read_binary_stl_indexed(os.path.join(_ASSET_DIR, cfg["mag_stat"]))
        # Compute local z bounds of rotating head for tight tilted MRF cylinder
        zl_m = (mr_v - O_mag[None, :]) @ A_mag
        rl_m = np.linalg.norm((mr_v - O_mag[None, :]) - zl_m[:, None] * A_mag[None, :], axis=1)
        mrf_m_v, mrf_m_t = _make_tilted_cylinder_mesh(
            O_mag, A_mag, float(zl_m.min()) - 0.004, float(zl_m.max()) + 0.006, float(rl_m.max()) + 0.008
        )
        stl_parts["magImpeller.stl"] = [("magImpeller", mr_v, mr_t)]
        stl_parts["magBase.stl"] = [("magBase", ms_v, ms_t)]
        stl_parts["rotatingZone_mag.stl"] = [("rotatingZone_mag", mrf_m_v, mrf_m_t)]
        mrf_zones["MRFZone_mag"] = {
            "origin": [float(x) for x in O_mag],
            "axis": [float(x) for x in A_mag],
            "rpm": float(cad_p.mag_rpm),
            "omega": float(2.0 * math.pi * cad_p.mag_rpm / 60.0),
        }

    if cad_p.enable_hs:
        hr_v, hr_t = _read_binary_stl_indexed(os.path.join(_ASSET_DIR, cfg["hs_rot"]))
        hs_v, hs_t = _read_binary_stl_indexed(os.path.join(_ASSET_DIR, cfg["hs_stat"]))
        zl_h = (hr_v - O_hs[None, :]) @ A_hs
        rl_h = np.linalg.norm((hr_v - O_hs[None, :]) - zl_h[:, None] * A_hs[None, :], axis=1)
        gap_m = float(hs_spec["datasheet_dims_mm"].get("Radial_Gap", 1.0)) / 1000.0
        # MRF cylinder sits strictly at midpoint of 1.0 mm rotor-stator radial gap!
        mrf_h_v, mrf_h_t = _make_tilted_cylinder_mesh(
            O_hs, A_hs, float(zl_h.min()) - 0.002, float(zl_h.max()) + 0.004, float(rl_h.max()) + 0.5 * gap_m
        )
        stl_parts["hsRotor.stl"] = [("hsRotor", hr_v, hr_t)]
        stl_parts["hsStator.stl"] = [("hsStator", hs_v, hs_t)]
        stl_parts["rotatingZone_hs.stl"] = [("rotatingZone_hs", mrf_h_v, mrf_h_t)]
        mrf_zones["MRFZone_hs"] = {
            "origin": [float(x) for x in O_hs],
            "axis": [float(x) for x in A_hs],
            "rpm": float(cad_p.hs_rpm),
            "omega": float(2.0 * math.pi * cad_p.hs_rpm / 60.0),
        }

    pad = 0.04 * (2.0 * R_m)
    z_top_m = datums["Top_Inner_Apex"] / 1000.0
    tri_counts = {fname: int(sum(len(t) for _, _, t in regs)) for fname, regs in stl_parts.items()}

    metadata = {
        "source_type": "exact_uploaded_stl",
        "assembly_id": assembly_id,
        "assembly_label": cfg["label"],
        "head_standard": v_spec["head_standard"],
        "datums_Z_mm": datums,
        "enable_mag": cad_p.enable_mag,
        "enable_hs": cad_p.enable_hs,
        "mag_xy_mm": (float(O_mag[0] * 1000.0), float(O_mag[1] * 1000.0)),
        "hs_xy_mm": (float(O_hs[0] * 1000.0), float(O_hs[1] * 1000.0)),
        "mag_tilt_deg": float(mag_spec["tilt_deg"]),
        "hs_tilt_deg": float(hs_spec["tilt_deg"]),
        "mag_origin_mm": [float(x) for x in mag_spec["origin_mm"]],
        "hs_origin_mm": [float(x) for x in hs_spec["origin_mm"]],
        "mag_axis": [float(x) for x in A_mag],
        "hs_axis": [float(x) for x in A_hs],
        "center_distance_mm": float(math.hypot(O_mag[0] - O_hs[0], O_mag[1] - O_hs[1]) * 1000.0),
        "hs_stator_od_mm": float(cad_p.hs_stator_od() * 1000.0),
        "mag_tip_speed": float(cad_p.mag_tip_speed()),
        "hs_tip_speed": float(cad_p.hs_tip_speed()),
        "mrf_zones": mrf_zones,
        "triangle_counts": tri_counts,
        "block_bounds": {
            "xmin": -(R_m + pad), "xmax": (R_m + pad),
            "ymin": -(R_m + pad), "ymax": (R_m + pad),
            "zmin": z_apex_m - pad, "zmax": z_top_m + pad,
        },
        "location_in_mesh": (0.0, 0.0, 0.5 * (0.0 + z_wvl_m)),
    }
    return STLAssemblyResult(stl_parts=stl_parts, shapes={}, metadata=metadata)
