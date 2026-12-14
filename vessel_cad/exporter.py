import io
import os
import tempfile
import zipfile
from typing import Any

import numpy as np


def build_ascii_stl(regions: list[tuple[str, np.ndarray, np.ndarray]]) -> bytes:
    lines: list[str] = []
    for patch_name, verts, tris in regions:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        mags = np.linalg.norm(normals, axis=1)
        valid = mags > 1e-18
        normals = normals[valid] / mags[valid, None]
        v0, v1, v2 = v0[valid], v1[valid], v2[valid]

        lines.append(f"solid {patch_name}\n")
        for n, p0, p1, p2 in zip(normals, v0, v1, v2):
            lines.append(
                f"  facet normal {n[0]:.7e} {n[1]:.7e} {n[2]:.7e}\n"
                f"    outer loop\n"
                f"      vertex {p0[0]:.7e} {p0[1]:.7e} {p0[2]:.7e}\n"
                f"      vertex {p1[0]:.7e} {p1[1]:.7e} {p1[2]:.7e}\n"
                f"      vertex {p2[0]:.7e} {p2[1]:.7e} {p2[2]:.7e}\n"
                f"    endloop\n"
                f"  endfacet\n"
            )
        lines.append(f"endsolid {patch_name}\n")
    return "".join(lines).encode("ascii")


def generate_block_mesh_dict(meta: dict, cells_per_diameter: int = 24) -> str:
    b = meta["block_bounds"]
    dx = b["xmax"] - b["xmin"]
    dz = b["zmax"] - b["zmin"]
    nx = max(12, int(round(cells_per_diameter * 1.15)))
    nz = max(12, int(round(nx * (dz / max(dx, 1e-6)))))
    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

scale 1;

vertices
(
    ({b['xmin']:.6f} {b['ymin']:.6f} {b['zmin']:.6f})
    ({b['xmax']:.6f} {b['ymin']:.6f} {b['zmin']:.6f})
    ({b['xmax']:.6f} {b['ymax']:.6f} {b['zmin']:.6f})
    ({b['xmin']:.6f} {b['ymax']:.6f} {b['zmin']:.6f})
    ({b['xmin']:.6f} {b['ymin']:.6f} {b['zmax']:.6f})
    ({b['xmax']:.6f} {b['ymin']:.6f} {b['zmax']:.6f})
    ({b['xmax']:.6f} {b['ymax']:.6f} {b['zmax']:.6f})
    ({b['xmin']:.6f} {b['ymax']:.6f} {b['zmax']:.6f})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({nx} {nx} {nz}) simpleGrading (1 1 1)
);

edges ();

boundary
(
    backgroundWall
    {{
        type patch;
        faces
        (
            (3 7 6 2)
            (0 4 7 3)
            (2 6 5 1)
            (1 5 4 0)
            (0 3 2 1)
            (4 5 6 7)
        );
    }}
);

mergePatchPairs ();
"""


def generate_surface_feature_extract_dict(meta: dict) -> str:
    stls = ["vessel.stl"]
    if meta["enable_mag"]:
        stls.extend(["magImpeller.stl", "magBase.stl"])
    if meta["enable_hs"]:
        stls.extend(["hsRotor.stl", "hsStator.stl"])

    blocks = []
    for stl in stls:
        blocks.append(
            f"""{stl}
{{
    extractionMethod    extractFromSurface;
    extractFromSurfaceCoeffs {{ includedAngle 150; }}
    writeObj            no;
}}"""
        )
    header = (
        "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
        "    class       dictionary;\n    object      surfaceFeatureExtractDict;\n}\n\n"
    )
    return header + "\n\n".join(blocks) + "\n"


def generate_mrf_properties(meta: dict) -> str:
    blocks = []
    for zone_name, info in meta["mrf_zones"].items():
        ox, oy, oz = info["origin"]
        ax, ay, az = info["axis"]
        blocks.append(
            f"""{zone_name}
{{
    cellZone    {zone_name};
    active      true;
    nonRotatingPatches (vesselWall liquidSurface magBase hsStator);
    origin      ({ox:.6f} {oy:.6f} {oz:.6f});
    axis        ({ax:.6f} {ay:.6f} {az:.6f});
    omega       {info['omega']:.4f}; // {info['rpm']:.0f} RPM
}}"""
        )
    header = (
        "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
        "    class       dictionary;\n    object      MRFProperties;\n}\n\n"
    )
    return header + "\n\n".join(blocks) + "\n"


def generate_snappy_snippet(meta: dict) -> str:
    lx, ly, lz = meta["location_in_mesh"]
    geom_lines = [
        "    vessel.stl\n    {\n        type triSurfaceMesh;\n        name vessel;\n"
        "        regions { vesselWall { name vesselWall; } liquidSurface { name liquidSurface; } }\n    }"
    ]
    zone_lines = []
    if meta["enable_mag"]:
        geom_lines.append("    magImpeller.stl      { type triSurfaceMesh; name magImpeller; }")
        geom_lines.append("    magBase.stl          { type triSurfaceMesh; name magBase; }")
        geom_lines.append("    rotatingZone_mag.stl { type triSurfaceMesh; name rotatingZone_mag; }")
        zone_lines.append(
            "    rotatingZone_mag { level (2 2); cellZone MRFZone_mag; faceZone MRFZone_mag_faces; cellZoneInside inside; }"
        )
    if meta["enable_hs"]:
        geom_lines.append("    hsRotor.stl          { type triSurfaceMesh; name hsRotor; }")
        geom_lines.append("    hsStator.stl         { type triSurfaceMesh; name hsStator; }")
        geom_lines.append("    rotatingZone_hs.stl  { type triSurfaceMesh; name rotatingZone_hs; }")
        zone_lines.append(
            "    rotatingZone_hs  { level (3 3); cellZone MRFZone_hs; faceZone MRFZone_hs_faces; cellZoneInside inside; }"
        )

    return (
        "// Key geometry & cellZone blocks for system/snappyHexMeshDict\n"
        "geometry\n{\n"
        + "\n".join(geom_lines)
        + "\n};\n\n"
        + f"// Inside castellatedMeshControls:\nlocationInMesh ({lx:.6f} {ly:.6f} {lz:.6f});\n\n"
        + "// Inside refinementSurfaces:\n"
        + "\n".join(zone_lines)
        + "\n"
    )


def build_openfoam_zip(result: Any, include_step: bool = False) -> bytes:
    meta = result.metadata
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, regions in result.stl_parts.items():
            zf.writestr(f"constant/triSurface/{fname}", build_ascii_stl(regions))

        zf.writestr("system/blockMeshDict", generate_block_mesh_dict(meta))
        zf.writestr("system/surfaceFeatureExtractDict", generate_surface_feature_extract_dict(meta))
        zf.writestr("constant/MRFProperties", generate_mrf_properties(meta))
        zf.writestr("snappyHexMesh_snippet.txt", generate_snappy_snippet(meta))

        if include_step and getattr(result, "shapes", None):
            import cadquery as cq
            with tempfile.TemporaryDirectory() as tmpdir:
                for name, shape in result.shapes.items():
                    step_path = os.path.join(tmpdir, f"{name}.step")
                    cq.exporters.export(shape, step_path)
                    zf.write(step_path, arcname=f"cad_step/{name}.step")
    return buf.getvalue()
