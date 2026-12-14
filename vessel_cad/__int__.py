from .params import BottomMixerVesselParams
from .presets import (
    IKA_UTE_PRESETS,
    NOVASEPTIC_GMP_PRESETS,
    get_hs_preset,
    get_mag_preset,
)
from .exporter import (
    build_ascii_stl,
    build_openfoam_zip,
    generate_block_mesh_dict,
    generate_mrf_properties,
    generate_snappy_snippet,
    generate_surface_feature_extract_dict,
)
from .stl_assemblies import (
    STLAssemblyResult,
    UPLOADED_ASSEMBLY_FILES,
    has_uploaded_stl_assets,
    load_uploaded_assembly,
    load_uploaded_specs,
)

try:
    from .builder import BuildResult, build_bottom_mixer_assembly
    HAS_CADQUERY = True
except ImportError:
    BuildResult = None
    build_bottom_mixer_assembly = None
    HAS_CADQUERY = False

__all__ = [
    "BottomMixerVesselParams",
    "BuildResult",
    "STLAssemblyResult",
    "HAS_CADQUERY",
    "NOVASEPTIC_GMP_PRESETS",
    "IKA_UTE_PRESETS",
    "UPLOADED_ASSEMBLY_FILES",
    "get_mag_preset",
    "get_hs_preset",
    "has_uploaded_stl_assets",
    "load_uploaded_assembly",
    "load_uploaded_specs",
    "build_bottom_mixer_assembly",
    "build_ascii_stl",
    "build_openfoam_zip",
    "generate_block_mesh_dict",
    "generate_mrf_properties",
    "generate_snappy_snippet",
    "generate_surface_feature_extract_dict",
]
