from dataclasses import asdict, dataclass
import json
import math
from typing import Literal


@dataclass(frozen=True)
class BottomMixerVesselParams:
    # Vessel (meters) — Default: 300 L DIN 28011 Torispherical Vessel (ZG5 + IKA UTE TP115/2)
    T: float = 0.745
    H: float = 0.71936          # Total liquid depth from bottom inner apex (0 L) to WVL (575 mm above TL)
    bottom_type: Literal["din28011_torispherical", "elliptical", "flat"] = "din28011_torispherical"
    jacket_top_above_tl: float = 0.595  # Jacket top datum above bottom tangent line [m]
    cad_assembly_id: str = "Vessel_2_300L_ZG5_UTE115"

    # Bottom-Mount Magnetic Mixer (Metenova® Zero-g ZG5 default — meters / degrees)
    enable_mag: bool = True
    mag_model_name: str = "Metenova Zero-g ZG5"
    mag_blade_style: Literal["swept_hydrofoil", "flat_pitched"] = "swept_hydrofoil"
    mag_radial_offset: float = -0.140   # Signed radial offset [m] (-X side)
    mag_angle_deg: float = 0.0          # Signed angular position [deg]
    mag_tilt_deg: float = 11.0          # Inward shaft tilt angle toward centerline [deg]
    mag_D: float = 0.148                # Mixing head outer diameter Dia_A [m]
    mag_h_head: float = 0.1185          # Mixing head height B [m]
    mag_d_hub: float = 0.060            # Magnet skirt OD Dia_E [m] (post Dia_C = 32 mm)
    mag_n_blades: int = 4
    mag_blade_angle_deg: float = 32.0
    mag_t_blade: float = 0.0035
    mag_clearance: float = 0.0111       # Gap between plate/origin and rotor bottom [m]
    mag_base_d: float = 0.108           # Welded tank plate OD [m]
    mag_base_h: float = 0.010           # Tank plate protrusion [m]
    mag_rpm: float = 300.0

    # Bottom-Mount High-Shear Rotor-Stator Mixer (IKA UTE TP115/2 default)
    enable_hs: bool = True
    hs_model_name: str = "IKA UTE TP115/2"
    hs_radial_offset: float = 0.210     # Signed radial offset [m] (+X side)
    hs_angle_deg: float = 0.0           # Signed angular position [deg]
    hs_tilt_deg: float = 16.0           # Inward shaft tilt angle toward centerline [deg]
    hs_d_rotor: float = 0.099           # Inner toothed rotor OD [m]
    hs_h_rotor: float = 0.025           # Active rotor tooth height [m] (stator H = 31 mm)
    hs_n_rotor_blades: int = 24         # Number of rotor teeth
    hs_t_rotor_blade: float = 0.0030
    hs_gap: float = 0.0010              # Radial gap between rotor OD and stator ID [m] (1.0 mm)
    hs_stator_thick: float = 0.0070     # Stator wall thickness (99 + 2*1 + 2*7 = 115 mm OD)
    hs_n_stator_slots: int = 32         # Number of stator slots
    hs_slot_ratio: float = 0.52
    hs_clearance: float = 0.0071        # Rotor bottom elevation above mounting origin [m]
    hs_base_d: float = 0.1155           # Stator flange OD [m]
    hs_base_h: float = 0.0050
    hs_rpm: float = 3000.0

    # Tessellation
    lin_tol: float = 2e-4
    ang_tol: float = 0.10

    @property
    def R(self) -> float:
        return self.T / 2.0

    @property
    def dish_depth(self) -> float:
        if self.bottom_type == "din28011_torispherical":
            # DIN 28011 torispherical head (Rc = T, rk = 0.10*T): h_dish = 0.1938 * T
            return 0.1938 * self.T
        if self.bottom_type == "elliptical":
            return 0.25 * self.T
        return 0.0

    def mag_xy(self) -> tuple[float, float]:
        rad = math.radians(self.mag_angle_deg)
        return (self.mag_radial_offset * math.cos(rad), self.mag_radial_offset * math.sin(rad))

    def hs_xy(self) -> tuple[float, float]:
        rad = math.radians(self.hs_angle_deg)
        return (self.hs_radial_offset * math.cos(rad), self.hs_radial_offset * math.sin(rad))

    def mag_axis_vec(self) -> tuple[float, float, float]:
        """Unit shaft axis pointing inward toward vessel centerline by mag_tilt_deg."""
        mx, my = self.mag_xy()
        r_m = math.hypot(mx, my)
        tilt = math.radians(self.mag_tilt_deg)
        if r_m < 1e-9 or abs(tilt) < 1e-9:
            return (0.0, 0.0, 1.0)
        ux, uy = -mx / r_m, -my / r_m
        return (math.sin(tilt) * ux, math.sin(tilt) * uy, math.cos(tilt))

    def hs_axis_vec(self) -> tuple[float, float, float]:
        """Unit shaft axis pointing inward toward vessel centerline by hs_tilt_deg."""
        hx, hy = self.hs_xy()
        r_h = math.hypot(hx, hy)
        tilt = math.radians(self.hs_tilt_deg)
        if r_h < 1e-9 or abs(tilt) < 1e-9:
            return (0.0, 0.0, 1.0)
        ux, uy = -hx / r_h, -hy / r_h
        return (math.sin(tilt) * ux, math.sin(tilt) * uy, math.cos(tilt))

    def z_dish_at_r(self, r: float) -> float:
        if self.bottom_type == "flat":
            return 0.0
        ratio = min(abs(r) / self.R, 0.9999)
        if self.bottom_type == "din28011_torispherical":
            # Spherical crown Rc = T transitioning smoothly to knuckle rk = 0.1*T
            Rc = self.T
            if abs(r) <= 0.88 * self.R:
                return Rc - math.sqrt(max(Rc * Rc - r * r, 0.0))
            return self.dish_depth * (1.0 - math.sqrt(max(0.0, 1.0 - ratio * ratio)))
        return self.dish_depth * (1.0 - math.sqrt(max(0.0, 1.0 - ratio * ratio)))

    def liquid_volume_m3(self) -> float:
        if self.bottom_type == "din28011_torispherical":
            # Exact DIN 28011 head internal volume V_dish = 0.0998 * T^3 + cylinder above TL
            h_d = self.dish_depth
            if self.H <= h_d:
                return 0.0998 * (self.T ** 3) * ((self.H / max(h_d, 1e-6)) ** 2)
            return 0.0998 * (self.T ** 3) + math.pi * (self.R ** 2) * (self.H - h_d)
        return math.pi * (self.R ** 2) * (self.H - self.dish_depth / 3.0)

    def hs_stator_od(self) -> float:
        return self.hs_d_rotor + 2.0 * (self.hs_gap + self.hs_stator_thick)

    def mag_tip_speed(self) -> float:
        return math.pi * self.mag_D * (self.mag_rpm / 60.0)

    def hs_tip_speed(self) -> float:
        return math.pi * self.hs_d_rotor * (self.hs_rpm / 60.0)

    def validate(self) -> None:
        if self.T <= 0 or self.H <= 0:
            raise ValueError("Vessel T and H must be strictly positive.")
        if self.H <= self.dish_depth + 0.08 * self.T:
            raise ValueError("Liquid height H must exceed bottom dish depth by at least 8% of T.")
        if not self.enable_mag and not self.enable_hs:
            raise ValueError("Enable at least one mixer (magnetic or high-shear).")

        if self.enable_mag:
            r_mag_outer = max(self.mag_D / 2.0, self.mag_base_d / 2.0)
            if abs(self.mag_radial_offset) + r_mag_outer >= self.R - 0.010:
                raise ValueError(
                    f"Magnetic mixer (outer radius {r_mag_outer*1000:.1f} mm at offset {self.mag_radial_offset*1000:.0f} mm) "
                    f"exceeds vessel radius (R={self.R*1000:.0f} mm). Increase vessel diameter T or reduce |offset|."
                )
            if self.mag_d_hub >= 0.72 * self.mag_D:
                raise ValueError("Magnetic hub diameter must be smaller than 72% of impeller diameter.")
            if self.mag_h_head <= 0.015:
                raise ValueError("Magnetic mixing head height must be > 15 mm.")

        if self.enable_hs:
            r_hs_out = max(self.hs_stator_od() / 2.0, self.hs_base_d / 2.0)
            if abs(self.hs_radial_offset) + r_hs_out >= self.R - 0.010:
                raise ValueError(
                    f"High-shear assembly (outer radius {r_hs_out*1000:.1f} mm at offset "
                    f"{self.hs_radial_offset*1000:.0f} mm) exceeds vessel radius (R={self.R*1000:.0f} mm)."
                )
            if self.hs_gap < 0.0005:
                raise ValueError("High-shear rotor-stator gap must be >= 0.5 mm.")
            if self.hs_clearance < 0.004:
                raise ValueError("High-shear rotor clearance must be >= 4 mm.")

        if self.enable_mag and self.enable_hs:
            mx, my = self.mag_xy()
            hx, hy = self.hs_xy()
            dist = math.hypot(mx - hx, my - hy)
            min_sep = (self.mag_D / 2.0) + (self.hs_stator_od() / 2.0) + 0.010
            if dist < min_sep:
                raise ValueError(
                    f"Magnetic and high-shear mixers overlap or are too close (center distance {dist*1000:.1f} mm "
                    f"< required {min_sep*1000:.1f} mm). Place them on opposite sides (e.g., -150 mm vs +160 mm) "
                    f"or increase angular separation."
                )

    def cache_key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)
