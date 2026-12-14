"""
Nominal dimensions for:
1. Metenova® Zero-g (ZG3, ZG5) & Merck Millipore NovAseptic® GMP bottom-mount magnetic mixers
2. Metenova® HS5 & IKA ULTRA-TURRAX® UTE (TP115/2, UTE 60/115/150/220) bottom-entry high-shear mixers

Primary plant assemblies match the exact uploaded STEP/STL CFD packages:
  - Vessel 1 (100 L): ID = 535 mm DIN 28011 Torispherical | WVL = 380 mm above TL (H_liq = 483.67 mm)
      * Left (-150 mm, 16 deg tilt): Metenova Zero-g ZG3 (Dia A = 117 mm, 4 swept blades, max 490 RPM)
      * Right (+160 mm, 17 deg tilt): Metenova HS5 (Rotor OD = 105 mm, Stator OD = 119 mm, 1.0 mm gap, max 3900 RPM)
  - Vessel 2 (300 L): ID = 745 mm DIN 28011 Torispherical | WVL = 575 mm above TL (H_liq = 719.36 mm)
      * Left (-140 mm, 11 deg tilt): Metenova Zero-g ZG5 (Dia A = 148 mm, 4 swept blades, max 490 RPM)
      * Right (+210 mm, 16 deg tilt): IKA UTE TP115/2 (Rotor OD = 99 mm, Stator OD = 115 mm, 1.0 mm gap, max 3000 RPM)
"""

from typing import Any

NOVASEPTIC_GMP_PRESETS: dict[str, dict[str, Any]] = {
    "Metenova Zero-g ZG3": {
        "code": "ZG3",
        "tank_plate_code": "ZG3 Tank Plate (108 mm)",
        "cad_assembly_id": "Vessel_1_100L_ZG3_HS5",
        "max_tank_L": 150,
        "recommended_T_mm": 535.0,
        "recommended_H_mm": 483.67,
        "recommended_jacket_top_mm": 421.0,
        "recommended_mag_offset_mm": -150.0,
        "recommended_hs_offset_mm": 160.0,
        "mag_tilt_deg": 16.0,
        "mag_D_mm": 117.0,          # Datasheet Dia_A = 117 mm
        "mag_h_head_mm": 108.5,     # Datasheet B = 108.5 mm (total assembly D = 156.3 mm)
        "mag_d_hub_mm": 60.0,       # Datasheet Dia_E = 60.0 mm (post Dia_C = 32.0 mm)
        "mag_base_d_mm": 108.0,     # Stationary tank plate OD = 108 mm
        "mag_base_h_mm": 10.0,
        "mag_clearance_mm": 11.8,
        "mag_n_blades": 4,
        "mag_blade_angle_deg": 32.0,
        "mag_t_blade_mm": 3.2,
        "rpm_min": 50.0,
        "rpm_max": 490.0,
        "default_rpm": 350.0,
        "motor_kw": 0.37,
    },
    "Metenova Zero-g ZG5": {
        "code": "ZG5",
        "tank_plate_code": "ZG5 Tank Plate (108 mm)",
        "cad_assembly_id": "Vessel_2_300L_ZG5_UTE115",
        "max_tank_L": 500,
        "recommended_T_mm": 745.0,
        "recommended_H_mm": 719.36,
        "recommended_jacket_top_mm": 595.0,
        "recommended_mag_offset_mm": -140.0,
        "recommended_hs_offset_mm": 210.0,
        "mag_tilt_deg": 11.0,
        "mag_D_mm": 148.0,          # Datasheet Dia_A = 148 mm
        "mag_h_head_mm": 118.5,     # Datasheet B = 118.5 mm (total assembly D = 166.3 mm)
        "mag_d_hub_mm": 60.0,       # Datasheet Dia_E = 60.0 mm (post Dia_C = 32.0 mm)
        "mag_base_d_mm": 108.0,     # Stationary tank plate OD = 108 mm
        "mag_base_h_mm": 10.0,
        "mag_clearance_mm": 11.1,
        "mag_n_blades": 4,
        "mag_blade_angle_deg": 32.0,
        "mag_t_blade_mm": 3.5,
        "rpm_min": 50.0,
        "rpm_max": 490.0,
        "default_rpm": 300.0,
        "motor_kw": 0.55,
    },
    "GMP 500 (GM5)": {
        "code": "GM5/15",
        "tank_plate_code": "GM5/33",
        "max_tank_L": 500,
        "recommended_T_mm": 680.0,
        "recommended_H_mm": 880.0,
        "recommended_mag_offset_mm": -140.0,
        "recommended_hs_offset_mm": 185.0,
        "mag_tilt_deg": 0.0,
        "mag_D_mm": 142.0,
        "mag_h_head_mm": 71.0,
        "mag_d_hub_mm": 56.0,
        "mag_base_d_mm": 90.0,
        "mag_base_h_mm": 10.0,
        "mag_clearance_mm": 8.0,
        "mag_n_blades": 4,
        "mag_blade_angle_deg": 32.0,
        "mag_t_blade_mm": 3.5,
        "rpm_min": 50.0,
        "rpm_max": 490.0,
        "default_rpm": 300.0,
        "motor_kw": 0.55,
    },
    "GMP 50 (GM05)": {
        "code": "GM05/15",
        "tank_plate_code": "GM05/33",
        "max_tank_L": 50,
        "recommended_T_mm": 440.0,
        "recommended_H_mm": 580.0,
        "recommended_mag_offset_mm": -95.0,
        "recommended_hs_offset_mm": 115.0,
        "mag_tilt_deg": 0.0,
        "mag_D_mm": 96.0,
        "mag_h_head_mm": 52.0,
        "mag_d_hub_mm": 40.0,
        "mag_base_d_mm": 72.0,
        "mag_base_h_mm": 8.0,
        "mag_clearance_mm": 6.0,
        "mag_n_blades": 4,
        "mag_blade_angle_deg": 32.0,
        "mag_t_blade_mm": 2.5,
        "rpm_min": 50.0,
        "rpm_max": 490.0,
        "default_rpm": 350.0,
        "motor_kw": 0.25,
    },
    "GMP 100 (GM1)": {
        "code": "GM1/15",
        "tank_plate_code": "GM1/33",
        "max_tank_L": 100,
        "recommended_T_mm": 540.0,
        "recommended_H_mm": 700.0,
        "recommended_mag_offset_mm": -115.0,
        "recommended_hs_offset_mm": 145.0,
        "mag_tilt_deg": 0.0,
        "mag_D_mm": 120.0,
        "mag_h_head_mm": 53.0,
        "mag_d_hub_mm": 48.0,
        "mag_base_d_mm": 90.0,
        "mag_base_h_mm": 9.0,
        "mag_clearance_mm": 7.0,
        "mag_n_blades": 4,
        "mag_blade_angle_deg": 32.0,
        "mag_t_blade_mm": 3.0,
        "rpm_min": 50.0,
        "rpm_max": 490.0,
        "default_rpm": 350.0,
        "motor_kw": 0.25,
    },
    "GMP 1000 (GM10)": {
        "code": "GM10/15",
        "tank_plate_code": "GM10/33",
        "max_tank_L": 1000,
        "recommended_T_mm": 950.0,
        "recommended_H_mm": 1400.0,
        "recommended_mag_offset_mm": -180.0,
        "recommended_hs_offset_mm": 230.0,
        "mag_tilt_deg": 0.0,
        "mag_D_mm": 160.0,
        "mag_h_head_mm": 71.0,
        "mag_d_hub_mm": 66.0,
        "mag_base_d_mm": 150.0,
        "mag_base_h_mm": 12.0,
        "mag_clearance_mm": 9.0,
        "mag_n_blades": 4,
        "mag_blade_angle_deg": 32.0,
        "mag_t_blade_mm": 4.0,
        "rpm_min": 50.0,
        "rpm_max": 490.0,
        "default_rpm": 300.0,
        "motor_kw": 0.55,
    },
}

IKA_UTE_PRESETS: dict[str, dict[str, Any]] = {
    "Metenova HS5": {
        "generator_code": "Metenova HS5",
        "batch_range_L": "50 - 200 L",
        "min_vessel_T_mm": 500.0,
        "hs_stator_od_mm": 119.0,   # Stator Dia_D = 119 mm
        "hs_d_rotor_mm": 105.0,     # Rotor Dia_A = 105 mm
        "hs_gap_mm": 1.0,           # Radial Gap = 1.0 mm
        "hs_stator_thick_mm": 6.0,  # 105 + 2*1.0 + 2*6.0 = 119 mm
        "hs_h_rotor_mm": 28.2,      # Active rotor tooth height = 28.2 mm (Stator A = 44.5 mm)
        "hs_n_rotor_blades": 28,    # Measured from STL: 28 rotor teeth
        "hs_t_rotor_blade_mm": 2.8,
        "hs_n_stator_slots": 24,    # Measured from STL: 24 stator slots
        "hs_slot_ratio": 0.52,
        "hs_clearance_mm": 80.8,    # Elevated pedestal rotor bottom at local z = 80.8 mm
        "hs_base_d_mm": 102.0,      # Pedestal base OD = 102 mm
        "hs_base_h_mm": 12.0,
        "hs_tilt_deg": 17.0,        # 17 deg inward tilt in 100 L vessel
        "default_rpm": 3000.0,
        "rpm_max": 3900.0,
        "motor_kw": 3.0,
    },
    "IKA UTE TP115/2": {
        "generator_code": "TP 115/2 (Single-Stage)",
        "batch_range_L": "150 - 500 L",
        "min_vessel_T_mm": 640.0,
        "hs_stator_od_mm": 115.0,   # Stator OD = 115 mm, ID = 101 mm
        "hs_d_rotor_mm": 99.0,      # Rotor OD = 99 mm
        "hs_gap_mm": 1.0,           # Radial Gap = 1.0 mm
        "hs_stator_thick_mm": 7.0,  # 99 + 2*1.0 + 2*7.0 = 115 mm
        "hs_h_rotor_mm": 25.0,      # Active rotor tooth H = 25.0 mm (Stator H = 31.0 mm)
        "hs_n_rotor_blades": 24,    # Measured from STL: 24 rotor teeth
        "hs_t_rotor_blade_mm": 3.0,
        "hs_n_stator_slots": 32,    # Measured from STL: 32 stator slots
        "hs_slot_ratio": 0.52,
        "hs_clearance_mm": 7.1,     # Compact bottom flange entry (local z = 7.1 mm)
        "hs_base_d_mm": 115.5,      # Stator flange OD = 115.5 mm
        "hs_base_h_mm": 5.0,
        "hs_tilt_deg": 16.0,        # 16 deg inward tilt in 300 L vessel
        "default_rpm": 3000.0,
        "rpm_max": 3000.0,
        "motor_kw": 2.5,
    },
    "IKA UTE 115": {
        "generator_code": "TP 115/4",
        "batch_range_L": "80 - 400 L",
        "min_vessel_T_mm": 640.0,
        "hs_stator_od_mm": 115.0,
        "hs_d_rotor_mm": 96.0,
        "hs_gap_mm": 2.5,
        "hs_stator_thick_mm": 7.0,
        "hs_h_rotor_mm": 36.0,
        "hs_n_rotor_blades": 12,
        "hs_t_rotor_blade_mm": 3.5,
        "hs_n_stator_slots": 18,
        "hs_slot_ratio": 0.50,
        "hs_clearance_mm": 45.0,
        "hs_base_d_mm": 185.0,
        "hs_base_h_mm": 16.0,
        "hs_tilt_deg": 0.0,
        "default_rpm": 3000.0,
        "rpm_max": 3600.0,
        "motor_kw": 2.5,
    },
    "IKA UTE 60": {
        "generator_code": "TP 60/4",
        "batch_range_L": "20 - 70 L",
        "min_vessel_T_mm": 420.0,
        "hs_stator_od_mm": 60.0,
        "hs_d_rotor_mm": 48.0,
        "hs_gap_mm": 2.0,
        "hs_stator_thick_mm": 4.0,
        "hs_h_rotor_mm": 24.0,
        "hs_n_rotor_blades": 8,
        "hs_t_rotor_blade_mm": 2.5,
        "hs_n_stator_slots": 12,
        "hs_slot_ratio": 0.50,
        "hs_clearance_mm": 32.0,
        "hs_base_d_mm": 115.0,
        "hs_base_h_mm": 12.0,
        "hs_tilt_deg": 0.0,
        "default_rpm": 3000.0,
        "rpm_max": 4500.0,
        "motor_kw": 1.85,
    },
    "IKA UTE 150": {
        "generator_code": "TP 150/4",
        "batch_range_L": "150 - 750 L",
        "min_vessel_T_mm": 780.0,
        "hs_stator_od_mm": 150.0,
        "hs_d_rotor_mm": 126.0,
        "hs_gap_mm": 3.0,
        "hs_stator_thick_mm": 9.0,
        "hs_h_rotor_mm": 45.0,
        "hs_n_rotor_blades": 14,
        "hs_t_rotor_blade_mm": 4.0,
        "hs_n_stator_slots": 20,
        "hs_slot_ratio": 0.50,
        "hs_clearance_mm": 55.0,
        "hs_base_d_mm": 225.0,
        "hs_base_h_mm": 18.0,
        "hs_tilt_deg": 0.0,
        "default_rpm": 3000.0,
        "rpm_max": 3600.0,
        "motor_kw": 5.5,
    },
}


def get_mag_preset(name: str) -> dict[str, Any]:
    if name not in NOVASEPTIC_GMP_PRESETS:
        raise KeyError(f"Unknown Magnetic Mixer preset: {name}")
    return dict(NOVASEPTIC_GMP_PRESETS[name])


def get_hs_preset(name: str) -> dict[str, Any]:
    if name not in IKA_UTE_PRESETS:
        raise KeyError(f"Unknown High-Shear Mixer preset: {name}")
    return dict(IKA_UTE_PRESETS[name])
