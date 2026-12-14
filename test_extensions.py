import numpy as np
from mixing_extensions import rotor_stator_gap_estimate, mixing_time_from_field

r = rotor_stator_gap_estimate(0.096, 0.0025, 3000, 1000, 0.5, 200, 0.036)
assert abs(r["couette_shear_s"] - (np.pi * 0.096 * 3000 / 60) / 0.0025) < 1e-9
assert r["power_equivalent_shear_s"] > 0

V = np.ones((5, 6)) * 0.001
u = np.zeros_like(V)
w = np.zeros_like(V)
res = mixing_time_from_field(u, w, V, 0.5, 0.6, 1e-3, max_time_s=500, n_samples=60)
assert res["mass_error"] < 1e-9
assert np.all(np.diff(res["cv"]) <= 1e-8)
assert res["reached"]

no = mixing_time_from_field(u, w, V, 0.5, 0.6, 0.0, max_time_s=20, n_samples=4)
assert no["t_mix_s"] is None and no["mass_error"] < 1e-12

# Exact divergence-free streamfunction face fluxes must preserve uniform concentration identically
nr, nz = 6, 8
re = np.linspace(0.0, 0.34, nr + 1)
ze = np.linspace(0.0, 0.88, nz + 1)
RV, ZV = np.meshgrid(re / 0.34, ze / 0.88, indexing="ij")
psi_c = -0.002 * np.sin(np.pi * RV**2) * np.sin(np.pi * ZV)
qz_f = 2.0 * np.pi * (psi_c[1:, 1:-1] - psi_c[:-1, 1:-1])
qr_f = -2.0 * np.pi * (psi_c[1:-1, 1:] - psi_c[1:-1, :-1])
A_ring = np.pi * (re[1:] ** 2 - re[:-1] ** 2)
V_ring = np.outer(A_ring, np.diff(ze))
tr_ex = mixing_time_from_field(
    np.zeros((nr, nz)), np.zeros((nr, nz)), V_ring, 0.34, 0.88, 1e-4,
    max_time_s=600.0, n_samples=60, qr_faces=qr_f, qz_faces=qz_f
)
assert tr_ex["used_exact_fluxes"] is True
assert tr_ex["uniform_state_drift"] < 1e-11
assert tr_ex["mass_error"] < 1e-12
assert tr_ex["reached"] is True

print("PASS Couette shear, power estimate, conservative mixing, exact solenoidal streamfunction fluxes, diffusion decay, and no-mixing case")
