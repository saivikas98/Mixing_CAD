"""Executable, dependency-light verification of mixer source attribution.
Run: python dual_mixer_validation.py
Not an experimental or 3D CFD validation.
"""
import numpy as np
from types import SimpleNamespace
from ns_2d_cfd import compute_mixer_source_budget, _compute_mean_strain


def run():
    rng = np.random.default_rng(42)
    nr, nz = 16, 24
    volume = rng.uniform(1e-5, 3e-4, (nr, nz))
    wmag = rng.uniform(0.01, 1, (nr, nz))
    whsm = rng.uniform(0.01, 1, (nr, nz))
    m = {"Nr": nr, "Nz": nz, "V": np.r_[0., volume.ravel()],
         "w_mag_eps": wmag.ravel(), "w_rs_eps": whsm.ravel()}
    p = SimpleNamespace(rho=998., phi_rs_gap=0.78)
    cases = [(0.,0.), (100.,0.), (0.,300.), (100.,300.), (1e-8,1e-8)]
    for pm, ph in cases:
        d = compute_mixer_source_budget(p,m,{"P_mag_W":pm,"P_rs_W":ph})
        def integrated(key): return float(np.sum(d[key] * p.rho * volume))
        assert np.isclose(integrated("eps_mag"),pm,rtol=1e-12,atol=1e-12)
        assert np.isclose(integrated("eps_hsm"),ph*(1-p.phi_rs_gap),rtol=1e-12,atol=1e-12)
        assert np.isclose(integrated("eps_combined")+d["P_hsm_gap_W"],pm+ph,rtol=1e-12,atol=1e-12)
        assert np.allclose(d["eps_combined"],d["eps_mag"]+d["eps_hsm"])
        assert np.all(np.isfinite(d["eps_combined"])) and np.min(d["eps_combined"])>=0
        print(f"PASS MAG={pm:g} W HSM={ph:g} W power balance and source isolation")
    r=np.linspace(.01,.5,20)[:,None];z=np.linspace(0,1,30)[None,:]
    R=np.broadcast_to(r,(20,30));v=5*R;zero=np.zeros_like(v)
    gamma=_compute_mean_strain(zero,zero,v,R,r[1,0]-r[0,0],z[0,1]-z[0,0])
    assert np.max(gamma)<1e-10
    print('PASS rigid-body rotation resolved shear approximately zero')
    try:
        compute_mixer_source_budget(SimpleNamespace(rho=998.,phi_rs_gap=1.2),m,{"P_mag_W":10.,"P_rs_W":10.})
        raise AssertionError('invalid gap fraction accepted')
    except ValueError: print('PASS invalid gap fraction rejected')
    print('7/7 verification cases passed; external physics validation NOT performed')

if __name__=='__main__':run()
