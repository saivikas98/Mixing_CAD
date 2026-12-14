import numpy as np
from mixing_extensions import power_rheology_dispersion,mixing_time_from_field
shape=(5,6); z=np.zeros(shape);g=np.ones(shape)*10;T=np.ones(shape)*298.15
kw=dict(rho=1000,tau_y_pa=1.5,consistency_pa_sn=.35,flow_index=.72)
a=power_rheology_dispersion(z,g,T,**kw)
assert np.max(a['D_turb'])==0
b=power_rheology_dispersion(np.ones(shape)*10,g,T,**kw)
c=power_rheology_dispersion(np.ones(shape)*100,g,T,**kw)
assert np.all(c['D_turb']>b['D_turb'])
d=power_rheology_dispersion(np.ones(shape)*10,g,T,1000,100,.35,.72)
assert np.all(d['D_turb']<b['D_turb'])
V=np.ones(shape)*.001
r=mixing_time_from_field(z,z,V,.5,.6,b['D_eff'],max_time_s=200,n_samples=25)
assert r['mass_error']<1e-9
assert np.all(np.isfinite(b['D_eff']))
print('PASS: zero power, power monotonicity, yield damping, field diffusivity and tracer conservation')
