"""Transparent engineering-model equations and assumptions for the 2.5D simulator."""
import streamlit as st
import inspect
import pandas as pd


def _show_df(df):
    if 'width' in inspect.signature(st.dataframe).parameters:
        st.dataframe(df, hide_index=True, width='stretch')
    else:
        st.dataframe(df, hide_index=True, use_container_width=True)


def render_equations_assumptions_tab(p, ns=None):
    st.title('Equations, Model Assumptions & Validity')
    st.info('2.5D axisymmetric-with-swirl engineering approximation. It is NOT a resolved 3D CFD calculation or experimentally validated VisiMix equivalent.')
    sections = st.tabs(['Governing flow', 'MAG & HSM sources', 'Shear & rheology', 'Heat transfer', 'Dispersion & mixing time', 'Assumptions / V&V'])
    with sections[0]:
        st.header('2.5D momentum and continuity')
        st.latex(r'\frac{1}{r}\frac{\partial(ru_r)}{\partial r}+\frac{\partial u_z}{\partial z}=0')
        st.latex(r'\rho\left(\frac{\partial\mathbf u}{\partial t}+\mathbf u\cdot\nabla\mathbf u\right)=-\nabla p+\nabla\cdot(2\mu_{eff}\mathbf S)+\mathbf f_{MAG}+\mathbf f_{HSM}')
        st.latex(r'|\mathbf u|=\sqrt{u_r^2+u_\theta^2+u_z^2},\qquad\mathbf S=\tfrac12(\nabla\mathbf u+\nabla\mathbf u^T)')
        st.markdown('**Implementation:** axisymmetric r-z grid, circumferential swirl, approximate momentum-source distributions and turbulence closure. An off-axis mixer is represented by an azimuthally averaged surrogate. Local blades, slots, discharge jets and three-dimensional eddies are not resolved.')
    with sections[1]:
        st.header('Separate mixer power and subgrid sources')
        st.latex(r'P_{bulk}=P_{MAG}+(1-\phi_{gap})P_{HSM},\qquad P_{gap}=\phi_{gap}P_{HSM}')
        st.latex(r'\varepsilon_{MAG,i}=\frac{P_{MAG}w_{MAG,i}}{\rho V_i},\qquad\varepsilon_{HSM,i}=\frac{P_{HSM,bulk}w_{HSM,i}}{\rho V_i}')
        st.latex(r'\varepsilon_{source,i}=\varepsilon_{MAG,i}+\varepsilon_{HSM,i},\quad\sum_iw_{MAG,i}=\sum_iw_{HSM,i}=1')
        st.warning('The power maps are imposed engineering source distributions. They are not separately solved mixer velocity fields. Gap power is excluded from bulk-source shear and included in the thermal budget. The HSM swirl-transfer factor is heuristic and requires calibration.')
    with sections[2]:
        st.header('Resolved shear, rotor-stator gap, and Herschel-Bulkley viscosity')
        st.latex(r'\dot\gamma_{resolved}=\sqrt{2\mathbf S:\mathbf S}')
        st.latex(r'\dot\gamma_{gap,nominal}=\frac{\pi D_{rotor}N_{rpm}}{60\delta},\quad\tau_{gap}\approx\mu_{app}\dot\gamma_{gap}')
        st.latex(r'\dot\gamma_{gap,power}=\sqrt{\frac{P_{gap}}{\mu_{app}V_{gap}}},\quad V_{gap}\approx\pi D_{rotor}\delta h')
        st.latex(r'\tau(\dot\gamma,T)=\tau_y(T)(1-e^{-m\dot\gamma})+K(T)\dot\gamma^n,\quad\mu_{app}=\frac{\tau}{\max(\dot\gamma,\dot\gamma_{min})}')
        st.latex(r'K(T),\tau_y(T)\propto\exp\left[\frac{E_a}{R_g}\left(\frac1T-\frac1{T_{ref}}\right)\right]')
        st.markdown('**Assumptions:** regularized yield stress; apparent viscosity depends on local shear and temperature. Nominal Couette gap shear ignores slots, teeth, gap recirculation, cavitation and turbulence. Power-equivalent gap shear is a separate consistency check, not a correction to Couette shear. Source-equivalent MAG and HSM shear rates must not be added arithmetically.')
    with sections[3]:
        st.header('Energy and temperature')
        st.latex(r'\rho c_p\left(\frac{\partial T}{\partial t}+\mathbf u\cdot\nabla T\right)=\nabla\cdot(k_{eff}\nabla T)+\Phi+q_{subgrid}')
        st.latex(r'\Phi\approx2\mu_{eff}\mathbf S:\mathbf S,\qquad Q_{jacket}=UA(T_j-T_{bulk})')
        st.markdown('**Implementation note:** the existing NS solver redistributes assigned mechanical power into a thermal source and uses an approximate jacket boundary model. This is a power-budget closure, not a resolved rotor-stator heat-generation field. NoZ and NS jacket histories are not yet strictly identical.')
    with sections[4]:
        st.header('Power-based non-Newtonian tracer dispersion')
        st.latex(r'u^\prime=(C_\varepsilon\varepsilon_{source}\ell)^{1/3},\qquad\nu_t=\frac{u^\prime\ell}{3}')
        st.latex(r'Re_t=\frac{u^\prime\ell}{\nu_{app}},\quad f_{Re}=\frac{Re_t}{1+Re_t},\quad f_y=\frac{K(T)\dot\gamma^n}{K(T)\dot\gamma^n+\tau_y(T)}')
        st.latex(r'D_{eff}=D_m+\frac{\nu_t}{Sc_t}f_{Re}f_y')
        st.latex(r'\frac{\partial C}{\partial t}+\mathbf u\cdot\nabla C=\nabla\cdot(D_{eff}\nabla C)')
        st.latex(r't_{95}=\min\{t:\max_i|C_i(t)/\bar C-1|\leq0.05\}')
        st.markdown('**Numerics:** conservative finite-volume ring compartments, upwind face advection, harmonic-mean face diffusivity, and sparse matrix-exponential time evolution. The threshold is ±5% in every compartment, not a vessel-average 95% concentration.')
        st.warning('C_epsilon, mixing length and turbulent Schmidt number are empirical closure inputs, not experimentally calibrated constants. Power alone does not uniquely determine turbulent dispersion. Mixing-time predictions depend strongly on velocity-field accuracy, tracer injection position, mesh and closure calibration.')
    with sections[5]:
        st.header('Assumptions, limitations and evidence')
        rows=[
            ('Flow geometry','Axisymmetric r-z with swirl; off-center mixers azimuthally averaged','High','3D reference / PIV flow maps'),
            ('MAG momentum','Empirical torque and circulation forcing','High','Torque, pumping and mixing-time tests'),
            ('HSM momentum','Empirical jet and swirl transfer; gap not meshed','High','Rotor-stator pumping and torque curves'),
            ('Shear','Resolved tensor in tank; separate nominal gap estimate','High near gap','Gap geometry and local shear reference'),
            ('Rheology','Regularized temperature-dependent Herschel-Bulkley','Medium to high','Flow curve across relevant shear and temperature'),
            ('Thermal','Assigned power dissipation and approximate jacket transfer','Medium to high','Temperature-rise and heat-loss experiments'),
            ('Dispersion','Power/mixing-length closure with yield and Re damping','High','Tracer tests at multiple speeds and viscosities'),
            ('Mixing time','Fixed velocity field; 5% max local deviation criterion','High','Multi-location tracer tests'),
            ('2D x-y blade CFD (Tab 11)','Planar immersed-boundary blades/stator/baffles; no 3D axial u_z','Medium-high (planar only)','3D OpenFOAM MRF/AMI & PIV in impeller plane'),
            ('3D STL blade CFD (Tab 12)','Pure-Python 3D voxelized STL blades/stator; zero empirical Np/Nq/Rankine','High (first-principles 3D)','Grid refinement & VFD shaft torque check'),
        ]
        _show_df(pd.DataFrame(rows,columns=['Subsystem','Model assumption','Uncertainty','Recommended validation']))
        st.markdown('**Required numerical checks:** grid convergence, mass continuity, torque and energy residuals, nonnegative diffusivity, tracer conservation, sensitivity to gap fraction and turbulent-dispersion coefficient.')
        if ns is not None:
            values={k:ns.get(k) for k in ['operating_case','max_div','power_err_pct','torque_err_pct','P_mag_source_W','P_rs_bulk_source_W','P_rs_gap_unresolved_W'] if k in ns}
            st.subheader('Current run: available diagnostics')
            _show_df(pd.DataFrame([{'Quantity':k,'Value':v} for k,v in values.items()]))
        st.error('Passing numerical source-accounting tests is NOT validation of velocity, local shear, temperature or mixing time. External reference data are required to quantify predictive accuracy.')
