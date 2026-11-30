from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from .io import _sha256, _mofa_input_sha256
from .thermal import MODULE_VERSION as MODEL_VERSION
TIME_LABELS = ('t_0','t_1','t_2','t_3')
def to_common_temperature(Tbar, state_phase, theta):
    common=np.asarray(Tbar,float).copy()
    common[:, np.asarray(state_phase)==2] *= theta
    return common

def region_capacity_weighted_temperature(Tbar_common, state_volume, state_region,
                                         state_phase, n_regions, capacity_fluid, capacity_solid):
    """Energy-equivalent regional temperature on the common physical temperature scale."""
    Tbar_common=np.asarray(Tbar_common,float)
    state_volume=np.asarray(state_volume,float)
    state_region=np.asarray(state_region,int)
    storage=np.where(np.asarray(state_phase)==1, capacity_fluid, capacity_solid)
    weighted_volumes=state_volume*storage
    out=np.full((Tbar_common.shape[0], n_regions), np.nan, dtype=float)
    for r in range(n_regions):
        mask=state_region==r
        if np.any(mask):
            out[:,r]=np.sum(Tbar_common[:,mask]*weighted_volumes[mask],axis=1)/np.sum(weighted_volumes[mask])
    return out

def field_region_capacity_means(full_fields,region_map,solid_mask,n_regions,capacity_fluid,capacity_solid):
    full_fields=np.asarray(full_fields,float)
    region_map=np.asarray(region_map,int)
    weights=np.where(np.asarray(solid_mask,dtype=bool),capacity_solid,capacity_fluid)
    out=np.full((full_fields.shape[0],n_regions),np.nan,dtype=float)
    for r in range(n_regions):
        mask=region_map==r
        if np.any(mask):
            out[:,r]=(np.sum(full_fields[:,mask]*weights[mask],axis=1)/np.sum(weights[mask]))
    return out

def region_heat_capacity_weights(state_volume, state_region, state_phase,
                                 n_regions, capacity_fluid, capacity_solid):
    """Integrated phase-storage weights for every averaging region."""
    vol = np.asarray(state_volume, dtype=float)
    reg = np.asarray(state_region, dtype=int)
    phase = np.asarray(state_phase, dtype=int)
    w = vol * np.where(phase == 1, capacity_fluid, capacity_solid)
    region_w = np.bincount(reg, weights=w, minlength=n_regions)
    if (len(region_w) != n_regions or not np.all(np.isfinite(region_w))
            or np.any(region_w <= 0)):
        raise RuntimeError("Each averaging region must have positive total storage.")
    return region_w


def capacity_weighted_column_profile(region_means, region_heat_capacity,
                                     n_region_y, n_region_x):
    """Column energy-equivalent temperature, not mean of region means."""
    reg = np.asarray(region_means, dtype=float)
    if reg.ndim != 3 or reg.shape[1:] != (n_region_y, n_region_x):
        raise ValueError("Regional history must have shape (time, n_y, n_x).")
    weights = np.asarray(region_heat_capacity, dtype=float).reshape(n_region_y, n_region_x)
    return np.einsum('tyx,yx->tx', reg, weights) / weights.sum(axis=0)[None, :]


def max_intrinsic_phase_error_by_region(Tm_common, Td_common, state_region,
                                        n_regions, n_region_y, n_region_x):
    """At each region/time, the MAX over its intrinsic phase-state errors."""
    state_region = np.asarray(state_region, dtype=int)
    errors = np.abs(np.asarray(Tm_common) - np.asarray(Td_common))
    if errors.ndim != 2 or len(state_region) != errors.shape[1]:
        raise ValueError("Intrinsic state error and region mapping mismatch.")
    region_err = np.full((errors.shape[0], n_regions), -np.inf, dtype=float)
    for s, region_id in enumerate(state_region):
        region_err[:, region_id] = np.maximum(region_err[:, region_id], errors[:, s])
    if not np.all(np.isfinite(region_err)):
        raise RuntimeError("A region is missing intrinsic phase-state temperatures.")
    return region_err.reshape(-1, n_region_y, n_region_x)


# The following diagnostics use the already saved phase-resolved states.
def phase_column_temperatures(state_history, phase, region, volumes, nrx, theta):
    """Intrinsic volume averages of each phase across a streamwise region column."""
    hist=np.asarray(state_history,dtype=float)
    phase=np.asarray(phase,dtype=int)
    region=np.asarray(region,dtype=int)
    volumes=np.asarray(volumes,dtype=float)
    if hist.ndim != 2 or hist.shape[1] != len(volumes):
        raise ValueError('Phase column history and state volumes do not match')
    ans=[]
    for target_phase in (1,2):
        cols=np.full((len(hist),nrx),np.nan,dtype=float)
        for col in range(nrx):
            active=(phase==target_phase)&((region%nrx)==col)
            if np.any(active):
                cols[:,col]=np.average(hist[:,active],axis=1,weights=volumes[active])
        ans.append(cols)
    return ans[0], theta*ans[1]



def validate(paths):
    """Audit the matching simulation contracts and report full-time errors."""
    with np.load(paths.mofa, allow_pickle=False) as z:
        tag = json.loads(z["metadata_json"].item())["case_tag"]
    CASE_ORDER = (tag,)
    mfiles, dfiles = {tag: paths.mofa}, {tag: paths.dns}
    results={}
    time_rows=[]
    summary_rows=[]
    for tag in CASE_ORDER:
        with np.load(mfiles[tag],allow_pickle=False) as z:
            t_model=np.asarray(z['t_save'],float)
            T_m=np.asarray(z['Tbar'],float)
            pick=np.asarray(z['selected_idx'],int)
            volume=np.asarray(z['state_volume'],float)
            state_index=np.asarray(z['state_index'],int)
            state_phase=np.asarray(z['state_phase'],int)
            state_region=np.asarray(z['state_region'],int)
            region_map=np.asarray(z['region'],int)
            region_weighted_m=np.asarray(z['region_weighted_fields'],float)
            weighted_columns_m=np.asarray(z['weighted_columns'],float)
            mmeta=json.loads(z['metadata_json'].item())
        with np.load(dfiles[tag],allow_pickle=False) as z:
            t_D=np.asarray(z['t_D'],float)
            T_d=np.asarray(z['Tbar_dns'],float)
            pick_dns=np.asarray(z['selected_idx'],int)
            dns_fields=np.asarray(z['selected_fields_common'],float)
            dmeta=json.loads(z['metadata_json'].item())
        # File digests guarantee that MoFA, DNS and flow belong together.
        if not Path(mfiles[tag]).is_file() or not Path(dfiles[tag]).is_file():
            raise FileNotFoundError(f"Missing validated case ({tag}) files.")
        if mmeta.get('flow_sha256') != dmeta.get('flow_sha256'):
            raise RuntimeError(f'Case ({tag}) MoFA and DNS flow digests differ.')
        # Exact file identity, or else identical physical inputs (the MoFA archive also
        # stores run-dependent timings, which do not affect the DNS problem).
        if dmeta.get('mofa_sha256') != _sha256(mfiles[tag]):
            if dmeta.get('mofa_input_sha256') != _mofa_input_sha256(mfiles[tag]):
                raise RuntimeError(
                    f'Case ({tag}) physical MoFA inputs differ from those used for DNS. '
                    'Rerun DNS stage for this case.')
        if mmeta.get('flow_sha256') != _sha256(Path(mmeta['flow_file'])):
            raise RuntimeError(f'Case ({tag}) flow was changed; rerun MoFA and DNS stages.')
        if mmeta['case_tag']!=tag or dmeta['case_tag']!=tag:
            raise RuntimeError(f'Case ({tag}) metadata do not agree')
        if mmeta.get('module_version')!=MODEL_VERSION or dmeta.get('module_version')!=MODEL_VERSION:
            raise RuntimeError(f'Case ({tag}) source version mismatch: rerun MoFA and DNS stages.')
        if mmeta.get('pulse_kind') != 'raised_cosine_pulse_flush' or dmeta.get('pulse_kind') != mmeta.get('pulse_kind'):
            raise RuntimeError(f'Case ({tag}) inlet types do not match the raised-cosine forcing contract')
        if dmeta.get('format_version', 0) != 66 or 'time_step_selection' not in dmeta:
            raise RuntimeError(f'Case ({tag}) requires the single-run DNS output from DNS stage.')
        if dmeta.get('mofa_case_file')!=str(mfiles[tag]):
            raise RuntimeError(f'Case ({tag}) DNS does not correspond to the MoFA results')
        if len(pick) != 4 or len(pick_dns) != 4:
            raise RuntimeError(
                f'Case ({tag}) expects four snapshots, but MoFA has {len(pick)} and DNS has {len(pick_dns)}. '
                'Rerun MoFA and DNS stages if the saved results were generated for five snapshots.'
            )
        if not np.array_equal(pick, pick_dns):
            raise RuntimeError(f'Case ({tag}) MoFA and DNS snapshot indices differ. Rerun DNS stage.')
        if T_m.shape!=T_d.shape or not np.allclose(t_model/mmeta['omega'],t_D,rtol=2e-12,atol=2e-13):
            raise RuntimeError(f'Case ({tag}) physical time or state ordering mismatch')
        if not np.all(np.isfinite(T_d)) or not np.all(np.isfinite(T_m)):
            raise RuntimeError(f'Case ({tag}) contains nonfinite temperatures')
        # Check the same raised-cosine pulse in both solutions.
        for time_key in ('inlet_duration_D', 'inlet_duration_crossings', 'observation_crossings'):
            if not np.isclose(float(mmeta[time_key]), float(dmeta[time_key]), rtol=0, atol=1e-12):
                raise RuntimeError(f'Case ({tag}) MoFA and DNS disagree on {time_key}.')
        with np.load(mfiles[tag], allow_pickle=False) as data:
            inlet_history = np.asarray(data['f_history'], dtype=float)
        after_shutdown = t_D >= float(mmeta['inlet_duration_D']) - 1e-12
        if not np.all(inlet_history[after_shutdown] == 0.0):
            raise RuntimeError(f'Case ({tag}) inlet is nonzero after shutdown.')
        if not np.isclose(t_D[-1] * mmeta['Pe_B'] * mmeta['mean_ux'],
                          mmeta['observation_crossings'], rtol=1e-10):
            raise RuntimeError(f'Case ({tag}) simulation did not reach the end of flushing.')
        if mmeta.get('pulse_clock') != 'domain_advective' or dmeta.get('pulse_clock') != 'domain_advective':
            raise RuntimeError(f'Case ({tag}) has an unexpected inlet clock.')
        pulse_duration_D = float(mmeta['inlet_duration_D'])
        if not np.isclose(pulse_duration_D,
                          float(mmeta['inlet_duration_crossings']) * float(mmeta['advective_time']),
                          rtol=1e-10, atol=1e-13):
            raise RuntimeError(f'Case ({tag}) inlet-duration clock conversion is inconsistent.')
        phase_b=state_phase==1
        phase_g=state_phase==2
        theta=float(mmeta['Theta_T'])
        EB=np.abs(T_m[:,phase_b]-T_d[:,phase_b])
        EG=theta*np.abs(T_m[:,phase_g]-T_d[:,phase_g])
        max_B=np.max(EB,axis=1)
        max_G=np.max(EG,axis=1)
        max_all=np.maximum(max_B,max_G)
        nrx=int(mmeta['grid']['n_region_x'])
        nry=int(mmeta['grid']['n_region_y'])
        n_regions=int(mmeta['grid']['n_regions'])
        ell=float(mmeta['grid']['region_width'])
        edges=np.asarray(mmeta['grid']['region_x_edges'],float)
        x=.5*(edges[:-1]+edges[1:])

        # Common-temperature averages that combine both phases within each averaging region.
        Tm_common=to_common_temperature(T_m,state_phase,theta)
        Td_common=to_common_temperature(T_d,state_phase,theta)
        capacity_fluid=float(mmeta['C_B'])
        capacity_solid=float(mmeta['Lambda_C'])*float(mmeta['C_G'])
        region_avg_m=region_capacity_weighted_temperature(
            Tm_common,volume,state_region,state_phase,n_regions,capacity_fluid,capacity_solid).reshape(-1,nry,nrx)
        region_avg_d=region_capacity_weighted_temperature(
            Td_common,volume,state_region,state_phase,n_regions,capacity_fluid,capacity_solid).reshape(-1,nry,nrx)
        with np.load(Path(mmeta['flow_file']),allow_pickle=False) as z:
            solid_mask=np.asarray(z['solid_mask'],dtype=bool)
        region_avg_d_from_field=field_region_capacity_means(
            dns_fields,region_map,solid_mask,n_regions,capacity_fluid,capacity_solid).reshape(-1,nry,nrx)
        # DNS and MoFA snapshot fields are saved in float64.
        # Compare independently recomputed regional integrals at much smaller
        # tolerance than the smallest reported MoFA–DNS validation errors.
        regional_field_consistency = float(np.max(np.abs(region_avg_d[pick]-region_avg_d_from_field)))
        if not np.allclose(region_avg_d[pick],region_avg_d_from_field,rtol=1e-10,atol=1e-10):
            raise RuntimeError(
                f'Case ({tag}) DNS regional state/field mismatch ' 
                f'(max absolute difference {regional_field_consistency:.3e}). '
                'Recompute MoFA and DNS for float64 field snapshots.')
        region_storage=region_heat_capacity_weights(
            volume,state_region,state_phase,n_regions,capacity_fluid,capacity_solid)
        combined_columns_m=capacity_weighted_column_profile(region_avg_m,region_storage,nry,nrx)
        combined_columns_d=capacity_weighted_column_profile(region_avg_d,region_storage,nry,nrx)
        region_error_all=np.abs(region_avg_m-region_avg_d)
        region_error=region_error_all[pick]
        # The four displayed regional maps must correspond exactly to the selected
        # profiles and saved snapshots; do not confuse time indices with 0..3.
        if not np.allclose(region_avg_m[pick], region_weighted_m, rtol=1e-10, atol=1e-10):
            raise RuntimeError(f'Case ({tag}): saved MoFA regional maps differ from the selected-time profiles')
        if not np.allclose(combined_columns_m[pick], weighted_columns_m, rtol=1e-10, atol=1e-10):
            raise RuntimeError(f'Case ({tag}): saved MoFA column profiles do not match capacity-weighted regional profiles')
        # Distinguish intrinsic phase-region errors from errors in the combined
        # heat-capacity-weighted temperature. Their maxima are not interchangeable.
        intrinsic_region_error_all=max_intrinsic_phase_error_by_region(
            Tm_common,Td_common,state_region,n_regions,nry,nrx)
        region_error_columns=np.max(intrinsic_region_error_all[pick],axis=1)
        if not np.allclose(np.max(intrinsic_region_error_all,axis=(1,2)),max_all,
                           atol=1e-13,rtol=1e-10):
            raise RuntimeError(f'Case ({tag}): intrinsic region error map does not match Emax history.')

        tadv=t_D*float(mmeta['Pe_B'])*float(mmeta['mean_ux'])
        results[tag]=dict(mmeta=mmeta,dmeta=dmeta,pick=pick,volume=volume,
          state_phase=state_phase,state_index=state_index,Tm=T_m,Td=T_d,
          x=x, max_B=max_B,max_G=max_G,max_all=max_all,t_D=t_D,tadv=tadv,
          region_map=region_map,region_avg_m=region_avg_m,region_avg_d=region_avg_d,
          combined_columns_m=combined_columns_m,combined_columns_d=combined_columns_d,
          region_error_columns=region_error_columns,
          regional_field_consistency_max=regional_field_consistency,
          whole_region_max_error=np.max(region_error_all,axis=(1,2)),
          dns_fields=dns_fields,ell=ell)
        for ii,j in enumerate(pick):
            time_rows.append(dict(case=tag,stage=TIME_LABELS[ii],t_D=float(t_D[j]),
              t_over_ta=float(tadv[j]),max_fluid_error=float(max_B[j]),
              max_solid_error=float(max_G[j]),max_region_average_error=float(np.max(region_error[ii]))))
        summary_rows.append(dict(case=tag,
            MoFA_fulltime_state_min=float(np.min(Tm_common)),
            MoFA_fulltime_state_max=float(np.max(Tm_common)),
            MoFA_state_range_violation=float(max(0.0, -np.min(Tm_common),
                                            np.max(Tm_common)-float(np.max(mmeta['inlet_channel_scales'])))),
            Pe_L=float(mmeta['Pe_B']),
            Pe_ell=float(mmeta['Pe_f']), Pe_ell_mean=float(mmeta['Pe_f'])*float(mmeta['mean_ux']),
            pulse_duration_over_ta=float(mmeta['inlet_duration_crossings']),
            Pe_d0=float(mmeta['Pe_grain']),
            epsilon=float(mmeta['epsilon']),epsilon0=float(mmeta['epsilon0']),
            omega=float(mmeta['omega']),Pi_B=float(mmeta['Pi_B']),
            max_fluid_error=float(max_B.max()),max_solid_error=float(max_G.max()),
            max_region_average_error=float(region_error_all.max()),
            dns_region_field_consistency_max=float(regional_field_consistency),
            Emax=float(max_all.max()),Emax_over_epsilon0=float(max_all.max()/mmeta['epsilon0'])))

    with np.load(paths.flow,allow_pickle=False) as z:
        fm=json.loads(z['metadata_json'].item())
    d0=float(fm['geometry_metadata']['configuration']['nominal_grain_diameter'])
    for tag in CASE_ORDER:
        m=results[tag]['mmeta']
        region_d0=float(fm['averaging_region_width_d0'])
        if not np.isclose(m['grid']['region_width'],region_d0*d0):
            raise RuntimeError(f'Case ({tag}) has an incorrect averaging-region width.')
        nrx=int(np.ceil(float(m['grid']['Lx'])/(region_d0*d0)-1e-10))
        nry=int(round(float(m['grid']['Ly'])/(region_d0*d0)))
        if (m['grid']['n_region_x'],m['grid']['n_region_y'])!=(nrx,nry):
            raise RuntimeError(f'Case ({tag}) has an incorrect region partition.')
        if not np.isclose(m['grid']['region_x_edges'][-1],m['grid']['Lx']):
            raise RuntimeError(f'Case ({tag}) ARs do not cover the whole domain.')

    times=pd.DataFrame(time_rows)
    summary=pd.DataFrame(summary_rows)
    print('Four selected time points:')
    display(times[['case','stage','t_D','t_over_ta']].round(4).set_index(['case','stage']))
    print('Full-time phase-region and combined-region errors (not just displayed stages):')
    display(summary.round(6).set_index('case'))
    # Full-time maximum intrinsic phase-average error against the reference scale epsilon_0.
    acceptance = pd.DataFrame([
        dict(case=row['case'], Pi_B=row['Pi_B'], epsilon0=row['epsilon0'], Emax=row['Emax'],
             Emax_over_epsilon0=float(row['Emax_over_epsilon0']),
             below_epsilon0=bool(float(row['Emax_over_epsilon0']) < 1.0))
        for row in summary_rows]).set_index('case').loc[list(CASE_ORDER)]
    print('Full-time maximum phase-average error versus epsilon_0:')
    display(acceptance.style.format({'Pi_B': '{:.3f}', 'epsilon0': '{:.3e}', 'Emax': '{:.3e}',
                                     'Emax_over_epsilon0': '{:.3f}'}))
    ltne_records=[]
    for tag in CASE_ORDER:
        rr=results[tag]
        nrx=int(rr['mmeta']['grid']['n_region_x'])
        phase=np.asarray(rr['state_phase'],int)
        with np.load(mfiles[tag],allow_pickle=False) as z:
            region=np.asarray(z['state_region'],int)
        theta=float(rr['mmeta']['Theta_T'])
        Bm,Gm=phase_column_temperatures(rr['Tm'],phase,region,rr['volume'],nrx,theta)
        Bd,Gd=phase_column_temperatures(rr['Td'],phase,region,rr['volume'],nrx,theta)
        Dm=Bm-Gm
        Dd=Bd-Gd
        if not np.any(np.isfinite(Dd)):
            raise RuntimeError(f'Case ({tag}) has no columns containing both thermal phases.')
        gap_error=np.abs(Dm-Dd)
        ltne_records.append(dict(case=tag,
            max_abs_LTNE_DNS=float(np.nanmax(np.abs(Dd))),
            max_abs_LTNE_MoFA=float(np.nanmax(np.abs(Dm))),
            max_abs_LTNE_difference=float(np.nanmax(gap_error)),
            rms_LTNE_difference=float(np.sqrt(np.nanmean(gap_error**2)))))
        rr['phase_B_MoFA']=Bm;rr['phase_G_MoFA_common']=Gm
        rr['phase_B_DNS']=Bd;rr['phase_G_DNS_common']=Gd
        rr['LTNE_MoFA']=Dm;rr['LTNE_DNS']=Dd

    ltne_table=pd.DataFrame(ltne_records)
    print('Fluid–solid phase-temperature difference diagnostics:')
    display(ltne_table.set_index('case').round(6))
    # All-time validation diagnostic, independent of the four field snapshots.
    err_rows=[]
    for tag in CASE_ORDER:
        r=results[tag]; m=r['mmeta']
        t=np.asarray(r['tadv'],float)
        # The raised-cosine pulse has extrema at its start, midpoint, and end.
        duration=float(m['inlet_duration_crossings'])
        extrema=np.array([0.0, 0.5 * duration, duration])
        err_curves={'fluid phase':np.asarray(r['max_B'],float),
                    'solid phase':np.asarray(r['max_G'],float),
                    'whole region':np.asarray(r['whole_region_max_error'],float)}
        for measure,values in err_curves.items():
            j=int(np.argmax(values))
            nearest=int(np.argmin(np.abs(extrema-t[j])))
            err_rows.append(dict(case=tag,measure=measure,
                peak_absolute_error=float(values[j]),peak_over_epsilon0=float(values[j]/m['epsilon0']),
                t_peak_over_ta=float(t[j]),nearest_pulse_extremum_index=nearest,
                distance_to_extremum_over_ta=float(abs(t[j]-extrema[nearest]))))
    peak_table=pd.DataFrame(err_rows)
    print('Peak errors across all saved times:')
    display(peak_table.round(6).set_index(['case','measure']))
    field_rows=[]
    for tag in CASE_ORDER:
        r=results[tag];mm=r['mmeta'];dm=r['dmeta']
        with np.load(mfiles[tag],allow_pickle=False) as z:
            mo=np.asarray(z['downscaled_fields'],float)
            volume=np.asarray(z['state_volume'],float)
            sp=np.asarray(z['state_phase'],int)
        with np.load(dfiles[tag],allow_pickle=False) as z:
            dn=np.asarray(z['selected_fields_common'],float)
        case=mm['case']
        storage=np.where(sp == 1, float(case['C_B']),
                         float(case['Lambda_C'])*float(case['Theta_T'])*float(case['C_G']))
        em=np.asarray(r['Tm']) @ (storage*volume)
        ed=np.asarray(r['Td']) @ (storage*volume)
        field_rows.append(dict(case=tag,raw_downscaled_min=float(np.min(mo)),
          raw_downscaled_max=float(np.max(mo)),
          maximum_absolute_field_difference=float(np.max(np.abs(dn-mo))),
          mean_absolute_field_difference=float(np.mean(np.abs(dn-mo))),
          maximum_absolute_energy_difference=float(np.max(np.abs(em-ed))),
          relative_energy_difference=float(np.max(np.abs(em-ed))/max(np.max(np.abs(ed)),1e-300))))
    checks=pd.DataFrame(field_rows)

    cost_rows=[]
    for tag in CASE_ORDER:
        mm=results[tag]['mmeta']; dm=results[tag]['dmeta']
        mt=mm['timings_seconds']; dt=dm['timings_seconds']
        # The saved DNS run must satisfy its declared time-step policy.
        if (float(dm['achieved_advective_cfl']) >
                float(dm['numerical_configuration']['max_advective_cfl'])*(1+1e-10)):
            raise RuntimeError(f"Case ({tag}) actual DNS CFL exceeds its saved limit.")
        if (float(dm['steps_per_pulse']) <
                float(dm['numerical_configuration']['min_steps_per_pulse'])*(1-1e-10)):
            raise RuntimeError(f"Case ({tag}) pulse is under-resolved by the specified DNS step policy.")
        offline=float(mt['offline_total'])
        online=float(mt['online_ode'])
        downscale=float(mt['snapshot_downscaling'])
        mofa_total=offline+online+downscale
        dns_assembly=float(dt['assembly_time'])
        dns_factor=float(dt['factor_time'])
        dns_march=float(dt['march_time'])
        dns_setup=dns_assembly+dns_factor
        dns_total=dns_setup+dns_march
        # Once the matrices have been assembled/factorized, each additional
        # inlet history requires a new time march (both models), plus four
        # downscaled fields for MoFA. The comparison is like-for-like.
        mofa_repeat=online+downscale
        dns_repeat=dns_march
        cost_rows.append(dict(
            case=tag,
            MoFA_setup_s=offline,MoFA_time_march_s=online,MoFA_four_fields_s=downscale,
            MoFA_one_shot_s=mofa_total,
            DNS_assembly_s=dns_assembly,DNS_factorization_s=dns_factor,
            DNS_time_march_s=dns_march,DNS_one_shot_s=dns_total,
            one_shot_speedup=dns_total/mofa_total,
            repeated_inlet_speedup=dns_repeat/mofa_repeat,
            ten_inlet_histories_speedup=(dns_setup+10.0*dns_repeat)/(
                offline+10.0*mofa_repeat),
            DNS_time_steps=int(dt['n_steps']),DNS_dt_D=float(dt['dt']),
            DNS_advective_CFL=float(dm['achieved_advective_cfl']),
            DNS_steps_per_pulse=float(dm['steps_per_pulse']),
            DNS_Fourier_sum=float(dm['achieved_diffusive_fourier_sum']),
            DNS_cell_Pe=float(dm['max_fluid_cell_peclet'])
        ))
    costs=pd.DataFrame(cost_rows)
    print('Field/energy checks:')
    display(checks.round(6).set_index('case'))
    print('One-shot costs and like-for-like reuse of precomputed setup:')
    main_cols=['case','MoFA_setup_s','MoFA_time_march_s','MoFA_four_fields_s',
               'MoFA_one_shot_s','DNS_assembly_s','DNS_factorization_s',
               'DNS_time_march_s','DNS_one_shot_s','one_shot_speedup','ten_inlet_histories_speedup']
    display(costs[main_cols].round(3).set_index('case'))
    print('DNS time-step selection and spatial-resolution diagnostics:')
    accuracy_cols=['case','DNS_time_steps','DNS_dt_D','DNS_advective_CFL',
                   'DNS_steps_per_pulse','DNS_Fourier_sum','DNS_cell_Pe']
    display(costs[accuracy_cols].set_index('case'))
    if not acceptance.loc[tag, "below_epsilon0"]:
        print("Emax < epsilon0 is NOT met.")
    else:
        print('Emax < epsilon0 is met.')
    return results[tag], summary, costs
