"""Gaussian Wilson views of ordinal development/calibration examples only."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import jax
import numpy as np
from scipy.signal.windows import tukey
from wdm_transform import TimeSeries
import wdm_transform

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / 'out_wgd_views_20261013'
sys.path.insert(0, str(REPO / 'studies/wgd_training_20261013'))
from geometry import TrainingGeometry, independent_pack, packed_to_grid

FS, N, NT = 4096, 2048, 64
VIEW, NU, SUPPORT = .12, .5, 16
TIME = (np.arange(N) - N//2) / FS
FREQUENCY = np.fft.rfftfreq(N, 1/FS)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def crop(arrays, category, detector):
    gps = float(arrays[f'{category}_{detector}_gps'])
    start = float(arrays[f'{category}_{detector}_t0'])
    center = int(np.rint((gps-start)*FS))
    values = np.asarray(arrays[f'{category}_{detector}_full'], dtype=float)[center-N//2:center+N//2]
    if len(values) != N or not np.isfinite(values).all():
        raise ValueError('Incomplete/nonfinite calibration segment')
    return values, dict(gps=gps, center_rounding_offset_seconds=start+center/FS-gps)

def data_condition(values):
    return (values-values.mean()) * tukey(N, .2)

def unit(values):
    values = np.asarray(values, dtype=float)
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ValueError('Degenerate display vector')
    return values / norms[:, None], norms

def transform(values):
    values, norms = unit(values)
    w = TimeSeries(values, dt=1/FS, backend='jax').to_wdm(nt=NT, window='gaussian', nu=NU, support=SUPPORT)
    coordinates = independent_pack(np.asarray(w.coeffs)) / np.sqrt(N)
    grid = packed_to_grid(coordinates)
    # Public edge storage repeats half the entries; only even physical rows
    # have independent DC/Nyquist coordinates. Mask the other display sites.
    grid[:, 1::2, 0] = np.nan; grid[:, 1::2, -1] = np.nan
    restored = np.asarray(w.to_time_series().data)
    reconstruction = float(np.linalg.norm(restored-values) / np.linalg.norm(values))
    energy_error = float(np.max(abs(np.sum(coordinates**2, axis=1)-1)))
    if reconstruction > 1e-8 or energy_error > 1e-8:
        raise ValueError('Gaussian reconstruction/independent-energy gate failed')
    return dict(values=values, grid=grid, coordinates=coordinates,
        time=np.asarray(w.time_grid)-N/(2*FS), frequency=np.asarray(w.freq_grid),
        normalization_factors=norms.tolist(), roundtrip_relative_error=reconstruction,
        independent_energy_max_error=energy_error,
        displayed_time_energy=np.sum(values[:, abs(TIME) <= VIEW]**2, axis=1).tolist())

def panels(display, labels, filename, title, description, frequency_max, band=False):
    count = len(labels)
    tm = abs(display['time']) <= VIEW
    fm = display['frequency'] <= frequency_max
    images = display['grid'][:, tm][:, :, fm]
    limit = float(np.nanmax(abs(images))); floor = limit**2 * 1e-6
    fig, axes = plt.subplots(3, count, figsize=(5.1*count, 8.5), sharex=True, squeeze=False,
                             gridspec_kw={'height_ratios':[.75, 1, 1]})
    left = .115 if count == 2 else .085
    fig.subplots_adjust(left=left, right=.88, bottom=.19, top=.79, wspace=.16, hspace=.27)
    time_mask = abs(TIME) <= VIEW
    amplitude_limit = np.max(abs(display['values'][:, time_mask])) * 1.06
    for column, label in enumerate(labels):
        ax = axes[0, column]
        ax.plot(1000*TIME[time_mask], display['values'][column, time_mask], color=('#3376a4','#608354','#b56339')[column%3], lw=.85)
        ax.set_title(label, fontsize=10); ax.set_ylim(-amplitude_limit, amplitude_limit); ax.grid(alpha=.2)
        for row in (1, 2):
            ax = axes[row, column]; values = images[column].T
            if row == 1:
                signed = ax.pcolormesh(1000*display['time'][tm], display['frequency'][fm], values,
                    shading='nearest', cmap='RdBu_r', vmin=-limit, vmax=limit, rasterized=True)
            else:
                energy = ax.pcolormesh(1000*display['time'][tm], display['frequency'][fm], np.maximum(values**2, floor),
                    shading='nearest', cmap='magma', norm=LogNorm(vmin=floor, vmax=limit**2), rasterized=True)
            if band:
                for boundary in (300,800):ax.axhline(boundary, ls=':', color='#a0a0a0', lw=.75)
            ax.set_ylim(0, frequency_max)
        axes[2,column].set_xlabel('Time from source center / glitch trigger [ms]')
        for ax in axes[:,column]:ax.set_xlim(-1000*VIEW, 1000*VIEW);ax.axvline(0, color='.55', lw=.6, alpha=.7)
    axes[0,0].set_ylabel('Time amplitude\n(unit complete-frame norm)')
    axes[1,0].set_ylabel('Signed WGD\nFrequency center [Hz]')
    axes[2,0].set_ylabel('WGD coefficient²\nFrequency center [Hz]')
    fig.colorbar(signed, cax=fig.add_axes((.902,.448,.017,.187)), label='Signed independent coordinate')
    fig.colorbar(energy, cax=fig.add_axes((.902,.19,.017,.187)), label='Coefficient² (common log scale)')
    fig.suptitle(title, y=.975, fontsize=15)
    fig.text(left,.93,description,fontsize=9 if count == 2 else 10)
    retained=' / '.join(f'{100*x:.1f}%' for x in display['displayed_time_energy'])
    fig.text(left,.886,f'Each complete 0.5 s frame has unit display energy; central ±120 ms retains {retained}.',fontsize=9)
    fig.text(left,.09,'Gaussian Wilson: 7.8125 ms × 64 Hz cells; ν=0.5, support 16. Shared colour limits; odd edge sites masked.',fontsize=8 if count == 2 else 8.5)
    fig.text(left,.044,'CCSN is a clean simulated source; the archived blip contains detector noise. Power maps discard sign/phase.',fontsize=8 if count == 2 else 8.5)
    fig.savefig(OUT/(filename+'.png'),dpi=180);fig.savefig(OUT/(filename+'.pdf'));plt.close(fig)
    return dict(common_signed_limit=limit, common_energy_floor=floor, frequency_view_max=frequency_max)

def gallery(display, assignments):
    tm=abs(display['time'])<=VIEW; limit=float(np.nanmax(display['grid'][:,tm]**2)); floor=limit*1e-6
    fig,axes=plt.subplots(2,3,figsize=(14.5,7.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.065,right=.9,bottom=.17,top=.84,wspace=.11,hspace=.26)
    for row in (0,1):
        for col,a in enumerate(assignments):
            ax=axes[row,col];index=2*col+row
            values=display['grid'][index,tm].T**2
            image=ax.pcolormesh(1000*display['time'][tm],display['frequency'],np.maximum(values,floor),
                shading='nearest',cmap='magma',norm=LogNorm(vmin=floor,vmax=limit),rasterized=True)
            title=a['waveform']['name'] if row==0 else a['episode']['event']['id']+' (observed blip + noise)'
            ax.set_title(title,fontsize=10);ax.set_xlim(-120,120);ax.set_ylim(0,2048);ax.axvline(0,color='.65',lw=.6)
            if col==0:ax.set_ylabel(('Clean CCSN' if row==0 else 'Real H1 blip')+'\nFrequency center [Hz]')
            if row==1:ax.set_xlabel('Time from center / trigger [ms]')
    fig.colorbar(image,cax=fig.add_axes((.922,.17,.013,.67)),label='Independent coefficient² / complete frame energy')
    fig.suptitle('Full-band WGD morphology: three CCSN sources and three real blips',y=.965,fontsize=15)
    fig.text(.065,.9,'First three predeclared H1 calibration pairs; no PSD whitening or frequency cut. Shared scale after unit frame norms.',fontsize=10)
    fig.text(.065,.092,'Top: conditioned physical source coefficients before training mean/scale. Bottom: mean/tapered detector strain, including noise.',fontsize=9)
    fig.text(.065,.04,'Displayed crop is ±120 ms of a 0.5 s frame; colour floor clips the display only. These examples do not establish population separation.',fontsize=8.5)
    fig.savefig(OUT/'gallery.png',dpi=180);fig.savefig(OUT/'gallery.pdf');plt.close(fig)
    return dict(common_energy_maximum=limit,common_energy_floor=floor)

def main():
    OUT.mkdir(exist_ok=True)
    plan_path=REPO/'out_compressed_bank_20261010/plan.json';plan=read(plan_path)
    assignments=[a for a in plan['assignments'] if a['cohort']=='calibration' and a['episode']['event']['host']=='H1'][:3]
    if len(assignments)!=3:raise ValueError('Missing ordinal calibration examples')
    source_path=REPO/'out_faithful_pca_vae/waveforms_evidence_validation.npz'
    if sha(source_path)!=plan['heldout_sha256']:raise ValueError('Development source changed')
    prepared=read(REPO/'out_wgd_training_20261013/prepare.json');geometry_path=REPO/'out_wgd_training_20261013/geometry.npz'
    if sha(geometry_path)!=prepared['geometry_sha256']:raise ValueError('Training source geometry changed')
    geometry=TrainingGeometry.load(geometry_path)
    with np.load(source_path,allow_pickle=False) as data:
        if not np.array_equal(data['time'],geometry.source_time):raise ValueError('Source grid changed')
        native=[]
        for a in assignments:
            row=a['waveform']['row']
            if str(data['names'][row])!=a['waveform']['name']:raise ValueError('Ordinal source identity changed')
            native.append(np.asarray(data['x'][row],dtype=float))
    source=geometry.physical(np.asarray(native))
    full=[];raw_glitches=[];examples=[];noise=reference_psd=None
    for i,a in enumerate(assignments):
        event=a['episode']['event'];archive=REPO.parent/a['episode']['path']
        if event['split']!='calibration' or event['host']!='H1' or sha(archive)!=a['episode']['sha256']:
            raise ValueError('Non-calibration or changed archive')
        with np.load(archive,allow_pickle=False) as data:
            glitch,meta=crop(data,'glitch','H1')
            if meta['gps']!=event['gps']:raise ValueError('Glitch trigger mismatch')
            if i==0:
                noise,noise_meta=crop(data,'noise','H1')
                reference_psd=np.interp(FREQUENCY,np.fft.rfftfreq(16384,1/FS),data['noise_H1_psd'])
        full.extend([source[i],data_condition(glitch)])
        raw_glitches.append(glitch)
        examples.append(dict(source=a['waveform'],glitch=event,archive_path=str(archive),archive_sha256=sha(archive),**meta))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    unweighted=transform(np.asarray(full))
    primary=transform(np.asarray(full[:2]))
    primary_labels=[assignments[0]['waveform']['name']+'\nClean simulated CCSN',assignments[0]['episode']['event']['id']+'\nObserved H1 blip + detector noise']
    raw_limits=panels(primary,primary_labels,'time_signed_energy','Unwhitened Gaussian-window coordinates',
        'Full physical WGD; source uses training conditioning. Observed blip is mean/tapered, with no PSD weighting.',2048)
    gallery_limits=gallery(unweighted,assignments)
    band=(FREQUENCY>=300)&(FREQUENCY<=800)
    if np.any(reference_psd[band]<=0) or not np.isfinite(reference_psd).all():raise ValueError('Invalid reference PSD')
    gain=np.zeros_like(reference_psd);median=np.median(reference_psd[band]);gain[band]=np.sqrt(median/reference_psd[band])
    weighted=[np.fft.irfft(np.fft.rfft(data_condition(v))*gain,n=N) for v in (source[0],noise,raw_glitches[0])]
    norm_conversion=np.sqrt(2/(FS*median));injection_factor=20/(np.linalg.norm(weighted[0])*norm_conversion)
    nominal_fd=np.fft.rfft(data_condition(source[0]))*injection_factor
    rho=np.sqrt(4/(N*FS)*np.sum(abs(nominal_fd[band])**2/reference_psd[band]))
    if not np.isclose(rho,20,rtol=1e-12):raise ValueError('Nominal injection norm failed replay')
    weighted_display=transform(np.asarray([weighted[0],weighted[1]+injection_factor*weighted[0],weighted[2]]))
    weighted_labels=['Same intrinsic CCSN\nNo detector noise','Same CCSN + real calibration noise\nNominal reference-PSD source norm 20','Same observed H1 blip\nReal strain includes noise']
    weighted_limits=panels(weighted_display,weighted_labels,'reference_weighted','WGD after reference-PSD weighting and frequency selection',
        '300–800 Hz Fourier selection; one common archived H1 PSD. This conditioned view differs from the VAE inputs.',1024,True)
    arrays=OUT/'display_arrays_local.npz'
    np.savez_compressed(arrays,time=TIME,full_unit=unweighted['values'],full_coordinates=unweighted['coordinates'],
        weighted_unit=weighted_display['values'],weighted_coordinates=weighted_display['coordinates'],gain=gain)
    files=[plan_path,source_path,geometry_path,HERE/'plot_examples.py',REPO/'studies/wgd_training_20261013/geometry.py']
    package=Path(wdm_transform.__file__).resolve().parent
    report=dict(scope='Ordinal illustrative development sources and calibration detector records; no classifier or population inference',
        selection='First three H1 calibration assignments in existing frozen plan, retained without visual/outcome selection',examples=examples,
        configuration=dict(fs=FS,n=N,nt=NT,nf=N//NT,window='gaussian',nu=NU,support=SUPPORT,dt_seconds=1/FS,
            cell_time_spacing_seconds=(N//NT)/FS,cell_frequency_spacing_hz=FS/(2*(N//NT)),time_crop_seconds=[-VIEW,VIEW]),
        unweighted=dict(description='Conditioned physical source before training mean/scale; observed frame has mean subtraction and Tukey alpha.2. No PSD weighting or band selection.',
            shape_display_norm='Separate complete 0.5s L2 norms; removes amplitude, does not equalize noise or astrophysical SNR',**raw_limits,
            examples_complete_norms=unweighted['normalization_factors'],examples_time_crop_energy_fraction=unweighted['displayed_time_energy']),
        reference_weighted=dict(description='Fixed archived H1 noise PSD weighting and300–800Hz Fourier cut; not actual VAE input features or calibrated real-noise likelihood',
            noise_gps=noise_meta['gps'],reference_psd_sha256=hashlib.sha256(reference_psd.tobytes()).hexdigest(),
            nominal_injected_source_Fourier_PSD_norm=float(rho),injection_factor=float(injection_factor),
            normalization_factors=weighted_display['normalization_factors'],time_crop_energy_fraction=weighted_display['displayed_time_energy'],**weighted_limits),
        validations={name:{key:d[key] for key in ('roundtrip_relative_error','independent_energy_max_error')} for name,d in [('unweighted',unweighted),('weighted',weighted_display)]},
        gallery_display=gallery_limits,input_hashes={str(p):sha(p) for p in files},
        package_sources={str(p):sha(p) for p in package.rglob('*.py')},
        versions={p:importlib.metadata.version(p) for p in ('numpy','scipy','jax','matplotlib')},
        no_sealed_final_waveform_or_strain_reads=True,no_data_fetch=True,no_model_training=True,
        preserved_initial_attempt='initial_double_data_taper: weighted glitch was accidentally data-tapered twice; corrected current output applies one common data window',
        output_hashes={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.png','.pdf','.npz')})
    (OUT/'provenance.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('WGD_VIEWS_PASS',json.dumps(report['validations']),flush=True)

if __name__=='__main__':main()
