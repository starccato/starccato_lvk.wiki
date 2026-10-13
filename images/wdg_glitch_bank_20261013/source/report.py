"""Inspectable development figures and compact scalar summaries."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from denoising import OUT,HERE,N,FS,forward,grid,sha,save_json

COLORS={'identity':'#999999','time_pca4':'#aec7e8','time_pca8':'#1f77b4',
        'time_pca16':'#194e82','time_pca32':'#172c46','time_pca64':'#3a7d44',
        'time_pca96':'#6a3d80','wdg_local4':'#e68613','wdg_local8':'#bd3a32'}
LABELS={'identity':'No denoising','wdg_local4':'Local WDG4','wdg_local8':'Local WDG8'}
LABELS.update({f'time_pca{r}':f'Global PCA{r}' for r in (4,8,16,32,64,96)})


def write_figure(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=180,bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    plt.close(fig)


def recovery_figures(out):
    a=pd.read_csv(out/'recovery.csv');extra=out/'capacity_controls.csv'
    if extra.exists():
        b=pd.read_csv(extra)
        a=pd.concat([a,b[b.method.isin(['time_pca64','time_pca96'])]],ignore_index=True)
    a=a[(a.role=='confirmation')&(a.nominal_snr>0)]
    methods=[m for m in COLORS if m in set(a.method)]
    weighted=pd.read_csv(extra) if extra.exists() else None
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True)
    for column,background in enumerate(('gaussian','real')):
        for row,metric in enumerate(('white_relative_sqerr','primary30_1024_relative_sqerr' if weighted is not None else 'physical_relative_sqerr')):
            axis=axes[row,column]
            for method in methods:
                source=weighted if row==1 and weighted is not None else a
                data=source[(source.role=='confirmation')&(source.nominal_snr>0)&(source.background==background)&(source.method==method)]
                if data.empty:continue
                med=data.groupby('nominal_snr')[metric].median()
                axis.plot(med.index,med.values,'o-',label=LABELS[method],color=COLORS[method],
                          linewidth=2 if 'local' in method else 1.1,markersize=4)
            axis.set_yscale('log');axis.grid(alpha=.2,which='both')
            axis.set_xticks([4,8,16,32]);axis.set_xlim(3,33)
            if row==0:axis.set_title('Known Gaussian noise' if background=='gaussian' else 'Archived real noise')
            else:axis.set_xlabel('Nominal injected Fourier PSD SNR')
            if column==0:axis.set_ylabel('Whitened relative squared error' if row==0 else ('Stationary PSD-weighted squared error' if weighted is not None else 'Physical relative squared error'))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.06),ncol=5,fontsize=8)
    fig.suptitle('Known analytic glitches: denoising recovery on separate confirmation backgrounds',fontsize=12)
    fig.text(.5,-.11,'Fixed true crop. Lower: 30–1024 Hz short-grid stationary diagnostic, not calibrated evidence. Local WDG has greater conditional capacity.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.95));write_figure(fig,out/'recovery')
    summaries=a.groupby(['background','method','nominal_snr'])[
        ['white_relative_sqerr','physical_relative_sqerr','white_mismatch']].median().reset_index()
    summaries.to_csv(out/'confirmation_recovery_summary.csv',index=False)
    return summaries


def real_glitch_figure(out):
    with np.load(out/'bank_arrays.npz',allow_pickle=False) as f:
        indices=np.flatnonzero(f['roles']=='validation')[:3]
        names=f['event_ids'][indices];v=f['noise_variance'][indices]
        arrays={m:f['white_'+m][indices] for m in ('identity','time_pca8','wdg_local4','wdg_local8')}
    fig,axes=plt.subplots(3,4,figsize=(11,6),sharex=True,sharey=True)
    active=grid(np.ones(N),inactive=np.nan)
    times=(np.arange(64)-32)*32/FS;freq=np.arange(33)*FS/(2*32)
    for column,(method,x) in enumerate(arrays.items()):
        q=forward(x);power=grid(q*q/np.maximum(v,1e-12),inactive=np.nan)
        for row in range(3):
            im=axes[row,column].pcolormesh(times*1000,freq,power[row].T,
                norm=LogNorm(vmin=.1,vmax=1e4),cmap='magma',shading='nearest')
            axes[row,column].set_xlim(-100,100);axes[row,column].set_ylim(0,1100)
            if row==0:axes[row,column].set_title(LABELS[method],fontsize=10)
            if column==0:axes[row,column].set_ylabel(str(names[row])+'\nFrequency [Hz]',fontsize=8)
            if row==2:axes[row,column].set_xlabel('Time from extracted peak [ms]',fontsize=8)
    fig.suptitle('First three validation blips: signed WDG denoising, displayed as coefficient power',fontsize=11)
    fig.text(.5,.01,'Power divided by estimated local extraction variance. These conditioned views are not the physical bank or independent-pixel likelihood.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.03,.92,.95))
    cax=fig.add_axes([.93,.16,.014,.64]);fig.colorbar(im,cax=cax,label='Coefficient power / noise variance')
    write_figure(fig,out/'real_glitch_views')
    return dict(event_ids=names.tolist(),selection='firstthree validation rows, before visualinspection',
                displayed_units='event-PSD-conditioned WDG squared coefficient / quiet-context variance')


def compression_figures(out,shape=False):
    rows=[];deployments=[]
    banks=('globalPCA8_shape','localWDGPCA8_shape') if shape else ('globalPCA8','localWDGPCA8')
    suffix='_shape' if shape else ''
    for bank in banks:
        path=out/('compression_'+bank)/'compression_assessment.json'
        if not path.exists():continue
        meta=json.loads(path.read_text())
        for row in meta['summaries']:rows.append(dict(bank=bank,**row))
        for row in meta['deployments']:deployments.append(dict(bank=bank,**row))
    if not rows:return None
    frame=pd.DataFrame(rows);deploy=pd.DataFrame(deployments)
    frame.to_csv(out/('compression'+suffix+'_summary.csv'),index=False);deploy.to_csv(out/('compression'+suffix+'_costs.csv'),index=False)
    keys=list(deploy.columns)
    size=next((k for k in ('saved_bank_payload_bytes','bank_payload_bytes','payload_bytes','archive_bytes','bank_archive_bytes') if k in keys),None)
    if size is None:
        save_json(out/'compression_field_inventory.json',{'deployment_fields':keys})
        return frame
    joined=frame[frame.role=='checkpoint'].merge(deploy[['bank','method',size]],on=['bank','method'])
    weighted='reference_noise_weighted_target_residual_median'
    metric=weighted if weighted in joined else 'physical_residual_median'
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for axis,bank in zip(axes,banks):
        subset=joined[joined.bank==bank]
        for domain,color in [('time','#1f77b4'),('meyer','#6a3d80'),('gaussian','#e68613')]:
            for beta in (0,1):
                selection=subset[subset.method.str.startswith(domain+'_beta'+str(beta))]
                axis.scatter(selection[size]/1000,selection[metric],marker='o' if beta==1 else 'x',
                    s=28,color=color,label=domain+f' VAE beta{beta}',alpha=.8)
        p=subset[subset.method.str.startswith('pca')]
        axis.plot(p[size]/1000,p[metric],'*-',color='#172c46',label='Exact PCA',markersize=9)
        for _,row in p.iterrows():axis.annotate(row.method.upper(),(row[size]/1000,row[metric]),fontsize=7)
        axis.set_yscale('log');axis.grid(alpha=.2);axis.set_xlabel('Saved bank payload [kB]')
        axis.set_title('Global PCA8 target' if bank.startswith('globalPCA8') else 'Local WDG8 target')
    axes[0].set_ylabel('Reference PSD-weighted target residual' if metric==weighted else 'Physical target residual')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.12),ncol=4,fontsize=8)
    fig.suptitle(('Amplitude-factored shapes' if shape else 'Physical glitch estimates')+': 25 development validation events',fontsize=11)
    fig.text(.5,-.18,'Target reconstruction is separate from recovery of clean glitches and from calibrated search performance.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.95));write_figure(fig,out/('compression'+suffix+'_fidelity_cost'))
    return frame


def evidence_figure(out):
    path=out/'evidence_screen'/'acceptance.csv'
    if not path.exists():return None
    data=pd.read_csv(path)
    data=data[data.signal_model=='signal__original']
    versions=['original','pca4','pca8','pca16','pca32']+[
        f'{domain}_beta1_d8_s{seed}' for domain in ('time','meyer','gaussian') for seed in (0,1)]
    labels=['Original','PCA4','PCA8','PCA16','PCA32','Time VAE s0','Time VAE s1',
            'Meyer VAE s0','Meyer VAE s1','Gaussian VAE s0','Gaussian VAE s1']
    conditions=[('noise',0.,'Noise: false signal'),('signal',6.,'CCSN SNR6: signal'),
                ('glitch',20.,'Glitch SNR20: false signal')]
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),sharey=True)
    table=[]
    for axis,bank in zip(axes,('globalPCA8','localWDGPCA8')):
        counts=np.zeros((3,len(versions)),dtype=int)
        for row,(kind,snr,label) in enumerate(conditions):
            for col,version in enumerate(versions):
                selected=data[(data.glitch_model==bank+'__'+version)&(data.kind==kind)&(data.nominal_snr==snr)]
                if len(selected)!=1:raise ValueError('Incomplete acceptance comparison')
                r=selected.iloc[0]
                if r.confirmation_trials!=128 or r.calibration_noise_accepts!=12:
                    raise ValueError('Unexpected frozen trial count')
                counts[row,col]=r.confirmation_accepts
                table.append(dict(bank=bank,version=version,condition=label,
                                  accepts=int(r.confirmation_accepts),trials=128,
                                  threshold=float(r.threshold),ci_low=float(r.descriptive_conditional_binomial95_low),
                                  ci_high=float(r.descriptive_conditional_binomial95_high)))
        im=axis.imshow(counts,vmin=0,vmax=128,cmap='viridis',aspect='auto')
        for row in range(3):
            for col in range(len(versions)):
                axis.text(col,row,str(counts[row,col]),ha='center',va='center',fontsize=8,
                          color='white' if counts[row,col]<70 else '#101010')
        axis.set_xticks(np.arange(len(labels)),labels,rotation=50,ha='right',fontsize=8)
        axis.set_yticks(np.arange(3),[r[2] for r in conditions],fontsize=9)
        axis.set_title('Global PCA8 glitch target' if bank=='globalPCA8' else 'Local WDG8 glitch target',fontsize=10)
    fig.suptitle('Compression does not fix the original bank\'s unseen-glitch coverage failure',fontsize=12)
    fig.text(.5,.015,'Original CCSN numerator; each threshold accepts 12/128 calibration noise draws. Confirmation: four fixed PSDs, paired draws, one morphology per class.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.08,.93,.93))
    cax=fig.add_axes([.945,.43,.012,.36]);fig.colorbar(im,cax=cax,label='Accepted as signal / 128')
    write_figure(fig,out/'evidence_acceptance')
    pd.DataFrame(table).to_csv(out/'evidence_acceptance_summary.csv',index=False)
    return table


def real_observation_diagnostics(out):
    """Post-run descriptive application of the already frozen Gaussian thresholds."""
    screen=out/'evidence_screen'
    if not (screen/'scores.csv').exists():return None
    scores=pd.read_csv(screen/'scores.csv')
    thresholds=pd.read_csv(screen/'acceptance.csv')
    thresholds=thresholds[thresholds.kind=='noise']
    rows=[]
    for kind,role,expected in [('observed_blip','validation',25),
                               ('real_noise','original_calibration_development',8)]:
        data=scores[(scores.kind==kind)&(scores.role==role)].pivot(index='case',columns='model',values='logBF')
        if len(data)!=expected or data.isna().any().any():raise ValueError('Missing original-observation pairs')
        for r in thresholds.itertuples():
            statistic=data[r.signal_model]-np.logaddexp(np.log(.5),np.log(.5)+data[r.glitch_model])
            rows.append(dict(signal_model=r.signal_model,glitch_model=r.glitch_model,
                             kind=kind,role=role,trials=expected,
                             accepted_as_signal=int((statistic>r.threshold).sum()),
                             gaussian_calibration_threshold=float(r.threshold),
                             scope='Post-run conditional diagnostic; existing thresholds unchanged; selected/historically exposed data; not real-background calibration or FAR'))
    pd.DataFrame(rows).to_csv(out/'real_observation_acceptance.csv',index=False)
    return rows


def run(out=OUT):
    out=Path(out)
    recovery=recovery_figures(out);views=real_glitch_figure(out);compression=compression_figures(out);shapes=compression_figures(out,shape=True)
    evidence=evidence_figure(out)
    real=real_observation_diagnostics(out)
    meta=dict(status='development figures and summaries',sources={p.name:sha(p) for p in (HERE/'report.py',HERE/'PROTOCOL.md')},
        view_provenance=views,recovery_summary_rows=len(recovery),compression_summary_rows=0 if compression is None else len(compression),
        shape_compression_summary_rows=0 if shapes is None else len(shapes),
        evidence_summary_rows=0 if evidence is None else len(evidence),
        real_observation_diagnostic_rows=0 if real is None else len(real),
        artifacts={p.name:sha(p) for p in sorted(out.glob('*.png'))},scope='Recovery, target compression and original-data evidence are separate')
    save_json(out/'report.json',meta);print('REPORT',meta['artifacts'])


if __name__=='__main__':run()
