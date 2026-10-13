"""Scalar results and static research figures; no reserved data access."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import time
import sys
import numpy as np
from scipy.special import logsumexp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from run import OUT, HERE, write

def collect():
    cases=json.loads((OUT/'cases.json').read_text())['cases'];rows=[]
    for path in sorted((OUT/'inference').glob('*/*/complete.json')):
        record=json.loads(path.read_text());r=record['result'];row={k:record[k] for k in ('case','model','role','host','seconds_total')}
        row.update(status=r['status'],proposal_seconds=r.get('proposal_seconds'),final_draws_per_batch=r.get('final_draws_per_batch'),
            logB=r.get('domains',{}).get('fourier',{}).get('logB'),batch_range=r.get('domains',{}).get('fourier',{}).get('batch_logB_range'),
            minimum_batch_ess=r.get('domains',{}).get('fourier',{}).get('minimum_batch_ess'),
            minimum_ess_fraction=r.get('domains',{}).get('fourier',{}).get('minimum_batch_ess_fraction'),
            max_weight=r.get('domains',{}).get('fourier',{}).get('maximum_batch_weight'),
            paired_logB_error=r.get('paired_domain_parity',{}).get('pooled_logB_difference'),
            paired_loglike_error=r.get('paired_domain_parity',{}).get('max_loglike_and_logweight_difference'),
            posterior_weight_l1=r.get('paired_domain_parity',{}).get('normalized_posterior_weight_l1'),
            importance_passed=r.get('importance_gates_passed',False),
            posterior_latent_resample_error=r.get('posterior_resample_domain_max_difference'))
        rows.append(row)
    lookup={(r['case'],r['model']):r for r in rows};models=sorted(set(r['model'] for r in rows))
    by_model={m:dict(targets=sum(r['model']==m for r in rows),passed=sum(r['model']==m and r['importance_passed'] for r in rows),
        seconds_median=float(np.median([r['seconds_total'] for r in rows if r['model']==m]))) for m in models}
    comparisons=[]
    for case in cases:
        name=case['name'];c=dict(case=name,kind=case['kind'],episode=case['episode'],data_dd_over_rank=case['data_dd_over_rank'])
        for rank in (4,8,16,32):
            r=lookup.get((name,f'pca_gaussian_d{rank}'))
            c[f'pca{rank}']=r['logB'] if r else None
            c[f'pca{rank}_passed']=r['importance_passed'] if r else False
        for d in (4,8):
            group=[lookup.get((name,f'vae_d{d}_seed{s}')) for s in (0,1,2)]
            valid=[r['logB'] for r in group if r and r['logB'] is not None]
            c[f'vae{d}_all_seed_logB']=valid
            c[f'vae{d}_seed_range']=float(np.ptp(valid)) if valid else None
            c[f'vae{d}_all_seeds_passed']=all(r and r['importance_passed'] for r in group)
        for family in ('pca8','vae5'):
            group=[lookup.get((name,f'grouped_o3a_{family}__{det}')) for det in ('H1','L1')]
            vals=[r['logB'] for r in group if r and r['logB'] is not None]
            c[f'glitch_{family}_host_mixture_logB']=float(logsumexp(vals)-np.log(2)) if len(vals)==2 else None
            c[f'glitch_{family}_both_hosts_passed']=all(r and r['importance_passed'] for r in group)
        if case['kind']=='signal8_blip':
            g=lookup.get((name,'grouped_o3a_pca8__'+case['host']))
            c['signal_given_known_host_glitch']={}
            for m in [f'pca_gaussian_d{d}' for d in (4,8,16,32)]+[f'vae_d{d}_seed{s}' for d in (4,8) for s in (0,1,2)]:
                sg=lookup.get((name,m+'__plus_glitch_pca8'))
                if sg and g and sg['logB'] is not None and g['logB'] is not None:
                    c['signal_given_known_host_glitch'][m]=dict(logB=sg['logB']-g['logB'],importance_passed=sg['importance_passed'] and g['importance_passed'])
        comparisons.append(c)
    finite=[r for r in rows if r['logB'] is not None]
    summary=dict(cases=len(cases),expected_targets=188,completed_targets=len(rows),importance_passed=sum(r['importance_passed'] for r in rows),
        inconclusive=sum(not r['importance_passed'] for r in rows),
        maximum_paired_loglike_error=max((r['paired_loglike_error'] or 0 for r in finite),default=0),
        maximum_paired_logB_error=max((r['paired_logB_error'] or 0 for r in finite),default=0),
        maximum_posterior_weight_l1=max((r['posterior_weight_l1'] or 0 for r in finite),default=0),
        maximum_posterior_latent_resample_error=max((r['posterior_latent_resample_error'] or 0 for r in finite),default=0),
        total_matrix_target_seconds=sum(r['seconds_total'] for r in rows),by_model=by_model,comparisons=comparisons,
        rows=rows,meaning='Scores are log B(model/noise), conditional on fixed sky/polarization/timing and saved PSD; local-glitch host mixture uses equal host priors.',
        limits=['All real-noise PSD adequacy unresolved; no calibrated search or SMEE reproduction.','The common amplitude prior is too restrictive for several injections: H1 nominal amplitudes5-18 prior sigma; posterior recovery and model rankings are not performance conclusions.','Importance gates do not prove mode coverage or absolute evidence accuracy.','Initial numerical runtime repair attempt retained separately; only fixed-engine matrix summarized.'])
    write(OUT/'summary.json',summary)
    with (OUT/'scores.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]) if rows else ['case']);writer.writeheader();writer.writerows(rows)
    return summary

def plots(summary):
    cases=json.loads((OUT/'cases.json').read_text())['cases'];rows=summary['rows'];lookup={(r['case'],r['model']):r for r in rows}
    modelnames=[f'pca_gaussian_d{d}' for d in (4,8,16,32)]+[f'vae_d{d}_seed{s}' for d in (4,8) for s in (0,1,2)]
    matrix=np.full((len(cases),len(modelnames)),np.nan);failed=[]
    for i,c in enumerate(cases):
        for j,m in enumerate(modelnames):
            r=lookup.get((c['name'],m))
            if r and r['logB'] is not None:
                matrix[i,j]=r['logB']
                if not r['importance_passed']:failed.append((j,i))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(12,6.4));image=ax.imshow(matrix,aspect='auto',cmap='viridis')
    ax.set_xticks(range(len(modelnames)),['PCA'+str(d) for d in (4,8,16,32)]+['VAE'+str(d)+' s'+str(s) for d in (4,8) for s in (0,1,2)],rotation=35,ha='right')
    ax.set_yticks(range(len(cases)),[c['episode'].split('_')[0]+' episode: '+c['kind'].replace('_',' + ') for c in cases]);ax.grid(False)
    for j,i in failed:
        rgba=image.cmap(image.norm(matrix[i,j]));light=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
        ax.scatter(j+.32,i-.29,marker='x',c='white' if light<.5 else 'black',s=25)
    for i in range(len(cases)):
        for j in range(len(modelnames)):
            if np.isfinite(matrix[i,j]):
                rgba=image.cmap(image.norm(matrix[i,j]));light=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if light<.5 else 'black')
    fig.colorbar(image,ax=ax,label='Conditional log B(signal/noise) [nat]')
    ax.set_title('Existing models: full-covariance Fourier and Gaussian-window scores coincide')
    ax.set_xlabel('All frozen signal models; stronger PCA retained')
    if failed:ax.legend(handles=[Line2D([],[],marker='x',color='black',linestyle='',label='IS gates failed')],loc='upper left',bbox_to_anchor=(1.01,-.08))
    fig.text(.01,.012,'Development only: shifted detector donors; fixed sky/polarization/timing; real-noise PSD mismatch remains.',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,1));fig.savefig(OUT/'model_scores.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.6))
    for passed,color,label in [(True,'#247e88','IS gates pass'),(False,'#d86636','IS gates fail')]:
        x=[i for i,r in enumerate(rows) if r['importance_passed']==passed and r['paired_loglike_error'] is not None]
        y=[max(rows[i]['paired_loglike_error'],1e-16) for i in x]
        ax.scatter(x,y,c=color,label=label,s=18)
    ax.axhline(1e-8,color='gray',ls='--',label='Parity target');ax.set_yscale('log');ax.set_ylabel('Max paired log-likelihood error [nat]');ax.set_xlabel('All case/model/hypothesis targets')
    ax.set_title('Coordinate parity is separate from evidence convergence');ax.legend(ncol=3,fontsize=9)
    fig.tight_layout();fig.savefig(OUT/'domain_parity.png',dpi=160);plt.close(fig)

def posterior_plot(summary):
    """Predetermined seed0/source8 illustration; failed gates remain labelled."""
    from scipy.signal.windows import tukey
    rows={(r['case'],r['model']):r for r in summary['rows']}
    name='H1_1258965492__signal8'
    inventory=json.loads((OUT/'input_inventory.json').read_text())
    with np.load(inventory['waveform_sources']['evidence_validation']['path'],allow_pickle=False) as source:grid=np.asarray(source['time'])*1000
    with np.load(OUT/'prepared.npz',allow_pickle=False) as a:truth=a[name+'__truth_native']*tukey(len(grid),.2)
    names=[f'pca_gaussian_d{d}' for d in (4,8,16,32)]+['vae_d4_seed0','vae_d8_seed0']
    if not all((OUT/'inference'/name/m/'posterior_physical.npz').exists() for m in names):return
    fig,axes=plt.subplots(2,3,figsize=(11,5.7),sharex=True,sharey=True)
    for ax,m in zip(axes.flat,names):
        with np.load(OUT/'inference'/name/m/'posterior_physical.npz',allow_pickle=False) as a:q=a['fourier_wave_component0_quantiles']/1e-22
        ax.fill_between(grid,q[0],q[2],alpha=.25,color='#247e88',label='5--95% pointwise')
        ax.plot(grid,q[1],color='#247e88',lw=1.2,label='Posterior median')
        ax.plot(grid,truth/1e-22,color='black',lw=1,ls='--',label='Injected truth')
        passed=rows[(name,m)]['importance_passed'];ax.set_title(m.replace('pca_gaussian_d','PCA').replace('vae_d','VAE').replace('_seed0',' seed0')+('' if passed else ' *'),fontsize=10)
        ax.set_xlim(-28,28)
    axes[1,0].set_xlabel('Native source time [ms]');axes[1,1].set_xlabel('Native source time [ms]');axes[1,2].set_xlabel('Native source time [ms]')
    axes[0,0].set_ylabel('Source strain / 1e−22');axes[1,0].set_ylabel('Source strain / 1e−22');axes[0,0].legend(fontsize=7)
    fig.suptitle('Conditional source illustration: H1 episode, SNR8; injection amplitude10 prior sigma',fontsize=12)
    fig.text(.01,.01,'* IS gates failed. Restrictive amplitude prior and300–800Hz data band limit recovery. Native samples before frame projection/delay; all seeds retained.',fontsize=8)
    fig.tight_layout(rect=(0,.045,1,.97));fig.savefig(OUT/'posterior_source.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    s=collect();plots(s);posterior_plot(s);print(json.dumps({k:s[k] for k in ('completed_targets','importance_passed','inconclusive','maximum_paired_loglike_error','maximum_paired_logB_error','total_matrix_target_seconds')},indent=2))
