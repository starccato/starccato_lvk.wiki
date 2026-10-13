"""Display the first training event and all predeclared real-blip counts."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'out_glitch_regression_20261013'
N,FS=2048,4096


def main():
    with np.load(OUT/'comparison_training_shapes.npz',allow_pickle=False) as f:
        event=str(f['event_ids'][0])
        values={name:np.asarray(f[name][0],dtype=float) for name in ('old_narrow_training_cores','new_global_original','new_global_lineclean')}
    names={'old_narrow_training_cores':'Earlier narrow core','new_global_original':'New wide global bank',
           'new_global_lineclean':'Same new bank, line mask'}
    colors=['#6a3d80','#bd3a32','#237a45']
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    time=(np.arange(N)-N//2)/FS
    freq=np.fft.rfftfreq(N,1/FS)
    for (name,x),color in zip(values.items(),colors):
        sign=1. if x[N//2]>=0 else -1.
        axes[0].plot(time*1000,sign*x,color=color,label=names[name],lw=1.2)
        spectrum=2*abs(np.fft.rfft(x)/FS)**2
        axes[1].plot(freq,np.maximum(spectrum,1e-12),color=color,label=names[name],lw=1.3)
    axes[0].set(xlim=(-150,150),xlabel='Time from extraction centre [ms]',ylabel='Unit-hRSS shape [s⁻¹ᐟ²]')
    axes[1].axvspan(300,800,color='#aaaaaa',alpha=.15)
    axes[1].set(xlim=(0,1100),yscale='log',ylim=(1e-9,.2),xlabel='Frequency [Hz]',ylabel='Shape spectral power [1/Hz]')
    for ax in axes:ax.grid(alpha=.2)
    axes[1].text(550,.08,'Scoring band',ha='center',fontsize=8)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.04),ncol=3,fontsize=8)
    fig.suptitle('Physical bank estimates: first training event '+event,fontsize=11)
    fig.text(.5,-.10,'Same physical-event index. Sign aligned for display only; all traces use complete-frame unit hRSS. Estimated templates, not clean truth.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.93))
    for suffix in ('.png','.pdf'):fig.savefig(OUT/('physical_ringing'+suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)
    data=pd.read_csv(OUT/'acceptance.csv');data=data[data.kind=='observed_blip']
    labels=['New global','New local','Old narrow cores','Old PCA8','Old VAE5','Global + line mask','Local + line mask']
    fig,ax=plt.subplots(figsize=(9,3.5))
    ax.bar(np.arange(len(data)),data.accepted_as_signal,color=['#bd3a32','#e68613','#9272b0','#6a3d80','#4c6095','#237a45','#4b9b75'])
    for index,row in enumerate(data.itertuples()):ax.text(index,row.accepted_as_signal+.15,f'{row.accepted_as_signal}/{row.trials}',ha='center',fontsize=9)
    ax.set(ylim=(0,10),ylabel='Blips accepted as signal',title='Matched finite-bank diagnostic: 25 historical real validation blips')
    ax.set_xticks(np.arange(len(labels)),labels,rotation=18,ha='right',fontsize=9)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.text(.5,.01,'Original CCSN numerator, same raw observations/covariance/amplitude/arrival priors; each threshold accepts 12/128 Gaussian calibration noise.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1))
    for suffix in ('.png','.pdf'):fig.savefig(OUT/('real_blip_comparison'+suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)
    (OUT/'display_provenance.json').write_text(json.dumps(dict(event=event,selection='First training index before inspecting display',
        normalization='Original complete-frame hRSS shape; sign aligned for display only',
        scope='Physical estimated banks and conditional reused real-blip counts; not clean truth/FAR'),indent=2)+'\n')


if __name__=='__main__':main()
