"""Independent Dynesty integration of the saved full-covariance PCA target."""
import json
import time
import numpy as np
from dynesty import NestedSampler
from scipy.special import ndtri, gammainccinv
from .common import DEFAULT_OUT, read_json, write_json, save_npz, sha
from .likelihood import cubic, gaussian_coefficients


def load():
    base=DEFAULT_OUT/'normalization_audit'/'covariance_pca_reference'
    audit=read_json(base.with_suffix('.json'))['audit']
    if sha(base.with_suffix('.npz')) != audit['prepared_sha256']:
        raise ValueError('Prepared covariance reference changed')
    cfg=read_json(DEFAULT_OUT/'protocol.json')
    index=read_json(DEFAULT_OUT/'preflight_index.json')[audit['case']]
    response=read_json(DEFAULT_OUT/index['path'])['response']
    with np.load(base.with_suffix('.npz')) as archive:
        prepared={name:{key:archive[name+'_'+key] for key in ('b','g','first','spacing','dd','bins')}
                  for name in ('H1','L1')}
    for name,p in prepared.items():
        p['response']=response[name]
        p['first']=int(p['first']);p['spacing']=float(p['spacing'])
        p['bins']=int(p['bins']);p['dd']=float(p['dd'])
    return prepared,cfg,audit


def functions(prepared,cfg,analytic):
    def prior(u):
        u=np.clip(u,np.nextafter(0.,1.),np.nextafter(1.,0.))
        x=np.empty(len(u))
        x[0]=-ndtri((1-u[0])/2)
        x[1]=cfg['time_prior'][0]+u[1]*np.ptp(cfg['time_prior'])
        x[2]=np.pi*u[2]
        if analytic:
            for i,p in enumerate(prepared.values()):
                x[3+i]=(cfg['noise_scale_prior']['scale']+p['dd']/2)/gammainccinv(
                    cfg['noise_scale_prior']['shape']+p['bins'],u[3+i])
        else:
            x[3:]=ndtri(u[3:])
        return x
    def likelihood(x):
        if not np.all(np.isfinite(x)):
            return -np.inf
        btotal,gtotal,total=np.zeros(5),np.zeros((5,5)),0.
        if not analytic: v=np.r_[1.,x[3:]]
        for i,p in enumerate(prepared.values()):
            r=p['response']
            a=x[0]*(r['plus_zero']*np.cos(2*x[2])+r['plus_quarter']*np.sin(2*x[2]))
            b=a*cubic(p['b'],p['first'],p['spacing'],x[1])
            g=a*a*cubic(p['g'],p['first'],p['spacing'],x[1]).reshape(5,5)
            if analytic:
                btotal+=b/x[3+i];gtotal+=g/x[3+i]
            else:
                shape=cfg['noise_scale_prior']['shape']+p['bins']
                rate=cfg['noise_scale_prior']['scale']+p['dd']/2
                total-=shape*np.log1p(-(v@b-.5*v@g@v)/rate)
        return gaussian_coefficients(btotal,gtotal)[0] if analytic else total
    return prior,likelihood


def run():
    prepared,cfg,audit=load()
    rows=[]
    output=DEFAULT_OUT/'normalization_audit'/'covariance_independent_sampler_v2.json'
    for analytic in (True,False):
        prior,likelihood=functions(prepared,cfg,analytic)
        for seed in (841,842):
            start=time.monotonic()
            sampler=NestedSampler(likelihood,prior,5 if analytic else 7,nlive=1000,
                                   bound='multi',sample='rwalk',periodic=[2],rstate=np.random.default_rng(seed))
            sampler.run_nested(dlogz=.05,print_progress=False)
            r=sampler.results
            path=output.parent/f'covariance_dynesty_v2_{analytic}_{seed}.npz'
            save_npz(path,samples=r.samples,log_weights=r.logwt-r.logz[-1])
            rows.append(dict(analytic=analytic,seed=seed,nlive=1000,log_bayes_factor=float(r.logz[-1]),
                             error=float(r.logzerr[-1]),seconds=time.monotonic()-start,
                             calls=int(np.sum(r.ncall)),samples_sha256=sha(path)))
            write_json(output,dict(prepared_sha256=audit['prepared_sha256'],
                                   implementation_sha256=sha(__file__),periodic_parameters=['psi'],rows=rows))
            print(json.dumps(rows[-1]),flush=True)


if __name__ == '__main__':
    run()
