"""Repeat the saved covariance reference with more live points or a moved angle cut."""
import argparse
import json
import time
import numpy as np
import jax
from .covariance_independent_sampler import load
from .covariance_pca_reference import target, polarization_marginal_target
from .sampling import run_nested
from .common import DEFAULT_OUT, write_json, save_npz, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rotated',action='store_true')
    parser.add_argument('--nlive',type=int,default=2000)
    parser.add_argument('--slices',type=int,default=20)
    parser.add_argument('--polarization-nodes',type=int)
    parser.add_argument('--seeds',type=int,nargs='+',default=[751,752])
    args=parser.parse_args()
    jax.config.update('jax_enable_x64',True)
    p,c,a=load()
    origin=-np.pi/2 if args.rotated else 0.
    label='rotated' if args.rotated else 'highlive'
    if args.polarization_nodes:
        label=f'psi_marginal{args.polarization_nodes}'
    label+=f'_nlive{args.nlive}_slices{args.slices}'
    model=(polarization_marginal_target(p,c,args.polarization_nodes) if args.polarization_nodes
           else target(p,c,False,polarization_origin=origin))
    rows=[]
    for seed in args.seeds:
        start=time.monotonic()
        d,s=run_nested(model,seed,args.nlive,args.slices,.05,160000)
        path=DEFAULT_OUT/'normalization_audit'/f'covariance_{label}_{seed}.npz'
        save_npz(path,**s)
        rows.append(dict(seed=seed,nlive=args.nlive,slices=args.slices,diagnostics=d,
                         seconds=time.monotonic()-start,samples_sha256=sha(path)))
        write_json(DEFAULT_OUT/'normalization_audit'/f'covariance_{label}.json',
                   dict(prepared_sha256=a['prepared_sha256'],polarization_origin=origin,
                        polarization_nodes=args.polarization_nodes,
                        implementation_sha256=sha(__file__),rows=rows))
        print(json.dumps(rows[-1]),flush=True)


if __name__=='__main__':
    main()
