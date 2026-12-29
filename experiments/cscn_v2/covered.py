"""Spatially balanced author sets and exact small-network likelihoods."""
from .local import limited, induce, rebalance
from .run import source, storage, fit, digest, inner, tensor, balanced, CFG, OUT, R
from scale import likelihood
from unittest.mock import patch
from time import perf_counter
from pathlib import Path
from math import comb
import numpy as np
import pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from threadpoolctl import threadpool_limits
import argparse
B=OUT/'local'

def select(k, refit=False):
    B.mkdir(parents=True,exist_ok=True)
    original=source(k);g=limited(original)
    if refit:
        from .check import final
        estimate,_=final(k,'scale')
        d=pd.read_csv(OUT/'results/registry.csv')
        coordinates = estimate.theta[:,1:] if k=='C' else estimate.w
        for role,xy in zip('Z' if k=='C' else 'UV',np.split(coordinates,1+int(g.directed))):
            d[[role+'_x',role+'_y']]=xy
    else:
        d=pd.read_csv(R/'authors.csv',float_precision='round_trip')
    assert tuple(d.author_id)==g.authors
    n,q=(400,8) if k=='C' else (256,4)
    roles='Z' if k=='C' else 'UV'
    s=g.support();w=s.sum(0)
    eligible=np.flatnonzero((s>0).all(0))
    # Inactive roles have blank coordinates and are ineligible for selection.
    bins=np.full((len(roles),g.n),-1,dtype=int)
    for j,role in enumerate(roles):
        xy=d.loc[eligible,[role+'_x',role+'_y']].to_numpy()
        assert np.isfinite(xy).all()
        angle=np.arctan2(xy[:,1],xy[:,0])%(2*np.pi)
        bins[j,eligible]=np.floor(angle*q/(2*np.pi)).astype(int)%q
    if k=='C':
        chosen=sorted(i for t in range(q) for i in sorted(eligible[bins[0,eligible]==t],key=lambda j:(-w[j],g.authors[j]))[:n//q])
    else:
        # Two sets of quadrant counts. Maximize incidence first, then minimize summed index.
        c=eligible
        A=np.vstack([(u[c]==t).astype(float) for u in bins for t in range(q)])
        ret=milp(-w[c]+c/(2*n*g.n),integrality=1,bounds=Bounds(0,1),constraints=[LinearConstraint(A,32,np.inf),LinearConstraint(np.ones((1,len(c))),n,n)],options={'mip_rel_gap':0.0})
        assert ret.success and ret.mip_gap==0
        chosen=list(c[ret.x>.5])
    ix=np.asarray(chosen)
    from .improve import improve
    if k=="D":
        from .informed import improve as informed
        ix,swaps=informed(g,ix,bins,eligible,2.,1.)
        assert all(np.bincount(u[ix], minlength=4).min() >= 32 for u in bins)
    else:
        ix,swaps=improve(g,ix,bins,eligible)
    print('swaps',swaps)
    assert len(ix)==n
    loc=induce(g,ix)
    assert not np.diff(ix).min()<=0
    frame=d.iloc[ix][['author_id','display']].copy()
    frame['index']=ix
    for j,r in enumerate(roles):
        frame[r+'_sector']=bins[j,ix]+1
        if k == "C":
            np.testing.assert_array_equal(np.bincount(bins[j,ix]),np.full(q,n//q))
        frame[r+'_small']=loc.support()[j]
        frame[r+'_low']=s[j,ix]
        frame[r+'_large']=original.support()[j,ix]
        print(k,r,'small support',np.bincount(bins[j,ix][loc.support()[j]>0],minlength=q))
    stat={}
    for name,graph in [('large',original),('low',g)]:
        stat[name+'_touching']=int(sum(np.isin(e%graph.n,ix).any(axis=1).sum() for e in graph.observed.values()))
        stat[name+'_inside']=sum(induce(graph,ix).counts.values())
    print(k,n,loc.counts,stat,flush=True)
    storage.write_json(B/(k+'-design.json'),dict(**stat,**loc.summary()))
    if not refit:
        expected=pd.read_csv(R/'balanced-positions.csv')
        for role in roles:
            assert set(expected[expected.role == role].author_id) == set(frame.author_id)
    frame.to_csv(B/(k+'-roster.csv'),index=False)
    print(k, 'roster verified', len(frame))

def fit_exact(k,seeds=(6101,6102)):
    graph=source(k)
    roster=B/(k+'-roster.csv')
    f=pd.read_csv(roster)
    g=induce(limited(graph),f['index'])
    assert list(g.authors)==list(f.author_id)
    assert k=="D"
    from .streamed import prepare, replay, Stream, validate
    validate(g)
    layers=prepare(g)
    cfg=dict(CFG,ftol=0.,citation_max=2)
    orig=balanced.solve
    def tight(fun,x0,bounds,options,scales):
        def record(intermediate_result):
            nonlocal n_iter
            n_iter+=1
            if n_iter<5 or n_iter%10==0:
                print(k,seed,n_iter,perf_counter()-clock,intermediate_result.fun, np.linalg.norm(intermediate_result.x[:4*g.n].reshape(-1,2),axis=0),flush=True)
                np.save(tmp/'progress.npy',intermediate_result.x)
        return orig(fun,x0,bounds,dict(options,ftol=0.),scales,callback=record)
    for seed in seeds:
        ref=B/f'{k}-{seed}'
        meta=dict(method='full',start=seed,dimension=2,ridge=cfg['ridge'],layer_ridge=cfg['layer_ridge'],
            roster=digest(roster),graph=g.summary(),input=digest(OUT/'prepared/complete'))
        with storage.job(ref,meta) as tmp:
            if tmp is None:continue
            clock=perf_counter()
            x,status=fit.initialize(g,seed)
            print(k,seed,status,g.counts,flush=True)
            n_iter=it=0
            s=None
            for j in range(8):
                if s is not None:s,_=rebalance(tensor.Objective(g.n,s.w.shape,layers,cfg['ridge'],cfg['layer_ridge']),s)
                with patch.object(tensor,'Objective',Stream),patch.object(tensor,'solve',tight):
                    s=tensor.optimize(g.n,np.ascontiguousarray(x[:,1:]),layers,g.counts,cfg,1500,previous=s)
                it+=s.optimizer['iterations']
                if s.optimizer['projected_gradient_inf']<=cfg['gtol']:break
            seconds=perf_counter()-clock
            assert s.optimizer['projected_gradient_inf']<=cfg['gtol']
            audit=replay(g,layers,s)
            info=dict(start=seed,seconds=seconds,iterations=it,optimizer=s.optimizer,layers=[],pilots=[],
                  possible=sum(tensor.risk_size(g.n,key) for key in layers),positive=sum(g.counts.values()),**audit)
            print(k,seed,info,flush=True)
            storage.save_fit(tmp,s,info,{})
        storage.verify_job(ref,meta)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind', choices=('C','D'))
    p.add_argument('--start',type=int,choices=(6101,6102))
    p.add_argument('--refit',action='store_true',help='Select on newly fitted large-network coordinates')
    args=p.parse_args()
    with threadpool_limits(1):
        if not args.start:
            select(args.kind,args.refit)
            if args.kind == "C":
                from .fourth import selection
                selection()
        elif args.kind == "D":
            fit_exact("D",(args.start,))
        else:
            from .fourth import run
            run(args.start)
