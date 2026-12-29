"""Fixed-sample numerical checks for CSCN. Do not sample in this module."""
import os
if __name__=='__main__':
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS'):
        os.environ[k]='1'
import argparse
from pathlib import Path
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np
from scipy.special import log_expit
from threadpoolctl import threadpool_limits
from .local import rebalance
from .run import CFG,OUT,digest,source,inner,storage,tensor,balanced,stamp,data
from scale import likelihood

def folder(k, method):
    return OUT / (k + '-' + method)

def final(k,method,require=True):
    path=folder(k,method)
    storage.verify_job(path,{'method':method,'version':'V2','prepared':digest(OUT/'prepared/complete')})
    read=storage.load_fit if k=='D' else inner.load_inner
    est,report=read(path)
    ref=path.with_name(path.name+'-pg')
    if ref.exists():
        storage.verify_job(ref,{'source':digest(path/'complete')})
        est,refine=read(ref)
        report['refine']=refine
    if require:
        assert est.optimizer['projected_gradient_inf']<=CFG['gtol']
    return est,report

def inputs(g,path):
    raw=storage.load_layers(path)
    assert set(g.keys)==set(raw)
    for k,lay in raw.items():
        assert np.isfinite(lay.offset).all() and (lay.offset>=0).all()
        np.testing.assert_array_equal(g.observed[k],lay.edges[lay.y])
    return {k:raw[k] for k in g.keys}

def verify(g,layers,s):
    # Check against an explicit vectorized representation of the likelihood.
    n=sum(g.counts.values())
    val=0.
    if g.directed:
        obj=tensor.Objective(g.n,s.w.shape,layers,CFG['ridge'],CFG['layer_ridge'])
        x=obj.pack(s)
        loss,grad=obj(x)
        bounds=np.full(len(x),40.)
        bounds[:obj.dim]=6.
        pg=np.max(abs(np.clip(grad/n,x-bounds,x+bounds)))
        val+=.5*(np.sum(s.w**2)*CFG['ridge']+CFG['layer_ridge']*(
                    np.sum(s.beta[1:]**2)+np.sum(np.array(list(s.deviations.values()))**2)))
        for key,l in layers.items():
            f=np.prod(s.w[l.edges],axis=1).sum(axis=1)/np.sqrt(l.edges.shape[1])
            lp=log_expit(s.intercept(key))+log_expit(f)
            logits=lp-np.log(-np.expm1(lp))+l.offset
            val+=np.sum(np.logaddexp(0.,np.where(l.y,-logits,logits)))
        stored=s.optimizer['objective']
    else:
        basis=likelihood.CenteringBasis(g.n)
        co=basis.adjoint(s.theta)
        x=np.r_[co.ravel(),[s.beta[k] for k in layers]]
        a=np.zeros_like(s.theta)
        b=[]
        loss=0.
        val+=.5*CFG['ridge']*np.sum(s.theta[:,1:]**2)
        for key,l in layers.items():
            v,db=likelihood.layer_loss(s.theta,s.beta[key],l.edges,l.y,l.offset,None,likelihood.INNER,a)
            loss+=v
            b.append(db)
            z=s.theta[l.edges,1:]
            score=((z.sum(axis=1)**2).sum(axis=1)-(z**2).sum(axis=(1,2)))/2/np.sqrt(key*(key-1))
            logits=s.beta[key]+s.theta[l.edges,0].sum(axis=1)+score+l.offset
            val+=np.sum(np.logaddexp(0.,np.where(l.y,-logits,logits)))
        loss+=.5*CFG['ridge']*np.sum(s.theta[:,1:]**2)
        a[:,1:]+=CFG['ridge']*s.theta[:,1:]
        grad=np.r_[basis.adjoint(a).ravel(),b]
        lo=np.r_[np.full(co.size,-6.),[min(-60.,np.log((g.counts[k]+.5)/(tensor.risk_size(g.n,k)+1))-8) for k in layers]]
        pg=np.max(abs(np.clip(grad/n,x-6.,x-lo)))
        stored=s.optimizer['objective']*n
    np.testing.assert_allclose([val,loss],stored,rtol=3e-11)
    np.testing.assert_allclose(pg,s.optimizer['projected_gradient_inf'],atol=5e-13,rtol=1e-8)
    print(stamp(),'verified',g.directed,loss,val,pg,flush=True)
    return dict(loss=float(loss),alternative=float(val),replayed_pg=float(pg))

def check(k,method):
    g=source(k)
    path=folder(k,method)
    s,r=final(k,method,False)
    l=inputs(g,path)
    verify(g,l,s)
    if s.optimizer['projected_gradient_inf']<=CFG['gtol']:
        print('PG met',path,flush=True)
        return
    ref=path.with_name(path.name+'-pg')
    assert not ref.exists()
    cfg=dict(CFG,ftol=0.)
    meta=dict(source=digest(path/'complete'),code=digest(Path(__file__)),config=cfg)
    with storage.job(ref,meta) as tmp:
        segments=[]
        def record(intermediate_result):
            nonlocal count
            count+=1
            if count%100==0:
                np.save(tmp/f'iter-{count}.npy',intermediate_result.x)
                print(stamp(),path.name,count,intermediate_result.fun,flush=True)
        count=0
        def logged(fun,x0,bounds,options,scales):
            return balanced.solve(fun,x0,bounds,dict(options,ftol=0.),scales,callback=record)
        orig=balanced.solve
        def tight(fun,x0,bounds,options,scales):
            return orig(fun,x0,bounds,dict(options,ftol=0.),scales,callback=record)
        start=perf_counter()
        for j in range(8):
            old=s.optimizer['objective']
            begin=perf_counter()
            drop=0.
            if k=='D':
                obj=tensor.Objective(g.n,s.w.shape,l,cfg['ridge'],cfg['layer_ridge'])
                init,drop=rebalance(obj,s)
                with patch.object(tensor,'solve',logged):
                    s=tensor.optimize(g.n,s.w,l,g.counts,cfg,1500,previous=init)
            else:
                with patch.object(balanced,'solve',tight):
                    s=likelihood.optimize(s.theta,l,g.counts,g.counts,previous=s.beta,
                        steps=1500,balance_intercepts=True,ridge=cfg['ridge'])
            assert s.optimizer['objective']<=old-drop+1e-6
            segments.append(dict(seconds=perf_counter()-begin,drop=float(drop),optimizer=s.optimizer))
            print(stamp(),path.name,j,s.optimizer,flush=True)
            if s.optimizer['projected_gradient_inf']<=cfg['gtol']:
                break
        elapsed=perf_counter()-start
        assert s.optimizer['projected_gradient_inf']<=cfg['gtol']
        result=dict(seconds=elapsed,segments=segments,iterations=count,layers=[],pilots=[],optimizer=s.optimizer,verify=verify(g,l,s))
        (storage.save_fit if k=='D' else inner.save_inner)(tmp,s,result,{})
    storage.verify_job(ref,meta)
    print(stamp(),path.name,'refined',count,elapsed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('job')
    arg=p.parse_args()
    with threadpool_limits(limits=1):
        check(*arg.job.split('-'))
