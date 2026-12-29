"""Exact four-author extension of the fixed 400-person sample. One profile per process."""
from .covered import B as PRIOR,CFG,R,OUT,source,induce,inner,storage,fit,balanced,digest,likelihood
from experiments.real_data.data import RealGraph
from scale.domain import full_layer
from experiments.real_data.design import Layer
from numba import njit
from math import log1p,exp,sqrt,comb
from threadpoolctl import threadpool_limits
from time import perf_counter
from unittest.mock import patch
import sys
import numpy as np
import pandas as pd

B=OUT/'full-four-400'

@njit(cache=True)
def sumfour(theta,beta,grad):
    c=1/sqrt(12.)
    loss=0.
    gb=0.
    n=len(theta)
    for i in range(n-3):
        for j in range(i+1,n-2):
            b=beta+theta[i,0]+theta[j,0]+c*(theta[i,1]*theta[j,1]+theta[i,2]*theta[j,2])
            u=theta[i,1]+theta[j,1]
            v=theta[i,2]+theta[j,2]
            ls=da=0.
            for k in range(j+1,n-1):
                f=b+theta[k,0]+c*(u*theta[k,1]+v*theta[k,2])
                x=c*(u+theta[k,1])
                y=c*(v+theta[k,2])
                g=gx=gy=0.
                for l in range(k+1,n):
                    eta=f+theta[l,0]+x*theta[l,1]+y*theta[l,2]
                    e=exp(-abs(eta))
                    ls+=max(eta,0.)+log1p(e)
                    r=(1. if eta>=0. else e)/(1.+e)
                    grad[l,0]+=r
                    grad[l,1]+=r*x
                    grad[l,2]+=r*y
                    g+=r
                    gx+=r*theta[l,1]
                    gy+=r*theta[l,2]
                da+=g
                for h in (i,j,k):
                    grad[h,0]+=g
                    grad[h,1]+=g*(x-c*theta[h,1])+c*gx
                    grad[h,2]+=g*(y-c*theta[h,2])+c*gy
            loss+=ls
            gb+=da
    return loss,gb

base=likelihood.layer_loss
def fourloss(theta,beta,edges,y,offset,weight,target,grad):
    if edges.shape[1]!=4:return base(theta,beta,edges,y,offset,weight,target,grad)
    assert weight is None and target==likelihood.INNER and y.all() and not offset.any()
    v,db=sumfour(theta,beta,grad)
    # log(1+exp(eta))-eta for present teams. Evaluate each correction once.
    for row in edges:
        z=theta[row,1:]
        u=z.sum(0)
        v-=beta+theta[row,0].sum()+.5*(u@u-(z*z).sum())/sqrt(12.)
        grad[row,0]-=1.
        grad[row,1:]-=(u-z)/sqrt(12.)
    return v,db-len(edges)

def validate():
    rng=np.random.default_rng(843)
    from itertools import combinations
    e=np.array(list(combinations(range(23),4)),np.int32)
    y=rng.uniform(size=len(e))<.05
    for fac,b in [(0.,-2.),(.7,-7.),(5.,16.)]:
        t=rng.normal(size=(23,3))*fac
        grad=np.zeros_like(t);ref=grad.copy()
        v=base(t,b,e,y,np.zeros(len(e)),None,0,grad)
        w=fourloss(t,b,e[y],y[y],np.zeros(y.sum()),None,0,ref)
        np.testing.assert_allclose(v,w,rtol=1e-11)
        np.testing.assert_allclose(grad,ref,atol=1e-9,rtol=1e-10)
        print('compared four',v,w,np.max(abs(grad-ref)),flush=True)

def selection():
    B.mkdir(parents=True, exist_ok=True)
    g=source('C')
    f=pd.read_csv(PRIOR/'C-roster.csv')
    ix=f['index'].values
    low=RealGraph(g.authors,False,{k:e for k,e in g.observed.items() if k<=4})
    loc=induce(low,ix)
    assert all(loc.counts[k]>0 for k in (2,3,4))
    f['Z_small']=loc.support()[0]
    f['Z_low']=low.support()[0,ix]
    stat={}
    for name,graph in [('large',g),('low',low)]:
        stat[name+'_touching']=int(sum(np.isin(e,ix).any(axis=1).sum() for e in graph.observed.values()))
        stat[name+'_inside']=sum(induce(graph,ix).counts.values())
    storage.write_json(B/'C-design.json',dict(**stat,**loc.summary()))
    f.to_csv(B/'C-roster.csv',index=False)
    print(loc.summary(),stat,flush=True)
def verify4(g,fit):
    # Independent reference in blocks. Direct likelihood, no all-absent decomposition.
    t=fit.theta
    loss=.5*CFG['ridge']*np.sum(t[:,1:]**2)
    grad=np.zeros_like(t);grad[:,1:]+=CFG['ridge']*t[:,1:]
    slope=[]
    for m in (2,3,4):
        count=hits=0
        b=0.
        for e,y,off,w in full_layer(g.n,m,g.observed[m])():
            v,d=base(t,fit.beta[m],e,y,off,w,0,grad)
            loss+=v
            b+=d
            hits+=int(y.sum())
            count+=len(e)
        assert count==comb(g.n,m) and hits==g.counts[m]
        print('replayed order',m,count,hits,loss,flush=True)
        slope.append(b)
    basis=likelihood.CenteringBasis(g.n)
    co=basis.adjoint(t)
    x=np.r_[co.ravel(),[fit.beta[k] for k in (2,3,4)]]
    lo=np.r_[np.full(co.size,-6.),[min(-60.,np.log((g.counts[k]+.5)/(comb(g.n,k)+1))-8) for k in (2,3,4)]]
    pg=np.max(abs(np.clip(np.r_[basis.adjoint(grad).ravel(),slope]/sum(g.counts.values()),x-6.,x-lo)))
    prior=fit.optimizer['objective']*sum(g.counts.values())
    np.testing.assert_allclose(loss,prior,rtol=3.e-10)
    np.testing.assert_allclose(pg,fit.optimizer['projected_gradient_inf'],atol=1.e-10)
    assert pg<=CFG['gtol']
    return dict(loss=float(loss),alternative=float(prior),replayed_pg=float(pg))
def run(seed):
    roster=B/'C-roster.csv'
    original=source('C')
    part=induce(original,pd.read_csv(roster)['index'].values)
    g=RealGraph(part.authors,False,{m:part.observed[m] for m in (2,3,4)})
    path=B/f'C-{seed}'
    meta=dict(method='full',start=seed,dimension=2,ridge=CFG['ridge'],roster=digest(roster),
       graph=g.summary(),input=digest(OUT/'prepared/C.npz'))
    with storage.job(path,meta) as tmp:
        if tmp is None:return
        layers={}
        for m in [2,3]:
            e,y,off,_=zip(*full_layer(g.n,m,g.observed[m])())
            layers[m]=Layer(np.concatenate(e),np.concatenate(y),np.concatenate(off))
            np.testing.assert_array_equal(layers[m].edges[layers[m].y],g.observed[m])
        layers[4]=Layer(g.observed[4],np.ones(g.counts[4],bool),np.zeros(g.counts[4]))
        orig=balanced.solve
        it=0
        def record(intermediate_result):
            nonlocal it
            it+=1
            if it<=4 or it%10==0:
                print(seed,it,perf_counter()-start,intermediate_result.fun,flush=True)
                np.save(tmp/'progress.npy',intermediate_result.x)
        def tight(fun,x0,bounds,options,scales):
            return orig(fun,x0,bounds,dict(options,ftol=0.),scales,callback=record)
        validate()
        start=perf_counter()
        x,status=fit.initialize(g,seed)
        with patch.object(balanced,'solve',tight),patch.object(likelihood,'layer_loss',fourloss):
            s=likelihood.optimize(x,layers,g.counts,g.counts,steps=12000,balance_intercepts=True,ridge=CFG['ridge'])
        seconds=perf_counter()-start
        print('completed',seed,it,seconds,s.optimizer,flush=True)
        assert s.optimizer['projected_gradient_inf']<=CFG['gtol']
        np.savez(tmp/'solution.npz',theta=s.theta,beta=np.array(list(s.beta.values())))
        audit=verify4(g,s)
        info=dict(start=seed,seconds=seconds,iterations=it,optimizer=s.optimizer,layers=[],pilots=[],
                 possible=sum(comb(g.n,k) for k in layers),positive=sum(g.counts.values()),**audit)
        inner.save_inner(tmp,s,info,{})
        print('verified',info,flush=True)
    storage.verify_job(path,meta)
if __name__=='__main__':
    with threadpool_limits(1):
        if sys.argv[1]=='test':
            selection();validate()
        else:run(int(sys.argv[1]))
