"""Exact rank-two directed Full. Sum every potential nonedge, then correct each positive once."""
from itertools import combinations
from math import sqrt,exp,log1p
from time import perf_counter
import numpy as np
from numba import njit
from scale import tensor
from .run import CFG,stamp
from .local import exact
from experiments.real_data.reference import directed_full_layer

@njit(cache=True)
def full22(w,b,grad):
    n=len(w)//2
    c=exp(-b)
    ic=1/(1+c)
    value=db=0.
    for i in range(n):
        for j in range(i+1,n):
            u=w[i,0]*w[j,0]*0.5
            v=w[i,1]*w[j,1]*0.5
            su=sv=loss=gb=0.
            for h in range(n,2*n):
                if h-n==i or h-n==j:continue
                a=u*w[h,0]
                d=v*w[h,1]
                da=dd=0.
                for l in range(h+1,2*n):
                    if l-n==i or l-n==j:continue
                    x=w[l,0]
                    y=w[l,1]
                    f=a*x+d*y
                    e=exp(-abs(f))
                    # Stable for either sign, including products beyond exp overflow.
                    num=1. if f>=0 else e
                    q=(c+(1+c)*e) if f>=0 else (1+c+c*e)
                    inv=1/q
                    loss+=log1p(num*inv)
                    gb+=num*inv
                    df=e*inv/(1+e)
                    da+=x*df
                    dd+=y*df
                    grad[l,0]+=a*df
                    grad[l,1]+=d*df
                grad[h,0]+=u*da
                grad[h,1]+=v*dd
                su+=w[h,0]*da
                sv+=w[h,1]*dd
            grad[i,0]+=0.5*w[j,0]*su
            grad[i,1]+=0.5*w[j,1]*sv
            grad[j,0]+=0.5*w[i,0]*su
            grad[j,1]+=0.5*w[i,1]*sv
            db+=gb*(c*ic)
            value+=loss
    return value,db

def prepare(g):
    assert g.directed and g.n<=300
    return {k:e for k,e in g.observed.items()}

class Stream(tensor.Objective):
    def __call__(self,x):
        w,beta,d=self.unpack(x)
        b=self.xmat@beta+d-self.log_n
        grad=np.zeros_like(w)
        gb=np.zeros_like(d)
        loss=0.
        for j,k in enumerate(self.keys):
            e=self.layers[k]
            if k==(2,2):
                val,slope=full22(w,b[j],grad)
                alt=np.zeros_like(w)
                v,t=tensor.tensor_layer_loss(w,b[j],e,np.zeros(len(e),bool),np.zeros(len(e)),alt)
                grad-=alt
                loss+=val-v
                gb[j]+=slope-t
                v,t=tensor.tensor_layer_loss(w,b[j],e,np.ones(len(e),bool),np.zeros(len(e)),grad)
                loss+=v
                gb[j]+=t
            else:
                if not hasattr(self,'cache'):self.cache={}
                if k not in self.cache:
                    batches=directed_full_layer(self.n,k,e)
                    self.cache[k]=[(h,y) for h,y,_,_ in batches()]
                for edges,y in self.cache[k]:
                    val,slope=tensor.tensor_layer_loss(w,b[j],edges,y,np.zeros(len(y)),grad)
                    loss+=val
                    gb[j]+=slope
        loss+=.5*self.ridge*np.square(w).sum()+.5*self.layer_ridge*(d@d+beta[1:]@beta[1:])
        grad+=self.ridge*w
        trend=self.xmat.T@gb
        trend[1:]+=self.layer_ridge*beta[1:]
        return float(loss),np.r_[grad.ravel(),trend,gb+self.layer_ridge*d]

def independent(n,k,positive):
    # Direct binary labels in canonical order. No score factorization or positive correction.
    if k!=(2,2):return directed_full_layer(n,k,positive)
    base=np.arange(n,dtype=np.int32)
    heads=np.array(list(combinations(range(n-2),2)),np.int32)
    idx={}
    for i,j,h,l in positive:idx.setdefault((i,j),[]).append(h*(2*n)+l)
    def generate():
        count=present=0
        for i,j in combinations(range(n),2):
            h=base[(base!=i)&(base!=j)][heads]+n
            edges=np.empty((len(h),4),np.int32)
            edges[:,0]=i
            edges[:,1]=j
            edges[:,2:]=h
            y=np.zeros(len(h),bool)
            if (i,j) in idx:y=np.isin(h[:,0]*(2*n)+h[:,1],idx[i,j])
            count+=len(y)
            present+=y.sum()
            yield edges,y,np.zeros(len(y)),None
        assert count==tensor.risk_size(n,k) and present==len(positive)
    return generate

def replay(g,layers,s):
    opt=Stream(g.n,s.w.shape,layers,CFG['ridge'],CFG['layer_ridge'])
    obj=tensor.Objective(g.n,s.w.shape,{k:independent(g.n,k,e) for k,e in layers.items()},CFG['ridge'],CFG['layer_ridge'])
    x=obj.pack(s)
    loss,grad=obj(x)
    val,ref=opt(x)
    np.testing.assert_allclose([loss,val],s.optimizer['objective'],rtol=3e-10)
    np.testing.assert_allclose(grad,ref,rtol=2e-9,atol=1e-8)
    bounds=np.full(len(x),40.)
    bounds[:obj.dim]=6.
    pg=np.max(abs(np.clip(grad/sum(g.counts.values()),x-bounds,x+bounds)))
    assert pg<=CFG['gtol']
    print(stamp(),'rechecked',loss,val,pg,np.abs(grad-ref).max(),flush=True)
    return dict(loss=float(loss),alternative=float(val),replayed_pg=float(pg),max_grad_error=float(np.abs(grad-ref).max()))

def validate(g):
    from .local import induce
    ix=np.unique(np.concatenate([e[:3].ravel() for e in g.observed.values()])%g.n)
    tiny=induce(g,ix)
    assert min(tiny.counts.values())>=1
    rng=np.random.default_rng(9127)
    obj=tensor.Objective(tiny.n,(2*tiny.n,2),exact(tiny),.1,.01)
    streamed=Stream(tiny.n,obj.shape,prepare(tiny),.1,.01)
    for scale in [0.,1.,5.]:
        x=rng.normal(size=obj.dim+8)
        x[:obj.dim]=np.clip(scale*x[:obj.dim],-6,6)
        if scale==5:x[obj.dim:]=0.;x[obj.dim]=18.
        v,d=obj(x)
        u,h=streamed(x)
        print('unit',tiny.counts,v,u,abs(d-h).max(),flush=True)
        np.testing.assert_allclose(v,u,rtol=1e-9)
        np.testing.assert_allclose(d,h,rtol=1e-9,atol=1e-7)
    clock=perf_counter()
    w=rng.normal(size=(g.n*2,2))
    val=full22(w,-14.,np.zeros_like(w))
    print('2x2 one evaluation',perf_counter()-clock,val,flush=True)
