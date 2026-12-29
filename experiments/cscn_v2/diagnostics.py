"""Numerical replay of the final sampled fits. Each row specifies the population."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scale.likelihood import CenteringBasis
from .run import data,tensor
from .run import source
from .check import final,folder,inputs,verify
from .corpus import R

def position_rows(k,m,g,xy,point):
    for r,v,s in zip('Z' if k=='C' else 'UV',np.split(xy,1+int(g.directed)),g.support()):
        for group,ix in [('active',s>0),('once_twice',(s>0)&(s<=2)),('three_plus',s>=3)]:
            z=v[ix]
            radius=np.linalg.norm(z,axis=1)
            eig=np.linalg.eigvalsh(np.cov(z.T))
            q=np.quantile(radius,[.05,.5,.95])
            minor=np.argmin(z.var(axis=0))
            row=dict(graph=k,method=m,point=point,role=r,population=group,n=len(radius),
                 norm_q05=q[0],norm_median=q[1],norm_q95=q[2],norm_lt_01=(radius<.1).mean(),
                 minor_share=eig[0]/eig.sum(),smaller_column=minor+1,
                 smaller_abs_lt_01=(abs(z[:,minor])<.1).mean(),
                 smaller_abs_median=np.median(abs(z[:,minor])),
                 smaller_abs_lt_001=(abs(z[:,minor])<.01).mean(),
                 smaller_abs_lt_0001=(abs(z[:,minor])<.001).mean())
            yield row

def run(k):
    g=source(k)
    prefix=k+'-'
    totals,layers,positions=[],[],[]
    init=set()
    for m in ('scale','uniform'):
        path=folder(k,m)
        init.add((path/'initial.sha256').read_text())
        s,r=final(k,m)
        l=inputs(g,path)
        replay=verify(g,l,s)
        extra=r.get('refine',{})
        p=s.optimizer
        metrics=dict(graph=k,method=m,positive=sum(g.counts.values()),possible=str(sum(tensor.risk_size(g.n,i) for i in g.keys)),
                 retained=sum(len(a.y) for a in l.values()),preparation=r['seconds']-r['final_seconds'],
                 pilots=sum(t['seconds'] for t in r['pilots']),sampling=sum(t['seconds'] for t in r['layers']),
                 steps=r['optimizer']['iterations']+extra.get('iterations',0),
                 final_fit=r['final_seconds']+extra.get('seconds',0),seconds=r['seconds']+extra.get('seconds',0),
                 pg=p['projected_gradient_inf'],**replay)
        if k=='C':
            co=CenteringBasis(g.n).adjoint(s.theta)
            metrics.update(position_bounds=int((abs(co[:,1:])>=6-1e-9).sum()))
            positions.extend(position_rows(k,m,g,s.theta[:,1:],'final'))
        if k=='D':
            assert not p['degenerate']
            metrics.update(position_bounds=int((abs(s.w)>=6-1e-9).sum()))
            positions.extend(position_rows(k,m,g,s.w,'final'))
        totals.append(metrics)
        for a in r['layers']:
            key=data.layer_key(a['key'])
            assert a['retained']==len(l[key].y)
            layers.append(dict(graph=k,method=m,order=tensor.order(key),possible=str(tensor.risk_size(g.n,key)),
                  guided_rate=a['g_pure']/a['g_raw'] if 'g_raw' in a else None,
                  **{t:v for t,v in a.items() if not isinstance(v,list)}))
        print(metrics)
    assert len(init)==1
    for name,rows in [('positions',positions),('timing',totals),('sampling',layers)]:
        if rows:pd.DataFrame(rows).to_csv(R/(prefix+name+'.csv'),index=False)
    if g.directed:
        t=pd.DataFrame(layers).dropna(subset=['guided_rate'])
        q=t.groupby('order')[['g_raw','g_pure','g_after','u_raw','u_after']].sum().astype(int)
        q['guided_rate']=q.g_pure/q.g_raw
        q.to_csv(R/(prefix+'thinning.csv'))
        print(q.to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['C','D'])
    a=p.parse_args()
    with threadpool_limits(limits=1):run(a.kind)
