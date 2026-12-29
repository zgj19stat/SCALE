"""Local Full and the same authors in the global fit. No small SCALE fit."""
from .covered import B as BASE,storage,inner,digest,np,pd,CFG,source
from .corpus import R
from .check import final
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import cdist,pdist
from scipy.stats import spearmanr
import json
import sys
from pathlib import Path

def positions(k,s):
    return s.w if k=='D' else s.theta[:,1:]
def neighbors(x,ids):
    d=cdist(x,x)
    np.fill_diagonal(d,np.inf)
    return [list(ids[np.lexsort((ids,row))[:5]]) for row in d]

def peers(g,r):
    t=[set() for _ in range(g.n)]
    for m,e in g.observed.items():
        for row in (e%g.n).tolist():
            if r=='Z':
                for i in row:t[i].update(j for j in row if j!=i)
            else:
                a,b=row[:m[0]],row[m[0]:]
                if r=='V':a,b=b,a
                for i in a:t[i].update(b)
    return t

def run(keys='CD',out=R):
    from .fourth import B as FOUR
    d=pd.read_csv(R/'authors.csv')
    fits=[];rows=[];stats=[]
    for k in keys:
        B=FOUR if k=='C' else BASE
        f=pd.read_csv(B/(k+'-roster.csv'))
        design=json.loads((B/(k+'-design.json')).read_text())
        n=design['n']
        assert len(f)==n and f.author_id.is_monotonic_increasing
        ix=f['index'].to_numpy()
        assert list(d.author_id[ix])==list(f.author_id)
        roles='Z' if k=='C' else 'UV'
        positive=design['positive']
        possible=sum(map(int,design['risk'].values()))
        both=np.hstack([f[r+'_small'].values>0 for r in roles])
        big=positions(k,final(k,'scale')[0])[np.hstack([ix+j*len(d) for j in range(len(roles))])]
        gg=source(k)
        small=[]
        for seed in [6101,6102]:
            path=B/f'{k}-{seed}'
            storage.verify_job(path,{'method':'full','roster':digest(B/(k+'-roster.csv'))})
            s,a=(storage.load_fit if k=='D' else inner.load_inner)(path)
            assert positive==a['positive'] and possible==a['possible']
            assert a['replayed_pg']<=CFG['gtol']
            assert abs(a["loss"]-a["alternative"])<1e-5
            fits.append(dict(network=k,max_team=4 if k=='C' else 2,method='Full',start=seed,n=n,positive=positive,possible=possible,iterations=a['iterations'],
                seconds=a['seconds'],loss=a['loss'],replayed_pg=a['replayed_pg'],selected=False))
            small.append(positions(k,s))
        pick=int(fits[-1]['loss']<fits[-2]['loss'])
        fits[-2+pick]['selected']=True
        full=small[pick]
        if k=='C':
            Q,_=orthogonal_procrustes(full[both],big[both])
            full=full@Q
        elif np.linalg.norm(full[both,::-1]-big[both])<np.linalg.norm(full[both]-big[both]):
            full=full[:,::-1]
        for j,r in enumerate(roles):
            pp=peers(gg,r)
            span=slice(j*n,(j+1)*n)
            active=both[span]
            ids=f.author_id.values[active]
            priority=sorted(ix[active],key=lambda i:(-int(d[r+'_distinct_peers'][i]),-int(d[r+'_support'][i]),d.author_id[i]))
            ids_map=dict(zip(f.author_id,ix))
            point=dict()
            nn={}
            for m,v in [('large',big),('full',full)]:
                z=v[span][active]
                if m=='large':np.testing.assert_allclose(v[span],d.loc[ix,[r+'_x',r+'_y']].values,atol=1e-9)
                nn[m]=dict(zip(ids,neighbors(z,ids)))
                point[m]=dict(zip(ids if m!='large' else f.author_id, z if m!='large' else v[span]))
            batch=[]
            inside=set(ix)
            for t,a in f.iterrows():
                i=a['index']
                assert len(pp[i])==d[r+'_distinct_peers'][i]
                name=a.author_id
                line=dict(role=r,author_id=name,display=a.display,sector=a[r+'_sector'],large_group=d[r+'_group'][i],
                      large_peers=len(pp[i]),example_rank=(priority.index(i)+1 if active[t] else None),
                      small_incidence=a[r+'_small'],low_incidence=a[r+'_low'],large_incidence=a[r+'_large'])
                for m in nn:
                    line[m+'_x'],line[m+'_y']=point[m].get(name,(None,None))
                    line[m+'_nn']='|'.join(nn[m].get(name,[]))
                    if active[t] and m!='full':
                        line['full_'+m+'_shared']=len(set(nn['full'][name])&set(nn[m][name]))
                    if active[t]:
                        near=[ids_map[b] for b in nn[m][name]]
                        line[m+'_direct']=sum(int(h in pp[i]) for h in near) if r=='Z' else None
                        line[m+'_shared_outside']=sum(len((pp[i]&pp[h])-inside) for h in near)
                batch.append(line)
            rows.extend(batch)
            df=pd.DataFrame(batch).dropna(subset=['full_x'])
            assert len(df)==design['roles'][j]
            rho=spearmanr(pdist(big[span][active]),pdist(full[span][active])).statistic
            # Report aggregate sensitivity to initialization without exporting either run history.
            distances = [pdist(z[span][active]) for z in small]
            stability = spearmanr(*distances).statistic
            eigen = np.linalg.eigvalsh(np.cov(full[span][active].T))
            stat=dict(full_minor_share=eigen[0]/eigen.sum(), full_start_spearman=stability, network=k,max_team=4 if k=='C' else 2,role=r,n=n,common=len(ids),internal=positive,incident=design['low_touching'],
                higher_incident=design['large_touching'],possible=possible,full_large_nn5=df.full_large_shared.mean(),
                none=int((df.full_large_shared==0).sum()),
                distance_spearman=rho,mean_full_external=df.full_shared_outside.mean()/5,mean_large_external=df.large_shared_outside.mean()/5)
            print(stat)
            print(df.sort_values('example_rank')[['display','large_peers','small_incidence','low_incidence','large_incidence','full_large_shared','full_shared_outside','large_shared_outside']].head(3).to_string(index=False))
            stats.append(stat)
    for name,val in [('fits',fits),('summary',stats),('positions',rows)]:
        if name=='fits':
            val=[{k:x for k,x in row.items() if k!='selected'} for row in val if row['selected']]
        pd.DataFrame(val).to_csv(out/('balanced-'+name+'.csv'),index=False)

if __name__=="__main__":
    run()
