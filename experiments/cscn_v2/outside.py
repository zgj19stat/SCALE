"""Trace large-map neighborhoods to common peers in complete teams."""
from .balanced_summary import peers,neighbors
from .covered import B as H,source,induce,np,pd
from .corpus import R
from .fourth import B as F
from experiments.real_data.data import RealGraph

def external():
    a=pd.read_csv(R/'authors.csv')
    all_rows=[]
    for k in 'CD':
        cap=4 if k=='C' else 2
        g=source(k)
        f=pd.read_csv((F if k=='C' else H)/(k+'-roster.csv'))
        ix=f['index'].values
        low=RealGraph(g.authors,g.directed,{m:e for m,e in g.observed.items() if (max(m) if g.directed else m)<=cap})
        loc=induce(low,ix)
        for j,r in enumerate('Z' if k=='C' else 'UV'):
            P=peers(g,r);L=peers(low,r)
            S=[{ix[i] for i in v} for v in peers(loc,r)]
            mask=ix[(f[r+'_small']>0).values]
            assert np.array_equal(f[r+'_small'].values,loc.support()[j])
            pos=dict(zip(ix,range(len(ix))))
            ids=np.array(sorted(mask,key=lambda i:(-len(P[i]),-int(a[r+'_support'][i]),a.author_id[i])))
            nn=neighbors(a.loc[ids,[r+'_x',r+'_y']].values,ids)
            largest=[]
            counts=[]
            for z,(i,ns) in enumerate(zip(ids,nn)):
                for rank,h in enumerate(ns):
                    common=P[i]&P[h]
                    local=S[pos[i]]&S[pos[h]]
                    lo=L[i]&L[h]
                    assert local<=lo<=common
                    ext=common-set(ix)
                    row=dict(role=r,author_id=a.author_id[i],name=a.display[i],peer_rank=z+1,neighbor_rank=rank+1,
                        neighbor_id=a.author_id[h],neighbor=a.display[h],small_shared=len(local),
                        low_shared=len(lo),large_shared=len(common),outside_shared=len(ext),low_outside=len(lo-set(ix)),
                        large_i=len(P[i]),large_j=len(P[h]),local_i=len(S[pos[i]]),local_j=len(S[pos[h]]),
                        other_group=a[r+'_group'][h],focal_group=a[r+'_group'][i])
                    all_rows.append(row)
                    counts.append([len(local),len(lo),len(common),len(ext)])
                    if z<2:largest.append(row)
            print(r,'from anchors')
            for row in largest:print(row['name'],row['neighbor'],row['small_shared'],row['low_shared'],row['large_shared'],row['outside_shared'],row['low_outside'],row['other_group'])
            print('pairs',len(counts),'have peers at each step',(np.asarray(counts)>0).sum(0))
    df=pd.DataFrame(all_rows)
    df.to_csv(R/'outside.csv',index=False)
if __name__=='__main__':external()
