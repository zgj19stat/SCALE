"""Observed contacts by team size and descriptive partitions of the fitted networks."""
import argparse,random,os
from itertools import combinations
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.special import expit
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score
import igraph as ig
from .run import source,storage
from .run import R as SNAPSHOT
from .corpus import R
SEED=4103

@lru_cache(maxsize=2)
def graph(k):
    return source(k)

@lru_cache(maxsize=4)
def coords(kind,sample):
    if os.environ.get("CSCN_REFIT")=="1":
        from .check import final
        fit,_=final(kind,sample)
        return fit.theta[:,1:] if kind=='C' else fit.w
    # Use the archived coordinates to separate these analyses from optimizer reruns.
    df = pd.read_csv(SNAPSHOT / "authors.csv", float_precision="round_trip")
    assert tuple(df.author_id) == graph(kind).authors
    prefix = "" if sample == "scale" else "uniform_"
    roles = "Z" if kind == "C" else "UV"
    return np.vstack([df[[f"{r}_{prefix}x", f"{r}_{prefix}y"]].fillna(0).to_numpy() for r in roles])

@lru_cache(maxsize=6)
def adjacency(kind,method='scale',a=10,b=10):
    g=graph(kind)
    pairs=[]
    z=None if method=='flat' else coords(kind,method)
    for k,e in g.observed.items():
        if (k[0]>a or k[1]>b) if g.directed else k>a:continue
        if z is None:w=np.ones(len(e))
        elif g.directed:w=expit(np.prod(z[e],axis=1).sum(1)/np.sqrt(sum(k)))
        else:
            v=z[e]
            w=expit(((v.sum(1)**2).sum(1)-(v**2).sum((1,2)))/(2*np.sqrt(k*(k-1))))
        if not g.directed:
            for i,j in combinations(range(k),2):
                pairs.append((e[:,i],e[:,j],w/(k-1)))
        else:
            for i in range(k[0]):
                for j in range(k[0],sum(k)):
                    pairs.append((e[:,i],e[:,j]-g.n,w/(k[0]*k[1])))
    i,j,v=[np.concatenate(c) for c in zip(*pairs)]
    M=sp.csr_matrix((v,(i,j)),shape=(g.n,g.n))
    return M if g.directed else M+M.T

def to_ig(a):
    v=sp.triu(a,1,format='coo')
    return ig.Graph(n=a.shape[0],edges=list(zip(v.row.tolist(),v.col.tolist())),directed=False,
                    edge_attrs={'weight':v.data.tolist()})

def group(kind,method,seed=SEED):
    a=adjacency(kind,method)
    if kind=='D':a=sp.bmat([[None,a],[a.T,None]],format='csr')
    G=to_ig(a)
    ig.set_random_number_generator(random.Random(seed))
    p=G.community_leiden(objective_function='modularity',weights='weight',
                         resolution=1 if kind=='D' else .5,n_iterations=-1)
    c=np.array(p.membership)
    keep=a.getnnz(axis=1)>0
    sz=np.bincount(c[keep],minlength=int(c.max()+1))
    ids=np.lexsort((np.arange(len(sz)),-sz))[:np.count_nonzero(sz)]
    rec=np.zeros(len(sz),dtype=int)
    rec[ids]=np.arange(len(ids))+1
    shown=int((sz>=.025*keep.sum()).sum())
    return rec[c],shown

def layout(z,shown,df):
    a=adjacency('C')
    loc=np.zeros((len(z),2))
    for i in range(1,shown+1):
        v=np.where(z==i)[0]
        g=to_ig(a[v,:][:,v])
        ig.set_random_number_generator(random.Random(SEED+i))
        xy=np.asarray(g.layout_fruchterman_reingold(weights='weight',niter=240,grid='grid',
            seed=np.random.default_rng(SEED+i).uniform(-1,1,size=(len(v),2)).tolist()).coords)
        xy-=np.median(xy,axis=0)
        r=np.linalg.norm(xy,axis=1)
        loc[v]=xy/np.maximum(r[:,None],1e-10)*np.minimum(r[:,None]/np.quantile(r,.98),1.06)**.91
    keep=(z>=1)&(z<=shown)
    pd.DataFrame(dict(author_id=df.author_id,group=z,x=loc[:,0],y=loc[:,1]))[keep].to_csv(R/'layout.csv',index=False)

def sizes(kind):
    g=graph(kind)
    df=pd.read_csv(R/'registry.csv')
    assert tuple(df.author_id)==g.authors
    out=[]
    bysize=pd.DataFrame(dict(author_id=df.author_id))
    if kind=='C':
        z=np.ascontiguousarray(coords(kind,'scale'))
        z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-30)
        for m,e in g.observed.items():
            d=np.bincount(e.ravel(),minlength=g.n).astype(float)
            ref=(np.linalg.norm(d@z)**2-d@d)/(d.sum()**2-d@d)
            cos=np.mean(((z[e].sum(1)**2).sum(1)-m)/(m*(m-1)))
            A=adjacency(kind,'flat',m)
            _,lbl=connected_components(A,directed=False)
            bysize['Z'+str(m)]=A.getnnz(axis=1)
            out.append(dict(order=m,edges=len(e),cosine=cos,reference=ref,authors_up_to_m=(A.getnnz(axis=1)>0).sum(),
                       largest=np.bincount(lbl).max(),peer_pairs=A.nnz//2))
        pd.DataFrame(out).to_csv(R/'orders.csv',index=False)
    else:
        for a in range(1,6):
            for b in range(1,6):
                A=adjacency(kind,'flat',a,b)
                u,v=A.getnnz(axis=1),A.getnnz(axis=0)
                bysize['U'+str(a)+str(b)]=u
                bysize['V'+str(a)+str(b)]=v
                if a==b==5:np.testing.assert_array_equal(u,df.U_reach)
                out.append(dict(cited_cap=a,citing_cap=b,edges=sum(n for k,n in g.counts.items() if k[0]<=a and k[1]<=b),
                           U=int((u>0).sum()),V=int((v>0).sum()),pairs=A.nnz,
                           Hastie=int(u[df.index[df.author_id=='author_f61dfa99d12ff2f3'][0]]),
                           Zou=int(u[df.index[df.author_id=='author_0a3a31b16e123e0a'][0]])))
        pd.DataFrame(out).to_csv(R/'caps.csv',index=False)
    bysize.to_csv(R/(kind+'-peers.csv'),index=False)
    print(pd.DataFrame(out).round(4).to_string(index=False))

def robust_reach(by_paper):
    """Minimum number of distinct peers left after any one paper is omitted."""
    from collections import Counter
    counts = Counter(i for peers in by_paper.values() for i in peers)
    drop = max((sum(counts[i] == 1 for i in peers)
                for peers in by_paper.values()), default=0)
    return len(counts), len(counts) - drop


def peer_counts(role, ids):
    # Each paper is on the focal author's side. A citing author who also
    # wrote the cited paper is excluded for that citation only.
    from collections import defaultdict
    from .corpus import corpus, read
    _, teams, papers, _, flow, _ = corpus()
    if role == 'V':
        citing = defaultdict(lambda: defaultdict(set))
        for row in read('citations'):
            p, q = row['cited_paper_id'], row['citing_paper_id']
            tail = teams.get(p, set())
            head = teams.get(q, set()) - tail
            if 1 <= len(tail) <= 5 and 1 <= len(head) <= 5:
                for i in head:
                    citing[i][q].update(tail)

    def counts(i):
        keys = papers[role].get(i, ())
        if role == 'Z':
            return robust_reach({p: teams[p] - {i} for p in keys})
        if role == 'U':
            return robust_reach({p: flow[p] for p in keys})
        return robust_reach(citing[i])
    return np.asarray([counts(i) for i in ids], dtype=int).T


def run(kind):
    g=graph(kind)
    df=pd.read_csv(R/'registry.csv')
    assert tuple(df.author_id)==g.authors
    roles='UV' if kind=='D' else 'Z'
    archived = os.environ.get("CSCN_REFIT") != "1" and os.environ.get("CSCN_REPARTITION") != "1"
    if archived:
        records = pd.read_csv(SNAPSHOT / "authors.csv", keep_default_na=False)
        if tuple(records.author_id) != g.authors:
            raise ValueError("Memberships do not match the registry")
        parts = np.concatenate([records[r+'_group'].str[1:].replace('', '0').astype(int)
                                for r in roles])
        sizes = np.bincount(parts)[1:]
        shown = int((sizes >= .025 * np.count_nonzero(parts)).sum())
        visible = np.concatenate([records[r+'_shown'].to_numpy() for r in roles])
        np.testing.assert_array_equal(visible, (parts > 0) & (parts <= shown))
    else:
        parts,shown=group(kind,'scale')
    print(kind,shown,np.bincount(parts)[:shown+2],flush=True)
    members,leaders,stability=[],[],[]
    cap=pd.read_csv(R/(kind+'-peers.csv'))
    assert tuple(cap.author_id)==g.authors
    if archived:
        stored = pd.read_csv(SNAPSHOT / 'stability.csv', float_precision='round_trip')
        stability = stored[stored.role.isin(list(roles))].to_dict('records')
        design = {}
    else:
        design={k:group(kind,k)[0] for k in ['uniform','flat']}
    for j,r in enumerate(roles):
        off=slice(j*g.n,(j+1)*g.n)
        v=parts[off]
        active=v>0
        for k,p in design.items():
            stability.append(dict(role=r,weights=k,ARI=adjusted_rand_score(v[active],p[off][active])))
        for m,prefix in [('scale',''),('uniform','uniform_')]:
            xy=coords(kind,m)[off]
            df[r+'_'+prefix+'x'],df[r+'_'+prefix+'y']=xy.T
        pf=cap[r+(str(max(g.keys)) if kind=='C' else '55')].to_numpy()
        pm=cap[r+('2' if kind=='C' else '22')].to_numpy()
        support=g.support()[j]
        np.testing.assert_array_equal(pf>0,active)
        np.testing.assert_array_equal(support>0,active)
        df[r+'_group']=[r+str(i) if i else '' for i in v]
        df[r+'_shown']=(v>=1)&(v<=shown)
        df[r+'_distinct_peers']=pf
        df[r+'_peers_cap2']=pm
        df[r+'_percentile']=np.where(active,(rankdata(pf,'max')-(~active).sum())/active.sum(),np.nan)
        df[r+'_hub']=False
        full, robust = peer_counts(r, df.author_id)
        np.testing.assert_array_equal(full, pf)
        df[r+'_robust_peers']=robust
        order=np.lexsort((df.author_id.to_numpy(),-support,-pf,-robust))
        for i in range(1,shown+1):
            ix=v==i
            who=order[ix[order]][:2]
            df.loc[who,r+'_hub']=True
            for rank,h in enumerate(who,1):
                leaders.append(dict(role=r,group=i,rank=rank,author_id=df.author_id[h],name=df.display[h],
                               peers=pf[h],robust_peers=robust[h],support=support[h],peers_cap2=pm[h]))
            members.append(dict(role=r,group=i,members=ix.sum(),absent_cap2=(ix&(pm==0)).sum(),
                             peers=pf[ix].sum(),peers_cap2=pm[ix].sum()))
            print(r,i,ix.sum(),(ix&(pm==0)).sum(),df.display[who].tolist(),flush=True)
    if kind=='D':
        u,v=np.split(parts,2)
        joint=(u>0)&(u<=shown)&(v>0)&(v<=shown)
        mat=np.zeros((shown,shown),int)
        np.add.at(mat,(u[joint]-1,v[joint]-1),1)
        pd.DataFrame(mat,index=np.arange(1,shown+1),columns=np.arange(1,shown+1)).to_csv(R/'roles.csv',index_label='cited_group')
    else:layout(parts,shown,df)
    keep=['author_id']+[col for col in df if col[:2] in [r+'_' for r in roles]]
    for name,b in [('persons',df[keep]),('topics',pd.DataFrame(members)),('hubs',pd.DataFrame(leaders)),
                   ('stability',pd.DataFrame(stability))]:
        b.to_csv(R/(kind+'-'+name+'.csv'),index=False)
    print(stability,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['C','D'])
    p.add_argument('--sizes',action='store_true')
    args=p.parse_args()
    (sizes if args.sizes else run)(args.kind)
