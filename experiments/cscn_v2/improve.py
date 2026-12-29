import numpy as np
from numba import njit
@njit(cache=True)
def sweep(ptr,ind,starts,flat,initial,tags,candidates,weights,both):
    n=len(weights)
    active=np.zeros(n,np.bool_)
    active[initial]=True
    sup=np.zeros(2*n,np.int64)
    rem=np.zeros(len(starts)-1,np.int64)
    for j in range(len(rem)):
        for a in flat[starts[j]:starts[j+1]]:
            rem[j]+=not active[a%n]
        if rem[j]==0:
            for a in flat[starts[j]:starts[j+1]]:sup[a]+=1
    for t in range(2000):
        gain=0
        best=-1e30
        for i in range(n):
            if not active[i]:continue
            loss=0
            for j in ind[ptr[i]:ptr[i+1]]:
                rem[j]+=1
                if rem[j]==1:
                    for a in flat[starts[j]:starts[j+1]]:
                        sup[a]-=1
                        if sup[a]==0:loss+=1+3*(both and sup[(a+n)%(2*n)]==0)
            for u in candidates:
                if active[u] or tags[i]!=tags[u]:continue
                val=-loss
                for j in ind[ptr[u]:ptr[u+1]]:
                    if rem[j]==1:
                        for a in flat[starts[j]:starts[j+1]]:
                            if sup[a]==0:val+=1+3*(both and sup[(a+n)%(2*n)]==0)
                            sup[a]+=1
                for j in ind[ptr[u]:ptr[u+1]]:
                    if rem[j]==1:
                        for a in flat[starts[j]:starts[j+1]]:sup[a]-=1
                if val>0 and (val>gain or val==gain and weights[u]-weights[i]>best):
                    gain=val
                    best=weights[u]-weights[i]
                    x=i
                    y=u
            for j in ind[ptr[i]:ptr[i+1]]:
                rem[j]-=1
                if rem[j]==0:
                    for a in flat[starts[j]:starts[j+1]]:sup[a]+=1
        if not gain:break
        for j in ind[ptr[x]:ptr[x+1]]:
            rem[j]+=1
            if rem[j]==1:
                for a in flat[starts[j]:starts[j+1]]:sup[a]-=1
        for j in ind[ptr[y]:ptr[y+1]]:
            rem[j]-=1
            if rem[j]==0:
                for a in flat[starts[j]:starts[j+1]]:sup[a]+=1
        active[x]=False
        active[y]=True
    return np.flatnonzero(active),t
def improve(g,ix,bins,candidates):
    from scipy.sparse import csr_matrix
    n=g.n
    flat=np.concatenate([l.ravel() for l in g.observed.values()])
    widths=np.concatenate([np.full(len(l),l.shape[1]) for l in g.observed.values()])
    starts=np.r_[0,np.cumsum(widths)]
    mat=csr_matrix((np.ones(len(flat)),(flat%n,np.repeat(np.arange(len(widths)),widths))),shape=(n,len(widths)))
    tags=bins[0] if not g.directed else bins[0]+4*bins[1]
    return sweep(mat.indptr,mat.indices,starts,flat,ix,tags,candidates,g.support().sum(0),g.directed)
