import numpy as np
from numba import njit
@njit(cache=True)
def sweep(ptr,ind,starts,flat,initial,tags,candidates,weights,both,weight,bonus):
    n=len(weights)
    active=np.zeros(n,np.bool_)
    active[initial]=True
    sup=np.zeros(2*n,np.int64)
    dy=np.zeros(2*n,np.int64)
    rem=np.zeros(len(starts)-1,np.int64)
    for j in range(len(rem)):
        for a in flat[starts[j]:starts[j+1]]:
            rem[j]+=not active[a%n]
        if rem[j]==0:
            for a in flat[starts[j]:starts[j+1]]:sup[a]+=1;dy[a]+=starts[j+1]-starts[j]==2
    for t in range(2000):
        gain=0.0
        best=-1e30
        for i in range(n):
            if not active[i]:continue
            loss=0.0
            for j in ind[ptr[i]:ptr[i+1]]:
                rem[j]+=1
                if rem[j]==1:
                    for a in flat[starts[j]:starts[j+1]]:
                        sup[a]-=1
                        loss+=np.sqrt(sup[a]+1)-np.sqrt(sup[a])+bonus*(sup[a]==0)*(1+3*(sup[(a+n)%(2*n)]==0))
                        if starts[j+1]-starts[j]==2:
                            dy[a]-=1
                            loss+=weight*(np.sqrt(dy[a]+1)-np.sqrt(dy[a]))
            for u in candidates:
                if active[u] or tags[i]!=tags[u]:continue
                val=-loss
                for j in ind[ptr[u]:ptr[u+1]]:
                    if rem[j]==1:
                        for a in flat[starts[j]:starts[j+1]]:
                            val+=np.sqrt(sup[a]+1)-np.sqrt(sup[a])+bonus*(sup[a]==0)*(1+3*(sup[(a+n)%(2*n)]==0))
                            if starts[j+1]-starts[j]==2:
                                val+=weight*(np.sqrt(dy[a]+1)-np.sqrt(dy[a]))
                                dy[a]+=1
                            sup[a]+=1
                for j in ind[ptr[u]:ptr[u+1]]:
                    if rem[j]==1:
                        for a in flat[starts[j]:starts[j+1]]:sup[a]-=1;dy[a]-=starts[j+1]-starts[j]==2
                if val>1e-8 and (val>gain+1e-8 or abs(val-gain)<1e-8 and weights[u]-weights[i]>best):
                    gain=val
                    best=weights[u]-weights[i]
                    x=i
                    y=u
            for j in ind[ptr[i]:ptr[i+1]]:
                rem[j]-=1
                if rem[j]==0:
                    for a in flat[starts[j]:starts[j+1]]:sup[a]+=1;dy[a]+=starts[j+1]-starts[j]==2
        if not gain:break
        for j in ind[ptr[x]:ptr[x+1]]:
            rem[j]+=1
            if rem[j]==1:
                for a in flat[starts[j]:starts[j+1]]:sup[a]-=1;dy[a]-=starts[j+1]-starts[j]==2
        for j in ind[ptr[y]:ptr[y+1]]:
            rem[j]-=1
            if rem[j]==0:
                for a in flat[starts[j]:starts[j+1]]:sup[a]+=1;dy[a]+=starts[j+1]-starts[j]==2
        active[x]=False
        active[y]=True
    return np.flatnonzero(active),t
def improve(g,ix,bins,candidates,weight=1.,bonus=0.):
    from scipy.sparse import csr_matrix
    n=g.n
    flat=np.concatenate([l.ravel() for l in g.observed.values()])
    widths=np.concatenate([np.full(len(l),l.shape[1]) for l in g.observed.values()])
    starts=np.r_[0,np.cumsum(widths)]
    mat=csr_matrix((np.ones(len(flat)),(flat%n,np.repeat(np.arange(len(widths)),widths))),shape=(n,len(widths)))
    tags=bins[0] if not g.directed else bins[0]+4*bins[1]
    return sweep(mat.indptr,mat.indices,starts,flat,ix,tags,candidates,g.support().sum(0),g.directed,weight,bonus)
