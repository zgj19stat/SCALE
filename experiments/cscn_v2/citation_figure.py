"""Citation roles, coverage by team size, and the two fitted tensor factors."""
import numpy as np
import pandas as pd
from .figure import (new,save,head,tx,rect,rule,ink,mute,light,hair,chalk,dc,dark,mix,
                     pe,PathPatch,MPath,OUT,R)

def plot():
    src=R
    groups=pd.read_csv(src/'D-persons.csv').fillna('')
    topics=pd.read_csv(src/'D-theme-summary.csv').set_index('group')
    p=pd.read_csv(R/'D-peers.csv')
    d=pd.read_csv(R/'registry.csv')
    assert d.author_id.equals(p.author_id) and d.author_id.equals(groups.author_id)
    u,v=[groups[r+'_group'].str.slice(1).replace('',0).astype(int).values for r in 'UV']
    n=len(topics)//2
    assert 2*n==len(topics) and 1<=n<len(dc)
    shown=(u>0)&(v>0)&(u<=n)&(v<=n)
    small=(p.U22>0)&(p.V22>0)
    joint=np.zeros((n,n),int)
    np.add.at(joint,(u[shown]-1,v[shown]-1),1)
    assert joint.sum()==shown.sum()
    detail=[]
    for i in range(1,n+1):
        for j in range(1,n+1):
            ix=(u==i)&(v==j)
            detail.append(dict(cited=f'U{i}',citing=f'V{j}',both55=int(ix.sum()),both22=int((ix&small).sum()),
                               cited22=int((ix&(p.U22>0)).sum()),citing22=int((ix&(p.V22>0)).sum())))
    df=pd.DataFrame(detail)
    df.to_csv(R/'coverage.csv',index=False)
    print(df.iloc[::n+1].to_string(index=False))
    fig,a=new(1145)
    head(a,'A',16,'Cited and citing communities',f'{joint.sum():,} authors in both roles')
    for x,h,t in [(10,'left','Cited authors'),(990,'right','Citing authors')]:
        tx(a,x,53,t,14.2,ink,True,h)
    tx(a,500,53,'Authors in both parts of the same community',12.1,mute,False,'center')
    x1,x2=292,708
    def center(k):return 102+568*k/(n-1)
    unit=min(57,490/n)/max(joint.sum(0).max(),joint.sum(1).max())
    def top(k,m):return center(k)-m*unit/2
    for diagonal in (False,True):
        for i in range(n):
            for j in range(n):
                if (i==j)!=diagonal:continue
                y1=top(i,joint[i].sum())+joint[i,:j].sum()*unit
                y2=top(j,joint[:,j].sum())+joint[:i,j].sum()*unit
                h=joint[i,j]*unit
                path=[(x1,y1),(459,y1),(541,y2),(x2,y2),(x2,y2+h),(541,y2+h),
                      (459,y1+h),(x1,y1+h),(x1,y1)]
                a.add_patch(PathPatch(MPath(path,[1,4,4,4,2,4,4,4,79]),ec='none',
                            fc=dc[i+1],alpha=.65 if diagonal else .28))
                if diagonal:
                    tx(a,500,(y1+y2+h)/2,f'{joint[i,j]:,}',12.2,ink,True,'center',
                       bbox=dict(boxstyle='round,pad=.19',fc='white',ec=mix(dc[i+1],.6),lw=.8),zorder=5)
    for i in range(n):
        y=center(i)
        for j,r in enumerate('UV'):
            tag=r+str(i+1)
            count=(joint[:,i] if j else joint[i]).sum()
            row=topics.loc[tag]
            x=10 if not j else 990
            side=('left','right')[j]
            rect(a,(x1-8 if not j else x2),top(i,count),8,unit*count,dc[i+1])
            tx(a,x,y-18,tag+'   '+row.topic if not j else row.topic+'   '+tag,12.0,dark(dc[i+1]),True,side)
            for k,name in enumerate([row.hub1,row.hub2]):
                tx(a,x,y+2+17*k,name,11.8,ink,False,side)
            tx(a,(x1+12 if not j else x2-12),y,f'{count:,}',11.6,ink,True,'right' if j else 'left',
               bbox=dict(boxstyle='round,pad=.14',fc='white',ec='none',alpha=.90),zorder=5)
    rule(a,8,710,992,710)
    from .local_figure import draw
    draw(a,'D')
    save(fig,'citations')
if __name__=='__main__':plot()
