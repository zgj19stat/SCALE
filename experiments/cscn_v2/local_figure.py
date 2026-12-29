"""Two networks per model, with common authors and no coordinate jitter."""
from .figure import head,rule,tx,ink,light,mute,zc,dc,np,pd,dark,pe,hair,R,OUT
from .run import R as SNAPSHOT
from matplotlib.patches import Rectangle
import os
def draw(a,k):
    z=k=='C'
    source=R if os.environ.get('CSCN_REFIT') == '1' else SNAPSHOT
    p=pd.read_csv(source/'balanced-positions.csv')
    q=pd.read_csv(source/'balanced-summary.csv')
    times=pd.read_csv(source/'balanced-fits.csv')
    minutes=float(times.loc[times.network == k, "seconds"].item())/60
    data=pd.read_csv(R/'authors.csv')
    traces=pd.read_csv(source/'outside.csv')
    timing=pd.read_csv(source/(k+'-timing.csv'))
    seconds=float(timing.loc[timing.method=='scale','seconds'].item())
    y=910 if z else 939
    if z:
        head(a,'B',705,'The same 400 authors in both fits','Circles mark the five nearest neighbors of the starred author')
        rule(a,370,739,370,1127,hair)
    else:
        head(a,'B',739,'256 authors in two roles',f'Full on 256 authors   ·   SCALE on {len(data):,} authors')
        rule(a,500,767,500,1120,hair)
        for i,r in enumerate(['U','V']):
            n=q.query('role==@r').iloc[0].common
            tx(a,250+i*500,775,['Cited','Citing'][i]+f'   ·   {int(n)} common authors',14.5,ink,True,'center')
    if not z:tx(a,500,1134,'Selected teams   →   all authors at the same orders   →   all authors through order (5, 5)',11.8,mute,False,'center')
    for r in ('Z' if z else 'UV'):
        group=p[p.role==r]
        t=group[group.small_incidence>0].copy().set_index('author_id')
        row=q[q.role==r].iloc[0]
        pal=zc if z else dc
        c=[pal[int(g[1:])] if int(g[1:])<len(pal) else '#87919D' for g in t.large_group]
        pts={'Z':[185,555],'U':[128,375],'V':[625,872]}[r]
        focus=t.sort_values('example_rank').index[0]
        shared=traces[(traces.role==r)&(traces.author_id==focus)].sort_values(['large_shared','neighbor_rank'],ascending=[False,True]).iloc[0]
        partner=shared.neighbor_id
        assert partner in t.loc[focus,'large_nn'].split('|')
        xyz=np.abs(group[['full_x','full_y','large_x','large_y']]).max().max()
        lim=max(3,np.ceil(xyz*1.025),np.ceil(data.loc[data[r+'_support']>0,[r+'_x',r+'_y']].abs().max().max()))
        unit=(143 if z else 104)/lim
        tick=int(lim//2)
        for j,m in enumerate(['full','large']):
            cx=pts[j]
            top=748 if z else 806
            col={'full':'#8A4B20','large':'#19636D'}[m]
            label={'full':'Small network  ·  Full','large':'Large network  ·  SCALE'}[m]
            if m=='full':label=f'Full   ·   {minutes:.1f} min'
            if m=='large':label=f'SCALE   ·   {seconds:.1f} s' if z else f'SCALE   ·   {seconds/60:.1f} min'
            if z:label=('400 authors   ·   ' if m=='full' else f'{len(data):,} authors   ·   ')+label
            tx(a,cx,top,label,13.4 if z else 13.2,col,True,'center')
            xx=lambda v:cx+v*unit
            yy=lambda v:y-v*unit
            for h in range(-2,3):
                val=h*tick
                rule(a,xx(val),yy(-lim),xx(val),yy(lim),light if not h else hair,.57,zorder=-2)
                rule(a,xx(-lim),yy(val),xx(lim),yy(val),light if not h else hair,.57,zorder=-2)
                if abs(h)==2:
                    tx(a,xx(val),yy(-lim)+12,str(val).replace('-','−'),10.6,mute,False,'center')
                    tx(a,xx(-lim)-4,yy(val),str(val).replace('-','−'),10.6,mute,False,'right')
            x=xx(t[m+'_x']);v=yy(t[m+'_y'])
            if m=='large':
                bg=data[(data[r+'_support']>0)&~data.author_id.isin(group.author_id)]
                inside=(bg[r+'_x'].abs()<=lim)&(bg[r+'_y'].abs()<=lim)
                assert inside.all(),(r,lim,(~inside).sum())
                a.scatter(xx(bg[r+'_x']),yy(bg[r+'_y']),s=2 if z else 1.5,fc='#B6C5CF',alpha=.27,ec='none',rasterized=True,zorder=0)
            if not z and m=='large':
                blank=group[group.small_incidence==0]
                a.scatter(xx(blank.large_x),yy(blank.large_y),s=15,fc='none',ec='#95A9B7',lw=.7,zorder=2)
            a.scatter(x,v,s=16 if z else 13,fc=c,alpha=.90,ec='white',lw=.38,zorder=3)
            if z:
                nn=t.loc[focus,m+'_nn'].split('|')
                if m=='large':
                    # Only the highlighted author and five neighbors, at their fitted relative positions.
                    ids=[focus]+nn
                    midx=(x[ids].min()+x[ids].max())/2
                    midy=(v[ids].min()+v[ids].max())/2
                    u,v0=867,910
                    zoom=14
                    rx=(x[ids]-midx)*zoom+u
                    ry=(v[ids]-midy)*zoom+v0
                    assert max(abs(rx-u).max(),abs(ry-v0).max())<104
                    a.add_patch(Rectangle((u-116,v0-116),232,232,fc='#F6F9FB',ec=light,lw=.8))
                    rule(a, u-116, v0, u+116,v0, hair,.6,zorder=2)
                    rule(a, u,v0-116, u,v0+116, hair,.6,zorder=2)
                    a.scatter(x[focus],v[focus],s=72,marker='*',c=ink,ec='white',lw=.3,zorder=6)
                    a.add_patch(Rectangle((midx-116/zoom,midy-116/zoom),232/zoom,232/zoom,
                                          fc='none',ec=mute,lw=.85,zorder=5))
                    for sign in [-1,1]:
                        rule(a,midx+116/zoom,midy+sign*116/zoom,u-116,v0+sign*116,mute,.78,
                             ls=(0,(3,3)),zorder=3)
                    tx(a,u,top,'SCALE neighbors  ×14',13.4,col,True,'center')
                    tx(a,u,1102,'Carroll and five neighbors',12.3,col,True,'center')
                    for who in nn:
                        if who!=partner:
                            a.scatter(rx[who],ry[who],s=13,fc=c[t.index.get_loc(who)],ec=ink,lw=.85,zorder=6)
                    a.scatter(rx[focus],ry[focus],s=154,marker='*',c=ink,lw=0,zorder=7)
                    a.scatter(rx[partner],ry[partner],s=21,marker='D',c=ink,ec='white',lw=.4,zorder=7)
                a.scatter(x[nn],v[nn],s=62 if j==0 else 30,fc='none',ec=ink,lw=1.02,zorder=4)
            close=np.hypot(x[focus]-x[partner],v[focus]-v[partner])<12
            for h in [focus,partner]:
                name=t.loc[h,'display'].split(' [')[0]
                short=name.split()[-1]
                if not z and short=='Zhu':
                    short=name
                X,Y=x[h],v[h]
                if z and j==1:
                    X,Y=rx[h],ry[h]
                # Label leaders are laid out for the two printed figures only.
                offsets={
                    ('Z',0):((-28,36),(32,32)), ('Z',1):((-21,27),(-18,-22)),
                    ('U',0):((13,-31),(13,39)), ('U',1):((-31,-37),(-32,-12)),
                    ('V',0):((9,-39),(-17,36)), ('V',1):((-18,-28),(-25,-10))}
                dx,dy=offsets[r,j][int(h==partner)]
                rule(a,X,Y,X+dx,Y+dy,ink,.87,zorder=5)
                tx(a,X+dx+(3 if dx>0 else -3),Y+dy,short,11.9,ink,True,'left' if dx>0 else 'right',
                    path_effects=[pe.withStroke(linewidth=3,foreground='white')],zorder=6)
                if z and j==1:
                    continue
                if close and h==partner and m=='full':
                    for color,width in [('white',2.7),(ink,1.15)]:
                        a.scatter(X,Y,s=210,marker='D',fc='none',ec=color,lw=width,zorder=6.5)
                    continue
                a.scatter(X,Y,s=(104 if close else 132) if h==focus else (34 if close else 50),marker='*' if h==focus else 'D',ec='white',fc=ink,lw=.82,zorder=7)
            if z:
                tx(a,cx,1102,f'Orders 2–4   ·   {row.internal:,} internal teams' if m=='full' else f'Orders 2–10   ·   {row.higher_incident:,} incident teams',12.3,col,True,'center')
            elif not j:
                tx(a,cx+124,1081,f'{row.full_large_nn5:.2f} of 5 neighbors shared on average',13,ink,True,'center')
                tx(a,cx+124,1109,('Shared citing authors' if r=='U' else 'Shared cited authors')+f'    {int(shared.small_shared)}  →  {int(shared.low_shared)}  →  {int(shared.large_shared):,}',12.6,mute,False,'center')
