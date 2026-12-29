"""Build the role-specific title corpus and size contrasts from the released tables."""
from pathlib import Path
from collections import defaultdict,Counter
from math import ceil
import csv,json,re,unicodedata
from functools import lru_cache
import numpy as np
import pandas as pd
from .run import RELEASE,OUT,source,storage
DATA=RELEASE/'data'
R=OUT/'results'
R.mkdir(parents=True,exist_ok=True)
def read(file):
    with (DATA/(file+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def norm(title):
    return ' '.join(re.findall('[a-z0-9]+',unicodedata.normalize('NFKC',title).lower()))
@lru_cache(maxsize=1)
def corpus():
    papers={p['paper_id']:p for p in read('papers')}
    people=defaultdict(set)
    for p in read('paper_authors'):people[p['paper_id']].add(p['author_id'])
    pubs={r:defaultdict(set) for r in 'ZUV'}
    for p,a in people.items():
        if 2<=len(a)<=10:
            for i in a:pubs['Z'][i].add(p)
    inbound=defaultdict(set)
    flow=defaultdict(set)
    overlap=eligible=0
    for row in read('citations'):
        p,q=row['cited_paper_id'],row['citing_paper_id']
        if p not in people or q not in people:continue
        a,b=people[p],people[q]-people[p]
        if not b:continue
        if not a&people[q]:inbound[p].add(q)
        if len(a)<=5 and len(b)<=5:
            eligible+=1
            overlap+=int(bool(a&people[q]))
            for i in a:pubs['U'][i].add(p)
            for i in b:pubs['V'][i].add(q)
            flow[p].update(b)
    from .run import expected
    assert eligible==expected()['D']['records']
    return papers,people,pubs,inbound,flow,overlap
def h_index(x):
    return max([0]+[k for k,n in enumerate(sorted(x,reverse=True),1) if n>=k])
def roster():
    # Selection for the author table is external citation reach, across all
    # team sizes and only between entirely disjoint papers.
    g=source('C')
    d=source('D')
    assert g.authors==d.authors
    ids=list(g.authors)
    names={p['author_id']:p['name'] for p in read('authors')}
    count=Counter(n.casefold().strip() for n in names.values())
    ds=[names[i]+(' ['+i[-5:]+']' if count[names[i].casefold().strip()]>1 else '') for i in ids]
    assert len(set(ds))==g.n
    papers,people,pubs,inbound,flow,overlap=corpus()
    reach=defaultdict(set)
    impact=defaultdict(list)
    for p,citers in inbound.items():
        for i in people[p]:
            reach[i].update(citers)
            impact[i].append(len(citers))
    df=pd.DataFrame(dict(author_id=ids,name=[names[i] for i in ids],display=ds,
        R=[len(reach[i]) for i in ids],h=[h_index(impact[i]) for i in ids]))
    c1=df.R.nlargest(ceil(.002*g.n)).min()
    c2=df.h.nlargest(ceil(.01*g.n)).min()
    df['appendix']=(df.R>=c1)&(df.h>=c2)
    print('appendix',c1,c2,int(df.appendix.sum()),'overlap',overlap)
    for r,support in zip('ZUV',[*g.support(),*d.support()]):
        df[r+'_support']=support
        df[r+'_papers']=[len(pubs[r].get(i,())) for i in ids]
        np.testing.assert_array_equal(df[r+'_papers']>0,support>0)
        fields=Counter(t['field'] for t in papers.values())
        for f in fields:
            pdf={p for p,t in papers.items() if t['field']==f}
            df[r+'_'+f]=[len(pubs[r].get(i,set())&pdf) for i in ids]
        np.testing.assert_array_equal(df[[r+'_'+f for f in fields]].sum(axis=1),df[r+'_papers'])
    opposite=defaultdict(Counter)
    for p,users in flow.items():
        for i in people[p]:opposite[i].update(users)
    # Recompute unique citing peers by source paper, retaining all cited authors.
    impact=[]
    df['U_reach']=[len(opposite[i]) for i in ids]
    ix=dict(zip(ids,range(g.n)))
    for p,users in flow.items():
        for i in sorted(people[p]):
            unique=sum(opposite[i][u]==1 for u in users)
            impact.append(dict(author_id=i,name=names[i],paper_id=p,title=papers[p]['title'],
                   doi=papers[p]['doi'],size=len(people[p]),total=len(opposite[i]),peers=len(users),
                   exclusive=unique,after_omission=len(opposite[i])-unique))
    pd.DataFrame(impact).sort_values(['exclusive','peers','author_id','paper_id'],
       ascending=[False,False,True,True]).to_csv(R/'omission.csv',index=False)
    df.to_csv(R/'registry.csv',index=False)
    storage.write_json(R/'scope.json',dict(R=int(c1),h=int(c2),external=int(sum(map(len,inbound.values()))),
                    overlap=overlap,authors=int(df.appendix.sum())))
    return df
if __name__=='__main__':roster()
