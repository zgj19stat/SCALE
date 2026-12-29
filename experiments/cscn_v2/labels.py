"""Post-hoc vocabulary scores for fixed CSCN memberships. Recompute after deleting each author block."""
import argparse,csv,re
from hashlib import sha256
from collections import defaultdict
import pandas as pd
from .corpus import R,corpus,norm,np
from .specialties import FIELDS
THEMES={k:v[1] for k,v in FIELDS.items()}

def write(path, rows):
    with open(path, "w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


from .themes import select, score, match, SETTINGS

def label(k):
    if not k:return 'Mixed themes'
    return ' / '.join(FIELDS[j][0] for j in k.split('+'))

def evaluate(q):
    q.update(score(q))
    return q

def run(kind,directory=R):
    persons=pd.read_csv(directory/(kind+'-persons.csv'))
    topics=pd.read_csv(directory/(kind+'-topics.csv'))
    hubs=pd.read_csv(directory/(kind+'-hubs.csv'))
    papers,people,pubs,_,_,_=corpus()
    author_papers=defaultdict(set)
    for p,team in people.items():
        for i in team:author_papers[i].add(p)
    texts={p:norm(rec['title']) for p,rec in papers.items()}
    tt={k:re.compile(r'\b(?:'+s+r')\b') for k,s in THEMES.items()}
    vocab={k:{p for p,s in texts.items() if pat.search(s)} for k,pat in tt.items()}
    allrows,summary,checks,titlelog=[],[],[],[]
    blocks=[set() for _ in range(5)]
    for i in persons.author_id:
        blocks[int(sha256(i.encode()).hexdigest(),16)%5].add(i)
    for role in ('Z' if kind=='C' else 'UV'):
        u=pubs[role]
        full={k:{i for i,v in u.items() if v & f} for k,f in vocab.items()}
        catalog={}
        def collect(t,write_results=False):
            g=role+str(t.group)
            members=set(persons[persons[role+'_group']==g].author_id)
            assert len(members)==t.members
            hh=hubs[(hubs.role==role)&(hubs.group==t.group)].sort_values('rank')
            a,b=[u[i] for i in hh.author_id]
            excluded=set.union(*(author_papers[i] for i in hh.author_id))
            affected=set().union(*(people[p] for p in excluded))&set(u)
            active=(set(u)-affected)|{i for i in affected if u[i]-excluded}
            ins,out=members&active,active-members
            assert not active&set(hh.author_id)
            samples=[(ins-block,out-block) for block in blocks]
            reduced=[[] for _ in blocks]
            def stats(k,p,users,validate=False):
                supp=users-{i for i in affected&users if not (u[i]-excluded)&p}
                if validate:
                    for (sel,other),results in zip(samples,reduced):
                        counts=dict(group=g,key=k,in_hits=len(supp&sel),in_total=len(sel),
                                 out_hits=len(supp&other),out_total=len(other),h1=len(a&p),h2=len(b&p),
                                 total1=len(a),total2=len(b),difference=len(supp&sel)/len(sel)-len(supp&other)/len(other))
                        results.append(evaluate(counts))
                n,m=len(supp&ins),len(supp&out)
                return dict(group=g,key=k,in_hits=n,in_total=len(ins),out_hits=m,
                            out_total=len(out),difference=n/len(ins)-m/len(out),
                            h1=len(a&p),h2=len(b&p))
            candidates=[stats(k,vocab[k],full[k],not write_results) for k in THEMES]
            for q in candidates:
                q.update(total1=len(a),total2=len(b))
                evaluate(q)
            if not write_results:
                catalog[g]=[candidates]+reduced
                return
            kk=choices["standard"][g]
            votes=[v[g] for v in omissions]
            chosen=[v for v in candidates if v["key"]==kk]
            for q in candidates:q.update(selected=int(q['key'] in {v['key'] for v in chosen}))
            allrows.extend(candidates)
            en=label(kk)
            words=set().union(*(vocab[q['key']] for q in chosen))
            users=set().union(*(full[q['key']] for q in chosen))
            w=stats(kk,words,users)
            if kk:assert min(w['h1'],w['h2'])>=2 and min(w['h1']/len(a),w['h2']/len(b))>=.1
            print(g,kk,en,round(w['difference'],4),w['h1'],w['h2'],list(hh.name),flush=True)
            if not kk:print('Unresolved',sorted([(c['key'],round(c['difference'],4),c['h1'],c['h2']) for c in candidates],key=lambda v:-v[1])[:4])
            summary.append(dict(**w,topic=en,members=len(members),
                hub1=hh.name.iloc[0],total1=len(a),hub2=hh.name.iloc[1],total2=len(b)))
            checks.append(dict(group=g,standard=kk,retained=votes.count(kk),**{f'omit_{j+1}':v for j,v in enumerate(votes)},**{k:v[g] for k,v in choices.items() if k!="standard"}))
            for h in hh.itertuples():
                for p in sorted(u[h.author_id]):
                    matches=match(papers[p]['title'], kk) if kk else []
                    assert bool(matches) == (p in words)
                    titlelog.append(dict(group=g,hub=h.rank,author_id=h.author_id,paper=p,doi=papers[p]['doi'],
                                     title=papers[p]['title'],matches=' | '.join(sorted(matches))))
        role_topics=list(topics[topics.role==role].itertuples())
        for t in role_topics:collect(t)
        def run_rule(index,**kw):
            return select({g:sets[index] for g,sets in catalog.items()},**kw)
        choices={k:run_rule(0,**options) for k,options in SETTINGS.items()}
        omissions=[run_rule(j+1) for j in range(len(blocks))]
        for t in role_topics:collect(t,True)
    for k,rows in [('scores',allrows),('summary',summary),('sensitivity',checks),('titles',titlelog)]:
        write(directory/(kind+'-theme-'+k+'.csv'),rows)

def combine():
    def join(name):
        return pd.concat([pd.read_csv(R/(k+'-'+name+'.csv')) for k in 'CD'],ignore_index=True)
    df=pd.read_csv(R/'registry.csv')
    for k in 'CD':
        d=pd.read_csv(R/(k+'-persons.csv'),float_precision='round_trip')
        assert df.author_id.equals(d.author_id)
        for c in d.columns:df[c]=d[c]
    labels=join('theme-summary').set_index('group').topic.to_dict()
    for r in 'ZUV':
        df[r+'_topic']=df[r+'_group'].map(labels)
        assert (df[r+'_topic'].notna()==df[r+'_shown']).all()
    for name in ['topics','hubs','stability','theme-summary','theme-sensitivity','theme-scores','theme-titles']:
        d=join(name)
        if name in ('topics','hubs'):d['topic']=(d.role+d.group.astype(str)).map(labels)
        d.to_csv(R/(name+'.csv'),index=False)
    df.to_csv(R/'authors.csv',index=False)
    ap=df[df.appendix].copy().sort_values(['R','h','author_id'],ascending=[False,False,True])
    for r in 'ZUV':ap.loc[(ap[r+'_support']>0)&~ap[r+'_shown'],r+'_group']=r+'+'
    ap.to_csv(R/'appendix.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('job',choices=['C','D','combine'])
    job=p.parse_args().job
    if job=='combine':combine()
    else:run(job)
