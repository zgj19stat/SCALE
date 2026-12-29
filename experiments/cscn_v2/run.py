"""One paired full-graph fit per network and design. Run from the SCALE root."""
import os
if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMBA_NUM_THREADS","MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
import argparse
import json
import platform
from datetime import datetime
from pathlib import Path
from importlib.metadata import version
from hashlib import sha256
from time import perf_counter
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info
from scale import tensor, balanced
from experiments.real_data import fit, data, storage
from experiments.real_data.data import config
from experiments.real_data.fit import fit_real
from experiments.real_data.split import partition
from experiments.real_data.split import Masks
from . import inner
from .observed import sample_crossfit
from .design import sample as post

RELEASE = Path(os.environ.get("CSCN_RELEASE", data.ROOT / "data" / "CSCN-V2")).resolve()
OUT = Path(os.environ.get("SCALE_OUTPUT", data.ROOT.parent / "SCALE-output")).resolve()
R = data.ROOT / "results" / "cscn"
SEED, START = 5101, 6101
CFG = dict(data.config(), remove_shared_from="citing", gamma=16., min_accept=0.,
           rank=2, coauthor_max=10, citation_max=5, final_steps=12000,
           seeds=[SEED], starts=[START], test_fraction=0.)
MASK = Masks(CFG['inner_seed'],CFG['outer_seed'])
def expected():
    return release()['graphs']

def warm_up(directed):
    from experiments.real_data.validation import toy

    start = perf_counter()
    g = toy(directed, n=7)
    cfg = dict(config(), grid=3, preliminary=40, initial_steps=2, refit_steps=2, final_steps=2)
    for method in ("scale", "full"):
        masks = Masks(41, 42, 0.1 if method == "scale" else 0.0)
        train, _ = partition(g, masks)
        fit_real(train, masks, method, cfg, 11, 13, paired=True)
    return perf_counter() - start


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def release():
    info=json.loads((RELEASE/'version.json').read_text())
    if (info.get('version'), info.get('status'), info.get('frozen_on'),
        info.get('authors'), info.get('paper_authors')) != ('V2', 'frozen', '2026-12-29', 30045, 125305):
        raise ValueError("Expected CSCN V2 frozen on 2026-12-29 with 30,045 author records.")
    canonical = data.ROOT / 'data' / 'CSCN-V2' / 'version.json'
    if info != json.loads(canonical.read_text()):
        raise ValueError("The selected CSCN manifest differs from the published snapshot.")
    if info['data_sha256'] != {k+'.csv':v for k,v in data.hashes(RELEASE/'data').items()}:
        raise ValueError("CSCN table checksums do not match the frozen snapshot.")
    return info

def prepare():
    info=release()
    meta=dict(version=info['version'],inputs=info['data_sha256'],remove_shared_from='citing',
              coauthor_max=10,citation_max=5,source=digest(Path(data.__file__)))
    build=OUT/'prepared'
    with storage.job(build,meta) as dest:
        if dest is not None:
            graphs,freq,stats=data.build_graphs(RELEASE/'data',CFG)
            assert stats['citation_records']==info['graphs']['D']['records'] and stats['coauthor_papers']==info['graphs']['C']['records']
            assert graphs['C'].authors==graphs['D'].authors
            for k,g in graphs.items():
                test(g,k)
                storage.save_graph(dest/(k+'.npz'),g)
                np.savez_compressed(dest/(k+'-multiplicity.npz'),**{data.layer_name(key):arr for key,arr in freq[k].items()})
            storage.write_json(dest/'counts.json',dict(cleaning=stats,**{k:g.summary() for k,g in graphs.items()}))
            storage.write_csv(dest/'support.csv',[dict(index=j,author_id=graphs['C'].authors[j],
                             coauthor=int(c),cited=int(t),citing=int(h))
                             for j,(c,t,h) in enumerate(data.support_table(graphs))])
    storage.verify_job(build,meta)
    print(stamp(),'verified',build,flush=True)

def test(g,kind):
    assert g.n==release()['authors'] and g.directed==(kind=='D')
    assert (sum(g.counts.values()),g.summary()['active'],len(g.keys))==tuple(expected()[kind][j] for j in ('distinct','active','layers'))
    assert g.authors.index('author_622846d4b7720dcf')!=g.authors.index('author_madstat_5141')

def source(kind):
    build=OUT/'prepared'
    storage.verify_job(build,dict(version='V2',inputs=release()['data_sha256'],remove_shared_from='citing',
                             source=digest(Path(data.__file__))))
    graph=storage.load_graph(build/(kind+'.npz'))
    test(graph,kind)
    return graph

def sources():
    d=data.ROOT
    files=[Path(__file__).resolve(),d/'experiments/real_data/config.json']
    for sub in ('scale','experiments/real_data'):
        files.extend((d/sub).glob('*.py'))
    files.extend(Path(__file__).with_name(f+'.py') for f in ('inner','observed','design'))
    return {(str(p.relative_to(d)) if p.is_relative_to(d) else str(p.relative_to(OUT))):digest(p) for p in sorted(files)}

def execute(kind,method):
    g=source(kind)
    directed=g.directed
    assert not MASK.fraction and method in ('scale','uniform')
    dest=OUT/(kind+'-'+method)
    meta=dict(version='V2',config=CFG,prepared=digest(OUT/'prepared/complete'),graph=g.summary(),
        method=method,seed=SEED,start=START,paired=True,sources=sources(),python=platform.python_version(),
        packages={k:version(k) for k in ('numpy','scipy','numba','threadpoolctl','psutil')},
        design='guided thinning plus independent uniform' if directed and method=='scale' else method,
        model='order-adjusted directed tensor' if directed else 'degree-adjusted inner product')
    with storage.job(dest,meta) as tmp:
        if tmp is None:
            print('Verified existing result',dest,flush=True)
            return
        print(stamp(),kind,method,'warmup',flush=True)
        warm=warm_up(True) if directed else inner.warm_inner()
        start=stamp()
        print(start,kind,method,'fitting',flush=True)
        runner=fit.fit_real if directed else inner.fit_inner
        save=storage.save_fit if directed else inner.save_inner
        sampler=post if directed and method=='scale' else sample_crossfit
        original=balanced.solve
        def logged(fun,x0,bounds,options,scales,callback=None):
            if options['maxiter']!=CFG['final_steps']:
                return original(fun,x0,bounds,options,scales,callback)
            assert callback is None
            init_hash=sha256(np.ascontiguousarray(x0).tobytes()).hexdigest()
            (tmp/'initial.sha256').write_text(init_hash+'\n')
            print(stamp(),kind,method,'final optimization',init_hash,flush=True)
            t=perf_counter()
            it=0
            with open(tmp/'trace.csv','w',buffering=1) as trace:
                print('iteration,seconds,scaled_objective',file=trace)
                def record(intermediate_result):
                    nonlocal it
                    it+=1
                    secs=perf_counter()-t
                    print(f'{it},{secs:.6f},{intermediate_result.fun:.17g}',file=trace)
                    if it==520 or it%500==0:
                        np.save(tmp/f'iter-{it}.npy',intermediate_result.x)
                        print(stamp(),kind,method,it,secs,intermediate_result.fun,flush=True)
                return original(fun,x0,bounds,options,scales,record)
        tick=perf_counter()
        with storage.rss_peak() as rss,patch.object(fit,'sample_crossfit',sampler),patch.object(
                tensor if directed else balanced,'solve',logged):
            est,report,layers=runner(g,MASK,method,CFG,SEED,START,paired=True)
        report.update(rss,started=start,finished=stamp(),warm_seconds=warm,call_seconds=perf_counter()-tick,
                      threads=threadpool_info())
        assert set(g.keys)==set(layers)
        for k,s in layers.items():
            np.testing.assert_array_equal(g.observed[k],s.edges[s.y])
            assert np.isfinite(s.offset).all() and np.min(s.offset)>=0
        assert np.isfinite(est.w if directed else est.theta).all()
        assert (tmp/'trace.csv').exists()
        save(tmp,est,report,layers)
        print(stamp(),kind,method,report['seconds'],report['optimizer'],flush=True)
    storage.verify_job(dest,meta)
    print(stamp(),'verified',dest,flush=True)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job',choices=['prepare']+[k+'-'+m for k in ("C","D") for m in ['scale','uniform']])
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.job=='prepare':
            prepare()
        else:
            execute(*args.job.split('-'))
