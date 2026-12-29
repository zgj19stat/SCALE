"""Run all D.7 jobs, a single split, or collect the final split records."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

from threadpoolctl import threadpool_limits
from experiments.real_data import storage
from .. import run
from . import completion, fit, loss_bounds, split

ROOT = run.OUT / "validation"
JOBS = [(kind, seed) for kind in ("C", "D") for seed in split.SEEDS] + [("D", split.PAPER)]


def fingerprint():
    return {p.name: run.digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def compute(kind, seed):
    if (kind, seed) not in JOBS:
        raise ValueError("Choose one of the reported splits")
    graph = run.source(kind)
    papers = split.citing_papers(graph, run.RELEASE / "data") if kind == "D" else None
    mask, train, held = split.split(graph, seed, papers)
    dest = ROOT / f"{kind}-{seed}"
    fits, layers, checks = fit.fit_pair(train, held, mask, dest)
    scores = completion.summarize(train, held, mask, fits, papers)
    counts = split.paper_counts(papers, held, mask) if papers else {}
    bounds = loss_bounds.bounds(train, held, fits, layers, seed) if kind == "C" else []
    result = dict(code=fingerprint(), data=run.release()["data_sha256"], checks=checks,
                  scores=scores, counts=counts, bounds=bounds)
    storage.write_json(dest / "summary.tmp", result)
    (dest / "summary.tmp").replace(dest / "summary.json")


def collect(load, dest):
    bounds, trials, diagnostics, papers = [], [], [], []
    for kind, seed in JOBS:
        result = load(kind, seed)
        diagnostics.extend(result["checks"])
        bounds.extend(result["bounds"])
        for role, totals in result["scores"].items():
            trials.append(dict(seed=seed, role=role, **totals))
        if kind == "D":
            papers.append(dict(seed=seed, **result["counts"]))
    dest.mkdir(parents=True, exist_ok=True)
    sums = []
    for name, rows in [("loss-bounds", bounds), ("completion", trials),
                       ("paper-split", papers), ("diagnostics", diagnostics)]:
        file = dest / (name + ".csv")
        storage.write_csv(file, rows)
        file.write_bytes(file.read_bytes().replace(b"\r\n", b"\n"))
        sums.append(f"{sha256(file.read_bytes()).hexdigest()}  {file.name}\n")
    (dest / "SHA256SUMS").write_text("".join(sums))


def collect_jobs():
    data = run.release()["data_sha256"]

    def load(kind, seed):
        item = json.loads((ROOT / f"{kind}-{seed}" / "summary.json").read_text())
        if item["code"] != fingerprint() or item["data"] != data:
            raise ValueError("Mismatched validation sources or release")
        if any((r["network"], r["seed"]) != (kind, seed) for r in item["checks"]):
            raise ValueError("Wrong split")
        return item

    collect(load, ROOT / "records")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["all", "one", "collect"])
    parser.add_argument("--network", choices=["C", "D"])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if not os.environ.get("SCALE_OUTPUT") or run.OUT.is_relative_to(run.data.ROOT):
        parser.error("Set SCALE_OUTPUT to a working directory outside the repository")
    if args.action == "one" and (args.network, args.seed) not in JOBS:
        parser.error("Specify a valid --network and --seed")
    if args.action != "one" and (args.network or args.seed is not None):
        parser.error("Use --network and --seed with one only")
    with threadpool_limits(limits=1):
        if args.action in ("one", "all"):
            run.prepare()
            for kind, seed in JOBS if args.action == "all" else [(args.network, args.seed)]:
                compute(kind, seed)
        if args.action != "one":
            collect_jobs()
