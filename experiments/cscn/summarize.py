"""Collect the records of the CSCN fits in results/cscn.

python -m experiments.cscn.summarize [--dest results/cscn]

Reads the fits below SCALE_OUTPUT and writes
  fits.csv            one row per large fit: iterations, convergence, objective, retained possible hyperedges
  coauthor-loss.csv   held-out loss by split, method, budget ratio and order
  citation-loss.csv   held-out loss by split, method and pair of sizes
  nested.csv          fits to a small network and to all authors, compared on the same possible hyperedges
  small.csv           SCALE and the full likelihood on the two small networks
and copies the tables that need no further work (times, communities, layouts, labels, shared contacts, registry).
"""

import argparse, json, re, shutil
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.cscn import graphs

COPIES = (
    ["timing", "shared", "registry", "draws", "frequent"]
    + [
        f"{k}-{name}"
        for k in "CD"
        for name in (
            "authors",
            "hubs",
            "topics",
            "theme-scores",
            "theme-summary",
            "theme-titles",
        )
    ]
    + [f"communities-{k}{end}" for k in "CD" for end in ("", "-ari")]
)
NAME = re.compile(r"(coauthor|citation)-(full|\d+)-(?:(scale|uniform|orderwise|degree)-)?(\d+)-([\d.]+)$")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=graphs.ROOT / "results" / "cscn")
    dest = p.parse_args().dest
    dest.mkdir(parents=True, exist_ok=True)
    source = graphs.OUT
    fits, loss = [], dict(coauthor=[], citation=[])
    for path in sorted(source.glob("c[oi]*.npz")):
        match = NAME.match(path.stem)
        if not match:
            continue
        network, data, method, start, gamma = match.groups()
        method = method or "scale"
        key = dict(
            data=data,
            method=method,
            gamma=float(gamma) if network == "citation" or method in ("uniform", "orderwise") else np.nan,
            start=int(start),
        )
        table = path.with_suffix(".csv")
        if data != "full" and not table.exists():
            continue
        info = json.loads(str(np.load(path)["info"]))
        info["trace"][-1] if "trace" in info else info
        fits.append(
            dict(network=network)
            | key
            | dict(
                iterations=(
                    sum(t["iterations"] for t in info["trace"]) if "trace" in info else info["iterations"]
                ),
                converged=info["converged"],
                objective=info.get("penalized", info["objective"]),
                retained=info.get("retained"),
                expected_over_observed=info.get("expected_over_observed"),
            )
        )
        if data != "full":
            d = pd.read_csv(table)
            d.insert(0, "gamma", key["gamma"])
            d.insert(0, "method", method)
            d.insert(0, "split", int(data))
            loss[network].append(d[[c for c in d if not c.endswith("_expected")]])
    pd.DataFrame(fits).to_csv(dest / "fits.csv", index=False)
    for network, parts in loss.items():
        pd.concat(parts).sort_values(["method", "gamma", "split"], kind="stable").to_csv(
            dest / f"{network}-loss.csv", index=False
        )
    pd.concat([pd.read_csv(f) for f in sorted(source.glob("nested-[CD]-*.csv"))]).to_csv(
        dest / "nested.csv", index=False
    )
    small = pd.concat([pd.read_csv(f) for f in sorted(source.glob("small-[CD]-*.csv"))]).drop_duplicates(
        ["network", "method", "start"], keep="last"
    )
    small.sort_values(["network", "method", "start"]).to_csv(dest / "small.csv", index=False)
    shutil.copy(source / "C-links.npz", dest / "C-links.npz")
    missing = [name for name in COPIES if not (source / f"{name}.csv").exists()]
    for name in COPIES:
        if name not in missing:
            shutil.copy(source / f"{name}.csv", dest / f"{name}.csv")
    print(len(fits), "fits", "missing:", missing)


if __name__ == "__main__":
    main()
