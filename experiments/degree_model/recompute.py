"""Replay only the SCALE pilot paths used in the last information column of Table C.9."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np
from experiments.degree_model.run import ORDERS, SEED, SIZES, Truth, fit, rng_for


def replay(n, start, stop):
    path = Path(__file__).resolve().parents[2] / "results" / "degree_model" / f"n{n}.csv.gz"
    with gzip.open(path, "rt") as stream:
        saved = {int(r["replication"]): r for r in csv.DictReader(stream) if r["method"] == "scale"}
    truth = Truth(n)
    for r in range(start, stop + 1):
        seed = SEED + r
        # The last design is determined before observing the last order.
        obs = {m: truth.layer(m, rng_for(seed, 10, m)) for m in ORDERS[:-1]}
        value, error, fallback = fit(truth, obs, "scale", seed, diagnostics_only=True)
        row = saved[r]
        if int(row["pilot_fallbacks"]) != fallback:
            raise ValueError(f"pilot fallback mismatch at {n}, replication {r}")
        np.testing.assert_allclose([value, error],
                                   [float(row["min_fraction"]), float(row["max_pilot_error"])],
                                   atol=2e-7, rtol=0)
        yield r, value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=SIZES)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--stop", type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.start <= args.stop <= 1000:
        parser.error("expected 1 <= start <= stop <= 1000")
    print("replication,min_fraction")
    for replication, fraction in replay(args.n, args.start, args.stop):
        print(f"{replication},{fraction}", flush=True)
