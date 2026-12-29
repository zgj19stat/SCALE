"""Versioned, replayable fit artifacts with atomic per-job publication."""

import csv
import json
import tempfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread

import numpy as np
import psutil
from threadpoolctl import threadpool_info

from scale.tensor import TensorEstimate

from .data import RealGraph, layer_key, layer_name
from .design import Layer


def write_json(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, sort_keys=True, allow_nan=False)
                    if isinstance(v, (list, dict))
                    else v
                    for k, v in row.items()
                }
            )


def checksums(path):
    hashes = {}
    for p in sorted(path.iterdir()):
        if p.is_file() and p.name != "complete":
            digest = sha256()
            with p.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            hashes[p.name] = digest.hexdigest()
    return hashes


def verify_job(path, manifest):
    if not (path / "complete").is_file():
        raise ValueError(f"Incomplete job: {path}")
    saved = json.loads((path / "manifest.json").read_text())
    if any(saved.get(k) != v for k, v in manifest.items()) or json.loads(
        (path / "complete").read_text()
    ) != checksums(path):
        raise ValueError(f"Job metadata or content mismatch: {path}")


@contextmanager
def job(path, manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify_job(path, manifest)
        yield None
        return
    tmp = Path(tempfile.mkdtemp(dir=path.parent, prefix="." + path.name + "-"))
    write_json(tmp / "manifest.json", manifest)
    try:
        yield tmp
        write_json(tmp / "complete", checksums(tmp))
        tmp.rename(path)
    except Exception as e:
        write_json(tmp / "failure.json", {"error": repr(e)})
        raise


@contextmanager
def rss_peak():
    process = psutil.Process()
    stop = Event()
    stats = {"peak_rss_bytes": process.memory_info().rss}

    def watch():
        while not stop.wait(0.025):
            stats["peak_rss_bytes"] = max(stats["peak_rss_bytes"], process.memory_info().rss)

    thread = Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield stats
    finally:
        stop.set()
        thread.join()
        stats["peak_rss_bytes"] = max(stats["peak_rss_bytes"], process.memory_info().rss)


def save_graph(path, g):
    np.savez_compressed(
        path,
        authors=np.array(g.authors),
        directed=g.directed,
        **{layer_name(k): e for k, e in g.observed.items()},
    )


def load_graph(path):
    with np.load(path, allow_pickle=False) as z:
        return RealGraph(
            tuple(z["authors"].tolist()),
            bool(z["directed"]),
            {layer_key(k): z[k] for k in z.files if k not in ("authors", "directed")},
        )


def save_fit(out, est, report, layers):
    report["threads"] = threadpool_info()
    write_csv(out / "layers.csv", report["layers"])
    write_csv(out / "pilots.csv", report["pilots"])
    write_json(out / "fit.json", report)
    np.savez_compressed(
        out / "estimate.npz",
        n=est.n,
        w=est.w,
        beta=est.beta,
        **{layer_name(k): v for k, v in est.deviations.items()},
    )
    for k, layer in layers.items():
        if isinstance(layer, Layer):
            np.savez_compressed(
                out / ("layer-" + layer_name(k) + ".npz"),
                edges=layer.edges,
                y=layer.y,
                offset=layer.offset,
            )


def load_fit(path):
    report = json.loads((path / "fit.json").read_text())
    with np.load(path / "estimate.npz", allow_pickle=False) as z:
        d = {layer_key(k): float(z[k]) for k in z.files if k not in ("n", "w", "beta")}
        return TensorEstimate(int(z["n"]), z["w"], z["beta"], d, report["optimizer"]), report


def load_layers(path):
    layers = {}
    for f in path.glob("layer-*.npz"):
        with np.load(f, allow_pickle=False) as z:
            key = layer_key(f.stem.removeprefix("layer-"))
            layers[key] = Layer(z["edges"], z["y"], z["offset"])
    return layers
