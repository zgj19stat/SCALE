"""The timing study: one table and its macros."""
import numpy as np

from common import GAP, align, panel, read, row, seconds, select, size, split_phantom, value, write

FITS = (("scale", "SCALE"), ("orderwise4", "Order-by-order"), ("uniform4", "Uniform"), ("cine4", "CINE"),
        ("full", "Full"))
SIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096, 10_000, 30_000, 100_000)
ORDERS = range(3, 10)
WORDS = ("none", "one", "two", "three", "four", "five")


def main():
    data = read("timing/records")
    done = data[data.status == "returned"]
    mean = done.groupby(["config", "fit"]).seconds.mean()
    stopped = set(zip(data[data.status != "returned"].config, data[data.status != "returned"].fit))
    if stopped != {("B4", "full"), ("B6", "cine4")}:
        raise ValueError(f"unexpected limits: {stopped}")
    # a fit stopped at the limit enters the mean with the limit, which gives a lower bound
    partial = {c: data[(data.config == c[0]) & (data.fit == c[1])].seconds.mean() for c in stopped if c in mean.index}
    at_four = select(data, config="B4", fit="full")
    reached = WORDS[(at_four.status != "returned").sum()], WORDS[at_four.graph.nunique()]
    configs = [(f"A{n}", size(n)) for n in SIZES] + [(f"B{m}", str(m)) for m in ORDERS]
    cells = {}
    for fit, _ in FITS:
        there = [c for c, _ in configs if (c, fit) in mean.index]
        cells |= {(c, fit): t for c, t in zip(there, align([seconds(mean[c, fit]) for c in there]))}
    lines = [panel("Orders two through five, by number of vertices $n$", 7)]
    for i, (config, label) in enumerate(configs):
        if i == len(SIZES):
            lines += [GAP, panel("$n=500$ and orders two through $M$, by highest order $M$", 7)]
        best = min(value(split_phantom(cells[config, fit])[0]) for fit, _ in FITS if (config, fit) in cells)
        line = []
        for fit, _ in FITS:
            if (config, fit) in partial:
                line.append(f"$>{f'{int(partial[config, fit]):,}'.replace(',', '{,}')}$")
            elif (config, fit) in cells:
                core, pad = split_phantom(cells[config, fit])
                line.append(f"${f'\\mathbf{{{core}}}' if value(core) == best else core}{pad}$")
            else:
                line.append("$>7{,}200$" if (config, fit) in stopped else "\\multicolumn{1}{c}{---}")
        lines.append(row(label, select(data, config=config).graph.nunique(), *line))
    write("timing", "tab:timing", "Mean fitting times in seconds.",
          "Times average over the graphs in the second column, with $\\gamma_m=4$ for the sampled fits. Full denotes "
          f"the full likelihood. At $M=4$ the full likelihood reached the limit of two hours on {reached[0]} of the "
          f"{reached[1]} graphs, with 7,200 seconds entered in the mean. CINE at $M=6$ reached the limit on the first "
          "graph. A dash marks a configuration that was not run because the time extrapolated from smaller ones "
          "exceeds five hours or because the method had reached the limit at a smaller one. Bold marks the shortest "
          "time in each row.",
          "rrrrrrr", row("$n$ or $M$", "Graphs", *(label for _, label in FITS)), lines)

    large = done[done.config.str.startswith("A") & (done.n >= 512)].groupby(["fit", "n"]).seconds.mean()
    out = {}
    for key, fit in (("scale", "scale"), ("orderwise", "orderwise4"), ("uniform", "uniform4")):
        x = large[fit]
        out[f"S4/slope/{key}"] = f"{np.polyfit(np.log(x.index), np.log(x.values), 1)[0]:.2f}"
    return out | {"S4/time/cine/minutes": f"{mean['A1024', 'cine4'] / 60:.0f}",
                  "S4/time/scale1024": f"{mean['A1024', 'scale']:.1f}",
                  "S4/time/large/scale": f"{mean['A100000', 'scale']:.0f}",
                  "S4/time/large/uniform": f"{mean['A100000', 'uniform4']:.0f}"}
