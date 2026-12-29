"""Extract the two bounds checks and four local convergence checks in Supplement D."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scale.sampling import CenteringBasis
from experiments.cscn_v2.run import OUT, inner


def summary(full, coauthor, citation):
    for method in ('scale', 'uniform'):
        est, saved = inner.load_inner(full / ('C-' + method))
        coeff = CenteringBasis(len(est.theta)).adjoint(est.theta)
        at_limit = np.abs(coeff) >= 6. - 1.e-9
        assert at_limit.sum() == saved['optimizer']['basis_coefficients_at_bound']
        yield dict(network='C', method=method, degree_at_bound=int(at_limit[:, 0].sum()),
                   position_at_bound=int(at_limit[:, 1:].sum()))
    for kind, folder in [('C', coauthor), ('D', citation)]:
        for seed in (6101, 6102):
            d = json.loads((folder/f'{kind}-{seed}'/'fit.json').read_text())
            assert d['start'] == seed and abs(d['alternative'] - d['loss']) < 1e-5
            yield dict(network=kind, method='Full', start=seed, replayed_pg=d['replayed_pg'])


if __name__ == '__main__':
    result = pd.DataFrame(summary(OUT, OUT/'full-four-400', OUT/'local'))
    result.to_csv(OUT/'fit-checks.csv', index=False)
    print(result)
