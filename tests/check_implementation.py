"""Compute the checks of the implementation and save them to results/implementation/checks.json.

    python tests/check_implementation.py

Prints and saves the largest discrepancy of the proposal, thinned-design and directed inclusion probabilities from
exact enumeration, the Pearson statistic of the proposal draw frequencies, the largest |z| of the Monte Carlo node
identity, the largest finite-difference gradient error and the errors of the two expansions with factors of any sign.
paper/statements.py compares the last errors with Supplement A.3.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from test_expansions import errors  # noqa: E402
from test_implementation import (directed_discrepancies, draw_frequency, gradient_errors, node_z,  # noqa: E402
                                 proposal_and_thinning_discrepancies)


def main():
    pearson, df = draw_frequency()
    gradients = gradient_errors()
    result = dict(
        enumeration_max_discrepancy=max(proposal_and_thinning_discrepancies() + directed_discrepancies()),
        pearson_statistic=pearson, pearson_df=df, node_max_abs_z=node_z(),
        gradient_max_error=max(gradients.values()),
        gradient_max_error_by_score={str(k): v for k, v in gradients.items()},
        expansions={k: int(v) if k == "tensor_terms" else float(v) for k, v in errors().items()})
    out = ROOT / "results" / "implementation" / "checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
