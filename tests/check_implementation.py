"""Compute the implementation checks reported in the supplement and save them to results/implementation/checks.json.

    python tests/check_implementation.py

Prints and saves the largest discrepancy of the proposal, thinned-design and directed inclusion probabilities from
exact enumeration, the Pearson statistic of the proposal draw frequencies, the largest |z| of the Monte Carlo node
identity and the largest finite-difference gradient error. paper/implementation.py turns them into macros.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from test_implementation import (directed_discrepancies, draw_frequency, gradient_errors, node_z,  # noqa: E402
                                 proposal_and_thinning_discrepancies)


def main():
    pearson, df = draw_frequency()
    gradients = gradient_errors()
    result = dict(
        enumeration_max_discrepancy=max(proposal_and_thinning_discrepancies() + directed_discrepancies()),
        pearson_statistic=pearson, pearson_df=df, node_max_abs_z=node_z(),
        gradient_max_error=max(gradients.values()),
        gradient_max_error_by_score={str(k): v for k, v in gradients.items()})
    out = ROOT / "results" / "implementation" / "checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
