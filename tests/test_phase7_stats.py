import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC_DIR = os.path.join(REPO_ROOT, "src")
for path in (REPO_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from gaitkd.stats import bootstrap_ci, paired_t_test


def test_bootstrap_ci_toy():
    diffs = [1.0, 2.0, 3.0, 4.0]
    mean, low, high = bootstrap_ci(diffs, n_bootstrap=1000, ci=0.95, seed=0)
    assert low <= mean <= high


def test_paired_t_test_runs():
    diffs = [0.1, 0.2, -0.1, 0.05]
    p = paired_t_test(diffs)
    assert 0.0 <= p <= 1.0
