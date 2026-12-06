import warnings

import pytest

from flowtrace.config import MonitorConfig, SimConfig
from flowtrace.pipeline import Study
from flowtrace.sim import simulate

SMALL = SimConfig(seed=7, n_customers=900, n_days=126, schemes_per_1k_customers=40.0)
SMALL_MONITOR = MonitorConfig(burn_in_weeks=5, train_weeks=(5, 12), valid_weeks=(12, 15), test_weeks=(15, 18),
                              alerts_per_week=10)


@pytest.fixture(scope="session")
def bank():
    return simulate(SMALL)


@pytest.fixture(scope="session")
def study(bank):
    warnings.filterwarnings("ignore", category=UserWarning)
    return Study.prepare(bank, SMALL_MONITOR)
