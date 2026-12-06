import pytest

from flowtrace.config import SimConfig
from flowtrace.sim import simulate

SMALL = SimConfig(seed=7, n_customers=900, n_days=126, schemes_per_1k_customers=40.0)


@pytest.fixture(scope="session")
def bank():
    return simulate(SMALL)
