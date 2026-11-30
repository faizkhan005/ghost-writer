import os
import sys
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

settings.register_profile("ci", max_examples=200, deadline=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("dev", max_examples=40, deadline=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


@pytest.fixture(scope="session")
def lookup():
    from ghostwriter.lookup import CandidateLookup
    return CandidateLookup(uncertainty=1)


@pytest.fixture(scope="session")
def lm():
    from ghostwriter.lm import WittenBellLM
    return WittenBellLM.from_file(ROOT / "data" / "lm" / "seed_corpus.txt")
