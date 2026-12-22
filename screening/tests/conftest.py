"""Shared fixtures: a small synthetic archive and a campaign over it."""

from unittest import mock

import Models.SolarSTEPS
import numpy as np
import pytest
from solarsteps_screening.config import (
    CampaignConfig,
    DataConfig,
    EvalConfig,
    SequenceConfig,
    StudyConfig,
)
from solarsteps_screening.synthetic import write_synthetic_dataset

NY, NX = 40, 56


class _ZeroedEmptyNumpy:
    """Proxy for numpy whose empty() returns zeros instead of stray memory."""

    def __getattr__(self, name):
        return getattr(np, name)

    def empty(self, *args, **kwargs):
        return np.zeros(*args, **kwargs)


@pytest.fixture(scope="session", autouse=True)
def deterministic_solarsteps_buffers():
    """Work around SolarSTEPS building its window sizes from uninitialised memory
    (`np.empty(n) + np.inf`), which fails when the memory happens to hold NaN.
    Remove once the pinned SolarSTEPS contains the fix (np.full(n, np.inf))."""
    with mock.patch.object(Models.SolarSTEPS, "np", _ZeroedEmptyNumpy()):
        yield


@pytest.fixture(scope="session")
def archive(tmp_path_factory):
    root = tmp_path_factory.mktemp("archive")
    days = [f"2026-06-{d:02d}" for d in range(1, 13)]
    write_synthetic_dataset(root, days, ny=NY, nx=NX, step_minutes=10)
    return root


@pytest.fixture
def make_campaign(archive, tmp_path):
    def _make(verification_bbox=None, root=None, **sequence_overrides) -> CampaignConfig:
        sequences = {
            "n_input": 4,
            "n_output": 4,
            "n_tuning": 4,
            "n_confirmation": 3,
            "n_test": 3,
            "min_gap_steps": 4,
            "test_stride_steps": 8,
            "seed": 1,
        }
        sequences.update(sequence_overrides)
        return CampaignConfig(
            data=DataConfig(
                root=str(root or archive),
                filename_format="NetCDF4_sds_%Y-%m-%dT%H_%M_%SZ.nc",
                bbox="4,50,18,62",
                verification_bbox=verification_bbox,
            ),
            sequences=SequenceConfig(**sequences),
            evaluation=EvalConfig(ensemble_members=3, test_ensemble_members=3, workers=1),
            workdir=str(tmp_path / "work"),
        )

    return _make


@pytest.fixture
def campaign(make_campaign):
    return make_campaign()


@pytest.fixture
def manifest(campaign):
    from solarsteps_screening.sequences import build_manifest

    return build_manifest(campaign, log=lambda message: None)


def make_study(**overrides) -> StudyConfig:
    values = {
        "name": "unit",
        "noise_method": "local-SSFT",
        "algorithm": "random",
        "max_evals": 4,
        "max_stages": 2,
        "space": {
            "ar_order": [1],
            "noise_win_km": [60, 220],
            "noise_std_win_km": [60, 220],
            "scale_ratio": [1.7, 3.3],
        },
    }
    values.update(overrides)
    study = StudyConfig(**values)
    study.validate()
    return study


@pytest.fixture
def study():
    return make_study()
