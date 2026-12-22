"""Running on a large model domain and verifying on a smaller region of it."""

import json

import numpy as np
import pytest
import xarray as xr
from conftest import NX, NY
from solarsteps_screening.data import (
    bbox_inside,
    ratio_cache_dir,
    read_ratio,
    region_slices,
)
from solarsteps_screening.evaluate import Evaluator
from solarsteps_screening.scoring import crps_per_lead, nan_fraction
from solarsteps_screening.sequences import Manifest, build_manifest
from solarsteps_screening.space import ModelParams
from solarsteps_screening.synthetic import write_synthetic_dataset

# The synthetic grid: 40 x 56 pixels, latitude 62 -> 50 (descending), longitude 4 -> 18.
GRID = {"ny": NY, "nx": NX, "lat0": 62.0, "lat1": 50.0, "lon0": 4.0, "lon1": 18.0}
SOUTH_EAST = "6,50,16,57"  # excludes the northern 10 rows (latitude above 59.2)
PARAMS = ModelParams(1, "local-SSFT", 11, 11, 4)


def quiet(message):
    return None


def blank_north(root, rows=10):
    """Make the northern rows of every file missing, as where the sun is too low."""
    for path in sorted(root.glob("*.nc")):
        with xr.open_dataset(path) as source:
            ds = source.load()
        for name in ("sds", "sds_cs"):
            ds[name][..., :rows, :] = np.nan
        ds.to_netcdf(path)


class TestRegion:
    def test_the_region_is_the_rectangle_of_the_box(self):
        rows, cols = region_slices(GRID, SOUTH_EAST)

        lat = np.linspace(62, 50, NY)[rows]
        lon = np.linspace(4, 18, NX)[cols]
        assert lat.min() >= 50 and lat.max() <= 57
        assert lon.min() >= 6 and lon.max() <= 16
        # The pixels just outside are not part of it.
        assert rows.start == 0 or np.linspace(62, 50, NY)[rows.start - 1] > 57
        assert rows.stop == NY or np.linspace(62, 50, NY)[rows.stop] < 50

    def test_it_works_for_either_orientation_of_the_axes(self):
        flipped = {**GRID, "lat0": 50.0, "lat1": 62.0}

        rows, _ = region_slices(flipped, SOUTH_EAST)

        lat = np.linspace(50, 62, NY)[rows]
        assert lat.min() >= 50 and lat.max() <= 57

    def test_a_box_outside_the_grid_is_rejected(self):
        with pytest.raises(ValueError, match="fewer than two pixels"):
            region_slices(GRID, "30,10,31,11")

    def test_a_box_inside_another(self):
        assert bbox_inside(SOUTH_EAST, "4,50,18,62")
        assert not bbox_inside("2,50,16,57", "4,50,18,62")
        assert not bbox_inside("6,50,16,70", "4,50,18,62")


class TestCacheDirectory:
    def test_another_crop_never_reuses_cached_maps(self, make_campaign, tmp_path):
        a = make_campaign().data
        b = make_campaign().data
        b.bbox = "4,50,18,60"

        assert ratio_cache_dir(tmp_path, a) != ratio_cache_dir(tmp_path, b)

    def test_the_verification_box_does_not_invalidate_the_maps(
        self, make_campaign, tmp_path
    ):
        # The maps cover the model domain; the region is applied afterwards.
        a = make_campaign().data
        b = make_campaign(verification_bbox=SOUTH_EAST).data

        assert ratio_cache_dir(tmp_path, a) == ratio_cache_dir(tmp_path, b)

    def test_moving_the_archive_keeps_the_cache(self, make_campaign, tmp_path):
        a = make_campaign().data
        b = make_campaign().data
        b.root = "/somewhere/else"

        assert ratio_cache_dir(tmp_path, a) == ratio_cache_dir(tmp_path, b)


def test_an_irregular_grid_is_refused(tmp_path, make_campaign):
    path = tmp_path / "irregular.nc"
    lat = np.array([62.0, 61.0, 59.5, 57.0, 53.0])
    lon = np.linspace(4, 18, 6)
    values = np.ones((1, 5, 6), "float32")
    xr.Dataset(
        {"sds": (("time", "y", "x"), values), "sds_cs": (("time", "y", "x"), values)},
        coords={"time": [np.datetime64("2026-06-01T12:00")], "y": lat, "x": lon},
    ).to_netcdf(path)

    with pytest.raises(ValueError, match="regular grid"):
        read_ratio(path, make_campaign().data)


class TestScoring:
    def forecast_and_truth(self):
        rng = np.random.default_rng(0)
        truth = rng.random((3, 8, 10))
        forecast = truth[None] + rng.normal(0, 0.05, (4, 3, 8, 10))
        return forecast, truth

    def test_only_the_region_counts(self):
        forecast, truth = self.forecast_and_truth()
        region = (slice(2, 6), slice(3, 9))
        spoiled = forecast.copy()
        spoiled[..., :2, :] += 5.0  # a terrible forecast outside the region
        spoiled[..., :, :3] -= 5.0

        assert crps_per_lead(spoiled, truth, region) == pytest.approx(
            crps_per_lead(forecast, truth, region)
        )
        assert not np.allclose(
            crps_per_lead(spoiled, truth), crps_per_lead(forecast, truth)
        )

    def test_the_region_gives_the_score_of_the_cropped_maps(self):
        forecast, truth = self.forecast_and_truth()
        region = (slice(1, 5), slice(2, 7))

        cropped = crps_per_lead(forecast[..., 1:5, 2:7], truth[:, 1:5, 2:7])

        assert crps_per_lead(forecast, truth, region) == pytest.approx(cropped)

    def test_missing_values_are_counted_in_the_region_only(self):
        forecast = np.zeros((2, 1, 6, 6))
        forecast[..., :2, :] = np.nan

        assert nan_fraction(forecast) == pytest.approx(1 / 3)
        assert nan_fraction(forecast, (slice(2, 6), slice(0, 6))) == 0.0
        assert nan_fraction(forecast, (slice(0, 2), slice(0, 6))) == 1.0


@pytest.fixture
def gap_archive(tmp_path):
    root = tmp_path / "gap_archive"
    write_synthetic_dataset(
        root, [f"2026-06-{d:02d}" for d in range(11, 17)], ny=NY, nx=NX, step_minutes=10
    )
    blank_north(root)
    return root


class TestSequenceSelection:
    def build(self, make_campaign, root, **kwargs):
        sequences = {"n_tuning": 4, "n_confirmation": 2, "test_days_of_month": None}
        verification = kwargs.pop("verification_bbox", None)
        sequences.update(kwargs)
        campaign = make_campaign(verification_bbox=verification, root=root, **sequences)
        return build_manifest(campaign, log=quiet)

    def test_gaps_outside_the_region_do_not_reject_sequences(
        self, make_campaign, gap_archive
    ):
        manifest = self.build(make_campaign, gap_archive, verification_bbox=SOUTH_EAST)

        assert len(manifest.sets["tuning"]) == 4
        assert not any("too many gaps" in key for key in manifest.rejected)

    def test_the_same_gaps_reject_everything_when_verifying_the_whole_domain(
        self, make_campaign, gap_archive
    ):
        with pytest.raises(RuntimeError, match="No tuning sequence"):
            self.build(make_campaign, gap_archive)

    def test_gaps_inside_the_region_reject_sequences(self, make_campaign, gap_archive):
        with pytest.raises(RuntimeError, match="No tuning sequence"):
            self.build(make_campaign, gap_archive, verification_bbox="6,58,16,62")

    def test_the_domain_limit_can_still_reject_them(self, make_campaign, gap_archive):
        # The blanked rows are a quarter of the model domain.
        with pytest.raises(RuntimeError, match="No tuning sequence"):
            self.build(
                make_campaign,
                gap_archive,
                verification_bbox=SOUTH_EAST,
                max_domain_nan_fraction=0.1,
            )

    def test_a_generous_domain_limit_accepts_them(self, make_campaign, gap_archive):
        manifest = self.build(
            make_campaign,
            gap_archive,
            verification_bbox=SOUTH_EAST,
            max_domain_nan_fraction=0.5,
        )

        assert len(manifest.sets["tuning"]) == 4


class TestManifest:
    def test_the_region_and_model_domain_are_recorded(self, make_campaign):
        manifest = build_manifest(make_campaign(verification_bbox=SOUTH_EAST), log=quiet)
        rows, cols = manifest.region()

        assert (manifest.grid["ny"], manifest.grid["nx"]) == (NY, NX)
        assert manifest.verification_bbox == SOUTH_EAST
        assert (rows.stop - rows.start, cols.stop - cols.start) == (23, 40)
        assert manifest.region_pixels() == 23 * 40

    def test_without_a_box_the_whole_domain_is_verified(self, manifest):
        rows, cols = manifest.region()

        assert (rows, cols) == (slice(0, NY), slice(0, NX))
        assert manifest.region_pixels() == NY * NX

    def test_a_manifest_from_before_the_region_existed_still_loads(
        self, manifest, tmp_path
    ):
        manifest.save(tmp_path / "m.json")
        data = json.loads((tmp_path / "m.json").read_text())
        del data["verification_bbox"]
        (tmp_path / "old.json").write_text(json.dumps(data))

        assert Manifest.load(tmp_path / "old.json").verification_bbox is None

    def test_the_selection_does_not_depend_on_which_pixels_are_scored(
        self, make_campaign
    ):
        a = build_manifest(make_campaign(), log=quiet)
        b = build_manifest(make_campaign(verification_bbox=SOUTH_EAST), log=quiet)

        # Same archive, no gaps: the same sequences are drawn. Only the sun elevation
        # moves with the centre of the region, which the synthetic data do not reach.
        assert a.sets == b.sets


class TestEvaluator:
    def test_the_region_is_part_of_the_cache_key(self, make_campaign, campaign, manifest):
        with_region = build_manifest(
            make_campaign(verification_bbox=SOUTH_EAST), log=quiet
        )

        a = Evaluator(campaign, manifest).key(PARAMS, "tuning", 3, 0)
        b = Evaluator(campaign, with_region).key(PARAMS, "tuning", 3, 0)

        assert a != b

    def test_scores_differ_between_the_region_and_the_whole_domain(self, make_campaign):
        whole = make_campaign()
        part = make_campaign(verification_bbox=SOUTH_EAST)
        part.workdir = whole.workdir  # share the cache, as a real rerun would

        with Evaluator(whole, build_manifest(whole, log=quiet)) as evaluator:
            all_pixels = evaluator.evaluate(PARAMS, "tuning")
        with Evaluator(part, build_manifest(part, log=quiet)) as evaluator:
            some_pixels = evaluator.evaluate(PARAMS, "tuning")

        assert all_pixels.ok and some_pixels.ok
        assert all_pixels.key != some_pixels.key
        assert all_pixels.loss != some_pixels.loss

    def test_a_region_score_equals_scoring_the_forecast_on_that_region(
        self, make_campaign
    ):
        from solarsteps_screening.data import RatioCache
        from solarsteps_screening.model import run_forecast

        campaign = make_campaign(verification_bbox=SOUTH_EAST)
        manifest = build_manifest(campaign, log=quiet)
        with Evaluator(campaign, manifest) as evaluator:
            result = evaluator.evaluate(PARAMS, "tuning")

        cache = RatioCache(evaluator.cache_dir)
        stamps = manifest.stamps(manifest.starts("tuning")[0])
        maps = np.stack([cache.load(s) for s in stamps])
        forecast = run_forecast(
            maps[:4],
            PARAMS,
            manifest.n_output,
            campaign.evaluation.ensemble_members,
            input_noise=campaign.evaluation.input_noise,
        )
        expected = crps_per_lead(forecast, maps[4:], manifest.region())

        assert result.crps[0] == pytest.approx(expected)
