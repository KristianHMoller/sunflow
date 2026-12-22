from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from solarsteps_screening.data import index_files
from solarsteps_screening.sequences import (
    Manifest,
    build_manifest,
    candidate_starts,
    split_days,
    sun_elevation,
)

CENTRE = (56.0, 11.0)


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def run(start, count, step=10):
    return [start + timedelta(minutes=step * i) for i in range(count)]


class TestCandidates:
    def test_only_complete_daylight_runs_are_candidates(self):
        stamps = run(utc(2026, 6, 1, 8), 10)

        starts = candidate_starts(stamps, 10, 4, 10.0, CENTRE)

        assert starts == stamps[:7]

    def test_a_gap_breaks_the_sequence(self):
        stamps = run(utc(2026, 6, 1, 8), 6) + run(utc(2026, 6, 1, 9, 30), 6)

        starts = candidate_starts(stamps, 10, 4, 10.0, CENTRE)

        assert (
            utc(2026, 6, 1, 8, 30) not in starts
        )  # would need 08:50..09:10 which is missing
        assert utc(2026, 6, 1, 8, 0) in starts

    def test_night_scans_are_excluded(self):
        stamps = run(utc(2026, 6, 1, 22), 12)  # sun is below 10 degrees at 56 N

        assert candidate_starts(stamps, 10, 4, 10.0, CENTRE) == []

    def test_sun_elevation_is_higher_at_noon_than_in_the_morning(self):
        morning, noon = sun_elevation([utc(2026, 6, 1, 5), utc(2026, 6, 1, 11)], *CENTRE)

        assert noon > morning > 0


class TestSplitDays:
    def days(self, month=6):
        return [date(2026, month, d) for d in range(1, 29)]

    def test_test_days_are_fixed_by_day_of_month(self):
        split = split_days(self.days(), (5, 10), np.random.default_rng(0))

        assert {d.day for d in split["test"]} == set(range(5, 11))

    def test_the_other_days_are_divided_without_overlap(self):
        split = split_days(self.days(), (5, 10), np.random.default_rng(0))

        assert not split["tuning"] & split["confirmation"]
        assert not split["test"] & (split["tuning"] | split["confirmation"])
        assert len(split["tuning"] | split["confirmation"] | split["test"]) == 28

    def test_the_split_is_reproducible_and_depends_on_the_seed(self):
        a = split_days(self.days(), (5, 10), np.random.default_rng(0))
        b = split_days(self.days(), (5, 10), np.random.default_rng(0))
        c = split_days(self.days(), (5, 10), np.random.default_rng(1))

        assert a == b and a["tuning"] != c["tuning"]

    def test_no_test_range_means_no_test_days(self):
        split = split_days(self.days(), None, np.random.default_rng(0))

        assert split["test"] == set()


class TestBuildManifest:
    def test_the_sets_have_the_requested_sizes(self, manifest):
        assert {k: len(v) for k, v in manifest.sets.items()} == {
            "tuning": 4,
            "confirmation": 3,
            "test": 3,
        }

    def test_tuning_confirmation_and_test_days_are_disjoint(self, manifest):
        days = {k: {s.date() for s in manifest.starts(k)} for k in manifest.sets}

        assert not days["tuning"] & days["confirmation"]
        assert not days["test"] & (days["tuning"] | days["confirmation"])

    def test_the_test_set_comes_from_the_reserved_days(self, manifest):
        assert all(5 <= s.day <= 10 for s in manifest.starts("test"))
        assert all(not 5 <= s.day <= 10 for s in manifest.starts("tuning"))

    def test_sequences_in_a_set_keep_their_distance(self, manifest, campaign):
        step = timedelta(minutes=manifest.step_minutes)
        gap = campaign.sequences.min_gap_steps
        starts = manifest.starts("tuning")

        for a in starts:
            for b in starts:
                if a != b:
                    assert abs(a - b) >= gap * step

    def test_the_selection_is_reproducible(self, make_campaign, manifest):
        again = build_manifest(make_campaign(), log=lambda m: None)

        assert again.sets == manifest.sets

    def test_a_different_seed_selects_different_sequences(self, make_campaign, manifest):
        other = build_manifest(make_campaign(seed=2), log=lambda m: None)

        assert other.sets["tuning"] != manifest.sets["tuning"]

    def test_the_grid_and_step_are_recorded(self, manifest):
        info = manifest.grid_info()

        assert manifest.step_minutes == 10
        assert (info.ny, info.nx) == (40, 56)
        assert info.pixel_km > 0

    def test_manifest_round_trip(self, manifest, tmp_path):
        manifest.save(tmp_path / "m.json")

        assert Manifest.load(tmp_path / "m.json") == manifest

    def test_the_set_hash_changes_with_the_sequences(self, manifest):
        assert manifest.set_hash("tuning") != manifest.set_hash("confirmation")

    def test_a_set_that_cannot_be_filled_is_shorter(self, make_campaign):
        manifest = build_manifest(
            make_campaign(n_tuning=500, min_gap_steps=1), log=lambda m: None
        )

        assert 0 < len(manifest.sets["tuning"]) < 500

    def test_no_test_days_gives_an_empty_test_set(self, make_campaign):
        manifest = build_manifest(
            make_campaign(test_days_of_month=None), log=lambda m: None
        )

        assert manifest.sets["test"] == []

    def test_scans_on_another_grid_are_rejected(self, make_campaign, archive, tmp_path):
        from solarsteps_screening.synthetic import write_synthetic_dataset

        mixed = tmp_path / "mixed"
        write_synthetic_dataset(mixed, ["2026-06-01"], ny=40, nx=56)
        write_synthetic_dataset(mixed, ["2026-06-02"], ny=30, nx=40)
        campaign = make_campaign(n_tuning=20, n_confirmation=20, min_gap_steps=1)
        campaign.data.root = str(mixed)

        manifest = build_manifest(campaign, log=lambda m: None)

        grids = {(manifest.grid["ny"], manifest.grid["nx"])}
        assert len(grids) == 1
        assert any("other grid" in key for key in manifest.rejected)

    def test_parallel_and_serial_preparation_agree(self, make_campaign, manifest):
        parallel = make_campaign()
        parallel.evaluation.workers = 2

        assert build_manifest(parallel, log=lambda m: None).sets == manifest.sets

    def test_an_empty_archive_is_reported(self, make_campaign, tmp_path):
        campaign = make_campaign()
        campaign.data.root = str(tmp_path / "nothing")
        (tmp_path / "nothing").mkdir()

        with pytest.raises(FileNotFoundError):
            build_manifest(campaign, log=lambda m: None)


class TestHorizon:
    def test_the_horizon_in_minutes_gives_the_number_of_lead_times(self, make_campaign):
        campaign = make_campaign(n_output=None, horizon_minutes=40)

        manifest = build_manifest(campaign, log=lambda m: None)

        assert manifest.n_output == 4  # 40 minutes at the 10 minute step of the archive

    def test_a_horizon_that_is_no_multiple_of_the_step_is_rejected(self, make_campaign):
        campaign = make_campaign(n_output=None, horizon_minutes=45)

        with pytest.raises(ValueError, match="multiple"):
            build_manifest(campaign, log=lambda m: None)

    def test_without_either_setting_the_papers_16_lead_times_are_used(self):
        from solarsteps_screening.config import SequenceConfig
        from solarsteps_screening.sequences import resolve_n_output

        assert resolve_n_output(SequenceConfig(), 15) == 16

    def test_two_hours_is_eight_steps_of_15_minutes_and_twelve_of_10(self):
        from solarsteps_screening.config import SequenceConfig
        from solarsteps_screening.sequences import resolve_n_output

        seq = SequenceConfig(horizon_minutes=120)

        assert (resolve_n_output(seq, 15), resolve_n_output(seq, 10)) == (8, 12)


def test_the_synthetic_archive_is_indexed_completely(archive):
    files = index_files(archive, "NetCDF4_sds_%Y-%m-%dT%H_%M_%SZ.nc")

    assert len(files) == 12 * 43
