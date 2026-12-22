from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import xarray as xr
from solarsteps_screening.config import DataConfig
from solarsteps_screening.data import (
    RatioCache,
    fill_nan_nearest,
    format_to_regex,
    index_files,
    infer_step_minutes,
    parse_bbox,
    read_ratio,
)

FORMAT = "NetCDF4_sds_%Y-%m-%dT%H_%M_%SZ.nc"
DATA = DataConfig(root=".", filename_format=FORMAT, bbox="6,52,12,58")


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def write_file(path, sds, cs, lat, lon):
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(
        {
            "sds": (("time", "y", "x"), sds[None]),
            "sds_cs": (("time", "y", "x"), cs[None]),
        },
        coords={"time": [np.datetime64("2026-06-01T12:00")], "y": lat, "x": lon},
    ).to_netcdf(path)


class TestIndexing:
    def test_files_are_found_by_their_timestamp(self, tmp_path):
        for name in ("2026-06-01T12_00_00Z", "2026-06-01T12_10_00Z"):
            (tmp_path / f"NetCDF4_sds_{name}.nc").touch()
        (tmp_path / "NetCDF4_sds_2026-06-01T12_20_00Z_MSG.nc").touch()  # other pattern
        (tmp_path / "notes.txt").touch()

        found = index_files(tmp_path, FORMAT)

        assert list(found) == [utc(2026, 6, 1, 12, 0), utc(2026, 6, 1, 12, 10)]

    def test_subdirectories_in_the_format_are_supported(self, tmp_path):
        nested = tmp_path / "2026" / "06"
        nested.mkdir(parents=True)
        (nested / "sds_20260601_1230.nc").touch()

        found = index_files(tmp_path, "%Y/%m/sds_%Y%m%d_%H%M.nc")

        assert list(found) == [utc(2026, 6, 1, 12, 30)]

    def test_literal_characters_in_the_format_are_not_regex(self):
        pattern = format_to_regex("a.b_%Y.nc")

        assert pattern.fullmatch("a.b_2026.nc")
        assert not pattern.fullmatch("aXb_2026.nc")

    @pytest.mark.parametrize(
        "gaps, expected", [([10, 10, 10, 20], 10), ([15, 15, 30, 15], 15)]
    )
    def test_the_step_is_the_most_common_gap(self, gaps, expected):
        minutes = np.cumsum([0, *gaps])
        stamps = [utc(2026, 6, 1) + timedelta(minutes=int(m)) for m in minutes]

        assert infer_step_minutes(stamps) == expected

    def test_a_single_file_cannot_give_a_step(self):
        with pytest.raises(ValueError):
            infer_step_minutes([utc(2026, 6, 1)])


class TestBbox:
    def test_parsing(self):
        assert parse_bbox("4,50,18,62") == (4.0, 50.0, 18.0, 62.0)

    @pytest.mark.parametrize("bad", ["4,50,18", "18,50,4,62", "4,62,18,50"])
    def test_invalid_boxes_are_rejected(self, bad):
        with pytest.raises(ValueError):
            parse_bbox(bad)


class TestReadRatio:
    lat = np.linspace(60, 50, 21)  # descending, as in the real files
    lon = np.linspace(0, 20, 41)

    def test_the_ratio_is_cropped_to_the_box(self, tmp_path):
        shape = (len(self.lat), len(self.lon))
        write_file(
            tmp_path / "a.nc",
            np.full(shape, 400.0, "f4"),
            np.full(shape, 800.0, "f4"),
            self.lat,
            self.lon,
        )

        ratio, meta = read_ratio(tmp_path / "a.nc", DATA)

        assert np.allclose(ratio, 0.5)
        assert meta["lat0"] > meta["lat1"]
        assert 6 <= meta["lon0"] < meta["lon1"] <= 12
        assert 52 <= meta["lat1"] < meta["lat0"] <= 58
        assert ratio.shape == (meta["ny"], meta["nx"])

    def test_night_pixels_are_missing(self, tmp_path):
        shape = (len(self.lat), len(self.lon))
        cs = np.full(shape, 800.0, "f4")
        cs[:, :20] = 0.0  # no sun in the western part
        write_file(tmp_path / "a.nc", np.full(shape, 400.0, "f4"), cs, self.lat, self.lon)

        ratio, meta = read_ratio(tmp_path / "a.nc", DATA)

        assert 0 < meta["nan_fraction"] < 1
        assert np.isnan(ratio[:, 0]).all() and np.isfinite(ratio[:, -1]).all()

    def test_a_box_outside_the_data_is_reported(self, tmp_path):
        shape = (len(self.lat), len(self.lon))
        write_file(
            tmp_path / "a.nc",
            np.ones(shape, "f4"),
            np.ones(shape, "f4"),
            self.lat,
            self.lon,
        )

        with pytest.raises(ValueError, match="does not overlap"):
            read_ratio(tmp_path / "a.nc", DataConfig(".", FORMAT, "100,10,110,20"))


class TestCacheAndFill:
    def test_round_trip(self, tmp_path):
        cache = RatioCache(tmp_path)
        stamp = utc(2026, 6, 1, 12)
        assert not cache.has(stamp)

        cache.store(stamp, np.ones((3, 4), "f4"), {"ny": 3})

        assert cache.has(stamp)
        assert cache.load(stamp).shape == (3, 4)
        assert cache.meta(stamp) == {"ny": 3}

    def test_missing_pixels_take_the_nearest_value(self):
        field = np.array([[1.0, np.nan, 3.0], [np.nan, np.nan, np.nan]])

        filled = fill_nan_nearest(field)

        assert not np.isnan(filled).any()
        assert filled[0, 0] == 1.0 and filled[0, 2] == 3.0
        assert filled[1, 0] == 1.0

    def test_a_field_without_gaps_is_returned_unchanged(self):
        field = np.arange(6.0).reshape(2, 3)

        assert fill_nan_nearest(field) is field

    def test_an_empty_field_cannot_be_filled(self):
        with pytest.raises(ValueError):
            fill_nan_nearest(np.full((2, 2), np.nan))
