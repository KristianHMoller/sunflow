"""Finding the input files, reading them and caching the clear-sky index maps."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .config import DataConfig

_TOKEN_PATTERNS = {
    "%Y": r"\d{4}",
    "%m": r"\d{2}",
    "%d": r"\d{2}",
    "%H": r"\d{2}",
    "%M": r"\d{2}",
    "%S": r"\d{2}",
}
_TOKEN = re.compile("|".join(re.escape(t) for t in _TOKEN_PATTERNS))


def compile_format(filename_format: str) -> tuple[re.Pattern, list[str]]:
    """Regex for paths made by a strftime-style format, and its tokens in order."""
    parts, tokens, position = [], [], 0
    for match in _TOKEN.finditer(filename_format):
        start = match.start()
        parts.append(re.escape(filename_format[position:start]))
        parts.append(f"({_TOKEN_PATTERNS[match.group()]})")
        tokens.append(match.group())
        position = match.end()
    parts.append(re.escape(filename_format[position:]))
    return re.compile("".join(parts)), tokens


def format_to_regex(filename_format: str) -> re.Pattern:
    return compile_format(filename_format)[0]


def _timestamp(tokens: list[str], values: tuple[str, ...]) -> datetime | None:
    """Datetime from the matched pieces; repeated tokens must agree."""
    found: dict[str, int] = {}
    for token, value in zip(tokens, values):
        if found.setdefault(token, int(value)) != int(value):
            return None
    try:
        return datetime(
            found.get("%Y", 1970),
            found.get("%m", 1),
            found.get("%d", 1),
            found.get("%H", 0),
            found.get("%M", 0),
            found.get("%S", 0),
            tzinfo=timezone.utc,
        )
    except ValueError:
        return None


def index_files(root: str | Path, filename_format: str) -> dict[datetime, Path]:
    """Map timestamp (UTC) to file for every file under root matching the format."""
    pattern, tokens = compile_format(filename_format)
    found: dict[datetime, Path] = {}
    root = Path(root)
    for directory, _, files in os.walk(root):
        for name in files:
            path = Path(directory) / name
            match = pattern.fullmatch(path.relative_to(root).as_posix())
            if not match:
                continue
            stamp = _timestamp(tokens, match.groups())
            if stamp is not None:
                found[stamp] = path
    return dict(sorted(found.items()))


def infer_step_minutes(timestamps: list[datetime]) -> int:
    """Most common spacing between consecutive timestamps."""
    if len(timestamps) < 2:
        raise ValueError("Need at least two files to infer the time step")
    gaps = np.diff([t.timestamp() for t in timestamps]) / 60
    values, counts = np.unique(np.round(gaps).astype(int), return_counts=True)
    return int(values[np.argmax(counts)])


def parse_bbox(bbox: str) -> tuple[float, float, float, float]:
    lon_min, lat_min, lon_max, lat_max = (float(v) for v in bbox.split(","))
    if not (lon_min < lon_max and lat_min < lat_max):
        raise ValueError(f"Invalid bbox {bbox!r}; use lon_min,lat_min,lon_max,lat_max")
    return lon_min, lat_min, lon_max, lat_max


def bbox_inside(inner: str, outer: str) -> bool:
    i_lon0, i_lat0, i_lon1, i_lat1 = parse_bbox(inner)
    o_lon0, o_lat0, o_lon1, o_lat1 = parse_bbox(outer)
    return o_lon0 <= i_lon0 and i_lon1 <= o_lon1 and o_lat0 <= i_lat0 and i_lat1 <= o_lat1


def region_slices(grid: dict, bbox: str) -> tuple[slice, slice]:
    """Rows and columns of the grid whose pixel centres lie inside the bbox.

    `grid` holds ny, nx, lat0, lat1, lon0, lon1 as recorded for the cached maps (a
    regular grid, either orientation). The region is a rectangle in the grid.
    """
    lon_min, lat_min, lon_max, lat_max = parse_bbox(bbox)
    lat = np.linspace(grid["lat0"], grid["lat1"], grid["ny"])
    lon = np.linspace(grid["lon0"], grid["lon1"], grid["nx"])
    rows = np.where((lat >= lat_min) & (lat <= lat_max))[0]
    cols = np.where((lon >= lon_min) & (lon <= lon_max))[0]
    if rows.size < 2 or cols.size < 2:
        raise ValueError(
            f"The verification bbox {bbox} covers fewer than two pixels of the model "
            f"domain (latitude {grid['lat0']:.2f}..{grid['lat1']:.2f}, longitude "
            f"{grid['lon0']:.2f}..{grid['lon1']:.2f})."
        )
    return slice(int(rows.min()), int(rows.max()) + 1), slice(
        int(cols.min()), int(cols.max()) + 1
    )


def ratio_cache_dir(work: Path, data: DataConfig) -> Path:
    """Directory of the cached maps. It depends on everything that decides their content,
    so a changed bbox or variable name never reuses maps cropped another way."""
    settings = [data.bbox, data.sds_var, data.sds_cs_var, data.lon_coord, data.lat_coord]
    digest = hashlib.sha1(json.dumps(settings).encode()).hexdigest()[:8]
    return Path(work) / "cache" / f"ratio_{digest}"


def stamp_name(stamp: datetime) -> str:
    return stamp.strftime("%Y%m%dT%H%M")


def read_ratio(path: Path, data: DataConfig) -> tuple[np.ndarray, dict]:
    """Read one file, crop it to the bbox and return SDS / SDS_CS and grid metadata.

    The ratio is NaN where the clear-sky value is not positive (night) or either field
    is missing. Missing values are kept as NaN; the caller decides how to treat them.
    """
    import xarray as xr

    lon_min, lat_min, lon_max, lat_max = parse_bbox(data.bbox)
    with xr.open_dataset(path) as ds:
        lon = ds[data.lon_coord].values
        lat = ds[data.lat_coord].values
        lon_idx = np.where((lon >= lon_min) & (lon <= lon_max))[0]
        lat_idx = np.where((lat >= lat_min) & (lat <= lat_max))[0]
        if lon_idx.size < 2 or lat_idx.size < 2:
            raise ValueError(f"{path.name}: bbox {data.bbox} does not overlap the data")
        window = {
            data.lat_coord: slice(lat_idx.min(), lat_idx.max() + 1),
            data.lon_coord: slice(lon_idx.min(), lon_idx.max() + 1),
        }

        def field(name: str) -> np.ndarray:
            array = ds[name]
            if "time" in array.dims:
                array = array.isel(time=0)
            return array.isel(window).values.astype(np.float64)

        sds, sds_cs = field(data.sds_var), field(data.sds_cs_var)
        lat_sel = lat[window[data.lat_coord]]
        lon_sel = lon[window[data.lon_coord]]

    for name, axis in (("latitude", lat_sel), ("longitude", lon_sel)):
        steps = np.diff(axis)
        if not np.allclose(steps, steps[0], rtol=1e-3, atol=0):
            # The verification region is rebuilt from the edges of the grid.
            raise ValueError(f"{path.name}: {name} is not on a regular grid")

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sds_cs > 0, sds / sds_cs, np.nan)
    ratio[~np.isfinite(ratio)] = np.nan
    meta = {
        "ny": int(ratio.shape[0]),
        "nx": int(ratio.shape[1]),
        "lat0": float(lat_sel[0]),
        "lat1": float(lat_sel[-1]),
        "lon0": float(lon_sel[0]),
        "lon1": float(lon_sel[-1]),
        "nan_fraction": float(np.isnan(ratio).mean()),
    }
    return ratio.astype(np.float32), meta


def grid_signature(meta: dict) -> tuple:
    return (
        meta["ny"],
        meta["nx"],
        round(meta["lat0"], 3),
        round(meta["lat1"], 3),
        round(meta["lon0"], 3),
        round(meta["lon1"], 3),
    )


class RatioCache:
    """Clear-sky index maps cropped to the study domain, one .npy file per scan."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _paths(self, stamp: datetime) -> tuple[Path, Path]:
        base = self.directory / stamp_name(stamp)
        return base.with_suffix(".npy"), base.with_suffix(".json")

    def has(self, stamp: datetime) -> bool:
        return all(p.exists() for p in self._paths(stamp))

    def store(self, stamp: datetime, ratio: np.ndarray, meta: dict) -> None:
        array_path, meta_path = self._paths(stamp)
        temporary = array_path.with_suffix(".tmp.npy")
        np.save(temporary, ratio)
        os.replace(temporary, array_path)
        meta_path.write_text(json.dumps(meta))

    def load(self, stamp: datetime, mmap: bool = False) -> np.ndarray:
        """The map; with mmap only the parts that are indexed are read from disk."""
        return np.load(self._paths(stamp)[0], mmap_mode="r" if mmap else None)

    def meta(self, stamp: datetime) -> dict:
        return json.loads(self._paths(stamp)[1].read_text())


def sequence_stamps(start: datetime, count: int, step_minutes: int) -> list[datetime]:
    return [start + timedelta(minutes=step_minutes * i) for i in range(count)]


def fill_nan_nearest(field: np.ndarray) -> np.ndarray:
    """Replace NaN by the nearest valid value (the paper interpolates missing pixels)."""
    mask = np.isnan(field)
    if not mask.any():
        return field
    if mask.all():
        raise ValueError("Cannot fill a field without valid values")
    from scipy import ndimage

    nearest = ndimage.distance_transform_edt(
        mask, return_distances=False, return_indices=True
    )
    return field[tuple(nearest)]
