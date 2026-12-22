"""Synthetic satellite-like data in the input format, for tests and a quick demonstration.

Clouds are a smooth random field that is advected and slowly evolves, so the
forecast has genuine signal to find. It says nothing about real tuning results.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import ndimage


def _cloud_field(rng: np.random.Generator, ny: int, nx: int) -> np.ndarray:
    field = ndimage.gaussian_filter(
        rng.standard_normal((ny, nx)), sigma=(ny / 14, ny / 14), mode="wrap"
    )
    field = (field - field.mean()) / field.std()
    return field


def write_synthetic_dataset(
    root: str | Path,
    days: list[str],
    ny: int = 48,
    nx: int = 64,
    step_minutes: int = 10,
    first_hour: int = 8,
    last_hour: int = 15,
    lat_range: tuple[float, float] = (62.0, 50.0),
    lon_range: tuple[float, float] = (4.0, 18.0),
    seed: int = 0,
) -> list[Path]:
    """Write one NetCDF file per scan (variables sds, sds_cs; coordinates x, y)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lat = np.linspace(lat_range[0], lat_range[1], ny)
    lon = np.linspace(lon_range[0], lon_range[1], nx)
    written: list[Path] = []
    for day_number, day in enumerate(days):
        rng = np.random.default_rng(seed + day_number)
        base, drift = _cloud_field(rng, ny, nx), _cloud_field(rng, ny, nx)
        velocity = rng.uniform(-1.2, 1.2, 2)
        steps = (last_hour - first_hour) * 60 // step_minutes + 1
        start = datetime.fromisoformat(day).replace(hour=first_hour, tzinfo=timezone.utc)
        for k in range(steps):
            stamp = start + timedelta(minutes=step_minutes * k)
            moved = ndimage.shift(base, velocity * k, order=1, mode="wrap")
            evolving = moved + 0.04 * k * ndimage.shift(
                drift, velocity * k, order=1, mode="wrap"
            )
            ratio = np.clip(0.65 + 0.28 * np.tanh(evolving), 0.05, 1.15)
            hour = stamp.hour + stamp.minute / 60
            clear_sky = max(0.0, 900.0 * np.sin(np.pi * (hour - 4.0) / 16.0))
            ds = xr.Dataset(
                {
                    "sds": (
                        ("time", "y", "x"),
                        (ratio * clear_sky)[None].astype("float32"),
                    ),
                    "sds_cs": (
                        ("time", "y", "x"),
                        np.full((1, ny, nx), clear_sky, "float32"),
                    ),
                },
                coords={
                    "time": [np.datetime64(stamp.replace(tzinfo=None))],
                    "y": lat,
                    "x": lon,
                },
            )
            path = root / f"NetCDF4_sds_{stamp:%Y-%m-%dT%H_%M_%SZ}.nc"
            ds.to_netcdf(path)
            written.append(path)
    return written
