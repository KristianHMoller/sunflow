"""Choosing the sequences (input maps plus the maps to verify against).

Following the paper: a test set from fixed days of each month, and tuning
sequences drawn at random from the other days. Added here: a confirmation set,
drawn from days disjoint from the tuning days, to catch optimisation noise.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from .config import CampaignConfig, DataConfig, SequenceConfig
from .data import (
    RatioCache,
    grid_signature,
    index_files,
    infer_step_minutes,
    parse_bbox,
    ratio_cache_dir,
    read_ratio,
    region_slices,
    sequence_stamps,
)
from .resources import available_cpus
from .space import GridInfo, pixel_size_km

SET_NAMES = ("tuning", "confirmation", "test")


def sun_elevation(stamps: list[datetime], lat: float, lon: float) -> np.ndarray:
    import pandas as pd
    import pvlib

    positions = pvlib.solarposition.get_solarposition(pd.DatetimeIndex(stamps), lat, lon)
    return positions["elevation"].to_numpy()


def candidate_starts(
    stamps: list[datetime],
    step_minutes: int,
    length: int,
    min_elevation: float,
    centre: tuple[float, float],
) -> list[datetime]:
    """Start times from which `length` consecutive scans exist, all in daylight."""
    present = set(stamps)
    step = timedelta(minutes=step_minutes)
    complete = [
        s for s in stamps if all(s + k * step in present for k in range(1, length))
    ]
    needed = sorted({s + k * step for s in complete for k in range(length)})
    elevation = dict(zip(needed, sun_elevation(needed, *centre)))
    return [
        s
        for s in complete
        if all(elevation[s + k * step] >= min_elevation for k in range(length))
    ]


def split_days(
    days: list[date],
    test_range: tuple[int, int] | None,
    rng: np.random.Generator,
) -> dict[str, set[date]]:
    """Test days by day of month; the other days shuffled into tuning and confirmation."""
    low, high = test_range if test_range else (0, -1)
    test = {d for d in days if low <= d.day <= high}
    rest = sorted(set(days) - test)
    order = rng.permutation(len(rest))
    half = math.ceil(len(rest) / 2)
    return {
        "test": test,
        "tuning": {rest[i] for i in order[:half]},
        "confirmation": {rest[i] for i in order[half:]},
    }


def _prepare_one(args: tuple[Path, datetime, DataConfig, str]) -> tuple[str, str | None]:
    path, stamp, data, cache_dir = args
    try:
        ratio, meta = read_ratio(path, data)
        RatioCache(cache_dir).store(stamp, ratio, meta)
        return stamp.isoformat(), None
    except Exception as error:  # a corrupt file must not stop the whole build
        return stamp.isoformat(), f"{type(error).__name__}: {error}"


def prepare_stamps(
    files: dict[datetime, Path],
    stamps: list[datetime],
    campaign: CampaignConfig,
    cache: RatioCache,
) -> dict[str, str]:
    """Cache the maps of the given scans. Returns {timestamp: error} for failures."""
    todo = [s for s in stamps if not cache.has(s)]
    if not todo:
        return {}
    tasks = [(files[s], s, campaign.data, str(cache.directory)) for s in todo]
    workers = campaign.evaluation.workers or available_cpus()
    if workers == 1 or len(tasks) == 1:
        results = [_prepare_one(t) for t in tasks]
    else:
        with mp.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
            results = pool.map(_prepare_one, tasks, chunksize=1)
    return {stamp: error for stamp, error in results if error}


def resolve_n_output(seq: SequenceConfig, step_minutes: int) -> int:
    """Number of lead times: from horizon_minutes and the step, else n_output, else 16."""
    if seq.horizon_minutes is not None:
        if seq.horizon_minutes % step_minutes:
            raise ValueError(
                f"horizon_minutes ({seq.horizon_minutes}) must be a multiple of the "
                f"time step ({step_minutes} min)"
            )
        return seq.horizon_minutes // step_minutes
    return seq.n_output if seq.n_output is not None else 16


@dataclass
class Manifest:
    step_minutes: int
    n_input: int
    n_output: int
    grid: dict
    sets: dict[str, list[str]]  # set name -> ISO start times
    rejected: dict[str, int]
    verification_bbox: str | None = None  # None: the whole model domain

    @property
    def length(self) -> int:
        return self.n_input + self.n_output

    def region(self) -> tuple[slice, slice]:
        """Rows and columns of the model grid the forecasts are verified on."""
        if self.verification_bbox is None:
            return slice(0, self.grid["ny"]), slice(0, self.grid["nx"])
        return region_slices(self.grid, self.verification_bbox)

    def region_pixels(self) -> int:
        rows, cols = self.region()
        return (rows.stop - rows.start) * (cols.stop - cols.start)

    def starts(self, name: str) -> list[datetime]:
        return [datetime.fromisoformat(s) for s in self.sets[name]]

    def stamps(self, start: datetime) -> list[datetime]:
        return sequence_stamps(start, self.length, self.step_minutes)

    def set_hash(self, name: str) -> str:
        return hashlib.sha1(json.dumps(self.sets[name]).encode()).hexdigest()[:12]

    def grid_info(self) -> GridInfo:
        g = self.grid
        return GridInfo(
            ny=g["ny"],
            nx=g["nx"],
            pixel_km=pixel_size_km(
                g["ny"], g["nx"], g["lat0"], g["lat1"], g["lon0"], g["lon1"]
            ),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=1))

    @classmethod
    def load(cls, path: Path) -> Manifest:
        return cls(**json.loads(path.read_text()))


def build_manifest(
    campaign: CampaignConfig, log: Callable[[str], None] = print
) -> Manifest:
    """Select sequences, cache the maps they need and write the manifest."""
    cfg, seq = campaign.data, campaign.sequences
    files = index_files(cfg.root, cfg.filename_format)
    if not files:
        raise FileNotFoundError(
            f"No files under {cfg.root} match {cfg.filename_format!r}"
        )
    stamps = list(files)
    step = cfg.step_minutes or infer_step_minutes(stamps)
    n_output = resolve_n_output(seq, step)
    length = seq.n_input + n_output
    lon_min, lat_min, lon_max, lat_max = parse_bbox(cfg.verification_bbox or cfg.bbox)
    centre = ((lat_min + lat_max) / 2, (lon_min + lon_max) / 2)

    log(
        f"{len(files)} files, {stamps[0]:%Y-%m-%d} to {stamps[-1]:%Y-%m-%d}, "
        f"step {step} min"
    )
    candidates = candidate_starts(stamps, step, length, seq.min_sun_elevation_deg, centre)
    log(f"{len(candidates)} candidate sequences of {length} scans in daylight")

    rng = np.random.default_rng(seq.seed)
    days = split_days(sorted({c.date() for c in candidates}), seq.test_days_of_month, rng)
    wanted = {
        "tuning": (seq.n_tuning, seq.min_gap_steps),
        "confirmation": (seq.n_confirmation, seq.min_gap_steps),
        "test": (seq.n_test, seq.test_stride_steps),
    }
    cache = RatioCache(ratio_cache_dir(campaign.work, cfg))
    reference: tuple | None = None
    reference_meta: dict | None = None
    region: tuple[slice, slice] | None = None
    sets: dict[str, list[str]] = {}
    rejected: dict[str, int] = {}
    read_errors: dict[str, str] = {}
    t0 = datetime(2000, 1, 1, tzinfo=timezone.utc)

    def region_nan_fraction(stamp: datetime, meta: dict) -> float:
        if region is None:
            return meta["nan_fraction"]
        return float(np.isnan(cache.load(stamp, mmap=True)[region]).mean())

    for name in SET_NAMES:
        count, gap = wanted[name]
        pool = [c for c in candidates if c.date() in days[name]]
        order = [pool[i] for i in rng.permutation(len(pool))]
        accepted: list[datetime] = []
        taken: set[int] = set()
        counts = {
            "unreadable": 0,
            "other grid": 0,
            "too many gaps": 0,
            "too many gaps in the domain": 0,
        }
        position = 0
        while len(accepted) < count and position < len(order):
            batch: list[datetime] = []
            batch_idx: set[int] = set()
            while position < len(order) and len(batch) < max(
                8, 2 * (count - len(accepted))
            ):
                cand = order[position]
                position += 1
                idx = int((cand - t0).total_seconds() // (60 * step))
                if any(
                    (idx + d) in taken or (idx + d) in batch_idx
                    for d in range(-gap + 1, gap)
                ):
                    continue
                batch.append(cand)
                batch_idx.add(idx)
            needed = sorted({s for c in batch for s in sequence_stamps(c, length, step)})
            failures = prepare_stamps(files, needed, campaign, cache)
            read_errors.update(failures)
            for cand in batch:
                if len(accepted) >= count:
                    break
                members = sequence_stamps(cand, length, step)
                if any(m.isoformat() in failures for m in members):
                    counts["unreadable"] += 1
                    continue
                metas = [cache.meta(m) for m in members]
                if reference is None:
                    reference, reference_meta = grid_signature(metas[0]), metas[0]
                    if cfg.verification_bbox:
                        region = region_slices(reference_meta, cfg.verification_bbox)
                if any(grid_signature(m) != reference for m in metas):
                    counts["other grid"] += 1
                    continue
                limit = seq.max_domain_nan_fraction
                if limit is not None and any(m["nan_fraction"] > limit for m in metas):
                    counts["too many gaps in the domain"] += 1
                    continue
                if any(
                    region_nan_fraction(s, m) > seq.max_nan_fraction
                    for s, m in zip(members, metas)
                ):
                    counts["too many gaps"] += 1
                    continue
                accepted.append(cand)
                taken.add(int((cand - t0).total_seconds() // (60 * step)))
        sets[name] = [c.isoformat() for c in sorted(accepted)]
        rejected.update({f"{name}: {k}": v for k, v in counts.items() if v})
        reasons = {k: v for k, v in counts.items() if v}
        log(
            f"{name}: {len(accepted)} of {count} sequences from {len(days[name])} days"
            + (f" (rejected {reasons})" if reasons else "")
        )
        if read_errors:
            log(f"  {len(read_errors)} scan(s) could not be read so far, e.g.:")
            for stamp, error in list(read_errors.items())[:3]:
                log(f"    {stamp}: {error[:160]}")

    if reference_meta is None:
        raise RuntimeError("No valid sequence found; check the data and the filters")
    if not sets["tuning"]:
        raise RuntimeError(
            f"No tuning sequence passed the filters (rejected: {rejected}). Check the "
            "verification region, min_sun_elevation_deg, max_nan_fraction and "
            "max_domain_nan_fraction."
        )
    manifest = Manifest(
        step_minutes=step,
        n_input=seq.n_input,
        n_output=n_output,
        grid={k: reference_meta[k] for k in ("ny", "nx", "lat0", "lat1", "lon0", "lon1")},
        sets=sets,
        rejected=rejected,
        verification_bbox=cfg.verification_bbox,
    )
    manifest.save(campaign.work / "manifest.json")
    info = manifest.grid_info()
    log(f"model domain {info.ny} x {info.nx} pixels, pixel {info.pixel_km:.2f} km")
    if region is not None:
        rows, cols = region
        log(
            f"verification region {cfg.verification_bbox}: "
            f"{rows.stop - rows.start} x {cols.stop - cols.start} pixels"
        )
    log("manifest saved")
    return manifest
