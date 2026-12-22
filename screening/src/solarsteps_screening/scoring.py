"""Scores of an ensemble forecast against the observed clear-sky index maps."""

from __future__ import annotations

import numpy as np

Region = tuple[slice, slice]


def crps_per_lead(
    forecast: np.ndarray, observed: np.ndarray, region: Region | None = None
) -> np.ndarray:
    """CRPS averaged over the pixels, for every lead time.

    forecast: (members, steps, ny, nx); observed: (steps, ny, nx). Pixels where the
    observation or any member is missing are left out, as in the authors' metrics code.
    With `region` (rows, columns) only those pixels of the model grid are scored.
    """
    import warnings

    import properscoring as ps

    if forecast.shape[1:] != observed.shape:
        raise ValueError(f"shape mismatch: {forecast.shape} vs {observed.shape}")
    if region is not None:
        forecast, observed = (
            forecast[..., region[0], region[1]],
            observed[..., region[0], region[1]],
        )
    scores = np.empty(observed.shape[0])
    for step in range(observed.shape[0]):
        members = np.moveaxis(forecast[:, step].astype(np.float64), 0, -1)
        with warnings.catch_warnings():
            # Pixels that are missing in every member (advected-in edges) warn harmlessly.
            warnings.simplefilter("ignore", RuntimeWarning)
            crps = ps.crps_ensemble(observed[step].astype(np.float64), members)
        scores[step] = np.nanmean(crps) if np.isfinite(crps).any() else np.nan
    return scores


def nan_fraction(forecast: np.ndarray, region: Region | None = None) -> float:
    """Share of forecast values that are missing (typically the advected-in edges)."""
    if region is not None:
        forecast = forecast[..., region[0], region[1]]
    return float(np.isnan(forecast).mean())
