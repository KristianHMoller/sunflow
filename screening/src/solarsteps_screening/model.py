"""Running SolarSTEPS exactly as in the authors' notebook, with tunable parameters."""

from __future__ import annotations

import copy

import numpy as np

from .data import fill_nan_nearest
from .space import ModelParams


def ensemble_forecast_serial(
    model, inputs: np.ndarray, motion: np.ndarray, n_steps: int, seeds
) -> np.ndarray:
    """SolarSTEPS.ensemble_forecast without its process pool.

    The library opens `Pool()` (one process per core of the machine) for every call. That
    cannot be nested inside our own workers and would oversubscribe a shared node, so the
    members are run one after another here and the parallelism is across sequences.
    The numerics are the library's own: `initiate_forecast` once, then
    `single_ens_forecast` per seed (checked against `ensemble_forecast` in the tests).
    Each member gets its own copy of the decomposition, which `single_ens_forecast`
    overwrites.
    """
    (
        phi,
        dec_lag_maps,
        metadata,
        decomposition_dict,
        noise_dict,
        variance_mat,
        li_std,
    ) = model.initiate_forecast(inputs, motion)
    data = {
        "input_maps": inputs,
        "motion_field": motion,
        "n_steps": n_steps,
        "phi": phi,
        "dec_lag_maps": dec_lag_maps,
        "metadata": metadata,
        "noise_dict": noise_dict,
        "variance_mat": variance_mat,
        "li_std": li_std,
    }
    members = [
        model.single_ens_forecast(
            seed, data={**data, "decomposition_dict": copy.deepcopy(decomposition_dict)}
        )
        for seed in seeds
    ]
    return np.array(members)


def build_model(params: ModelParams):
    from Models.SolarSTEPS import SolarSTEPS

    return SolarSTEPS(
        ar_order=params.ar_order,
        n_cascade_levels=params.n_levels,
        probmatching=True,
        norm=True,
        local=False,
        noise_kwargs={
            "noise_win_size": params.noise_win_px,
            "noise_std_win_size": params.noise_std_win_px or 15,
            "noise_method": params.noise_method,
        },
        norm_kwargs={"extra_normalization": True},
        verbose=False,
    )


def run_forecast(
    inputs: np.ndarray,
    params: ModelParams,
    n_steps: int,
    ensemble_members: int,
    seed_offset: int = 0,
    input_noise: float = 1e-5,
) -> np.ndarray:
    """Ensemble forecast of shape (members, n_steps, ny, nx).

    Mirrors Forecast.ipynb of the authors: the motion field is computed on the raw
    inputs, then uniform noise (seed 0) is added to the inputs of SolarSTEPS, and member
    i uses seed `seed_offset + i`.

    The inputs may have missing values (NaN), as in sunflow: the motion field is computed
    on the raw maps, SolarSTEPS (which rejects NaN) gets maps in which gaps hold the
    nearest valid value, and the forecast is NaN again where the last input had none.
    """
    from pysteps.motion.lucaskanade import dense_lucaskanade

    inputs = inputs.astype(np.float64)
    motion = dense_lucaskanade(inputs)
    missing = np.isnan(inputs[-1])
    noisy = np.stack([fill_nan_nearest(field) for field in inputs])
    if input_noise:
        noisy += np.random.RandomState(0).uniform(-input_noise, input_noise, noisy.shape)

    forecast = ensemble_forecast_serial(
        build_model(params),
        noisy,
        motion,
        n_steps,
        seed_offset + np.arange(ensemble_members),
    )
    forecast[..., missing] = np.nan
    return forecast
