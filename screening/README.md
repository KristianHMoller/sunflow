# solarsteps-screening

Screening of the SolarSTEPS hyper-parameters, following Carpentieri et al. (2023),
*Intraday probabilistic forecasts of surface solar radiation with cloud scale-dependent
autoregressive advection*, Applied Energy 351, 121775. It is meant to be re-run for a new
region (Denmark) and grid, and to move out of the sunflow repository later: it does not
import sunflow, only SolarSTEPS and pysteps.

## What the paper did, and what this reproduces

| | Paper | Here |
|---|---|---|
| Objective | mean CRPS over 16 lead times on clear-sky-index maps, 500 sequences | the same, as nCRPS (CRPS / 1.2) |
| Optimiser | Adaptive TPE (hyperopt), 50 evaluations (local-SSFT), 30 (SSFT) | the same by default; `tpe` and `random` also available |
| Ensemble | 10 members while tuning, 40 for the final test | the same, configurable |
| Parameters | AR order {1, 2}; `s_h` and `s_std` odd in [11, 101] px; cascade levels [4, 9] | the same ranges in physical units (see below) |
| Sequences | 4 inputs + 16 outputs (4 h); test on days 5-10 of each month | 4 inputs; the forecast length is set as `horizon_minutes` (the template uses 2 h, to save compute) or `n_output`; plus a confirmation set |
| Forecast call | `Forecast.ipynb` of the authors | reproduced (motion field on raw input, 1e-5 input noise, seeds 0..N-1) |

Scoring uses `properscoring` as in the authors' `compute_metrics.py`.

### Physical units

The cascade levels are anchored at the domain size and at the Nyquist wavelength (about two
pixels), so the number of levels `n` only sets the factor between the scales of adjacent
levels, `q = (L/2)^(1/n)` with `L` the largest grid dimension in pixels. The study files
therefore give `scale_ratio` (the paper's 4-9 levels on its 241 pixel grid is 3.31-1.70)
and the number of levels follows from the grid at hand. The noise windows are given in km
and converted to odd pixel counts (the paper's 11-101 px at 0.02 degrees is 20-186 km).
A study tuned on one grid then carries over to another, which is the point of tuning
for Denmark. The grid is treated as isotropic, with the geometric mean of the pixel
height and width at the domain centre as pixel size.

### Model domain and verification region

The model runs on all of `data.bbox`, but the forecasts are scored only inside
`data.verification_bbox`, a box inside it. The templates use `8.0,54.5,15.3,57.8` for the
scored box, a box around Denmark including Bornholm (112 x 254 pixels), and
`4.0,52.5,18.3,59.8` for the model domain: the scored box plus a margin of 4 degrees west,
3 east and 2 north and south (248 x 498 pixels).
This also decides which sequences are used: the sun elevation filter is evaluated at the
centre of the verification box, and `max_nan_fraction` counts missing pixels inside it only.
The model domain can have more gaps (in winter the north has no data where the sun is low);
those are filled before the forecast, and `max_domain_nan_fraction` can limit how much.
Without a verification box the whole model domain is scored. Cached maps depend on `bbox`,
not on the verification box, so changing the box does not re-read the archive; the scores
are cached per region.

**Why a margin, and why not the whole domain.** Clouds move into the scored box during the
forecast, and where the model domain ends nothing can be advected in; those pixels are NaN.
The margin was set from the cloud motion in 24 real sequences (Jul-Nov, 2 h horizon,
displacement within the scored box, 99th percentile): 2.5 degrees eastward (so 3 degrees
margin on the west), 1.75 westward (2 on the east), 0.4 southward and 0.9 northward (1 on each
side). The template margin is that plus one more degree on every side, as a reserve for faster
winter storms. The fastest sequence of the sample (median 73 km/h) had no NaN in the scored box
at +120 min even with the smaller margin; check the `forecast_nan` share in the ledger.

The other reason is memory. SolarSTEPS builds one full-size Fourier filter per noise window
(`ceil(ny/w) * ceil(nx/w)` arrays of `ny * nx` floats), so a worker's memory grows with the
domain area divided by the window area. Measured, one worker with 10 members and 12 lead times:

| Noise window | 552 x 1070 pixels (all of NW_EUROPE) | 248 x 498 pixels (this domain) |
|---|---|---|
| 101 px | 0.9 GB | 0.60 GB, 29 s |
| 51 px | - | 0.61 GB, 33 s |
| 25 px | 6.4 GB, 676 s | 0.78 GB, 46 s |
| 13 px (the paper's local-SSFT optimum) | over 16 GB | 1.34 GB, 102 s |
| 9 px | - | 2.1 GB, 176 s |
| 5 px | - | 5.9 GB, 527 s |

On the full domain the small windows of the paper cannot be run, and the cost per sequence
is about 30 times higher. The noise windows and cascade levels refer to the model domain: a
domain with a different largest side `L` gives a different number of levels for the same scale
ratio (see above). `solarsteps-screening search` reads the cores and the memory of the job and
decides per configuration how many sequences run at once: all cores for large windows, fewer
for a small window whose memory would not fit (on 128 cores and 243 GB: all from 15 px up,
103 at 11 px, 80 at 9 px, 32 at 5 px).

Running on an HPC without internet: see `/home/khm/Solar_nowcasting/screening_hpc/`.

### What is added to the paper's method

* **Edge hits extend the range.** In the paper the SSFT optimum (9 levels) sat at the upper
  bound of its search range. After each stage the tool checks whether at least half of the
  best `edge_top_k` trials lie within the outer `edge_fraction` of a range (at least one
  step) and, if so, moves that bound out (windows by `extend_factor`, levels by
  `extend_levels`) and runs another stage, up to `max_stages`. Hard limits (3-24 levels,
  windows of 5 px up to the grid size) are not chased and are flagged.
* **A noise floor.** The best configuration is re-run with other ensemble seeds; the spread
  says how far apart two configurations must be to count as different. The paper's own tables
  disagree between sections (e.g. SSFT window 35 vs 43 px, PA 9.23/0.15 vs 9.29/0.17).
* **Paired bootstrap** over sequences for all comparisons, and the set of configurations that
  cannot be told apart from the best, with its parameter ranges.
* **Confirmation on other days.** The top configurations and the references are re-scored on
  sequences from days disjoint from the tuning days, then the chosen one is scored on the test
  days. This guards against picking a lucky winner of the optimisation.
* **References.** Each study file lists configurations to score next to the tuned ones
  (the authors' notebook settings and the paper's optima).

## Usage

```shell
cd screening
uv venv --python 3.12 && uv pip install -e ".[dev]"       # own environment, see Notes
cp configs/campaign_template.yaml configs/campaign_denmark.yaml   # edit data.root

solarsteps-screening build    --campaign configs/campaign_denmark.yaml
solarsteps-screening estimate --campaign configs/campaign_denmark.yaml --study configs/study_local_ssft.yaml
solarsteps-screening search   --campaign configs/campaign_denmark.yaml --study configs/study_local_ssft.yaml
solarsteps-screening finalize --campaign configs/campaign_denmark.yaml --study configs/study_local_ssft.yaml
solarsteps-screening report   --campaign configs/campaign_denmark.yaml --study configs/study_local_ssft.yaml
```

Repeat `search` to `report` with `configs/study_ssft.yaml`. Everything is resumable: `search`
continues from the saved trials, and scored configurations are cached on disk, so an
interrupted run loses at most the evaluation in progress.

| Command | What it does |
|---|---|
| `build` | Indexes the archive, picks the sequences (daylight, no gaps, one grid) and caches the cropped clear-sky index maps. Writes `manifest.json`. |
| `estimate` | Times a few sampled configurations on your data and prints the cost of the whole campaign in core-hours. |
| `search` | Runs the staged hyperopt search on the tuning sequences. |
| `finalize` | Noise floor, confirmation and test. Writes `final.json`. |
| `report` | `summary.md` and plots: convergence, response of the loss to each parameter, pairwise maps, nCRPS by lead time (figure, and tables for the confirmation and test sets). |
| `synthetic` | Writes a small synthetic archive, for trying the chain and for the tests. |

Output is in `workdir`: `cache/` (maps), `evals/` (one file per scored configuration and
sequence set), `studies/<name>/` (ledger, stages, final result and report).

### Data

Files are found by a strftime-style `filename_format` below `data.root` (UTC, sub-directories
allowed). Each file needs the variables `sds` and `sds_cs` and 1-D longitude and latitude
coordinates (names configurable). The ratio is `sds / sds_cs` where `sds_cs > 0`; maps are
cropped to `data.bbox`. The time step is inferred from the files unless set.
`configs/campaign_pilot_example_data.yaml` runs the chain on the example files of this
repository; there is too little data there to tune anything.

## Notes and caveats

* **Cost.** On the Denmark model domain (248 x 498 pixels) with 10 members and 12 lead times,
  one sequence and configuration takes 29-176 s on one core for noise windows of 9-101 pixels
  and 527 s at 5 pixels (smaller windows are slower). A stage of 50 trials on 500 sequences is
  25,000 evaluations: about 200 core-hours if the windows are 25 px or more, 700 at 13 px.
  Use `estimate` before starting.
* **SolarSTEPS' process pool is bypassed.** `SolarSTEPS.ensemble_forecast` opens `Pool()` with
  one process per core of the machine on every call. That cannot be nested in this tool's
  workers and would oversubscribe a shared HPC node, so `model.py` runs the members serially
  with the library's own `initiate_forecast` and `single_ens_forecast`, and parallelism is
  across sequences. A test checks the result is identical to `ensemble_forecast`.
  The number of workers defaults to `SLURM_CPUS_PER_TASK`, else the CPU affinity mask.
* **Pinned dependencies.** pysteps must be below 2 (version 2 changed the API SolarSTEPS
  uses), and SolarSTEPS is pinned to the same commit as sunflow.
* **SolarSTEPS `np.empty` bug.** `np.empty(n) + np.inf` in `SolarSTEPS.initiate_forecast`
  can read NaN from stray memory and make a forecast fail. The tests work around it; a
  failure in a real run is recorded as a failed trial, not cached, and ignored by the
  optimiser. Remove the workaround in `tests/conftest.py` once SolarSTEPS is fixed.
* **Parameter mapping.** The paper's `s_h` is taken to be SolarSTEPS' `noise_win_size` and
  `s_std` its `noise_std_win_size`, from the code and the description in the paper.
* **Forecast horizon.** The cost grows with the number of lead times, so the template tunes on
  2 hours (`sequences.horizon_minutes: 120`, 12 steps at 10 minutes). The score is the mean over
  the lead times, so a shorter horizon weights the short leads more and the best settings can
  differ from those for 4 hours; the cascade levels matter most at longer leads. The paper's
  16 steps are the default when neither `horizon_minutes` nor `n_output` is given. Check how the
  chosen configuration does at the horizon you will run (`final.json` has the score per lead).
* **Time step.** The paper used 15 minute scans. Lead times, advection per step and the
  autocorrelation depend on the step, so results for another step are not directly comparable.
* **Missing forecast pixels.** Advection leaves NaN at the edges of the forecast; CRPS is
  averaged over the remaining pixels, as in the authors' code. The share is recorded per
  trial (`forecast_nan` in the ledger, within the verification region) so configurations
  that differ in it can be spotted. With a verification box well inside the model domain the
  edge effects of the model domain stay outside it. Missing input pixels are handled as in
  sunflow: the motion field is computed on the raw maps, SolarSTEPS gets maps in which gaps
  hold the nearest valid value, and the forecast is NaN again where the last input had none.
* **Not included.** Tuning of the probabilistic advection baseline, and SLURM job arrays.
  The unit of work is one configuration on one sequence set, cached by a hash of the
  configuration, the sequences, the ensemble size, the seeds and the code version, which is
  what an array job would need. Parallelism is currently one process pool on one machine.

## Tests

```shell
.venv/bin/python -m pytest
```

The tests run offline on a small synthetic archive. They do not say anything about real
tuning results, only that the machinery does what is described here.
