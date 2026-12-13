# Full-cohort extension protocol, 11–12 December 2026

This file records the bounded extension, resource checks and reproduction commands.
Completion is determined by the audited manifests and `report/coverage.csv`, never
by this plan. Interrupted/aborted runs are excluded. Timing probes use only clean
validation, seed 42, and are not benchmark results.

## Data and environment

The working tree initially was clean at `efc2240`; local main and origin/main
were identical (`git rev-list --left-right --count origin/main...HEAD`: `0 0`).
The existing HTML refresh in that commit was retained as the reporting baseline.

`python -m RecSys.fetch_data --root datasets` completed successfully. All raw
files were already present: no replacement/download was needed. Their SHA-256
hashes agree with the archived subset/full manifests. Download URLs, pinned
LightGCN revision and source hashes are copied to `extension/provenance/*.json`.
Raw datasets stay ignored by Git. Each new manifest records source/matrix hashes,
raw IDs, versions, arguments and all five split hashes; split NPZs are saved.

| Dataset | Full eligible cohort | Binary pairs | Definition |
| --- | --- | --- | --- |
| MovieLens-1M | 6,035 × 3,533 | 575,276 | ratings ≥4; at least 3 positives/user |
| Last.fm | 1,883 × 17,632 | 92,824 | positive listening counts; at least 3 positives/user |
| Yelp2018 | 31,668 × 38,048 | 1,561,406 | LightGCN supplied train/test pooled, then re-split |

Last.fm source contains 1,892 users and 92,834 pairs before eligibility filtering.
MovieLens excludes five users with fewer than three positive ratings. Full means
all source items and all eligible users, with **no** popularity/user caps; it does
not mean that users failing the declared eligibility threshold were retained.
No Yelp rating threshold or independent Yelp/Last.fm item metadata is invented.

Machine: AMD Ryzen AI 9 365, 20 logical CPUs, about 22 GiB physical RAM,
initially about 10 GiB available; 8 GiB swap is excluded from budgets. CUDA is
unavailable. The project interpreter is `/home/mihail/DZ/python/.venv/bin/python`
(Python 3.12.16; NumPy 2.4.6; SciPy 1.17.1; Torch 2.12.1; LightFM 1.17).
BLAS/OpenMP each use one thread. Several independent runs ran concurrently;
wall times are observations on a shared workstation, not isolated speed claims.

## Memory gate and measured validation probes

### Linux `/proc` dependency

`/proc` is the Linux kernel's virtual filesystem on the machine running the
experiment. It is outside this repository, is not listed in `.gitignore`, and
must not be copied into a checkout. `experiment_resources.available_memory()`
reads `MemAvailable` from `/proc/meminfo` and converts KiB to bytes. It reads
`/proc/self/cgroup` to locate the process's cgroup, then checks readable cgroup v2
`memory.max`/`memory.current` pairs under `/sys/fs/cgroup`, including ancestors.
The available budget is the minimum of host `MemAvailable` and each finite
cgroup limit minus current usage (clamped to zero). Swap is never included.

To repeat training, use Linux with those `/proc` files readable; in a container,
also expose its cgroup v2 hierarchy and limits. The current implementation has
no fallback for missing `/proc` files. A basic check before launching is:

```bash
export PYTHONPATH="$(dirname "$PWD")${PYTHONPATH:+:$PYTHONPATH}"
"${RECSYS_PYTHON:-python3}" -c 'from RecSys.experiment_resources import available_memory, GIB; print(available_memory() / GIB, "GiB available (host/cgroup minimum)")'
```

Every `final_experiments` run records this resource snapshot in its
`manifest.json` under `resources`; the archived gate checks are also in
`extension/preflight.json`. `check_ease()` rejects an estimated peak above 75%
of this available budget before allocating EASE matrices. Free memory and
cgroup limits vary across machines and concurrent workloads, so admission may
differ when rerunning the same command. These readings control resource
admission; they do not select seeds, splits, noise or hyperparameters. Peak RSS
is measured separately with `resource.getrusage` in `scripts/profile_full.py`
and `/usr/bin/time` for complete processes. Building `final_report` from saved
artifacts does not read `/proc`.

### Archived checks

`extension/preflight.json` contains the checked shapes/hashes and actual EASE
preflight rejections. `extension/profile.jsonl` contains individual fit time,
validation ranking time and Linux peak RSS for fresh processes. No test score
was used in these probes. A 512-user ranking batch is used, not a dense U×I
prediction matrix.

| Dataset | One I×I float64 | Conservative EASE peak estimate | Decision here |
| --- | ---: | ---: | --- |
| MovieLens | 0.093 GiB | 1.56 GiB | safe; prior completed EASE results retained |
| Last.fm | 2.316 GiB | 14.90 GiB | blocked before allocation |
| Yelp2018 | 10.786 GiB | 65.72 GiB | blocked before allocation |

The EASE estimate is `6 * I**2 * 8 + 1 GiB`: Gram, Cholesky copy, identity/solve,
precision, coefficients, sparse product and workspace/headroom. It is a
conservative planning estimate, not a measured peak or a claim that six dense
matrices necessarily coexist. The runner requires this estimate to fit within
75% of current available RAM, also respecting readable cgroup v2 limits.
A lower-precision/approximate EASE was not silently substituted.

An additional safe full MovieLens EASE probe measured 4.81 seconds fit, 1.14
seconds validation and 1.02 GiB fresh-process peak RSS; it anchors the explicitly
extrapolated large-catalog timing budget below. No full Last.fm/Yelp EASE was run.

Observed clean seed-42 probes, seconds (fit / validation ranking; peak RSS GiB):

| Dataset | unit | Gaussian | Gaussian 3-fold cross-fit | SVD rank64 | MultVAE |
| --- | --- | --- | --- | --- | --- |
| MovieLens | 0.57 / 0.35; 0.76 | 2.25 / 0.33; 0.80 | 7.16 / 0.32; 0.83 | prior saved runs | 13.09 / 0.45; 0.73 (10 epochs) |
| Last.fm | 0.96 / 0.26; 0.72 | 2.72 / 0.28; 0.72 | 12.04 / 0.27; 0.73 | 0.22 / 0.27; 0.68 | 17.24 / 0.51; 0.88 (10 epochs) |
| Yelp2018 | 3.04 / 8.14; 1.19 | 10.98 / 8.19; 1.32 | 40.88 / 7.91; 1.41 | 2.87 / 8.08; 0.96 | 65.55 / 16.78; 1.23 (1 epoch only) |

LightFM 10-epoch probes: MovieLens 5.61 / 1.53 seconds, peak 0.60 GiB;
Last.fm 0.87 / 2.24 seconds, peak 0.71 GiB. The full Yelp **one-epoch**
LightFM probe measured 2.54 seconds fit / 76.54 seconds validation, peak 1.03 GiB;
full ranking alone would take about 1.5 hours across the default 70 validation/test
calls. This is a timing probe, not a five-seed LightFM result.
Measured fresh-process peaks do not bound an entire suite's allocator peak, saved
arrays or concurrent processes. Allow 4 GiB available RAM per ResearchAE/neural
worker on these shapes; run sequentially on a constrained host. Do not start
multiple EASE workers on the recommended single-worker RAM budget.

## Bounded runs (five seeds each)

Seeds: **42, 43, 44, 45, 46**. Rank 16, outer updates 2, trim .1. Random per-user
one validation/one test; train has at least one event. Tune clean validation
NDCG@20 only; freeze parameters for noise. Test never participates in selection;
no validation refit. Both noisy_1 and noisy_0, levels 0/.1/.2 for robustness.
Original train UNION observed noisy train is masked; additions exclude both
validation and test. Ranking uses the full declared item catalog.

| Separate directory under extension/ | Scope | Validation budget | Expected evaluations | Planning active-time range |
| --- | --- | --- | ---: | --- |
| ml1m_controls | hybrid, natural, stability, crossfit, sampling, alpha; LightFM CF/genres | λ={1,10}, α={.0001,.005,.05,.2} | 645 | 30–75 min |
| ml1m_neural | robustness; MultVAE and LightFM only | VAE 10/30 epochs; LF 10/30 epochs × 1e-6/1e-4 | 60 | 15–35 min |
| lastfm_robustness | robustness; all 5 ResearchAE methods, SVD, MultVAE, LightFM | λ={1,10}, α={.005,.05}; same baseline grids | 240 | 20–50 min |
| lastfm_controls | stability, crossfit, floor, sampling, alpha | λ={1,10}, α={.0001,.005,.05,.2} | 485 | 25–60 min |
| yelp2018_focused | robustness; unit, Gaussian, SVD only | λ={1,10}, α={.005,.05}; SVD ranks16/32/64 | 90 | 25–55 min |

Planning times include tuning and full ranking and estimate active computation,
not elapsed availability of this shared host. All five runs completed on
12 December 2026, 1,520 evaluations total, each with seeds 42–46. The final audit
passed source hashes, disjoint splits, full source reconstruction and user
metrics (`extension/audit.json`). Raw /usr/bin/time outputs and JSON summary
are saved in `extension/timing/`.

| Completed protocol | CPU user+system | Recorded elapsed wall time | Peak RSS |
| --- | ---: | ---: | ---: |
| ml1m_controls | 44.20 min | 2:17:43 | 1.119 GiB |
| ml1m_neural | 33.90 min | 2:07:25 | 0.853 GiB |
| lastfm_robustness | 38.47 min | 2:11:59 | 1.013 GiB |
| lastfm_controls | 34.43 min | 2:07:57 | 0.808 GiB |
| yelp2018_focused | 32.23 min | 2:05:44 | 1.580 GiB |

Every exit status is zero; /usr/bin/time reports zero swaps. Major page faults
were zero except three in the MovieLens neural process. Elapsed time greatly exceeds CPU time. The available logs do not
establish the cause of host pauses/scheduling; do not relabel elapsed time as
active computation or present the planning ranges as observed wall times.
The independent jobs overlapped; their elapsed times must not be summed to
claim the end-to-end duration. CPU work summed to about 3.05 hours.

All ResearchAE methods within each run receive the same λ×α trial count.
Control runs compare original α={.005,.05} against expanded
α={.0001,.005,.05,.2}; this is a bounded **four-value** expansion, not the older
three-versus-seven-value experiment. Floor=.02/.1/.2/.5/1 at clean and 10%
Noisy1; initialization quantile/random11/random29; outer=0/1/2/5/10;
cross-fit=0/3. Hybrid histories=5/10/20 on the ≥22-event MovieLens cohort (4,995 users,
all 3,533 source positive-rated items). Other MovieLens controls use all 6,035
eligible users. The report lists each population and its actual evaluated count.
LightFM CF/genres share validation-selected epochs. VAE latent16/hidden128, CPU;
LightFM rank16/WARP/one thread; SVD ranks16/32/64 selected on validation.

Neural-only MovieLens has its own paired MultVAE−LightFM comparison. Its unit
reference is not borrowed from the older full protocol. Last.fm robustness and
controls also stay separate. Per-user recall/NDCG, raw IDs and clean group
memberships are saved for every evaluation; paired crossed user/seed bootstrap
uses 2,000 replicates, RNG1729. No intervals span different protocol signatures.

## Deferred work and limits

- Full EASE on Yelp2018 and Last.fm: blocked by checked memory budgets; no OOM
  experiment was attempted. Use at least 96 GiB RAM (roughly ≥88 GiB available)
  for the conservative Yelp gate; 128 GiB is safer on a shared machine. Last.fm
  requires ≥20 GiB available for this gate; use a 32 GiB or larger machine.
- Full Yelp trim/Student/Cauchy, floor, alpha expansion, sampling, stability,
  cross-fitting, LightFM and MultVAE final five-seed results are not supplied by
  the focused protocol. Research controls are hours of additional one-thread
  computation. Default full MultVAE alone requires about **13–31 hours** from
  700–1,700 epoch-equivalents × the measured 65.55 s/epoch, before overhead and
  shared-host variance. A 1-epoch timing probe is not a completed MultVAE study.
- Intermediate 5%/15% noise levels and the older seven-alpha full grid are not
  covered by these bounded runs. Do not pool them with the archived subsets or
  the older full MovieLens robustness/floor protocol.
- Hybrid metadata comparisons on Yelp/Last.fm are unsupported by these sources.
  The existing natural suite is coupled to that metadata comparison; it is not
  reported as completed there. Natural group summaries of robustness are not
  relabelled as metadata/natural-suite experiments.

## Exact commands

Run from the repository root in an environment installed with `pip install -e
'.[benchmark]' pytest`; install LightFM using `scripts/install_lightfm.sh` if
needed. Do not reuse a nonempty output directory. Commands below create new
results; they never overwrite archived data or claim to resume a partial run.

```bash
export RECSYS_PYTHON=/home/mihail/DZ/python/.venv/bin/python
sh scripts/run_full_extension.sh datasets results/full-extension-new
```

This runs the five bounded protocols sequentially and builds their report.
The script spells out every flag used above. To reproduce a single timing probe:

```bash
export PYTHONPATH="$(dirname "$PWD")${PYTHONPATH:+:$PYTHONPATH}"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$RECSYS_PYTHON" \
  -m RecSys.scripts.profile_full --dataset yelp2018 --data datasets/yelp2018 \
  --model MultVAE --epochs 1 --output results/yelp-timing.jsonl
```

On a sufficiently provisioned Linux machine, run the **unreduced** default
three-dataset suite (requests all eight suites; metadata suites execute only
for MovieLens; full catalogs, five seeds, all four baselines, original three vs
expanded seven α values, all five noise levels):

```bash
export RECSYS_PYTHON=/path/to/venv/bin/python
sh scripts/run_final.sh /path/to/datasets /path/to/new-full-suite full
```

The script fetches/verifies sources and checks all three EASE catalogs before
starting any training. On this workstation it rejects Yelp without training.
It remains CPU-only for MultVAE. Cubic EASE extrapolation from the measured
MovieLens fit (4.81 seconds, peak RSS 1.02 GiB) gives about 100 minutes per Yelp
fit and 10 minutes per Last.fm fit. The default grid has 60 EASE fits per dataset
(2 validation candidates + 10 noise cells, across 5 seeds): approximately 100
CPU hours for Yelp and 10 hours for Last.fm EASE alone. These are unmeasured
large-catalog extrapolations, sensitive to the destination BLAS/CPU and sparse
Gram cost. Including neural training and research controls, plan **several days
(roughly 5–8 days with the same one-thread settings)**, calibrate on the
destination machine, and reserve ample disk
space (several GiB) for per-user and event diagnostics. Do not infer this runtime
from the 240×600 subsets or from the matrix memory size alone.

To run the unreduced Yelp research/neural suite without EASE on a smaller-memory
machine (still a long CPU run, safe only after checking available worker RAM):

```bash
export PYTHONPATH="$(dirname "$PWD")${PYTHONPATH:+:$PYTHONPATH}"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$RECSYS_PYTHON" \
  -m RecSys.final_experiments --dataset yelp2018 --data /path/to/datasets/yelp2018 \
  --output /path/to/new-yelp-no-ease --seeds 42 43 44 45 46 \
  --baselines SVD_AE MultVAE LightFM
```

Regenerate the combined audited HTML after runs finish (no training/downloads):

```bash
"$RECSYS_PYTHON" -m RecSys.final_report --input output/final \
  --output output/final/report --bootstrap-samples 2000
```

Final verification: 43 pytest tests passed; shell syntax and Git whitespace
checks passed. The large-memory launcher was exercised and rejected Yelp EASE
before creating a training output directory (see `extension/preflight_launcher*`).
The first interrupted attempts and the aborted alpha-grid setup remain saved
and excluded; they are not counted among the 1,520 completed evaluations.
