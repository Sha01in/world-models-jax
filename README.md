# World Models (JAX) on CarRacing-v3 & VizDoom

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![JAX](https://img.shields.io/badge/JAX-0.11-orange.svg)](https://github.com/google/jax)
[![arXiv](https://img.shields.io/badge/arXiv-1803.10122-b31b1b.svg)](https://arxiv.org/abs/1803.10122)

A JAX/Equinox implementation of [World Models (Ha & Schmidhuber, 2018)](https://worldmodels.github.io/) applied to Gymnasium `CarRacing-v3` (**843.0**, solved) and `VizdoomTakeCover-v0` (**804.75 ± 503.57** across 500 unique reserved seeds for our own-world JAX pipeline, alongside a numerically verified JAX port & 3,000-game calibration of the authors' public `fd982b9` weights at **959.22 ± 555.80**).

| CarRacing-v3 (`843.0`) | VizdoomTakeCover-v0 (`804.75` pooled / live seed `30002`, `888` steps) |
| :---: | :---: |
| ![CarRacing Agent View](docs/debug_grid.png) | ![VizDoom Solved Agent](docs/assets/vizdoom/solved_agent_seed30000.gif) |
| *Real Observation vs. VAE Reconstruction vs. RNN Dream* | *Live `[Real \| VAE Recon \| MDN-RNN Dream]` with `P(death)` HUD* |

## 1. Overview

The agent consists of three independent components trained sequentially:

1. **Vision (V):** A convolutional VAE compressing 64×64×3 RGB frames into 32 latent dimensions for CarRacing or 64 for VizDoom (`src/vae.py`, `src/vae_training.py`).
2. **Memory (M):** An MDN-RNN predicting the next latent distribution and termination (`src/rnn.py`, `src/doom_training.py`). CarRacing adds a reward head trained with a 5× asymmetric MSE loss; VizDoom uses per-axis factorized 64×5 Gaussian mixtures, mean-over-latent scaling, and 10× weighted physical-death BCE.
3. **Controller (C):** A linear policy evolved entirely inside the GPU dream simulator via JAX-native CMA-ES or OpenAI-ES (`src/controller.py`, `src/dream.py`, `src/jax_cma.py`). VizDoom exposes both LSTM states, `[z_t, c_t, h_t]`, and scores actual survival steps (unit reward per transition).

### Project Structure

```text
.
├── src/                        # Core JAX/Equinox models, dream engine & reference port
│   ├── vae.py                  # Convolutional VAE (current & reference architectures)
│   ├── vae_training.py         # Isolated VAE training helpers & programmatic train_vae()
│   ├── rnn.py                  # MDN-RNN (CarRacing & per-axis factorized Doom)
│   ├── controller.py           # Linear & optional MLP controllers ([z, h] / [z, c, h])
│   ├── dream.py                # jax.lax.while_loop batched dream simulator
│   ├── jax_cma.py              # JAX-native CMA-ES
│   ├── env_utils.py            # 64×64 CarRacing & VizDoom wrappers
│   ├── doom_training.py        # Doom alignment, losses & packed-stream utilities
│   ├── doom_evaluation.py      # Parallel spawned real-game evaluator (lax.map)
│   └── doom_reference*.py      # Verified JAX port of hardmaru/WorldModelsExperiments@fd982b9
├── scripts/
│   ├── data_collection/        # CarRacing heuristic/recovery/aggressive & on-policy collectors
│   └── tools/                  # Audits, evaluators, verify_vizdoom_results.py & media gen
├── tests/                      # 58 unit & regression tests (CPU/GPU safe)
├── docs/
│   ├── data/                   # Self-contained verified JSON (vizdoom_verified_results.json)
│   ├── assets/vizdoom/         # Verified charts & live seed-30002 visuals
│   ├── vizdoom_reproduction.md # Track A own-world 9 fixes, 500-seed & R17 audit
│   ├── vizdoom_reference_audit.md # Track B fd982b9 port, doom-py bugs, 3k w0 & R5–R42
│   └── results_log.md          # Canonical chronological log (Phases 1–36 & R5–R42)
├── collect_data.py             # Parallel random/Brownian rollout collector
├── run_vae_training.py         # Directory-chunked rollout VAE trainer
├── train_vae.py                # Split-manifest isolated VAE trainer (also exports train_vae)
├── process_data.py             # Encode rollouts into latent series with fingerprints
├── train_rnn.py                # MDN-RNN training & short refinement
├── train_rnn_packed.py         # Doom packed 500-step stream RNN trainer
├── train_dream.py              # GPU dream evolution (jax_cma / es / cma)
├── test_agent.py               # Real-env evaluation, video & on-policy collection
└── run_test.py                 # Fast synthetic VAE smoke test (temp dir)
```

## CarRacing vs. VizDoom Loss Design

For **CarRacing-v3**, an **asymmetric reward loss** fixes optimism bias by penalizing overestimated rewards 5× more than underestimated rewards:

```python
# Penalize "Optimism" (Pred > Actual) significantly more than "Pessimism"
asymmetric_weight = jnp.where(diff > 0, 5.0, 1.0)
loss_reward = jnp.mean(asymmetric_weight * (diff ** 2))
```

For **VizdoomTakeCover-v0**, every living transition pays a constant reward of `+1.0` (including the terminal transition), so reward prediction cannot act as a survival probability. Doom controller training therefore maximizes survival steps directly using the 10× weighted physical-death head (distinguishing death from the 2,100-step timeout), per-axis factorized 64×5 mixtures, and reference temperature scaling (`log_pi / tau`, `sigma * sqrt(tau)`).

## 2. Installation

### Prerequisites
* Python 3.12+
* CUDA-enabled GPU (Recommended; verified on RTX 4070 Ti with CUDA 13)
* **Mac Users:** You may need `swig` to build Box2D (`brew install swig`).

### Setup
Using [uv](https://github.com/astral-sh/uv) (Recommended):

```bash
git clone https://github.com/Sha01in/world-models-jax.git
cd world-models-jax

# Installs the locked Python 3.12 / JAX 0.11.2 (CUDA 13) stack on Linux/WSL2
uv sync --python 3.12

# For Mac (Apple Silicon) users who want Metal acceleration:
# uv pip install "jax-metal"
```

> [!IMPORTANT]
> **Windows Users:** To enable GPU support, you **must** use [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install). Native Windows installations default to CPU-only mode because JAX does not support CUDA on Windows directly.

Or with pip:
```bash
pip install -r requirements.txt
# Note: requirements.txt targets Linux/CUDA; adjust JAX wheels on macOS/Windows.
```

### Verify Installation & Run Tests

```bash
# 1. Verify CUDA matmul + conv backward pass (exits non-zero on CPU fallback)
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
uv run python scripts/tools/check_gpu.py

# 2. Run the full unit & regression test suite (58 tests; CPU-safe, zero x64 leaks)
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=4   uv run python -m unittest discover -s tests -v

# 3. Fast synthetic VAE smoke test (writes only to a temporary directory)
uv run python run_test.py

# 4. Offline verification of all published VizDoom tables (zero artifacts/ required)
uv run python scripts/tools/verify_vizdoom_results.py   --verify-summary docs/data/vizdoom_verified_results.json
```

*Note:* The older `scripts/tools/run_pipeline_test.py` writes into default `data/` and `checkpoints/` paths; use a disposable checkout for that script.

## 3. Usage Pipeline

Every pipeline entrypoint takes `--env` (`CarRacing-v3` default, or `VizdoomTakeCover-v0`).

### Step 1: Collect Initial Rollout Data
`collect_data.py` collects parallel random rollouts (Brownian noise for CarRacing, uniform actions for VizDoom) into `data/rollouts/<env>/random/`:

```bash
uv run python collect_data.py --env CarRacing-v3 --episodes 2000 --workers 12
```

### Step 2: Train Vision (VAE)
Two supported VAE entrypoints serve distinct workflows:

* **Standard directory-chunked rollout training (`run_vae_training.py`):** streams `.npz` rollouts directly from `data/rollouts/<env>/` (ideal for CarRacing or general training):
  ```bash
  uv run python run_vae_training.py --env CarRacing-v3 --epochs 30
  ```
* **Isolated split-manifest experiment training (`train_vae.py`):** trains `current` or `reference` VAE geometries on an explicit immutable split manifest with best/final Adam + RNG checkpoint bundles (and re-exports programmatic `train_vae(...)` from `src/vae_training.py`):
  ```bash
  uv run python train_vae.py --env VizdoomTakeCover-v0     --split artifacts/doom_vision_round3_split.json     --output-dir checkpoints/VizdoomTakeCover-v0/vae_experiment     --architecture current --epochs 60
  ```

### Step 3: Process Data into Latents
Encode raw rollouts into latent sequences (`mu`, `logvar`, actions, rewards, physical death labels) with source-content fingerprints and VAE hash tracking:

```bash
uv run python process_data.py --env CarRacing-v3
```

### Step 4: Train Memory (MDN-RNN)

```bash
uv run python train_rnn.py --env CarRacing-v3
```

For VizDoom's 400-epoch packed 500-step stream regime (requiring a split manifest with `training_files` and `validation_files`):

```bash
uv run python train_rnn_packed.py --manifest artifacts/doom_split.json   --output checkpoints/VizdoomTakeCover-v0/long_experiment/rnn.eqx   --epochs 400 --batch-size 100 --seq-len 500
```

### Step 5: Evolve Controller in Dreams (`train_dream.py`)

```bash
# CarRacing (supports --strategy es | jax_cma | cma and any --pop_size)
uv run python train_dream.py --env CarRacing-v3 --strategy jax_cma

# VizDoom (Track A own-world protocol)
uv run python train_dream.py --env VizdoomTakeCover-v0 --strategy jax_cma   --checkpoint_dir checkpoints/VizdoomTakeCover-v0/experiment   --data_dir data/series/VizdoomTakeCover-v0-v2   --pop_size 64 --rollouts 16 --mini_batch_size 64 --generations 500 --temperature 1.15
```

### Step 6: Evaluate in Reality (`test_agent.py` & `evaluate_doom.py`)
`test_agent.py` automatically resizes CarRacing observations to 64×64, resolves `checkpoints/<env>/` (falling back to legacy `checkpoints/` when `--checkpoint_dir` is omitted), and writes per-episode `telemetry/` only when `--debug` or `--save_telemetry` is passed:

```bash
# CarRacing evaluation
uv run python test_agent.py --env CarRacing-v3 --episodes 5

# VizDoom parallel 100-game evaluation (8 workers, single-game lax.map shapes)
uv run python scripts/tools/evaluate_doom.py   --checkpoint-dir checkpoints/VizdoomTakeCover-v0/reproduction_refined_selected   --episodes 100 --seed 30000 --workers 8 --output artifacts/doom_eval.json
```

### Reproducing the Track B Reference Port (`hardmaru/WorldModelsExperiments@fd982b9`)
Fetch the pinned public TensorFlow weights + legacy `doom-py 0.0.15` WADs, verify numerical parity (`max |diff| <= 1.34e-5`), and run the compatibility-corrected `skill=4` / `RGB24` evaluator:

```bash
uv run python scripts/tools/fetch_doom_reference.py   --output-dir artifacts/doom_reference_round5/fd982b9
uv run python scripts/tools/fetch_doom_reference_assets.py   --output-dir artifacts/doom_reference_round5/doom_py_0015
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=4   uv run python scripts/tools/audit_doom_reference_port.py   --reference-dir artifacts/doom_reference_round5/fd982b9   --output artifacts/doom_reference_port_audit.json
uv run python scripts/tools/evaluate_doom_reference.py   --reference-dir artifacts/doom_reference_round5/fd982b9   --asset-dir artifacts/doom_reference_round5/doom_py_0015   --output artifacts/doom_reference_eval100.json   --episodes 100 --seed 120000 --workers 8 --difficulty 4 --color-order rgb
```

## 4. Iterative Improvement (Sim2Real2Sim)

To solve `CarRacing-v3` (>800) or close Sim2Real delusions in VizDoom without collecting 10,000+ blind random episodes, collect targeted failure/recovery rollouts and retrain M then C:

1. **Random bootstrap:** `uv run python collect_data.py --env CarRacing-v3 --episodes 2000 --workers 12`
2. **Recovery data (CarRacing heuristic + noise):** `uv run python scripts/data_collection/data_collection_recovery.py`
3. **Aggressive cornering data (CarRacing friction limits):** `uv run python scripts/data_collection/data_collection_aggressive.py`
4. **On-policy failure data (CarRacing or VizDoom):**
   ```bash
   uv run python scripts/data_collection/data_collection_on_policy.py      --env CarRacing-v3 --episodes 500 --workers 8
   ```
   *(Delegates to `test_agent.py --save_data --no_video`, preserving sidecar-aware loading, `[z, c, h]` memory, and 64×64 wrappers.)*
5. **Retrain M → C:** Run `process_data.py`, retrain `train_rnn.py`, and re-evolve `train_dream.py`.

## 5. Verified Results

### VizDoom (`VizdoomTakeCover-v0` — Solve Criterion: `> 750` over 100 games; Paper: `1092 ± 556`)

All metrics below are reproduced directly from saved per-game JSON records (171/171 SHA-256 hashes verified) by `scripts/tools/verify_vizdoom_results.py` and tracked in [`docs/data/vizdoom_verified_results.json`](docs/data/vizdoom_verified_results.json).

| Track / Experiment | Cohort(s) / Games | Mean ± Pop. SD | 95% Bootstrap CI / Paired Note |
| --- | --- | ---: | --- |
| **Track A** — Nov 2025 broken baseline | `30000–30099` (100) | 227.57 ± 111.85 | Dream `2,104.37`, terminal death recall `2.34%`; random `220.21 ± 104.18` |
| **Track A** — Phase 31 Iter 1 (9 fixes) | `20000–20099` (100) | 505.74 ± 308.09 | Paired `+266.75 [+214.93, +322.39]` vs broken; recall `72.66%` |
| **Track A — Canonical Own-World Incumbent** (`reproduction_refined_selected`, +1k failure eps) | **5 disjoint cohorts (500 unique seeds)** | **804.75 ± 503.57** | **SE `22.54`, stratified 95% CI `[761.57, 849.05]`** (`30k`: `840.06`, `40k`: `728.75`, `80k`: `817.91`, `110k`: `819.15`, `270k`: `817.87`) |
| **Track A** — R17 sharper 255-ep packed RNN | `270000–270099` (100) | 763.31 ± 433.26 | Dream `1,531.00`; paired `−54.56 [−167.76, +55.44]` vs `817.87` incumbent |
| **Track B** — Public `w0` compatibility ladder (`fd982b9`, JAX port `max \|diff\| = 1.335e-5`) | `120000–120099` (100) | 119.42 → 236.13 → **991.20 ± 506.48** | `skill=5/BGR24` → `skill=4/BGR24` (`+116.71`) → `skill=4/RGB24` (color fix **`+755.07 [+662.22, +850.52]`**) |
| **Track B — Public `w0` Calibration** (`fd982b9`, `skill=4`, `RGB24`) | **30 disjoint cohorts (3,000 unique seeds)** | **959.22 ± 555.80** | **SE `10.15`, stratified 95% CI `[939.76, 979.20]`**; range `831.96–1,138.98`, `1/30 >= 1092` |
| **Track B** — `w0` skeptic check 1 (unseeded sequential `new_episode()`) | 1 persistent `DoomGame` (100) | 851.90 ± 550.01 | 95% CI `[745.68, 961.50]`; refutes per-episode `set_seed()` depressing `w0` |
| **Track B** — `w0` skeptic check 2 (`--inference mean`, `eps=0`) | `120000–120099` (100) | 989.85 ± 568.45 | Paired `−1.35 [−114.30, +115.23]` vs posterior `991.20` |
| **Track B** — R18–R42 controller blending around `w0` (closed) | 25 paired cohorts (2,500 pairs) | 960.02 vs 958.39 (`w0`) | Paired **`+1.63 ± 11.97` SE** (`[−21.68, +24.94]`, `12/25` wins, `0/25 >= 1092`) |

**Key methodological & credibility qualifications:**
* **Own-world solve qualification:** The 500-seed interval `[761.57, 849.05]` measures **seed sampling uncertainty for one fixed checkpoint** across 5 disjoint 100-game cohorts (including Cohort 2 `40000–40099` at `728.75`), not variance across independent training runs. Our own-world pipeline uses full-frame OpenCV resizing, a 1,089-parameter affine controller, sampled-death dreams, mean-latent real inference, and mixed on-policy failure data (our own-world wrapper already used `skill=4` and `RGB24`; the two `doom-py 0.0.15` bugs affected porting legacy `gym-doom` recipes to `ViZDoom 1.2.4`). Round 4's separate candidate (`853.53 ± 572.26`, paired CI `[−85.29, +156.04]`) is excluded from headlines.
* **Round 17 transfer failure:** Round 17's paired 95% CI `[−167.76, +55.44]` crosses zero, illustrating a cohort dream-to-real overfitting drop without proving statistically significant harm.
* **Gap between `w0` (`959.22`) and the paper (`1092 ± 556`):** The observed `132.78`-step gap cannot be attributed to a single cause without the 2016 runtime; high single-cohort variance (`SE_100 ≈ 55.6`, matching our `555.80` episode SD), checkpoint/temperature selection, `fd982b9`'s `TEMPERATURE = 1.25` vs Table 1's `1.15`, unverified exact-checkpoint provenance, and `doom-py 0.0.15` → `ViZDoom 1.2.4` / Pillow 12 / JAX RNG differences all coexist.
* **Track B R18–R42 disclosure & closure:** Rounds 23–42 departed from zero-shot dream evolution by using real-game fitness/validation screening and reusing prior reserved test scores in candidate design (and Round 19 reused Round 16 fitness seeds); across 29 paired tests vs `w0` (Rounds 5–42), exactly 2/29 excluded zero two-sided (1 positive R37 at `w0`'s worst draw, 1 negative R19 at `w0`'s best draw). Track B tuning is permanently closed.
* **Provenance archive:** The 32 pruned Round 13–16 versioned provenance fork files remain preserved verbatim at annotated git tag `archive/vizdoom-r1-r16-provenance` (commit `055abf2`).

#### Verified VizDoom Visual Diagnostics
Regenerate charts offline via `uv run python scripts/tools/generate_vizdoom_media.py --charts` (or `--all` with GPU):

| Before vs. After (`338` blind death vs. `888` dodging) | `doom-py 0.0.15` → `ViZDoom 1.2.4` Compatibility Ladder |
| :---: | :---: |
| ![Solved vs Broken](docs/assets/vizdoom/solved_vs_broken_grid.png) | ![Port Bug Waterfall](docs/assets/vizdoom/port_bug_waterfall.png) |

| 30-Cohort `w0` Calibration (`N = 3,000` games) | Dream vs. Reality Overfitting Progression |
| :---: | :---: |
| ![w0 30 Cohorts](docs/assets/vizdoom/w0_30_cohorts_distribution.png) | ![Dream vs Reality](docs/assets/vizdoom/dream_vs_reality_progression.png) |

Full audits & additional visual ([`r18_r42_selection_mirage.png`](docs/assets/vizdoom/r18_r42_selection_mirage.png)):
* [Track A: VizDoom Reproduction Audit (`docs/vizdoom_reproduction.md`)](docs/vizdoom_reproduction.md)
* [Track B: Supplied-Model Reference Audit (`docs/vizdoom_reference_audit.md`)](docs/vizdoom_reference_audit.md)
* [Master Chronological Results Log (`docs/results_log.md`)](docs/results_log.md)
* [Verified JSON Data (`docs/data/vizdoom_verified_results.json`)](docs/data/vizdoom_verified_results.json)

### CarRacing-v3 (`843.0` — Solved)
To achieve **843.0** without 10,000+ random episodes, the winning dataset used ~3,500–4,000 targeted episodes:
* **2,000 Random Episodes:** Initial V and M bootstrap (`collect_data.py`).
* **500 Recovery Episodes:** Heuristic driver with noise (`scripts/data_collection/data_collection_recovery.py`).
* **500 Aggressive Episodes:** Fast corner entry teaching friction limits (`scripts/data_collection/data_collection_aggressive.py`).
* **500 On-Policy Failure Episodes:** Critical Sim2Real step (`scripts/data_collection/data_collection_on_policy.py`) showing the RNN actual crash trajectories.

*Note on reproducibility:* While JAX operations use explicit seeds, Box2D physics and multi-worker rollout collection can vary slightly across hardware/OS; learning curves and qualitative driving behavior remain consistent.

## 6. Credits
* Original Paper: [World Models](https://arxiv.org/abs/1803.10122) by David Ha and Juergen Schmidhuber.
* Reference Code: [hardmaru/WorldModelsExperiments](https://github.com/hardmaru/WorldModelsExperiments).
* Environments: [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) & [ViZDoom](https://github.com/Farama-Foundation/ViZDoom).
* Framework: [JAX](https://github.com/google/jax) & [Equinox](https://github.com/patrick-kidger/equinox).

## 7. Technical Notes: The JAX Advantage

This project pairs **GPU-accelerated dreaming** with **parallel CPU environments**:

1. **Batched GPU Dreaming (`src/dream.py`, `train_dream.py`):** `jax.vmap` and early-stopping `jax.lax.while_loop` simulate entire CMA-ES/ES populations simultaneously on a single consumer GPU (RTX 4070 Ti), with a locked CUDA 13 RNN update speedup of **2.17×** (`57.4 ms → 26.4 ms`).
2. **Parallel Real Environments (`src/doom_evaluation.py`, `test_agent.py`):** Spawned `AsyncVectorEnv` / worker processes step Box2D and ViZDoom in parallel while fusing VAE + RNN + controller inference on GPU using `jax.lax.map` to preserve single-game numerical reduction parity.
