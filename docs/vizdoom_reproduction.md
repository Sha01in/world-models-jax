# VizDoom reproduction audit — 2026-10-02

Branch: `feat/vizdoom`. Hardware: RTX 4070 Ti, Ubuntu under WSL2.

**Final Track A status:** The own-world JAX V→M→C pipeline solves `VizdoomTakeCover-v0` under our documented protocol: the canonical frozen incumbent (`checkpoints/VizdoomTakeCover-v0/reproduction_refined_selected/`) scored **840.06 ± 524.48** on its initial 100-game reserved test (`30000–30099`) and **804.75 ± 503.57** across **500 unique reserved seeds** (5 disjoint 100-game cohorts; stratified bootstrap 95% CI **[761.57, 849.05]** — seed sampling uncertainty for one fixed checkpoint, with cohort `40000–40099` at `728.75`). Four follow-up own-world loops (Rounds 2–4 and Round 17) did not establish a reliable paired improvement, and the paper's 1092-step mean remains unmatched. For Track B (the imported `hardmaru/WorldModelsExperiments@fd982b9` port, `doom-py 0.0.15` vs `ViZDoom 1.2.4` compatibility fixes, 3,000-game `w0` calibration, and Rounds 5–42), see [the reference audit](vizdoom_reference_audit.md). For the complete chronological experiment log (including Rounds 13–16), see [the results log](results_log.md).

## GPU and training performance

WSL initially could not access the GPU. The authorized WSL restart restored CUDA
access; the three monitoring containers were restarted afterward. The GPU
preflight now fails on CPU fallback and checks synchronized matrix multiplication
and convolution gradients.

The locked environment uses Python 3.12, JAX 0.11.2 with CUDA 13, Equinox 0.13.8,
and Optax 0.2.8. VizDoom 1.2.4 and Gymnasium 1.2.2 remain fixed to avoid changing
the scenario during this comparison. The existing CarRacing checkpoints load and
produce finite RNN outputs on CUDA; CarRacing was not retrained.

On a synchronized synthetic RNN optimizer benchmark (batch 32, sequence 256,
64 latent dimensions, 512 hidden units), the old stack took 57.4 ms per update;
the final locked stack took 26.4 ms, approximately **2.17× faster**. This measures
optimizer throughput, not complete training including disk I/O. Reports:
`artifacts/benchmark_cuda12.json` and `artifacts/benchmark_cuda13_locked_idle.json`.

The dream simulator uses a `while_loop` and stops when every rollout in a batch
has died. Raising the candidate batch from 8 to 64 reduced observed generation
time from roughly 4 seconds to 1 second with concurrent searches. These timings
include GPU contention and are not a controlled speedup measurement.

## Why the previous Doom result was unreliable

1. Stored `rewards[t]` and `dones[t]` describe the outcome of `actions[t]` from
   `obs[t]`. Training assigned outcomes to the preceding action and omitted the
   actual fatal action. Transition targets now retain all actions and
   mask only missing next observations out of the latent loss.
2. The rare death class was unweighted. Summing latent likelihood across 64 axes
   also dominated that head. Doom now averages the latent loss by dimension and
   weights positive death labels by 10, as in the reference implementation.
3. The RNN used VAE means, whereas the reference samples the VAE posterior.
   Median posterior standard deviation was about 0.954, versus about 0.085 for
   the original RNN's full mixture predictive distribution on the paired audit.
   Posterior sampling is now the default; consistent mean-latent training and
   inference remains a valid extension to compare experimentally.
4. The original Doom reference uses five mixtures independently for each latent
   dimension. This implementation previously shared one mixture choice across
   the entire vector. New Doom checkpoints use the reference factorization;
   legacy checkpoints remain readable.
5. Temperature previously scaled standard deviation by tau and left mixture
   weights unchanged. The reference divides mixture logits by tau and scales
   standard deviation by square root of tau.
6. Dreams could start midway through an episode with zero memory. They now start
   from recorded episode starts. Controllers see both cell and hidden state,
   `[z,c,h]`, rather than just `[z,h]`.
7. A learned reward near 1 was interpreted as survival confidence. Doom's unit
   reward cannot estimate death probability. Evolution now counts survival steps
   directly, including the terminal transition. The old checkpoint's dream
   score of 2104.37 exceeded the 2100-step maximum.
8. Real evaluation added 50 forced no-op steps absent from dream training; Doom
   now acts immediately. Actual game seeds are forwarded to VizDoom, and a
   2100-step wrapper limit distinguishes timeout from death.
9. Vector collection's default next-step autoreset could insert fake transitions.
   It now uses same-step autoreset and spawned workers. Processed data now use
   stable source IDs and a VAE fingerprint instead of shuffled numeric IDs.

These changes address concrete mismatches. They do not establish that free-running
model dynamics are accurate merely because reconstruction or one-step MSE looks
good.

## Data and world-model checks

The existing processed set contains **15,404 episodes and 3,703,860 frames**.
An exhaustive content check found three extra duplicate episodes, with **zero
duplicate groups crossing the current train/validation split**. Episode lengths
and internal termination labels were consistent. Re-encoding first, middle and
last observations from 64 matched raw episodes agreed with the current VAE.
That sample supports encoding consistency; it does not verify every encoding.

The corrected RNN trained for 20 epochs, seed 42, batch 32, learning rate 0.001,
global gradient clipping at 1, and a 2100-step maximum. The episode split was
14,634 training / 770 validation. Final validation loss was 1.02393.

On the same sampled 256 validation episodes, the original RNN detected **2.34%**
of actual terminal transitions at its death cutoff; the final corrected RNN
detected **72.66%**. The old model's training split is unknown, so this is a
diagnostic comparison, not a held-out generalization claim for the old model.
The corrected model's false-alarm/death scores must still be assessed under
free-running rollouts. The sigmoid of a positively weighted BCE logit is a
detection score, not a calibrated probability.

Reports: `artifacts/doom_series_integrity.json`,
`artifacts/doom_latent_consistency.json`,
`artifacts/doom_audit_original_paired_updated.json`, and
`artifacts/doom_audit_full_final.json`.

## Controller experiments

All new searches use a linear controller, 64 CMA candidates, 16 dreams per
candidate, and 64 fixed validation dreams. Candidates share random streams within
a generation. Checkpoints are selected by dream validation score instead of the
last generation's luckiest rollout. The linear controller has 1089 parameters,
including one bias; the reference controller has 1088 without bias.

An initial controller evolved 100 generations against an intermediate corrected
RNN. Full-model searches warm-started from that controller. Two smaller-batch
searches were intentionally interrupted after saving candidates, then continued
as fresh CMA searches with larger GPU batches. Their history files record the
actual generation counts; the filenames containing `500` are requested budgets,
not evidence that an interrupted stage completed 500 generations.

Four longer searches compare temperatures 1.15 and 1.30 and two death rules:

- **Threshold:** stop when the weighted death logit crosses zero, matching the
  reference simulator.
- **Sampled:** draw death events after subtracting `log(positive_weight)` from
  the weighted logit. This analytically undoes the class-weight odds multiplier;
  it is an extension, and does not guarantee empirical calibration.

Real inference is checked both with posterior samples and with VAE means. The
latter is another extension. Policy choices use 20 validation games with seeds
11000–11019. The final selected policy is evaluated separately on 100 games.

## Measured real-game results

Results below use seeds 20000–20099, a 2100-step cap, and mean ± population standard
deviation. The early corrected snapshot is fixed before the longer searches.

| Policy | Episodes | Mean survival ± SD |
| --- | ---: | ---: |
| Random actions | 100 | 222.58 ± 98.63 |
| Original checkpoint, legacy 50-step warmup | 100 | 247.30 ± 109.81 |
| Original checkpoint, no warmup | 100 | 238.99 ± 114.07 |
| Corrected intermediate model/controller | 100 | 382.53 ± 147.97 |
| Iteration 1 selected: sampled death, tau 1.15, real inference using VAE means | 100 | 505.74 ± 308.09 |

The [World Models paper](https://worldmodels.github.io/) reports 1092 ± 556 real
steps at temperature 1.15. Its solve criterion is mean survival above 750 over
100 episodes. The corrected policies improve this repository's original policy
but do **not** satisfy that criterion. The iteration-1 policy improved matched-seed
mean survival by 266.75 steps (2.12×) over the original without warmup. Its 20-game
validation mean of 701.85 was optimistic; use the separate 100-game result.
The paired bootstrap 95% interval for the improvement is 216.35–322.45 steps
(10,000 resamples, seed 123); this interval describes improvement over the old
policy, not attainment of the paper's target.
Reports: `artifacts/doom_selected_test100.json` and its checkpoint selection
provenance in `checkpoints/VizdoomTakeCover-v0/reproduction_selected/`.

This is not yet an exact replication: it reuses the repository's VAE, full-frame
preprocessing and mixed historical data, rather than the reference's cropped
images and 10,000 random episodes. Mean-latent inference and sampled termination
must be reported as extensions if selected.

## Failure-data refinement

The stronger policy still visits states the model handles poorly. On 128 episodes
from an early 213-episode sample of its new failure data, death recall was 28.13%
with posterior inputs and 28.91% with mean inputs, versus 72.66% on the older
held-out data. Low one-step MSE did not establish reliable transfer. All 213
encoded episodes were unique and their transition labels were consistent.

The next iteration collects 1000 episodes from this policy, retains separate
new failure holdouts plus the original 770 validation episodes, and mixes the
remaining failures with historical training data for fine-tuning. Processed
episodes now store source-content fingerprints and skip unchanged encodings on
reruns. The collector also fuses policy inference and memory update into one JIT
call; a 12-episode collection smoke check verified episode and terminal labels.

The completed collection contains 1000 unique episodes and 512,770 frames, with
mean survival 512.77 ± 319.30. Fine-tuning used 2560 historical training episodes
and 900 new episodes; validation retained the old 770 and a separate 100 new
episodes. After 12 epochs at learning rate 0.0003, terminal recall on those 100
new holdouts increased from 35% to 49% with posterior training, or 55% with mean
training. These teacher-forced diagnostics do not establish dream accuracy.

Each refined model received two 500-generation controller searches, with threshold
and sampled termination at tau 1.15. Seven policies, including the incumbent and
posterior/mean inference variants, were compared on seeds 12000–12019:

| Model / policy | Real validation mean (20 games) |
| --- | ---: |
| Posterior model, threshold, posterior inference | 800.70 |
| Posterior model, threshold, mean inference | 595.90 |
| Posterior model, sampled, posterior inference | 765.55 |
| Posterior model, sampled, mean inference | **832.45** |
| Mean model, threshold | 766.05 |
| Mean model, sampled | 694.50 |
| Iteration-1 incumbent | 392.50 |

The winner was frozen in `reproduction_refined_selected/` before a separate
100-game test using seeds 30000–30099:

| Policy | Mean survival ± SD (100 games) |
| --- | ---: |
| Random actions | 220.21 ± 104.18 |
| Original checkpoint, no warmup | 227.57 ± 111.85 |
| Refined posterior model, sampled-death dreams, mean real inference | **840.06 ± 524.48** |

The refined policy meets the paper's reported **mean >750 over 100 episodes**
solve criterion on this fresh test. It improves the matched original policy by
612.49 steps (3.69×); paired bootstrap 95% interval 519.50–712.73 steps. Its
mean's bootstrap interval is 741.16–946.20, so this single test does not establish
that the population mean exceeds 750. It also remains below the paper's reported
1092-step mean. No policy was selected or revised using these test outcomes.
The reused VAE, mixed data, full-frame preprocessing, sampled termination and
mean-latent inference make this an extension that reaches the solve criterion,
not an exact reproduction of the paper's complete protocol.

Reports: `artifacts/doom_refined_selected_test100.json`,
`artifacts/doom_original_matched30000.json`,
`artifacts/doom_random_matched30000.json`, and
`artifacts/doom_refinement_paired_comparison.json`. The frozen policy is runnable:

```bash
uv run python test_agent.py --env VizdoomTakeCover-v0 \
  --checkpoint_dir checkpoints/VizdoomTakeCover-v0/reproduction_refined_selected \
  --episodes 5 --no_video
```

The current WSL limits are 8 GB RAM / 8 CPU threads on a 32 GB / 16-thread host.
There was no active swapping and CPU capacity remained available during the
measured runs. 16 GB / 12 threads would provide headroom for larger VAE/data
jobs, but would require a restart; no WSL configuration changes were made.

## Longer training budget

The reference RNN trainer uses 400 epochs, batch 100, packed 500-step sequences,
carried LSTM memory, per-value gradient clipping at 1, and a decaying learning
rate. The shorter runs above therefore leave a substantial training-budget
difference. `train_rnn_packed.py` implements those training controls with explicit
episode resets, no latent targets across resets, physical death labels distinct
from timeouts, and separate complete-episode validation. Fragments beginning
mid-episode after stream partitioning receive no loss until the next true start.
The shuffled tail shorter than one batch is omitted each epoch. Posterior samples
are shared across adjacent chunk boundaries.

A two-epoch GPU pilot (1000 episodes, 485,587 frames) passed with finite losses;
the second epoch took 1.56 seconds of training plus validation. The longer run
uses all 14,631 unique historical training episodes and 900 new failures, preserving
the original 770 and new 100 validation episodes. It starts from the corrected
20-epoch model and Adam moments, then trains for 400 additional packed epochs.
This is continued training with the reference budget controls, not an exact
from-scratch reference replication. It saves the best held-out model separately
from the final model and immutable snapshots every 100 epochs.

Run status and arguments: `artifacts/doom_packed_long.status`,
`artifacts/doom_packed_long.log`, `artifacts/doom_packed_manifest.json`, and
`checkpoints/VizdoomTakeCover-v0/reproduction_packed_long/rnn.eqx.json`.

### Early stop and next refinement

The continued packed run was deliberately stopped after a fully saved **epoch
255 of 400**, rather than resumed to its original budget. Its best full-episode
held-out loss was **1.033261 at epoch 1** and never improved. At epoch 255,
training loss was 0.963839 and validation loss 1.106310. Both the best and last
models were frozen with matching VAE and metadata in
`reproduction_packed_stopped_255_best/` and
`reproduction_packed_stopped_255_latest/`. The last model's optimizer count was
verified against global step 29305; optimizer, history and RNG state are retained
for resumption. Stop reason and file hashes: `artifacts/doom_packed_early_stop.json`.

A paired posterior-sampled audit used the same 256 historical holdout episodes
and all 100 previous policy-failure holdouts, with seed 42 for all three models.
At a detection threshold of 0.5:

| World model | Historical death recall | New death recall | New live-frame false death rate |
| --- | ---: | ---: | ---: |
| Packed best, epoch 1 | 77.73% | 46% | 0.208% |
| Packed latest, epoch 255 | 54.69% | 40% | 0.116% |
| Frozen 840-step incumbent | 72.66% | 49% | 0.305% |

The later model reduced teacher-forced latent MSE and false alarms, but detected
fewer actual held-out deaths at this threshold. These death scores come from
weighted BCE and are not calibrated probabilities. The audit does not establish
which model produces a better controller; no new real-game score is available.
Reports: `artifacts/doom_packed_stop_audit_comparison.json` and the individual
`doom_packed_stop_*_audit.json` files.

The next iteration collects 1000 fresh training episodes from the frozen
incumbent using eight environments, CUDA inference, mean latents, no warmup,
and initial seed 50000. Collection survival statistics are training-data
statistics, not a new independent test result. The split retains all 870 prior
holdouts and reserves 100 of the new episodes. The planned refinement uses a
maximum of ten epochs at learning rate 0.0001, validation after each epoch, and
patience three. `train_rnn.py --save_best --early_stopping_patience 3` evaluates
the starting model as an eligible epoch-zero checkpoint, preserves matching
weights, optimizer and RNG for both best and last models, and stops if validation
fails to improve. Two integration tests exercise degrading refinement and an
improvement followed by three worse epochs; all 15 regression tests passed on
CUDA. Best-checkpoint selection precedes controller optimization. Reserved real
validation seeds 13000–13019 and
final test seeds 40000–40099 remain separate. Data-job status and provenance:
`artifacts/doom_refinement_round2_data.status` and
`artifacts/doom_refinement_round2_collection.json`.

Collection and encoding completed on 2026-10-03: 1000 episodes, 797,382 frames,
970 physical deaths and 30 timeouts. Collection survival was 797.38 ± 494.12;
this is a training-cohort statistic, not an independent controller test. The
selected pool has 3460 training and 970 validation episodes. All 4430 episodes
are unique, with no duplicate leakage, inconsistent lengths or internal terminal
labels. Reports: `artifacts/doom_refinement_round2_integrity.json` and
`artifacts/doom_refinement_round2_coverage.json`.

The short CUDA refinement stopped after epoch 6, selecting **epoch 3**. On its
fixed validation split the starting model scored 1.045809, best loss was
1.036670 and last loss was 1.037441. Best weights, matching optimizer and RNG
were frozen in `reproduction_refined_round2_selected_world/`; final weights
remain in `reproduction_refined_round2/`.
These losses use this run's split and aggregation and should not be compared
directly with the earlier packed run. Best and last checkpoints remain separate.
Real-game selection and the completed paired test are recorded below.

Paired posterior audits compared the selected world with the unchanged incumbent:

| Holdout cohort | Incumbent death recall | Refined death recall | Incumbent / refined live-frame false death rate |
| --- | ---: | ---: | ---: |
| Historical, 256 episodes | 72.66% | 76.17% | 0.430% / 0.480% |
| Previous failures, 100 episodes | 49% | 54% | 0.305% / 0.262% |
| Current policy, 100 episodes | 43% | 53% | 0.154% / 0.172% |

Using mean latents on the current-policy holdouts, recall improved from 46% to
55%, with false death rates 0.160% and 0.183%. Latent MSE also decreased in each
cohort. These are detection-threshold diagnostics, not gameplay results or proof
of calibrated death probabilities. Full reports:
`artifacts/doom_refinement_round2_audit_comparison.json`.

Two 500-generation CMA searches completed on the selected world at temperature
1.15, one with threshold death and one with sampled death. They share seed 63,
start-state data, population 64, 16 rollouts per candidate and batch 64. A separate
temperature comparison also completed on an unchanged copy of the incumbent world
at 1.0, 1.15 and 1.3, all with seed 64, sampled death, the original start-state
data, the same incumbent initialization and the same 500-generation budget.
The extra 1.15 run controls for the additional optimization budget; the untouched
840-step policy remains an additional baseline. At most two searches run at once.
Arguments, hashes and individual status paths:
`artifacts/doom_round2_controller_jobs.json`.
All five finished without search errors. Their best dream validation scores were
1153.72 (refined threshold), 1150.44 (refined sampled), and 1482.33 / 1222.08 /
967.42 (unchanged-world temperatures 1.0 / 1.15 / 1.3). These do not establish
real performance. Real validation compared each controller and the unchanged
incumbent under both mean and posterior inference on seeds 13000–13019; selection
preceded the reserved paired 100-game test. Supervisor status:
`artifacts/doom_round2_real_evaluations.status`.

## Final round-two real-game results (2026-10-03)

All twelve combinations used the same twenty validation seeds 13000–13019:

| Controller | Mean-latent validation mean | Posterior validation mean |
| --- | ---: | ---: |
| Refined world, threshold death, temperature 1.15 | 934.40 | 892.00 |
| Refined world, sampled death, temperature 1.15 | 718.40 | 612.75 |
| Unchanged world, sampled death, temperature 1.0 | 847.05 | 853.70 |
| Unchanged world, sampled death, temperature 1.15 | 876.60 | 668.40 |
| Unchanged world, sampled death, temperature 1.3 | **938.85** | 837.20 |
| Unchanged incumbent controller | 778.55 | 808.00 |

The predefined maximum-validation-mean rule selected the temperature-1.3 policy
with mean-latent inference. Its VAE, RNN, controller and selection provenance were
frozen in `reproduction_round2_real_selected/` before reserved test outcomes were
observed. Its world is identical to the incumbent world; this selected result
therefore concerns the separate temperature/controller experiment, not a new-data
world improvement. The refined threshold candidate was close on validation but
was not tested after selection. Twenty games and one CMA seed per condition do
not establish a general temperature ranking.

Both frozen policies then ran on the same 100 fresh test seeds 40000–40099:

| Policy | Mean ± population SD | Bootstrap 95% interval for mean |
| --- | ---: | ---: |
| Validation-selected temperature-1.3 policy | **775.85 ± 496.21** | 680.66–874.54 |
| Unchanged incumbent | **728.75 ± 483.70** | 635.61–825.00 |

Paired mean improvement was **47.10 steps**, with percentile bootstrap 95%
interval **−51.60 to +146.61** (50,000 resamples, seed 73400). The selected policy
survived longer in 52 games, the incumbent in 45, and three tied. This cohort
does not establish a reliable improvement. The selected sample mean exceeds the
paper's 750-step criterion, but its mean interval includes values below 750 and
the score remains below the paper's 1092 mean. The incumbent's earlier
840.06 ± 524.48 result on seeds 30000–30099 is retained separately; different
seed cohorts must not be treated as a paired comparison. Neither controller was
chosen or retrained using these final test outcomes.

Protocol remains a reused VAE with full-frame preprocessing, a controller bias,
mean real-game latents and sampled-death dream training, with no forced warmup,
a 2100-step cap and CUDA inference. These are extensions to the original paper.
Eight game workers preserve the serial calculation shapes and per-seed RNG;
replay checks matched existing serial outcomes. Fingerprints verified the frozen
models after both tests, including the unchanged incumbent controller.
Reports: `artifacts/doom_round2_selected_test100.json`,
`artifacts/doom_round2_incumbent_paired_test100.json`, and
`artifacts/doom_round2_paired_comparison.json`.

This is the requested stopping point. All experiment training and evaluation
processes have exited; no additional GPU work is queued. Original checkpoints,
the earlier incumbent, selected policy, refined best/last models, optimizer states
and datasets remain intact. No further loop, benchmark or video will run without
a new request. Resume instructions are in `artifacts/task_state.json`.

## GPU throughput checks (2026-10-03)

With two searches running, twelve samples measured 97–99% GPU activity,
roughly 2.6 GiB allocated VRAM, 55–62°C and a stable 2820 MHz core clock.
GPU activity measures time with a kernel executing; it does not measure peak
compute efficiency. A controlled benchmark on the same frozen world, initial
controller, starts and noise compared one and two processes after three warmup
generations. Each process measured eight generations with population 64,
16 rollouts and length 2100. A barrier synchronized the measurement windows;
each GPU stage was synchronized before timing. One process achieved 2.239
generations/second versus 1.923 combined with two, about 16% higher throughput
for serial searches. The dream stage accounted for about 94% of the single-job
GPU loop. Future jobs use one GPU process at a time for this workload. This is
a short benchmark, not a guarantee for different batch sizes or models.
Report: `artifacts/doom_search_concurrency_benchmark_synchronized.json`.

The real evaluator now supports `--workers 8`, with spawned games, per-seed
posterior RNG, explicit masked reseeding and reset LSTM states. Policy inference
and memory updates share one GPU call. Single-game calculation shapes are
preserved using `lax.map`: a direct `vmap` trial changed recurrent trajectories
and was rejected. Twenty mean-latent games matched the original frozen test
exactly in survival, rewards and action counts; eight posterior games matched
the serial evaluator exactly. In an eight-game benchmark with other searches
active, mean evaluation decreased from 18.943 to 14.887 seconds (1.27×).
These times include worker startup and compilation but exclude model loading;
they are not a full overnight speedup estimate. Seed/memory scheduling and
freezing explicit inference metadata passed regression tests. The GPU smoke
check now requests full multiplication precision for its known-value convolution
check, avoiding a false failure from reduced-precision rounding without changing
experiment inference precision.
Reports: `artifacts/doom_gpu_bench_mean_workers8_map.json`,
`artifacts/doom_gpu_bench_mean_reseed20_map.json`, and
`artifacts/doom_gpu_bench_posterior_workers8_map.json`.

## Reproducing and inspecting runs

```bash
uv sync --python 3.12
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
uv run python scripts/tools/check_gpu.py

uv run python train_rnn.py --env VizdoomTakeCover-v0 --epochs 20 --batch_size 32 \
  --output checkpoints/VizdoomTakeCover-v0/new_experiment/rnn.eqx
# Copy the matching VAE into new_experiment before controller evaluation.
uv run python scripts/tools/audit_doom.py --heldout \
  --rnn checkpoints/VizdoomTakeCover-v0/new_experiment/rnn.eqx
uv run python scripts/tools/audit_series_integrity.py \
  --manifest checkpoints/VizdoomTakeCover-v0/new_experiment/rnn.eqx.json

uv run python train_dream.py --env VizdoomTakeCover-v0 --strategy jax_cma \
  --checkpoint_dir checkpoints/VizdoomTakeCover-v0/new_experiment \
  --pop_size 64 --rollouts 16 --mini_batch_size 64 --generations 500 \
  --temperature 1.15 --seed 43
uv run python scripts/tools/evaluate_doom.py \
  --checkpoint-dir checkpoints/VizdoomTakeCover-v0/new_experiment \
  --episodes 100 --seed 30000 --workers 8 --output artifacts/new_experiment_test100.json
```

Use a fresh output name for each controller search. Exact completed-run arguments,
model fingerprints and histories are beside the checkpoints in
`checkpoints/VizdoomTakeCover-v0/reproduction_full/`. Keep the RNN JSON sidecar
with its checkpoint. Original model files were retained.

Validation: 13 regression tests passed, including packed-stream resets,
terminal-label alignment,
posterior temperature, death weighting, controller memory and terminal-step
survival scoring. All three optimizer paths passed short smoke runs; sequential
and spawned parallel inference were exercised. Ruff and whitespace checks passed.
The frozen refined policy also ran through `test_agent.py` at seed 30099 and
matched its separate evaluator's 250-step result.

Reference code: [Doom simulator](https://github.com/hardmaru/WorldModelsExperiments/blob/master/doomrnn/doomrnn.py),
[real Doom wrapper](https://github.com/hardmaru/WorldModelsExperiments/blob/master/doomrnn/doomreal.py),
[RNN training](https://github.com/hardmaru/WorldModelsExperiments/blob/master/doomrnn/rnn_train.py).

## Next iteration: vision audit and architecture comparison

CPU preparation for the new iteration is recorded in
[the vision experiment protocol](vizdoom_vision_experiment.md). The original
840.06-step incumbent and the completed paired round-two results remain
unchanged. The active goal now resumes bounded GPU experiments: CUDA preflight
passed and a serial current/reference VAE comparison started at 11:15 UTC on
2026-10-03. Progress and model provenance are recorded in the linked protocol
and `artifacts/doom_vision_round3_vae_jobs.json`.

Both 20-epoch pilots are complete (current held-out loss 45.2557, reference
46.0313). Because both were still improving, a serial continuation to at most
60 total epochs completed in fresh directories; see
`artifacts/doom_vision_round3_vae_extension_jobs.json`. No new real survival
result has been established.

The initial atlas shows the reused VAE preserving large approaching fireballs.
A fixed linear probe of its means on 100 separate newer holdout episodes gave
AUC 0.8872 for larger bright-color components and 0.7094 for smaller components.
These are color-based proxies without verified projectile labels; they support
investigating earlier/smaller visual cues but do not identify the gameplay
bottleneck. The shared data pool, reference VAE architecture and validated
training/encoding path support the running controlled comparison. No dream or
reconstruction result will substitute for real survival.

Both 60-epoch VAEs and the fixed vision diagnostics are now complete. Current
held-out VAE loss is 42.6414; reference geometry is 43.4174. Current reconstructs
the small audit cohort better but does not establish classification-proxy gains
and increases horizontal position error. Reference geometry scores worse on
both color-component proxies. Full paired intervals and limitations are in the
[vision protocol](vizdoom_vision_experiment.md#completed-feature-comparison-and-downstream-decision).
The next bounded test uses the fixed incumbent VAE and current epoch-60 VAE,
each with a fresh matched RNN/controller pipeline. The unchanged incumbent
policy remains the real survival control; all original checkpoints are retained.

The matched fresh RNNs and six 500-generation controller searches are complete.
Best RNN epochs were 15 (incumbent VAE) and 18 (current VAE), with matching
weights/Adam/RNG bundles verified and final states preserved. Current's RNN
missed more deaths than the fresh control on both fixed holdout cohorts,
despite fewer false alarms. These audits use corrected float32 posterior
inputs; legacy reports used float16 rounding. Neither model loss nor dream
scores establish a survival gain.

Real evaluation started at approximately 14:22 UTC on 2026-10-03. Fourteen
fixed policy/inference combinations receive 100 common validation games on
fresh seeds 60000–60099. The winner is frozen using validation only, then
tested against the unchanged mean-inference incumbent on reserved seeds
80000–80099. One GPU job runs at a time with eight game workers. Full protocol,
measured audit results and provenance are in the
[vision experiment record](vizdoom_vision_experiment.md#completed-fresh-rnns-and-death-audits).
All fourteen validation combinations and both reserved reports are now complete.
The best new policy averaged 467.51 validation steps; the unchanged incumbent
averaged 793.16 on the same seeds and was retained. The frozen selected policy
has identical controller parameters to the original and scored **817.91 ±
524.13** on test seeds 80000–80099, exactly matching the paired incumbent in
all 100 games. Mean bootstrap interval is [717.39, 922.52]; paired improvement
is zero. This iteration produced no improvement and remains below the paper.
The original 840.06 report is a different cohort and remains unchanged.

The next bounded pilot tests the preserved packed epoch-one best RNN against
the unchanged incumbent world, with fixed original VAE/tau 1.15 and four
matched 500-generation searches covering both termination modes. It does not
resume packed training. Proposed fresh validation/test ranges, guards and
limitations are recorded in the
[vision protocol](vizdoom_vision_experiment.md#next-bounded-slice-preserved-rnn-transfer).

CPU consolidation of the unchanged incumbent's three distinct reserved cohorts
(seeds 30000, 40000 and 80000, 100 games each) gives a descriptive mean
**795.57 ± 513.39** and cohort-stratified bootstrap mean interval
**[738.40, 854.28]**. All report weight fingerprints match the original frozen
incumbent and all 300 seeds are unique. Duplicate selected/paired copies are
excluded. This does not replace the original 840.06 benchmark or establish an
exact cross-study comparison: the oldest report lacks an explicit worker count
and inference field; its saved controller metadata/override establish mean
inference. Cohort protocols remain recorded and training uncertainty is excluded.
Artifact: `artifacts/doom_incumbent_3_cohort_summary.json`. No new games were run
and this descriptive analysis selects or tunes no policy.

## Final frozen-world comparison and stopping decision

All four frozen-RNN searches and ten real validation combinations completed.
The original VAE, controller architecture and temperature 1.15 stayed fixed;
both RNNs used the same incumbent controller initialization and CMA seed77.
Each entry is mean survival over the same 100 validation seeds 90000–90099.

| Frozen world / controller | Mean-latent inference | Posterior inference |
| --- | ---: | ---: |
| Incumbent / threshold | 825.38 | 745.97 |
| Packed best / threshold | 756.63 | 752.15 |
| Incumbent / sampled death | 802.56 | **879.74** |
| Packed best / sampled death | 742.60 | 772.87 |
| Unchanged original controller | 733.51 | 737.71 |

Validation selected the incumbent-world sampled-death controller with posterior
inference. Its world, policy, inference mode and all validation-report hashes
were frozen before the reserved tests. On 100 fresh paired seeds
110000–110099 it scored **853.53 ± 572.26**, versus **819.15 ± 478.46** for the
unchanged original mean-inference incumbent (population SDs). The paired mean
difference was **+34.38**, with 95% whole-game bootstrap interval
**[-85.29, +156.04]**; 47 wins, 52 losses and one tie. The selected mean's
interval is [743.72, 967.45]. These 50,000-resample intervals hold fitted
policies fixed and exclude training variability. A reliable gain is not
established. Test outcomes did not select or retrain a policy.

The selected candidate remains in
`checkpoints/VizdoomTakeCover-v0/frozen_transfer_round4_real_selected`;
the canonical original remains in `reproduction_refined_selected`. Keeping
the validation-selected candidate does not establish superiority on unseen
games. The packed best was evaluated as frozen weights; the deliberately
stopped epoch255 training run was never resumed. Its best has no saved best
optimizer; its latest weights, optimizer and RNG remain preserved.

Artifacts: `artifacts/doom_frozen_transfer_round4_real_evaluation_result.json`,
`artifacts/doom_frozen_transfer_round4_frozen_selection.json`, and
`artifacts/doom_frozen_transfer_round4_paired_comparison.json`.

The unchanged incumbent's four distinct reserved cohorts (30000, 40000, 80000
and 110000, 100 games each) give **801.47 ± 504.99** across 400 unique games,
with cohort-stratified bootstrap mean interval **[752.44, 851.16]**. All three
weight fingerprints match across the reports. Duplicate paired copies are
excluded. This descriptive consolidation replaces neither the original
**840.06 ± 524.48** cohort nor its protocol; the oldest report lacks explicit
worker/inference fields, with mean inference established by its saved metadata
and override. No additional games were run for this analysis. Artifact:
`artifacts/doom_incumbent_4_cohort_summary.json`.

The stopping decision uses the accumulated outcomes:

| Completed loop | Selected minus unchanged incumbent, paired steps | 95% interval |
| --- | ---: | ---: |
| Fresh data/refinement and temperature comparison, round2 | +47.10 | [-51.60, +146.61] |
| Vision and matched fresh downstream training, round3 | 0.00, unchanged incumbent retained | [0.00, 0.00] |
| Frozen RNN and termination comparison, round4 | +34.38 | [-85.29, +156.04] |

Round3's zero is an identical-policy check: all twelve new combinations lost
to the incumbent on validation, so it is not evidence that other policies
have zero uncertainty. The current VAE pipeline did outperform its matched
fresh incumbent-VAE controls by 169.75–275.81 validation steps across the six
CMA-seed/inference comparisons. Both fresh pipelines lost to the original
incumbent; that comparison cannot isolate the VAE from RNN training history.
The VAE result should not be described as an isolated VAE failure.

Across these follow-ups, fifteen 500-generation controller searches, new
policy-relevant data, short RNN refinement, two 60-epoch VAE comparisons and
matched fresh downstream models produced no reliable improvement on the
reserved real-game comparisons. Long packed training also failed to improve
held-out loss after epoch1. Continuing small changes within these tested
families has diminishing measured returns, so this effort stops here. This is
an empirical resource decision, not a claim that 853 steps is a fundamental
ceiling or that every possible future experiment will fail.

The paper reports **1092 ± 556** at temperature 1.15 over 100 real games
([primary paper](https://worldmodels.github.io/#cheating-the-world-model)).
Our environment/preprocessing, sampled frame pool, training histories,
initialization and affine controller differ from the reference procedure;
round2's on-policy data is an extension. Reconstruction loss, weighted death
scores and dream scores do not establish paper-level real performance. The
remaining protocol differences are recorded in the linked vision protocol.

All supervisors exited and final CPU analysis completed. The GPU is released
from this repository's work. The five-minute follow-up is paused after
completion; `artifacts/task_state.json` records consumed seeds, candidate and
incumbent paths, and a future-resume boundary. A future GPU experiment needs a
new request; completed test seeds must not become tuning or validation seeds.
Completion verification is in `artifacts/doom_experiment_completion_audit.json`.

## Round 17: Sharper packed RNN transfer failure (2026-10-14)

Round 17 tested whether the preserved packed-sequence own-world RNN deliberately
stopped at epoch 255 (`reproduction_packed_stopped_255_latest/rnn.eqx`) could
produce a stronger dream-evolved controller. Packed training was **never
resumed** (`stopped_early` remains intact). Relative to epoch 1, epoch 255
substantially lowered teacher-forced training loss (including death BCE from
`0.02456` to `0.00153`), while reducing held-out death recall at threshold 0.5
(`54.69%` historical / `40%` new vs `72.66%` / `49%` for the canonical
incumbent).

Two 250-generation CMA-ES searches at temperature 1.15 (population 64, 16
rollouts per candidate, seed 98, `frozen_transfer_round17_packed_epoch255_s98`)
produced sharply higher dream validation scores than the incumbent's `1243.48`:

- **Sampled death (`controller_frozen_s98_sampled250.npz`):** dream validation
  **1531.00** (generation 220).
- **Threshold death (`controller_frozen_s98_threshold250.npz`):** dream
  validation **1397.78** (generation 250).

Real-game validation on 80 fresh seeds (`260000–260079`) showed all five
packed-255 policy/inference variants trailing the unchanged canonical incumbent:

| Policy / inference mode | Real validation mean (80 games, `260000–260079`) |
| --- | ---: |
| Unchanged canonical incumbent (mean inference) | **792.23** |
| Packed-255 sampled death, posterior inference | 716.96 |
| Packed-255 threshold death, posterior inference | 709.56 |
| Packed-255 threshold death, mean inference | 703.81 |
| Packed-255 sampled death, mean inference | 670.86 |
| Packed-255 zero-shot incumbent transfer, mean inference | 576.23 |

*Protocol disclosure:* Despite losing real validation (`716.96` vs `792.23`),
the highest-scoring packed-255 candidate (sampled death, posterior inference)
was still evaluated against the unchanged incumbent on 100 reserved test seeds
(`270000–270099`):

| Frozen policy | Mean ± population SD (100 games, `270000–270099`) | Bootstrap 95% CI |
| --- | ---: | ---: |
| Packed-255 sampled death (posterior) | **763.31 ± 433.26** | [678.93, 848.78] |
| Unchanged canonical incumbent (mean) | **817.87 ± 497.64** | [721.54, 917.95] |

- **Paired difference (packed-255 minus incumbent):** **−54.56 steps**, whole-game
  paired bootstrap 95% CI **[−167.76, +55.44]** (50,000 resamples, seed
  `172700`; 44 wins, 55 losses, 1 tie; packed-255 min 113, max 2082, 0 timeouts).
- **Interpretation guardrail:** Because the paired 95% interval
  `[−167.76, +55.44]` spans zero, Round 17 does **not** prove statistically
  significant harm. Rather, alongside Round 3 (60-epoch VAEs cutting fatal-frame
  pixel MSE by ~25% while fresh-RNN survival fell to `409.55–467.51`), it illustrates
  a cohort dream-to-real transfer failure where optimizing an imperfect
  simulator's fit can raise dream scores (`1531.00`) without improving — and
  here coinciding with lower — real survival.

Artifacts: `artifacts/doom_frozen_transfer_round17_controllers_result.json`,
`artifacts/doom_frozen_transfer_round17_frozen_selection.json`,
`artifacts/doom_frozen_transfer_round17_paired_comparison.json`, and
`artifacts/doom_frozen_transfer_round17_completion_cpu_audit.json`.

## Five-cohort pooled own-world consolidation (500 unique seeds)

Pooling all five disjoint 100-game reserved cohorts evaluated with the single
canonical own-world incumbent (`checkpoints/VizdoomTakeCover-v0/reproduction_refined_selected/`,
verified by identical VAE/RNN/controller hashes across cohorts and excluding
duplicate Round 3 paired copies):

| Cohort | Reserved seeds | Episodes | Mean ± population SD |
| --- | --- | ---: | ---: |
| Refinement initial test (Phase 31) | `30000–30099` | 100 | 840.06 ± 524.48 |
| Round 2 paired control | `40000–40099` | 100 | 728.75 ± 483.70 |
| Round 3 retained control | `80000–80099` | 100 | 817.91 ± 524.13 |
| Round 4 paired control | `110000–110099` | 100 | 819.15 ± 478.46 |
| Round 17 paired control | `270000–270099` | 100 | 817.87 ± 497.64 |
| **Pooled (5 unique cohorts)** | **500 unique seeds** | **500** | **804.75 ± 503.57** |

- **Pooled uncertainty:** SE **22.54**, min 97, median 691.5, max 2100, 17
  timeouts; cohort-stratified 50,000-resample bootstrap 95% CI
  **[761.57, 849.05]**.
- **Scope and credibility qualifications:**
  - The 95% interval `[761.57, 849.05]` quantifies **seed sampling uncertainty
    for one fixed checkpoint** across 5 disjoint 100-game cohorts (including one
    cohort, `40000–40099`, that scored `728.75`, below `750`). It does **not**
    measure variance across independent end-to-end training runs.
  - Round 4's validation-selected candidate (`853.53 ± 572.26` on
    `110000–110099`, paired `+34.38 [−85.29, +156.04]`) is a different checkpoint
    tested on one 100-game cohort with a paired interval crossing zero; it is
    kept out of headline claims in favor of the 500-seed canonical incumbent.
  - **Remaining protocol differences from Ha & Schmidhuber (2018):** our
    own-world pipeline uses (1) full-frame 480-row OpenCV resize rather than
    top-400 crop + legacy `scipy` bytescale/uint8 wrap; (2) physical discrete
    action without a `restart` bit in the RNN; (3) 20-epoch unconcatenated
    training + 12-epoch failure-data fine-tuning rather than a 400-epoch
    500-step stream RNN; and (4) a 1,089-parameter affine (biased) controller
    with sampled-death dreams and mean-latent real inference rather than a
    1,088-parameter bias-free controller with threshold-death dreams and
    posterior inference. Closing these four protocol deltas on our own V/M
    models is left as future work.
  - **Local rollout data note:** During October 17, 2026 disk cleanup, local
    raw/processed rollout directories (`data/rollouts/*` and `data/series/*`)
    were deleted to reclaim ~26 GB. Frozen checkpoints
    (`checkpoints/VizdoomTakeCover-v0/reproduction_refined_selected/`) remain
    intact for evaluation; retraining an own-world VAE/RNN from scratch
    requires re-collecting rollouts first.

## Cross-references and provenance

- **Verified data & reproduction commands (171/171 hashes verified):** All pooled
  Track A and Track B headline metrics are recomputed from saved per-game
  records by `scripts/tools/verify_vizdoom_results.py` into
  [`docs/data/vizdoom_verified_results.json`](data/vizdoom_verified_results.json):
  - Standalone verify without gitignored `artifacts/`:
    `uv run python scripts/tools/verify_vizdoom_results.py --verify-summary docs/data/vizdoom_verified_results.json`
  - Full rebuild from local `artifacts/`:
    `uv run python scripts/tools/verify_vizdoom_results.py`
- **Track A visual diagnostics (generated by `scripts/tools/generate_vizdoom_media.py`):**
  - [`docs/assets/vizdoom/solved_agent_seed30000.gif`](assets/vizdoom/solved_agent_seed30000.gif)
    (live matched seed `30002`, solved `888` steps with `max P(death) = 0.991`)
  - [`docs/assets/vizdoom/solved_vs_broken_grid.png`](assets/vizdoom/solved_vs_broken_grid.png)
    (5×3 before/after keyframes & `R_Pred`/`P(death)` traces: solved `888` vs Nov 2025 broken `338`)
  - [`docs/assets/vizdoom/dream_vs_reality_progression.png`](assets/vizdoom/dream_vs_reality_progression.png)
    (Nov 2025 → Iter 1 → Refined Incumbent → R17 sharper 255-ep RNN)
- **Track B (imported public world, `fd982b9`, Rounds 5–42):** See
  [Supplied-Model Reference Audit](vizdoom_reference_audit.md) for the JAX
  weight port (`max |diff| <= 1.34e-5`), `doom-py 0.0.15` vs `ViZDoom 1.2.4`
  compatibility findings (`skill=5→4`, `BGR24` `+755.07`), 3,000-game `w0`
  calibration (`959.22 ± 555.80`), skeptic checks, and the Rounds 5–42 closure.
- **Chronological audit log (Phases 1–36 & Rounds 5–42):** The canonical
  chronological log — including the full Round 13–16 audit trail previously
  duplicated across all three documents — is kept once in
  [World Models Results Log](results_log.md).
- **Round 3 vision protocol:** [VizDoom Vision Experiment](vizdoom_vision_experiment.md).
- **Historical provenance tag:** The pruned Round 13–16 versioned provenance
  fork scripts (`_v2`, `_subspace`, `_subspace_v2`) remain preserved verbatim
  at annotated git tag `archive/vizdoom-r1-r16-provenance` (commit `055abf2`).
