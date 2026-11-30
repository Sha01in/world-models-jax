# Supplied-model reference audit

This diagnostic port loads the authors' public Doom VAE, RNN and controller
without a TensorFlow installation. It is separate from the reproduction's
trained checkpoints and evaluation pipeline. Loading supplied weights does not
reproduce training or establish the paper's 1092-step real-game mean.

The reference files come from
[`hardmaru/WorldModelsExperiments`, revision
`fd982b9691a941b52c6addbde29bc801ca6202c8`](https://github.com/hardmaru/WorldModelsExperiments/tree/fd982b9691a941b52c6addbde29bc801ca6202c8/doomrnn).
The downloader saves source URLs, byte counts and SHA-256 fingerprints in a
manifest. It preserves existing files and rejects modified or unrecognized
files. Downloads, weights and generated audit reports remain ignored by Git.

The port explicitly handles:

- TensorFlow's LSTM gate order, forget-bias offset and restart input/state reset.
- The factorized mixture-head layout and unclamped reference log standard deviations.
- NHWC-to-CHW encoder flattening and transpose-convolution kernel orientation.
- Native-frame cropping and the original SciPy RGB bytescaling/byte-cast behavior.

The last point is easy to misread: the old resize function returns bytes before
the wrapper computes `((1.0 - obs) * 255).round().astype(np.uint8)`. The final
cast wraps modulo 256; applying the expression to normalized floats produces
different pixels. A test executes the pinned legacy preprocessing functions
on three native images and checks byte-for-byte agreement. The harness uses
equivalent replacements for removed `np.float`, `ndarray.tostring` and
`Image.isImageType` APIs. Both paths use the installed Pillow; this is not a
comparison against the historical Pillow runtime.

## Reproduce the checks

From the repository root in the configured Linux/WSL virtual environment:

```bash
.venv/bin/python scripts/tools/fetch_doom_reference.py \
  --output-dir artifacts/doom_reference_round5/fd982b9

JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=4 \
  .venv/bin/python -m unittest tests.test_doom_reference -v

JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=4 \
  .venv/bin/python scripts/tools/audit_doom_reference_port.py \
  --reference-dir artifacts/doom_reference_round5/fd982b9 \
  --output artifacts/doom_reference_round5_port_cpu_audit_checked.json
```

The preprocessing comparison skips when the optional downloaded legacy source
is absent. The model audit requires the completed, fingerprint-checked download
and refuses to replace an existing report. Use a new output filename for a
later audit.

## Measured results, 2026-10-03

All 39 CPU unit tests passed, including the three reference tests and their
legacy preprocessing comparison. The full supplied-weight CPU audit also passed
against independent NumPy convolutions, transpose-convolution scatter additions
and recurrent equations:

| Calculation | Maximum absolute difference |
| --- | ---: |
| Encoder means, three synthetic frames | 0.0000008345 |
| Encoder log variances, three synthetic frames | 0.0000019074 |
| Decoder, one synthetic latent vector | 0.0000002980 |
| Recurrent states, 128 steps including restarts | 0.0000133514 |
| Controller actions on those states | 0.0000107884 |

The local report records the downloaded-file fingerprints, port/test source
fingerprints and tolerances. These checks establish numerical agreement with
independent implementations of the reference equations, not with a running
TensorFlow 1.8 session. The historical Pillow version, scenario/engine equality
and provenance of the exact checkpoint used for the paper's reported score
remain unverified. No real-game performance evaluations or training runs were
launched for this audit; there is no new measured real-game performance result.

The next diagnostic boundary is to verify the reference environment and
observation/action/recurrent-state timing before evaluating the supplied
controller on fresh seeds. That comparison should identify protocol differences
before changing our trained models.

## Reference environment comparison, round 5

The renewed goal is to match or exceed the paper's 1092-step mean. Earlier
stopping on diminishing returns remains a historical decision; it does not
complete this stricter goal. Original checkpoints and all consumed test cohorts
remain preserved.

The pinned `gym-doom` configuration and `doom-py` 0.0.15 distribution revealed
these differences from our prior pipeline:

| Setting | Reference recipe | Prior reproduction |
| --- | --- | --- |
| Effective difficulty | Original request5 clamped to4 by doom-py | 4 in installed config |
| Effective native color order | Old BGR24 emits RGB bytes | Modern RGB24 |
| Native image handling | Crop to first 400 rows, legacy resize/cast | Full-frame OpenCV resize |
| Episode start time, runtime getter | 14 | 1 |
| Engine timeout, runtime getter | 2100 | 0; wrapper caps at 2100 actions |
| Render HUD, config | True | False |
| Action threshold | 0.3333 | 0.3 |
| Controller | Bias-free `tanh([z,c,h] @ w)` | Affine controller |
| RNN input | Latent, raw action, restart | Latent and physical action in canonical mode |
| Game assets | Freedoom 0.10.1 from original download recipe | Installed ViZDoom assets |

The Take Cover WAD is identical in both packages, SHA-256
`6fcd3c50c7f303628a9c36f1af68dd5b683c56a81302cd1118f569dbb6637990`.
The Freedoom WAD differs: reference
`113ea2d9677074f54cbde29b8f739629f438ed20e3b1d3ba69c9478318ea504d`,
installed `729f100448d0b48e12ecc8004e096a9ea6df024467d962f002bb286805be3a8e`.
The pinned archive is inspected without installing old bindings, and selected
members are read without extracting arbitrary archive paths. The installed
engine has no difficulty getter; difficulty is a recorded setter/config request,
not a runtime readback. Other available getters, button order and one-step action
mapping were checked in live CPU environment smoke tests on seeds 120998/120999.

The first performance comparison was a fixed supplied-model diagnostic on 100
fresh games, seeds 120000–120099, with eight workers and no warmup. Policy choice
comes from the supplied file, not these outcomes. It preserves the reference
order: choose an action from current `z,c,h`, consume `z,raw action,restart` in
the RNN, then obtain the next game observation. Posterior noise and controller
arithmetic use FP64; VAE/RNN use FP32 with highest multiplication precision.
Independent JAX keys and actual game seeds are explicit per game. This differs
from the legacy NumPy/Gym streams and its game-seeding behavior. The installed
ViZDoom engine also differs; this is a port of the source recipe, not an exact
historical-runtime replay. Reports record actual controlled actions and reward
separately. A CPU check with a 32-tic timeout and start time14 completed32
actions, from engine tick14 through46, earning32 points. That check did not
show a timeout accounting mismatch.

Each validated episode is saved immediately, with frozen source/input hashes,
action counts and death/timeout labels. Recovery schedules only unfinished seeds
and requires the same frozen protocol. Future own-controller validation seeds
130000–130099 and final test seeds 140000–140099 are reserved separately; the
seed inventory must be rechecked before dispatch. Supplied-policy diagnostics
do not establish reproduction of our training or complete the model goal.

The literal skill5 port completed at **119.42 ± 38.97** over those100 games,
all deaths, mean bootstrap95% **[112.33,127.50]**. This is a preserved diagnostic
failure, not the faithful reference benchmark: inspection of the hash-pinned
`doom-py` source showed `setSkill(5)` clamps to4, passes `-skill4`, and the CLI
maps that to its fourth difficulty. Current ViZDoom clamps only above5 and
passes `-skill5` for the same API call. The portable wrapper now requests4 to
preserve effective difficulty. This source-based correction precedes a second
fixed-model diagnostic on the same100 seeds; no controller is selected from
those results. Both inputs/configuration and code fingerprints are retained.
The original prior reproduction already requested effective4; its difficulty
should not be described as different from the legacy environment. The skill4
control still using modern BGR completed **236.13 ±117.25**, all100 deaths.

Further source inspection found that the legacy renderer's nominal `BGR24`
places red, green and blue at offsets0,1,2, while current BGR24 uses2,1,0.
Modern **RGB24** preserves the original effective bytes. A CPU probe of three
reference frames independently supports that correction: supplied-VAE mean
reconstruction SSE is58.49–59.41 with modern BGR versus0.29–0.73 after swapping
toRGB; normalized inversion performs much worse. These are diagnostics, not
survival evidence. The correct comparison keeps effective skill4 and changes
only this source-verified color mapping, again with frozen models and the same
diagnostic seeds. The previous skill4/BGR source files were fingerprint-checked
and archived before the correction. Our prior reproduction already used modern
RGB, so this fixes reference-port compatibility rather than an RGB/BGR bug in
the original trained pipeline.

Tools: `scripts/tools/fetch_doom_reference_assets.py`,
`scripts/tools/evaluate_doom_reference.py`; local preparation
`artifacts/doom_reference_round5_preparation.json`, supervised job
`artifacts/run_reference_round5_control.py`, and intended report
`artifacts/doom_reference_round5_supplied_real100.json`. CUDA preflight is
required before dispatch and only one GPU job may run at a time. The corrected
supervisor/report are `artifacts/run_reference_round5_corrected_control.py` and
`artifacts/doom_reference_round5_supplied_effective_skill4_real100.json`;
the source/uncertainty audit is `artifacts/doom_reference_round5_difficulty_migration.json`.
The color-corrected supervisor/report are
`artifacts/run_reference_round5_rgb_control.py` and
`artifacts/doom_reference_round5_supplied_effective_rgb_real100.json`;
source audit `artifacts/doom_reference_round5_color_migration.json` and CPU
frame diagnostics `artifacts/doom_reference_round5_pixel_probe.json`.

The effective skill4/RGB diagnostic completed **eight games at 1083.88
± 526.27**, seeds 120000–120007, all deaths and no timeouts. All eight had
reward equal to controlled actions. This small diagnostic uses supplied author
weights and does not establish the paper's100-game result or a reproduction of
our training. Its report is `artifacts/doom_reference_round5_error_diagnostic8.json`.
The separate100-game attempt stopped at the reward-versus-step validation
check after preserving one valid episode, seed120002 with244 steps. The
offending record was not saved, and the eight-game replay did not reproduce
the error. The failure's cause remains unresolved; worker reassignment is a
candidate to inspect, not an established diagnosis. The full corrected-color
benchmark is incomplete, and no assertion has been relaxed to claim a result.

To prepare a fresh local reference directory and run the evaluator from the
repository root:

```bash
.venv/bin/python scripts/tools/fetch_doom_reference.py \
  --output-dir artifacts/doom_reference_round5/fd982b9
.venv/bin/python scripts/tools/fetch_doom_reference_assets.py \
  --output-dir artifacts/doom_reference_round5/doom_py_0015
.venv/bin/python scripts/tools/check_gpu.py
.venv/bin/python scripts/tools/evaluate_doom_reference.py \
  --reference-dir artifacts/doom_reference_round5/fd982b9 \
  --asset-dir artifacts/doom_reference_round5/doom_py_0015 \
  --output artifacts/doom_reference_round5_supplied_effective_rgb_real100.json \
  --episodes 100 --seed 120000 --workers 8 --difficulty 4 --color-order rgb
```

The commands document the diagnostic cohort already used here. Before a new
experiment, audit seed overlap and reserve a separate cohort. Existing partial
reports require matching input and source fingerprints; changed protocols need
a separate output. Downloaded weights, assets, logs and detailed reports remain
local under the ignored `artifacts/` directory. Never resume the packed run
deliberately stopped at epoch255.

Commit validation: all 41 tests passed on CPU, including per-seed RNG/memory
reset, recovery callbacks, reference policy timing, button mapping and timeout
labels. Ruff lint/format checks and `git diff --check` passed. These checks do
not resolve the preceding real-game evaluation failure described above.

## Full reference replay and controller refinement

A new full replay of the same fixed models and diagnostic schedule completed
all100 games on120000–120099: **991.20 ± 506.48**,98 deaths and2 timeouts.
Every reward equalled its controlled action count, and the first eight records
exactly matched the separate eight-game replay. The preceding scoring failure
did not recur; its original offending record is unavailable, so its cause
remains unresolved. An unchanged scoring assertion accepted both complete
2100-action timeouts. The current evaluator captures future failing records
separately from validated partial reports and refuses blind failure recovery.

The fixed-policy mean's whole-game bootstrap95% interval is
**[893.45,1091.04]**. Against the preserved effective-skill4/BGR control on the
same seeds, the effective-RGB correction adds **755.07** steps on average,
with paired95% **[662.22,850.52]**. These50,000 resamples, seed74121, condition
on fixed policies and exclude training variability. Neither the mean nor this
diagnostic establishes the requested1092-step performance of our trained model.
The public controller checkpoint is not proven to be the exact checkpoint
behind the paper's reported result, and engine/RNG/Pillow differences remain.

Report: `artifacts/doom_reference_round5_error_capture100.json`, SHA-256
`ebd003d07721c96308a9f12b4e763287a9ddbc2a34ef3b080661445be21bde27`.
CPU analysis: `artifacts/doom_reference_round5_rgb_analysis.json`. All frozen
input/source fingerprints passed before editing the evaluator; the exact
four source files also match the preserved
`artifacts/doom_reference_round5/source_snapshots/rgb_before_validator_fix/`.

The next bounded comparison trains a controller on the imported frozen public
world. It does not claim newly trained VAE/RNN weights. Settings are
temperature1.15,500 CMA generations,population64,16 trials per candidate,
candidate batch64,initial sigma0.02,seed91,starting from the public controller.
The controller has1088 bias-free weights over `[z,c,h]`; it sends raw actions
and an initial restart flag into the RNN. Latent/control arithmetic usesFP64,
the RNN usesFP32, and multiplication precision is highest. Dream death requires
a strictly positive logit, the terminal action earns one point, and invalid
active trajectories cause a failure rather than receiving a survival score.

Start distributions come from the reference `initial_z.json`, divided by10000.
A fixed shuffled90/10 split of start indices separates training from dream
validation. Candidates share16 starts and noise streams within each generation;
every10 generations, the population's best candidate and CMA mean face64 fixed
held-out dream rollouts. The initial policy remains eligible as the best
checkpoint. Best and latest policies, CMA optimizer, NumPy RNG and next JAX key
are retained. Dream validation is a training check, not proof of real transfer.

`scripts/tools/train_doom_reference_controller.py` and
`src/doom_reference_training.py` implement this comparison. All45 CPU tests
passed before GPU dispatch, including independent scalar rollout/state/action
checks, strict zero-logit survival, and an isolated actual-CMA checkpoint test
that reproduces the next population after restoring optimizer and RNG state.
CUDA matrix multiplication and convolution backward preflight passed. One GPU
job is supervised by `artifacts/run_reference_round5_controller_search.py`;
checkpoints are in
`checkpoints/VizdoomTakeCover-v0/reference_round5_controller_s91/`.

Real selection will compare distinct best/final/controller and posterior/mean
combinations on20 fresh validation games130000–130019, deduplicating identical
policies in the same inference mode. Freeze the validation winner before100
reserved tests140000–140099 and evaluate the supplied reference control on
those same test seeds for a paired comparison. The rest of the reserved
validation range remains unused. Re-audit seeds immediately before dispatch;
test outcomes must never choose or retrain a policy. The new evaluator checks
controller/world fingerprints and records inference mode and evaluation role.
Its additional isolated CPU test passed for mismatched-world rejection,
failed-record preservation, mean inference metadata, and refusal to blindly
resume a captured failure. The original840.06 result and all original
checkpoints remain preserved; packed training stopped at255 must not resume.

The search completed500 generations with input/source and checkpoint hashes
verified. Best held-out dream score was **1162.40625 at generation270**, versus
initial1110.796875; final CMA mean scored961.53125. This is an own controller
update on an imported public world, with real performance still unproven.
Best policy SHA-256:
`4bab7eabccabdc4cc259de156a7bcabb0b6c0a5cedf768f630242f29db4c4525`;
final policy:
`968bd53f8d66500be1891180f98b657ecd91095b6bdc2226567ddbf4723ea9c8`.
Optimizer/RNG and all originals passed preservation checks. Search result:
`artifacts/doom_reference_round5_controller_s91_result.json`.

The serial real supervisor `artifacts/run_reference_round5_real_evaluations.py`
completed six distinct validation combinations. Each completed report
must match its policy, inference, role, seeds, frozen inputs and source. Valid
partial reports recover unfinished seeds; captured failures require diagnosis.
`artifacts/doom_reference_round5_frozen_selection.json` records selection
and fingerprints before tests. Final job result will be
`artifacts/doom_reference_round5_real_evaluation_result.json`. Neither those
pending test results nor dream improvement currently proves the1092-step objective.

All six real validation reports passed independent CPU checks for exact seeds,
game records, summaries, policy/inference and frozen input/source hashes:

| Frozen controller | Posterior mean ± population SD | Mean-latent mean ± population SD |
| --- | ---: | ---: |
| Supplied reference | 877.75 ± 478.91 | 854.50 ± 400.92 |
| Best dream checkpoint, generation270 | **958.05 ± 596.39** | 918.85 ± 523.56 |
| Final CMA mean, generation500 | 697.65 ± 285.45 | 772.75 ± 353.09 |

The maximum20-game validation mean selected generation270 with posterior
inference. Selection was frozen at2026-10-03T21:39:24.496998Z before its reserved
100-game test began. Test seeds140000–140099 are also used for the unchanged
supplied posterior control. No test outcomes choose a policy. The validation
lead of80.30 steps is not an independent test improvement.
Its descriptive paired whole-game bootstrap95% interval is[-111.75,+281.35];
the selected validation mean's interval is[702.45,1226.75] (50,000 resamples,
seed74130). These intervals hold policies fixed and do not correct for choosing
the winner on these same20 games or for training variability. The validation
lead alone does not establish a reliable gain. CPU analysis:
`artifacts/doom_reference_round5_validation_uncertainty.json`; it read no test
outcomes and did not change the frozen selection.

`src/doom_reference_results.py` checks complete, unique game cohorts and
recomputes survival summaries. The CPU-only completion tool additionally
recomputes selection from validation, verifies frozen report/input/source
hashes and selection timing, and jointly resamples whole games for selected,
control and paired-difference95% intervals. Run it after both test reports
and the final supervisor result exist:

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=4 .venv/bin/python \
  scripts/tools/summarize_doom_reference_results.py
```

The default output is `artifacts/doom_reference_round5_paired_comparison.json`;
existing analyses are preserved. It records own-controller versus imported
world provenance and leaves goal completion for review. Its isolated fixtures
reject changed validation selection, missing games, wrong rewards/summaries
and mismatched paired worlds, and verify paired intervals with known gains.

The selected generation270/posterior controller has now completed all100
reserved games140000–140099 at **1035.22 ± 550.45**,92 deaths and8 timeouts.
Its fixed-policy whole-game bootstrap95% mean interval is **[929.91,1144.23]**
(50,000 resamples,seed74140). The100-game observed mean does not meet1092;
an interval containing the paper's mean does not prove the requested target.
This is our controller update on imported frozen public VAE/RNN weights.
All exact seed/game records, means/SDs, input/source fingerprints and agreement
with the frozen validation policy passed independent CPU checks in
`artifacts/doom_reference_round5_selected_test100_cpu_audit.json`. Report SHA-256:
`5378ec02257be63e2978a84eb3e03558de80f5e2574fe0e039b89d36968893db`.
The supplied posterior policy's paired100-game control completed at
**955.39 ± 541.20**,93 deaths and7 timeouts. Selected-minus-control mean gain
is **+79.83**, with paired whole-game bootstrap95% **[-22.26,+183.00]**;
48 wins,43 losses and9 ties. The control mean's interval is[850.09,1061.53].
These50,000 joint resamples use seed74140 and hold both policies/world fixed;
they exclude training variability and historical engine/RNG differences.
A reliable gain is not established, and1035.22 remains below1092.

The final CPU audit independently recomputed the validation-only winner,
verified all six validation reports and both exact100-game test cohorts,
checked report/world/source hashes and selection timing, and confirmed the
controller is an own update on imported public world weights. Artifact:
`artifacts/doom_reference_round5_paired_comparison.json`. Both supervisor and
evaluation child exited, and the GPU compute-process query was empty before
the next guarded experiment. Original checkpoints remain intact.

## Controlled temperature follow-up

The pinned public source sets dream temperature1.25
([source](https://github.com/hardmaru/WorldModelsExperiments/blob/fd982b9691a941b52c6addbde29bc801ca6202c8/doomrnn/doomrnn.py#L24)),
whereas the paper's strongest reported result uses1.15. The paper's temperature
effect is not monotonic:1.30 transferred worse than1.15
([paper](https://worldmodels.github.io/#cheating-the-world-model)). A matched1.25
comparison is a source-motivated hypothesis, not a guaranteed improvement.

`artifacts/doom_reference_round6_temperature_protocol.json` fixes the next
bounded comparison before dispatch. Only temperature and output path differ
from the1.15 search: the public world, starting policy, CMA seed91,sigma0.02,
500 generations,population64,16 trials,candidate batch64 and fixed64-dream
validation every10 generations stay identical. The frozen1.15 generation270
policy is retained as a control. Using64 dream validation rollouts still
differs from the paper's1024-rollout checks; this matched comparison isolates
temperature within one training realization, not general superiority.

Four distinct policies—supplied, frozen1.15 best, new1.25 best and new1.25 final—
use posterior inference on80 fresh validation games130020–130099, with
identical parameter/inference combinations deduplicated. The larger cohort is
motivated by the wide20-game validation interval. Only a newly updated1.25
policy that wins validation against both controls will be frozen for100 new
test games150000–150099, paired with the frozen1.15 policy on those same seeds.
Retaining an unchanged control will not trigger another100-game test of that
same policy to seek a lucky mean. No test outcomes select training settings,
checkpoint or inference mode.

The CPU seed precheck found no overlap with2084 recorded unique real seeds;
it consumes no games and must be repeated before dispatch. The prepared
launcher `artifacts/run_reference_round6_temperature_search.py` refuses to
start until the current paired reports and independent CPU comparison are
complete, the prior processes have exited and the exclusive GPU lock is free.
It then requires CUDA preflight, current source/input hashes, preserved
controls, and a fresh output path; it retains best/final, CMA optimizer and RNG.
Its CPU `--check-only` correctly returned not-ready while the existing paired
evaluation was live. Lint/format passed. Preparation started no GPU job, and
evaluation sources were left unchanged during that preparation.

After the completed paired CPU audit and confirmed prior process exit, the
guarded1.25 search completed all500 generations. Its best fixed held-out dream
score was889.296875 at generation210, versus initial768.1875; the final
checkpoint scored698.296875. Independent CPU checks verified checkpoint,
optimizer and RNG preservation, matched dream starting indices, and unchanged
world/source fingerprints and original checkpoints. Artifact:
`artifacts/doom_reference_round6_training_cpu_audit.json`. Dream scores at
different temperatures do not establish real survival performance.

All four posterior-inference policies completed the same80 validation games
on seeds130020–130099. CUDA preflight passed before evaluation.

| Policy | Mean ± population SD | Paired difference from supplied | 95% paired interval |
| --- | ---: | ---: | ---: |
| Frozen1.15 generation270 | 904.83 ±511.93 | −18.29 | [−156.40,+119.00] |
| Supplied control | **923.11 ±544.26** | — | — |
| New1.25 best, generation210 | 914.99 ±521.24 | −8.13 | [−131.61,+116.06] |
| New1.25 final, generation500 | 914.28 ±514.03 | −8.84 | [−155.79,+134.65] |

Validation retained the supplied control. Neither new candidate won, so the
reserved100-game cohort150000–150099 was not consumed. These descriptive
intervals use50,000 paired whole-game resamples, seed74180, and hold fitted
policies fixed; they exclude training and selection variability. They establish
no reliable improvement or1092-step result.

The independent CPU closure recomputed the selection from actual ordered game
records, verified source/world/controller and report fingerprints, and checked
that no reserved reports or partial games existed. Both evaluation processes
exited. Artifact:
`artifacts/doom_reference_round6_validation_closure_cpu_audit.json`.

A CPU-only training-history review confirmed52 dream checkpoint checks reused
the fixed64-rollout cohort in each search. The top two recorded dream scores
differ by14.34 at1.15 and38.41 at1.25. These aggregate gaps cannot establish
selection noise or overfitting without per-rollout variance. The
[paper's Doom appendix](https://worldmodels.github.io/#doomrnn) evaluated its
best controller over1024 dream rollouts. Increasing dream validation to1024
is therefore a source-backed follow-up hypothesis to reduce small-cohort
selection noise, not a promised real-game gain. Review artifact:
`artifacts/doom_reference_dream_selection_cpu_review.json`. The review itself
started no GPU job and used no reserved-test outcomes.

Inspection of the preserved, hashed500-generation optimizer states found
final CMA scales0.01452 at1.15 and0.01512 at1.25, from initial0.02. Aggregate
population dream fitness averaged916.04 then900.91 over the first/last50
generations at1.15, and738.11 then727.46 at1.25. These descriptive means show
no upward trend and provide no basis to assume simply extending the same
search will improve real survival. They do not establish optimizer collapse
or a causal explanation: candidates change and share random dream streams.
CPU artifact: `artifacts/doom_reference_optimizer_progress_cpu_review.json`.

## Smaller controller search with larger dream validation

The preregistered round7 recipe returns to temperature1.15 on the unchanged
public world and starting policy. Compared with the previous1.15 search,
initial CMA sigma changes from0.02 to0.005 and fixed dream validation grows
from64 to1024 rollouts. Seed91,500 generations,population64,16 fitness trials,
candidate batch64 and validation every10 generations remain fixed. This
tests the two changes together and cannot attribute an effect to either alone.

The CUDA search completed500 generations at2026-10-03T23:22:55Z. Its best
1024-dream score was950.0654 at generation120, versus initial928.0801; final
CMA mean scored911.2314. Best/final checkpoints and optimizer are preserved.
The independent CPU audit verified actual0–500 history, exact registered
arguments and start indices, optimizer count500 and final mean, NumPy RNG and
next JAX key, plus unchanged sources/world and incumbent fingerprints.
Artifact: `artifacts/doom_reference_round7_training_cpu_audit.json`.
These are dream scores; real performance remains unproven. The search session
exited0, and its supervisor and child have exited.

The frozen protocol reserves80 fresh validation seeds130100–130179 for the
new best/final policies, supplied control and frozen1.15 generation270 control.
Round6's retained supplied policy adds no distinct control. Identical parameter
sets are deduplicated, and controls win ties. Only a distinct new candidate
winning validation gets100 reserved games160000–160099, paired with the
highest validation control whose identity is frozen before test outcomes.
Retaining a control starts no reserved test. The serial real supervisor has
started, with CUDA matrix multiplication and convolution backward preflight
passed on the RTX4070Ti. Supervisor843089 and first evaluator843158 were
verified live; session94377 and current logs are in `artifacts/task_state.json`.
This dispatch started no concurrent repository GPU job. The completed selection
and subsequent test stage are recorded below.

The first control, frozen1.15 generation270, completed all80 validation games
at **920.03 ±534.36** (77 deaths,3 timeouts). Its fixed-policy whole-game
bootstrap95% mean interval is **[805.16,1038.41]**, using50,000 resamples,
seed74180. Complete ordered records, controller/world/source fingerprints and
registered cohort passed the independent CPU check in
`artifacts/doom_reference_round7_prior_control_validation_cpu_audit.json`.
The supplied control subsequently finished at **944.91 ±553.37** (74 deaths,
6 timeouts), mean95% **[824.55,1069.56]**. Prior-minus-supplied paired gain is
**−24.89**,95% **[−159.98,+111.19]**,30 wins/43 losses/7 ties. The paired
whole-game calculation uses the same50,000 resamples and seed74180; shared
world, numerical protocol, source fingerprints and both complete cohorts
passed verification in
`artifacts/doom_reference_round7_controls_validation_cpu_audit.json`.
The new best-generation120 candidate then completed **947.80 ±543.20**
(75 deaths,5 timeouts), mean95% **[831.36,1068.06]**. Its paired gain over
supplied is **+2.89**,95% **[−113.21,+118.34]**,25 wins/30 losses/25 ties;
over prior1.15 it is **+27.78**,95% **[−105.80,+161.58]**. The three complete
cohorts, shared world/protocol, source/input fingerprints and candidate
provenance passed the independent CPU check in
`artifacts/doom_reference_round7_best_validation_cpu_audit.json`.
This small observed lead establishes no reliable improvement. The final
checkpoint subsequently finished **875.79 ±544.29** (75 deaths,5 timeouts),
mean95% **[759.27,997.34]**; its paired difference from supplied is **−69.13**,
95% **[−211.14,+70.38]**.

All four80-game validation reports selected generation120. The policy and
the highest validation control, supplied posterior inference, were frozen at
**2026-10-04T00:09:49.485111Z** before reserved testing. The independent CPU
audit reconstructed the distinct parameter identities, all complete cohorts,
control-first selection and comparator, verified input/source/incumbent hashes
and freeze timing, and checked the test protocol against the frozen policy.
Artifact: `artifacts/doom_reference_round7_frozen_selection_cpu_audit.json`.
The selected policy completed100 fresh tests on160000–160099 at
**945.73 ±570.08** (93 deaths,7 timeouts), with fixed-policy bootstrap mean95%
**[836.80,1057.28]** from50,000 whole-game resamples, seed74140. The exact
cohort, records, frozen parameter identity, input/source fingerprints and
selection-before-test timing passed independent CPU verification in
`artifacts/doom_reference_round7_selected_test100_cpu_audit.json`.
This observed mean is below1092. The frozen supplied control completed
**922.62 ±562.71** on the same100 seeds, mean95% **[813.64,1033.16]**.
Selected-minus-supplied paired gain is **+23.11**,95% **[−64.56,+109.06]**,
41 wins/34 losses/25 ties. The50,000 paired whole-game resamples use seed74140
and hold fitted policies fixed; training/selection variability and historical
runtime differences are excluded. No reliable improvement is established.

The protocol-aware final CPU audit verified validation-only choice, strongest
control, both complete100-game cohorts, report/input/source fingerprints,
candidate provenance and freeze timing. Artifact:
`artifacts/doom_reference_round7_paired_comparison.json`. Session94377 exited0,
supervisor843089 and child885763 exited, the GPU compute-client query was
empty, and canonical incumbent fingerprints remained intact. Test outcomes
did not select or retrain a policy. The1092-step goal remains active.

Protocol: `artifacts/doom_reference_round7_fine_search_protocol.json`, SHA256
`9f9cb63038ea87a0926d770a4ed6ca5aad95693840fefe01c41ab383e867f5e8`.
Search result: `artifacts/doom_reference_round7_fine_search_result.json`.
This remains own-controller training on imported public VAE/RNN weights,
with modern runtime differences; the1092-step goal is unproven.

## Larger fitness average

The next recipe was registered before dispatch. Relative to
round7 it changes only the output path and candidate-fitness rollout count
from16 to64. Temperature1.15, sigma0.005, author initialization, CMA seed91,
500 generations, population64, candidate batch64 and1024 fixed dream
validation rollouts every10 generations stay identical.

Training-only history shows first/last50-generation population means912.95
and906.09. No per-rollout variance was saved, so this does not diagnose noisy
ranking or prove a cause. Increasing the fitness average is a controlled
hypothesis: under independent equal-variance draws,64 versus16 rollouts halves
the Monte Carlo standard error of an individual fitness estimate. That is an
expectation, not a measured reduction or a promised real-game gain. Evidence:
`artifacts/doom_reference_fitness_rollouts_cpu_review.json`.

The immutable protocol reserves80 fresh validation seeds130180–130259 and,
only for a new validation winner,100 test seeds170000–170099. Controls are the
supplied policy and the round7 generation120 winner chosen by validation.
The highest validation control is frozen before paired testing. Seed precheck
found no overlap with recorded games. Protocol:
`artifacts/doom_reference_round8_fitness64_protocol.json`, SHA256
`5a9f66836da835dcb9b6e708a9d1d3ff9c8b85055e3c430efee6dff4bac27e71`.

The guarded launcher requires the prior paired reports and independent
audit, prior process exit, preserved inputs/checkpoints, exclusive GPU lock
and fresh CUDA preflight. Its initial CPU check returned not-ready while the
pair ran. After the completed independent audit and verified process exit,
the CPU readiness check passed with no live previous processes. It requires
review rather than launching if the prior result reaches1092.
Four isolated CPU workflow fixtures passed retention/new-winner routes with
either public or trained policy as the strongest comparator. Their synthetic
scores are not experiment results. After the prior pair and audit completed,
the single CUDA search started with matrix multiplication and convolution
backward preflight passed. It completed500 generations, with best1024-dream
score953.3916 at generation300 versus initial928.3779; final CMA mean scored
901.1104. Session90086 exited0 and both search processes exited. An independent
CPU audit reconstructed0–500 history and900/100 disjoint start indices,
verified arguments, source/input fingerprints, best/final weights, optimizer
count500 and exact final mean, restored the saved NumPy RNG and recomputed the
next JAX key. Canonical incumbent and prior control remain intact. Artifact:
`artifacts/doom_reference_round8_training_cpu_audit.json`.

Fresh-seed and process-exit checks passed before the serial real supervisor
started. CUDA matrix multiplication and convolution backward preflight passed
again before its first validation. Supervisor928337 and evaluator928406 were
verified live, session10253; current stage and logs are recorded in task state.
Four80-game validations were scheduled. The copied frozen test-range metadata
upper bound was corrected before launch, and four isolated CPU routing fixtures
also checked the exact170000–170099 bounds. Dream scores establish no real-game
improvement; the completed real validations and selected test are recorded below.

The prior generation120 control completed80 games at **973.29 ±520.30**,
77 deaths/3 timeouts, with fixed-policy bootstrap95% mean interval
**[860.60,1090.03]** (50,000 whole-game resamples, seed74180). Complete
registered seeds, raw records, source/world/controller identity and preserved
incumbent passed independent CPU verification in
`artifacts/doom_reference_round8_prior_control_validation_cpu_audit.json`.
The recomputed standard deviation differs by1.14e-13, one unit in the last
place; the exact mean matches, and the strict1e-9 absolute tolerance passes.
No training or inference source changed. The supplied control completed
**922.10 ±543.40**,75 deaths/5 timeouts, mean95% **[804.71,1042.63]** on the
same80 seeds. Prior-minus-supplied paired gain is **+51.19**,95%
**[−56.91,+162.31]**,35 wins/25 losses/20 ties. This establishes no reliable
advantage. Complete raw cohorts, shared runtime/world/source fingerprints,
controller identity and canonical weights passed CPU verification in
`artifacts/doom_reference_round8_controls_validation_cpu_audit.json`.
The paired whole-game calculation uses50,000 resamples, seed74180, with fitted
policies held fixed and training/selection uncertainty excluded. The same
supervisor advanced to new best-generation300, evaluator953190 verified live
at16/80 games. These validation baselines are not reserved-test results.

New best-generation300 subsequently completed **931.41 ±523.98**,76 deaths/
4 timeouts, mean95% **[818.54,1047.91]**. Its paired differences are **−41.88**
from prior,95% **[−147.96,+63.29]**, and **+9.31** from supplied,95%
**[−93.66,+114.30]**. Complete records and shared world/runtime/source,
candidate provenance and preserved canonical weights passed CPU verification
in `artifacts/doom_reference_round8_best_validation_cpu_audit.json`.

Final-generation500 completed **1016.39 ±560.94**,73 deaths/7 timeouts,
mean95% **[895.89,1140.98]**. Its paired validation gain over prior is **+43.10**,
95% **[−86.03,+176.65]**; this is not a reliable improvement. All four complete
80-game cohorts selected the final checkpoint and prior generation120 as the
highest control. Both identities and posterior inference were frozen at
**2026-10-04T01:45:41.848942Z** before reserved testing. The independent CPU
audit reconstructed every task and parameter identity, raw scores and
control-first selection, source/world/incumbent fingerprints and freeze
timing. Artifact: `artifacts/doom_reference_round8_frozen_selection_cpu_audit.json`.
The selected policy completed100 fresh170000–170099 tests at **1026.99 ±597.70**,
90 deaths/10 timeouts, with fixed-policy bootstrap95% mean interval
**[911.33,1145.64]** (50,000 whole-game resamples, seed74140). Independent CPU
verification checked all100 actual records, registered seeds, frozen controller
and inference, source/world fingerprints, provenance, freeze timing and preserved
canonical weights. Artifact:
`artifacts/doom_reference_round8_selected_test100_cpu_audit.json`; original report
SHA256 `6cde9a0b7d29cf7980391385131d150642a1fafc1db2e3beb4a44e78e7297875`.
The observed mean is below1092. Its interval containing1092 does not prove the
goal. The frozen prior completed **1040.31 ±616.27** on the same100 seeds,
91 deaths/9 timeouts, mean95% **[920.58,1163.10]**. The selected-minus-prior
paired difference is **−13.32**,95% **[−129.75,+103.78]**,42 wins/43 losses/
15 ties. This establishes no reliable improvement. The protocol-aware CPU
auditor reconstructed selection from all validation cohorts and verified both
complete tests, source/world fingerprints, provenance and freeze timing.
Current runtime versions, raw controller identity, training-state fingerprints,
canonical preservation and actual process exit passed a separate completion
review; session10253 exited0 and no repository GPU work remained queued.
Artifacts: `artifacts/doom_reference_round8_paired_comparison.json` and
`artifacts/doom_reference_round8_completion_cpu_audit.json`.

An independent CPU comparison verified matching recorded sources, inputs,
initial parameters, dream start indices, seeds, precision and runtime versions;
only output and fitness-rollout arguments changed. However, the initial
1024-dream mean was928.3779 versus round7's928.0801, a difference of0.2979.
The cause is unresolved, and no per-rollout trace was saved. This is a recorded
repeatability limitation, not evidence of a fitness-rollout benefit or a
diagnosed backend cause. Artifact:
`artifacts/doom_reference_round8_initial_match_cpu_audit.json`.


## Rounds 9–16 summary (dream refinement to direct-real tuning)

The full chronological record of Rounds 9–16 — including every intermediate
validation checkpoint, process audit, and Round 16's complete closeout — is
maintained once in [the master results log](results_log.md) rather than
duplicated here. Key technical findings from Rounds 9–16:

- **Rounds 9–10 (validation-winner initialization, seeds 91 and 92):** Warm-starting
  fresh 500-generation dream CMA searches (`sigma=0.005`, 1,024 held-out dream
  rollouts) from the Round 8 validation winner failed to beat the retained
  control on 80 fresh validation games (`130260–130339` and `130340–130419`),
  leaving reserved cohorts `180000–180099` and `190000–190099` unused.
- **Batch-shape sensitivity diagnostic (between Rounds 10 and 11):** Evaluating
  identical controller weights, start states, and PRNG keys at 1,024 vs 2,048
  dream trajectories changed the mean dream score from `923.2109` to `910.6230`
  (`−12.5879`, with `783/1024` individual trajectory outcomes differing), while
  repeats within each call shape matched exactly. Round 11 fixed held-out dream
  validation to always evaluate one candidate (1,024 trajectories) per call;
  validation on `130420–130499` still retained the unchanged public control
  (`972.89` vs `963.89`), leaving `200000–200999` unused.
- **Round 12 (matched `tau=1.15` vs `1.10` pair):** Starting from the public
  controller with fixed single-candidate dream validation, `tau=1.10` raised
  held-out dream survival to `1076.31` (gen 310), yet all three new candidates
  trailed the unchanged public control (`957.56`) on 80 validation games
  (`130500–130579`), leaving `210000–210099` unused.
- **Rounds 13–14 (direct real-survival CMA — protocol departure):** Because
  dream-score gains failed to transfer, Rounds 13–14 switched CMA fitness to
  real ViZDoom survival (departing from the paper's dream-only controller
  training while keeping the imported public VAE/RNN fixed). Both rounds
  improved on repeated training holdouts (`1011.38` vs `768.56` in R13;
  `1002.08` vs `970.13` in R14) but lost to the retained control on fresh
  80-game validation (`130580–130659` and `130660–130739`), leaving
  `220000–220099` and `230000–230099` unused.
- **Rounds 15–16 (3D `z/c/h` block-gain subspace, direct real CMA):** Optimizing
  three bounded log gains (`0.25–4.0`) over the `[z(64), c(512), h(512)]`
  blocks produced validation winners that failed to establish reserved-test
  improvement:
  - **Round 15 (`240000–240099`, 16 fitness games/candidate):** Candidate scored
    **993.52 ± 584.91** vs public control **1031.13 ± 556.10** (paired
    **−37.61**, 95% CI `[−144.02, +69.25]`; 36 wins, 54 losses, 10 ties).
  - **Round 16 (`250000–250099`, 64 fitness games/candidate, 2,176 training
    games):** Validation on `130820–130899` selected the distinct final
    controller (`1063.94` vs public `994.83` and R15 parent `970.44`; note the
    best *training-holdout* archive remained generation 0 / unchanged R15
    parent at `914.03` vs final `909.67`). On 100 reserved paired games, Round
    16 final scored **923.61 ± 518.61** (sample SD `521.23`; 97 deaths / 3
    timeouts; CI `[823.94, 1027.10]`) vs public control **916.48 ± 527.67**
    (sample SD `530.32`; 94 deaths / 6 timeouts); paired change **+7.13 steps**,
    95% CI **[−106.44, +120.90]** (48 wins, 41 losses, 11 ties; 50,000
    resamples, seed `74182`).
  - **Round 16 checkpoint & audit provenance (preserved locally):** Selected
    final policy (`controller_gains_sigma025_pop8_fit64_g4.last.npz`) raw
    SHA-256 `afc3d3a0b3087c81d71f16d2e2e46abd316183cfbc483b576118df6f46cf8ee5`;
    R15 parent `da4e6e44eeed68a7155602b638e2cd85ec0d5d3ada5cc5a0c22065296687ba3b`;
    public control `b0f268d9fd137b10e8c7f372f0cb020dd804dc135dba24900c1e43733e77d6f4`.
- **Provenance tag for pruned R13–R16 fork scripts:** To keep `main` concise
  while preserving exact SHA-256 source provenance for the historical R6–R16
  JSON audits, the versioned Round 13–16 fork scripts (`_v2`, `_subspace`,
  `_subspace_v2`) were archived verbatim at annotated git tag
  `archive/vizdoom-r1-r16-provenance` (commit `055abf2`) before pruning.

## 3,000-game calibration of public `w0` weights (`ViZDoom 1.2.4`)

Across **30 disjoint 100-game reserved cohorts (3,000 unique seeds)** — the
Round 5 effective-skill4/RGB24 diagnostic (`120000–120099`), four Round 5–16
paired controls (`140000`, `160000`, `240000`, `250000`), and 25 Round 18–42
paired controls (`290000–2120099`) — the authors' unmodified public weights
(`w0`, posterior inference, `skill=4`, `RGB24`, top-400 crop + legacy bytescale)
achieved:

- **Pooled mean (3,000 unique games):** **959.22 ± 555.80** (population SD;
  sample SD `555.90`; standard error of the 3,000-game mean **10.15**; min 95,
  median 850.5, max 2100; 193 timeouts / 2,807 deaths; cohort-stratified
  50,000-resample bootstrap 95% CI **[939.76, 979.20]**, seed `74300`).
- **Cohort dispersion (30 × 100 games):** 100-game cohort means ranged from
  **831.96** (Round 37) to **1138.98** (Round 19), crossing `>= 1092` in only
  **1 of 30 cohorts (3.3%)**.
- **Interpreting the 132.78-step gap to `1092 ± 556`:** Our 3,000-game mean
  (`959.22`, SE `10.15`) sits **132.78 steps** below the paper's reported
  100-game mean of `1092 ± 556` (where `556` is the single-episode standard
  deviation over 100 games, implying a single-cohort standard error of
  `SE_100 ≈ 55.6`, closely matching our measured episode SD of `555.80`). Note
  that `10.15` is the standard error of *our* 3,000-game mean, not a test
  statistic against the paper's 100-game run, and multiple factors differ
  simultaneously across the two setups:
  1. **Evaluation variance & selection:** With single-cohort `SE_100 ≈ 55.6`,
     selecting a peak 100-game checkpoint across generations and temperature
     sweeps introduces substantial upward variance — one plausible contributor,
     though not proven as the sole cause of `1092`.
  2. **Commit & checkpoint provenance:** The public `fd982b9` repository sets
     `TEMPERATURE = 1.25` in `doomrnn.py:24` (versus Table 1's best `1.15`),
     and the uploaded `controller.json` is not proven to be the exact
     checkpoint behind the paper's `1092` entry.
  3. **Runtime & library drift:** Modern `ViZDoom 1.2.4`, Pillow 12, and
     explicit per-seed JAX RNG differ from 2016 `doom-py 0.0.15`, legacy
     SciPy/Pillow, and NumPy/Gym streams.

## Zero-retraining `w0` skeptic checks

Two targeted zero-retraining GPU diagnostics (stored under `skeptic_checks` in
[`docs/data/vizdoom_verified_results.json`](data/vizdoom_verified_results.json))
test whether evaluation-harness mechanics explain why `w0` averages `959.22`
rather than `1092` on `ViZDoom 1.2.4`:

1. **Check 1 — Sequential unseeded `new_episode()` sweep (100 games, 1 persistent
   `DoomGame`, `seed=None`, `set_seed()` never called; `policy_identity_max_diff = 0.0`):**
   Legacy `gym-doom` called `new_episode()` sequentially inside a persistent
   `DoomGame` without reseeding per episode.
   - **Result:** **851.90 ± 550.01** (sample SD `552.78`, SE **55.28**, min
     `108`, median `741.0`, max `2100`, `6` timeouts / `94` deaths; 50,000-resample
     bootstrap 95% CI **[745.68, 961.50]**, seed `74901`; elapsed `1,037.1s`;
     raw artifact `artifacts/doom_reference_skeptic_unseeded_seq100.json`).
   - **Verdict:** Sits `107.32` steps *below* our 3,000-game pooled mean
     (`959.22`; CI includes `959.22` and excludes `1092`), refuting the
     hypothesis that per-episode `set_seed()` depressed `w0`.
2. **Check 2 — Deterministic VAE mean-latent inference (`--inference mean`,
   `eps = 0`, 100 games on `120000–120099` paired against posterior `w0`):**
   Tests whether disabling VAE posterior sampling at test time lifts `w0`.
   - **Result:** **989.85 ± 568.45** (sample SD `571.32`, SE **57.13**, min
     `147`, median `871.5`, max `2100`, `11` timeouts / `89` deaths; 50,000-resample
     bootstrap 95% CI **[880.21, 1103.56]**, seed `74902`; elapsed `694.0s`;
     raw artifact `artifacts/doom_reference_skeptic_mean_120k.json`).
   - **Paired vs posterior `w0` (`991.20` on exact same seeds `120000–120099`):**
     **−1.35 ± 59.06 SE** (50,000-resample paired bootstrap 95% CI
     **[−114.30, +115.23]**, seed `74903`; `44` wins, `46` losses, `10` ties).
   - **Verdict:** Turning off posterior sampling produces virtually zero net
     change (`−1.35` steps) and does not explain `1092`.

## Rounds 5–42 complete summary and closure

Between October 14 and October 17, 2026, Rounds 18–42 ran 25 additional
100-game paired reserved tests (2,500 paired games) around `w0` on the imported
public VAE/RNN.

### Methodological disclosure (Rounds 18–42)

- **Rounds 18–22 (dream CMA / whitened subspaces around `w0`):** Diagnosed
  heavy `tanh` saturation of `w0` (`||w0||_2 = 24.98`, 82.6% saturated) and
  tested larger `sigma in {0.02, 0.04}`, weight decay, and 48-D/72-D whitened
  trust-region subspaces. All five rounds finished near `w0` (`−134.63` to
  `+27.10`).
- **Rounds 23–42 (hybrid real-game screening & reserved-score reuse):**
  Rounds 23–42 stopped performing pure zero-shot dream evolution and instead
  constructed linear/orthogonal superpositions of previously saved controllers
  (`r5`, `r7`, `r8`, `r16`, and intermediate `s*` vectors) screened on 40
  real-game fitness episodes and 80 real validation episodes. Unlike Rounds
  5–16's strict anti-leakage firewall, **Rounds 19–42 protocols reused prior
  reserved test scores to inform candidate construction** (e.g., `tri1000_test`,
  `all_1000plus_champions`, and Round 29/37 protocols), and **Round 19 reused
  Round 16's fitness seeds (`560000–560255`)**. By Round 42, candidate
  perturbations had collapsed onto a single direction around `w0`
  (`cos(o, o_186) >= 0.9924`, `< 0.8%` orthogonal energy).

### Summary table (Rounds 5–42)

| Round(s) | Method (all on imported public `fd982b9` VAE/RNN) | Reserved seeds (100 games) | Selected mean ± SD | Paired control mean ± SD | Paired delta |
| --- | --- | --- | ---: | ---: | ---: |
| R5 diag | Public `w0` compatibility (`skill=4, RGB24`) | `120000–120099` | — | 991.20 ± 506.48 (`w0`) | +755.07 vs BGR |
| R5 | Dream CMA (`tau=1.15`, `sigma=0.02`, 64-dream val) | `140000–140099` | 1035.22 ± 550.45 | 955.39 ± 541.20 (`w0`) | +79.83 |
| R6 | Dream CMA (`tau=1.25`) | `150000–150099` *(unused)* | *(retained `w0` on val)* | — | — |
| R7 | Dream CMA (`tau=1.15`, `sigma=0.005`, 1024-dream val) | `160000–160099` | 945.73 ± 570.08 | 922.62 ± 562.71 (`w0`) | +23.11 |
| R8 | Dream CMA (64 fitness rollouts) | `170000–170099` | 1026.99 ± 597.70 | 1040.31 ± 616.27 (`R7`) | −13.32 |
| R9–R12 | Dream CMA (val-winner init, seed 92, fixed val shape, `tau=1.10`) | `180k–210k` *(unused)* | *(retained controls on val)* | — | — |
| R13–R14 | Direct real-survival CMA (full 1,088-D) | `220k–230k` *(unused)* | *(retained R8 on val)* | — | — |
| R15 | Direct real CMA (3D `z/c/h` gains, 16 fit games) | `240000–240099` | 993.52 ± 584.91 | 1031.13 ± 556.10 (`w0`) | −37.61 |
| R16 | Direct real CMA (3D `z/c/h` gains, 64 fit games) | `250000–250099` | 923.61 ± 518.61 | 916.48 ± 527.67 (`w0`) | +7.13 |
| R18 | Dream CMA (`sigma in {0.02, 0.04}`) | `290000–290099` | 957.21 ± 567.79 | 930.11 ± 508.14 (`w0`) | +27.10 |
| R19 | Dream CMA (weight decay + optimizer mean; reused R16 fit seeds) | `310000–310099` | 1004.35 ± 556.72 | **1138.98** ± 591.14 (`w0`) | −134.63 |
| R20 | Whitened subspace (48-D) | `330000–330099` | 927.75 ± 558.08 | 909.52 ± 577.83 (`w0`) | +18.23 |
| R21 | Whitened subspace | `350000–350099` | 956.84 ± 568.60 | 979.91 ± 568.52 (`w0`) | −23.07 |
| R22 | Whitened trust-region subspace (72-D) | `370000–370099` | 876.98 ± 513.46 | 899.93 ± 548.54 (`w0`) | −22.95 |
| R23 | Hybrid real-screened blending around `w0` | `400000–400099` | 917.17 ± 525.78 | 854.80 ± 529.98 (`w0`) | +62.37 |
| R24 | Hybrid real-screened blending | `430000–430099` | 920.87 ± 518.09 | 963.06 ± 539.81 (`w0`) | −42.19 |
| R25 | Hybrid real-screened blending | `460000–460099` | 969.00 ± 515.34 | 881.55 ± 512.23 (`w0`) | +87.45 |
| R26 | Hybrid real-screened blending | `490000–490099` | 914.01 ± 557.74 | 904.61 ± 572.81 (`w0`) | +9.40 |
| R27 | Hybrid real-screened blending | `620000–620099` | 1006.72 ± 560.72 | 996.55 ± 569.01 (`w0`) | +10.17 |
| R28 | Hybrid real-screened blending | `720000–720099` | 929.05 ± 556.47 | 987.21 ± 534.63 (`w0`) | −58.16 |
| R29 | Multi-champion blend (reserved-score reuse) | `820000–820099` | 1038.03 ± 550.66 | 1058.38 ± 583.79 (`w0`) | −20.35 |
| R30 | Multi-champion blend | `920000–920099` | 973.57 ± 580.44 | 1033.54 ± 601.21 (`w0`) | −59.97 |
| R31 | Multi-champion blend | `1020000–1020099` | 956.38 ± 504.90 | 1000.21 ± 575.35 (`w0`) | −43.83 |
| R32 | Multi-champion blend (val peak `1129.04`) | `1120000–1120099` | 1004.02 ± 587.81 | 953.16 ± 522.08 (`w0`) | +50.86 |
| R33 | Multi-champion blend | `1220000–1220099` | 933.72 ± 507.23 | 928.28 ± 579.89 (`w0`) | +5.44 |
| R34 | Multi-champion blend | `1320000–1320099` | 966.17 ± 524.94 | 986.32 ± 573.76 (`w0`) | −20.15 |
| R35 | Multi-champion blend | `1420000–1420099` | 938.75 ± 544.38 | 977.71 ± 557.87 (`w0`) | −38.96 |
| R36 | Multi-champion blend (val peak `1117.89`) | `1520000–1520099` | 989.09 ± 535.68 | 968.11 ± 501.33 (`w0`) | +20.98 |
| R37 | Multi-champion blend (reserved-score reuse) | `1620000–1620099` | 1000.08 ± 547.21 | 831.96 ± 500.31 (`w0`) | +168.12 |
| R38 | Multi-champion blend | `1720000–1720099` | 988.54 ± 565.46 | 878.79 ± 528.79 (`w0`) | +109.75 |
| R39 | Multi-champion blend | `1820000–1820099` | 947.00 ± 606.60 | 977.42 ± 606.93 (`w0`) | −30.42 |
| R40 | Multi-champion blend | `1920000–1920099` | 906.97 ± 529.18 | 897.69 ± 538.91 (`w0`) | +9.28 |
| R41 | Multi-champion blend | `2020000–2020099` | 1006.15 ± 597.53 | 1038.77 ± 595.01 (`w0`) | −32.62 |
| R42 | Orthogonal superposition (final paused round) | `2120000–2120099` | 972.00 ± 533.43 | 983.20 ± 524.61 (`w0`) | −11.20 |
| **R18–R42 Pooled** | **25 paired reserved tests (2,500 games each)** | **2,500 unique seeds** | **960.02** | **958.39 (`w0`)** | **+1.63 ± 11.97 SE** |

### Track B verdict

- **Zero net lift over `w0`:** Across all 2,500 paired reserved games in Rounds
  18–42, selected candidates averaged **960.02** versus **958.39** for
  unchanged `w0` — a pooled paired delta of **+1.63 ± 11.97 SE** (`z = +0.14`,
  cohort-stratified 50,000-resample bootstrap 95% CI **[−21.68, +24.94]**,
  seed `74420`; 12 positive / 13 negative cohorts; `0/25` selected cohorts
  `>= 1092`).
- **Multiple-testing reality check:** Recomputed from raw per-game records
  across all **29 paired reference tests against `w0`** (4 in Rounds 5–16 plus
  25 in Rounds 18–42; 30 total including Round 8 vs Round 7), exactly **2 of 29
  (6.9%)** excluded zero two-sided at 95%: **1 positive** (Round 37: `1000.08`
  vs `831.96`, `+168.12`, CI `[+51.14, +283.83]`, when `w0` drew its worst
  cohort of 30) and **1 negative** (Round 19: `1004.35` vs `1138.98`,
  `−134.63`, CI `[−254.85, −13.52]`, when `w0` drew its best cohort of 30).
  This is symmetric null noise (expected `1.45` false positives at `alpha = 0.05`)
  and cannot establish superiority under adaptive multi-round testing.
- **Closure:** Even with real-game screening and reserved-score reuse in
  Rounds 23–42, local perturbations around `w0` yielded zero pooled lift.
  Track B controller tuning is **permanently closed**; no Round 43 is planned.

## Cross-references and verification

- **Verified data & reproduction commands (171/171 hashes verified):**
  `scripts/tools/verify_vizdoom_results.py` recomputes the 500-seed Track A,
  3,000-seed `w0`, 2,500-game R18–R42, and skeptic-check tables directly from
  saved per-game records into
  [`docs/data/vizdoom_verified_results.json`](data/vizdoom_verified_results.json):
  - Standalone verify without gitignored `artifacts/`:
    `uv run python scripts/tools/verify_vizdoom_results.py --verify-summary docs/data/vizdoom_verified_results.json`
  - Full rebuild from local `artifacts/`:
    `uv run python scripts/tools/verify_vizdoom_results.py`
- **Track B visual diagnostics (generated by `scripts/tools/generate_vizdoom_media.py --charts`):**
  - [`docs/assets/vizdoom/port_bug_waterfall.png`](assets/vizdoom/port_bug_waterfall.png)
    (`doom-py 0.0.15` → `ViZDoom 1.2.4` `119.42 → 236.13 → 991.20` ladder)
  - [`docs/assets/vizdoom/w0_30_cohorts_distribution.png`](assets/vizdoom/w0_30_cohorts_distribution.png)
    (30-cohort `N = 3,000` `w0` calibration vs `804.75` and `1092`)
  - [`docs/assets/vizdoom/r18_r42_selection_mirage.png`](assets/vizdoom/r18_r42_selection_mirage.png)
    (R18–R42 validation peaks vs `+1.63 ± 11.97` paired reserved reality)
- **Track A (own-world JAX reproduction):** [VizDoom Reproduction Audit](vizdoom_reproduction.md).
- **Master chronological log (Phases 1–36 & Rounds 5–42, incl. full R9–R16 audit trail):**
  [World Models Results Log](results_log.md).
