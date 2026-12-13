# Counterfactual Machine

Slide a bumper by a few millimeters. Will the ball still clip the ramp? Could that tiny move send it into a target, or make it miss a second ball entirely?

This is a local physics playground for trying those edits and a set of experiments about predicting their effects. You can move the bumper yourself, ask a model for a hint, and watch the simulator settle the question.

## Try it

From the repository root, with Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/) and Node.js installed:

```sh
uv sync --frozen --extra dev
npm ci --prefix ui
npm run build --prefix ui
uv run counterfactual serve --checkpoint artifacts/mechanics/swept-local-release/seed-0/model.pt --artifacts artifacts/mechanics/demo
```

Open **http://127.0.0.1:8000**. Drag the coral bumper and press **Drop ball**. **Give me a hint** scores up to 257 possible shifts and suggests the smallest one the model expects to work. Drop again to check its prediction. The trained hint model is included.

## What should a model learn from an edit?

In the one-ball experiments, the same ball starts from the same state in two scenes. Only the bumper moves. We compare predicting the edited trajectory directly with predicting a change relative to the original rollout. Each approach is trained with and without an extra task: predict an embedding of the future interaction. Only the training target sees the observed future. Its encoder is an exponential moving average (EMA) of the shared encoder.

![Paired scene geometry flows through a shared interaction encoder to a rollout. During joint-embedding training, a moving-average encoder of the observed future supplies a stopped-gradient target.](docs/figures/learning-from-edits.svg)

Across 182 held-out tasks with a successful grid edit, the four learned variants repaired 83.5–87.2% of tasks on average across three seeds. The analytic control repaired 87.9%. The paired comparisons leave a learned advantage open. [Experiment results](artifacts/architecture/summary.json)

## When will two balls meet?

In the two-ball experiment, a striker bounces toward a receiver on a shelf. To describe a near miss, let the two predicted paths pass through each other and measure their closest surface-to-surface distance. Zero is the contact boundary. Two simulation step sizes give two estimates of that clearance; a fitted distribution turns their disagreement and the approach geometry into a probability.

![A held-out 15 mm leftward shift produces two near-zero clearance estimates. A conditional Student-t distribution assigns 48% probability to contact. The reference simulator measures a 3.6 mm miss.](docs/figures/contact-probability.svg)

The largest gain in the known-physics setting came from skipping empty time steps instead of patching coarse clocks. An event-driven solver that jumps straight through free flight and flat slides matches the 1920 Hz simulator to **0.22 mm** across 48 fresh shelves (zero missed or invented hits) in **9.6 ms**, down from 230 ms for a fixed 960 Hz forecast. [Adaptive solver results](artifacts/relay-adaptive/results.json) · [Earlier encounter diagnosis](docs/relay-encounter.md)

## What if the physics is partly hidden?

When the geometry and materials are already known, fast exact physics leaves little room for a learned residual. That changes when each scene has hidden receiver mass, bounciness, and friction, and you only see **one noisy drop** at the starting bumper position.

Here an event-graph neural network looks at where the observed drop drifted away from a default rollout and proposes a distribution over the hidden parameters. A tempered two-round sequential Monte Carlo (SMC) update then runs 24 fast event-driven drops to refine that guess. If one extra drop is allowed, the model picks the shift where its particles disagree most. That gives it a targeted test.

![On held-out shelf 183036, a single drop misses the receiver, leaving mass uncertain. An event-graph GNN and tempered SMC propose a +14 mm probe where particles disagree most; the probe hits the receiver, updates mass from 0.83 to 1.73 kg (true 1.62), and cuts unseen-shift error from 109 to 25 mm.](docs/figures/hidden-physics-abduction.svg)

Across 64 fresh test shelves and three training seeds, passive **GNN+SMC** brings unseen-shift receiver error down from **115.4 mm** (default physics) and **65.7 mm** (24-eval optimization) to **37.9 mm**, significantly beating blind importance sampling (**48.7 mm**) and edging out prior-only SMC (**42.7 mm**). Adding one uncertainty-picked probe drops error on the remaining unseen shifts to **25.3 mm**, beating random probing (**29.8 mm**). Where the first drop misses the second ball, one well-placed probe can uncover the hidden mass directly. On layouts where no shift reaches the receiver, mass stays unobservable. [Abduction and active-probe results](artifacts/abduction-smc-active/results.json)

### update: From two disks to six

Can a model trained on two or three disks predict what happens when a fourth one joins the scene? We gave each disk its own hidden mass, bounce and friction. The disks share gravity and air drag. You get to see their positions during a noisy drop. Then someone moves a bumper, tilts a ramp or changes the launch. Where do the disks go?

The model compares the observed tracks with a simulation that uses default settings. It connects each contact to the disks or obstacles involved. The same network reads every disk’s contacts and proposes physical parameters for that disk. A second head proposes gravity and drag for the whole scene. If we observe another drop, we combine the evidence for each disk across both drops. A particle sampler then checks which settings reproduce the tracks and uses them to predict the next edit.

![A recorded four-disk drop feeds a shared graph. Disk-to-disk and disk-to-ramp contacts inform per-disk and scene-wide parameter proposals. A particle sampler fits the observed tracks before predicting an unseen edit.](docs/figures/multi-disk-inference.svg)

We tested seven unseen edits on each of 48 scenes with four to six disks. Across three training seeds, the graph proposal cut average path error from **180.6 to 164.5 mm** compared with starting the same two-round sampler from the prior. A simpler method drew all 24 particles straight from the prior and reached **159.7 mm**. The graph helped the two-round sampler. Whether it improves on the simpler method is still open. [Results and paired comparisons](artifacts/structural-full-mass-final/results.json)

![Path error by disk count and paired differences between methods on the 48 larger scenes.](artifacts/structural-full-mass-final/structural-generalization.svg)

What does that mean for an actual edit? In scene 470000, shifting a bumper 20 mm right and 25 mm up brought average peak receiver travel from **174 to 205 mm**, past the 180 mm goal. All four tested corners of a ±2 mm placement box cleared the goal at both simulator rates. Across the 39 scenes that started below goal, 11 had a repair that passed those checks. The model proposed 18 edits and four passed. These multi-disk experiments run offline. The browser playground above still runs the one-ball experiment. [Successful and failed bumper edits](artifacts/structural-full-mass-repairs/structural-bumper-repairs.svg) · [All repair decisions](artifacts/structural-full-mass-repairs/results.json)

### update: Which edit is worth verifying?

Watch the blue disk fall. Its arc gives us clues about gravity and drag. The first bounce tells us about the surface. When two disks meet, the change in their speeds helps us estimate their mass ratio.

![Scene 560105. A noisy track sampled 60 times a second, the fitted flight, the first bounce and the velocity changes when two disks meet.](docs/figures/reading-motion.svg)

We get one more drop to test what we learned. Then the planner tries edits in eight plausible worlds. The default planner predicts receiver travel directly. The optional [ranked decoder](src/counterfactual/response_ranks.py) learns how much weight to give the smaller outcomes. Both can pass on a scene.

```sh
uv run counterfactual repair --parent 560105 --disks 4 --decoder ranked
uv run counterfactual repair --parent 560886 --disks 5
uv run counterfactual repair --parent 560886 --disks 5 --decoder ranked
```

In scene 560105 the ranked planner moves the second bumper 25 mm left and 20 mm up. That gives the green disk room to roll underneath. We verify just that edit at the center and four corners of a ±2 mm box, at both 1,920 and 3,840 Hz. The lowest of the ten measurements is **232.3 mm** against a 180 mm goal.

![The search grid for eight edits. The planner rules out seven edits after 21 forecasts, then checks all 40 paths for the second bumper move.](docs/figures/sparse-search.svg)

Each square is one possible simulation. We [stop early](src/counterfactual/sparse_ranks.py) when even the best remaining outcomes can't make an edit win. Across 480 fresh scenes and three seeds, this reproduced **all 1,440 decisions** using 40,045 of 535,032 forecast paths. On 18 matched scenes, median planning time including probe choice and fitting fell from **3.86 to 1.28 seconds**. [Search audit](src/counterfactual/sparse_audit.py) · [Timing protocol](src/counterfactual/rank_timing.py)

Scene 560886 shows why the option to pass matters. The default planner suggests an edit that fails. The ranked planner declines. Each command saves the decision and figure under `artifacts/`. Use a fresh `--output` directory to bypass the cache.

Across the [480 scenes](configs/response-ranks.json), the ranked decoder improved the forecast score (CRPS) by 1.31 mm over a correction based on the original drop. After separate calibration it verified fewer repairs, averaging 40.3 per seed versus 47.0.

In a [separate test on 288 fresh failures](src/counterfactual/rank_confirmation.py), we changed only when to accept the top-ranked edit. We set the cutoff using scores from failed proposals. Verified repairs rose from **23.3 to 43.3 per seed**, and the share of proposals that failed rose from **4.1% to 9.7%**. This cutoff is still experimental and stays out of the CLI.

Run the checks with `uv run pytest -q` and `npm test --prefix ui`. Rebuild the README diagrams with `uv run python scripts/draw_overview.py`. To redraw the disk-count comparison from the saved results, run `uv run counterfactual figures --output artifacts/structural-full-mass-final`.
