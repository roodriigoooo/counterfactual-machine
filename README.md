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

Here an event-graph neural network looks at where the observed drop drifted away from a default rollout and proposes a distribution over the hidden parameters. A tempered two-round sequential Monte Carlo (SMC) update then runs 24 fast event-driven drops to refine that guess. If one extra drop is allowed, the model picks the shift where its particles disagree most — turning uncertainty into a targeted test.

![On held-out shelf 183036, a single drop misses the receiver, leaving mass uncertain. An event-graph GNN and tempered SMC propose a +14 mm probe where particles disagree most; the probe hits the receiver, updates mass from 0.83 to 1.73 kg (true 1.62), and cuts unseen-shift error from 109 to 25 mm.](docs/figures/hidden-physics-abduction.svg)

Across 64 fresh test shelves and three training seeds, passive **GNN+SMC** brings unseen-shift receiver error down from **115.4 mm** (default physics) and **65.7 mm** (24-eval optimization) to **37.9 mm**, significantly beating blind importance sampling (**48.7 mm**) and edging out prior-only SMC (**42.7 mm**). Adding one uncertainty-picked probe drops error on the remaining unseen shifts to **25.3 mm**, beating random probing (**29.8 mm**). Where the first drop misses the second ball, one well-placed probe can uncover the hidden mass directly — though on layouts where no shift reaches the receiver, mass stays unobservable. [Abduction and active-probe results](artifacts/abduction-smc-active/results.json)

Run the checks with `uv run pytest -q` and `npm test --prefix ui`. To redraw the three diagrams from the saved records, run `uv run python scripts/draw_overview.py`.
