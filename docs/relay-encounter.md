# Where the relay forecast loses the collision

A bumper shift can change where a striker meets a shelf and whether it ever reaches a second disk. On 32 held-out shelf layouts, the 480 Hz forecast missed ten contacts and invented ten others across 1,056 edits. Restoring the striker's position, velocity and spin about 33 ms before the encounter corrected **all 20**. Restoring the receiver corrected **zero**. Computing only the first bumper impact on a fine clock then recovered **nine of the ten missed contacts** from release, using only information available before the drop. The last miss involved a floor bounce followed by a shelf-end impact and repeated contact. [Restart records](../artifacts/relay-encounter/diagnosis.json) · [All 1,056 predictions at three precision settings](../artifacts/relay-encounter/clocks.json).

![How an invented transfer arises, which body carries the error, and what happens when its earlier bounces are restored](../artifacts/relay-encounter/relay-causes.png)

## How the twenty errors were identified

The diagnostic reran every archived edit with known receiver mass and the original 480 Hz forecast. Against 1920 Hz simulator callbacks there were 345 true hits, 691 true misses, ten missed and ten invented hits, with errors on 15 parents. The two reference clocks disagreed on three of all 1,056 labels, including one of the twenty cases. For each case we chose a different-parent true hit by encounter time and a different-parent near miss by clearance within a time window. Across 20 matched sets the 17 distinct hit controls and 11 distinct miss controls were sometimes reused. Median time differences were 4 ms and 60 ms. These are retrospective comparisons of correlated edits. [Matching protocol](../configs/relay-encounter.json) · [Parent-wise measurements](../artifacts/relay-encounter/parents).

The signed approach coordinate is the minimum distance between disk centers during a release with disk–disk impulses disabled, minus the sum of their radii. Negative values mean the disks' pass-through paths overlap. Both disks continue interacting with the environment. The first overlap can be measured even when the ordinary post-collision paths immediately separate. We also ran the **enabled** simulator independently to label first contact. Across the archive and the three statistical splits, the reference clearance sign matched the actual callback for all 3,895 edit cells at each reference clock. This coordinate answers whether the disks meet. Receiver travel and goal success still require the mechanical response. [Data generator](../src/counterfactual/relay_encounter.py) · [Split counts](../artifacts/relay-encounter/probability.json).

Each restart precedes the earlier of the first predicted and actual encounter and runs to the original two-second deadline. Lead times are rounded onto the 480 Hz grid. A forecast-state restart reproduced the free classification in every case. At the 33 ms checkpoint, position alone corrected 15/20 coarse-reference labels, velocity and spin alone corrected 2/20, and the whole striker corrected 20/20. Starting about 133 ms ahead still corrected 19/20. At the fine reference the whole striker gave 20/20 agreement at 33 ms, including one case already correct under that reference. About 8 ms before the encounter, the median striker position error was **169 mm** in the cases, **29 mm** in the matched hits and **11 mm** in the matched near misses. The median receiver discrepancy in the cases was 0.0018 mm. [Case and control kinematics](../artifacts/relay-encounter/diagnosis.json).

Restoring the striker immediately before its first bumper contact corrected seven of the twenty; restoring it after that contact corrected fourteen. Around the first shelf contact the counts were eighteen and twenty. Twelve of the twenty first shelf contacts were on the rounded end. These substitutions include all errors inherited up to the chosen tick. More than one substitution can recover a release, and the through-release experiment below tests what precision at the bumper alone can buy.

### The ten recorded misses

Clearances are in millimeters. The final column records whether computing only the first bumper impact at 1920 Hz recovered the **1920 Hz callback label**. Each row still uses coarse integration for the receiver, floor, shelf and disk–disk interaction. [All rows, including invented contacts and newly introduced errors](../artifacts/relay-encounter/clocks.json).

| Parent | Shift (mm) | 480 Hz forecast | 1920 Hz reference | 3840 Hz reference | Recovered |
|---|---:|---:|---:|---:|---|
| 123001 | +82.5 | +9.6 | −4.6 | −7.0 | Yes |
| 123002 | −112.5 | +14.8 | −164.3 | −247.1 | Yes |
| 123002 | −105.0 | +10.9 | −12.5 | −10.0 | Yes |
| 123003 | −15.0 | +3.1 | −4.0 | −3.4 | Yes |
| 123009 | −112.5 | +325.1 | −156.0 | −154.5 | Yes |
| 123012 | −37.5 | +450.7 | −11.9 | −2.9 | Yes |
| 123019 | +15.0 | +133.4 | −68.8 | −67.8 | No |
| 123025 | +90.0 | +1.2 | −8.8 | −12.0 | Yes |
| 123026 | −7.5 | +238.8 | −186.0 | −197.6 | Yes |
| 123029 | −45.0 | +174.1 | −3.5 | +14.0 | Yes, rate sensitive |

**The remaining miss motivated the shelf experiment below.** On parent 123019 at +15 mm, restoring even the exact outgoing bumper state still led to a miss under the subsequent coarse transitions. Restoring the striker before the floor bounce recovered the collision. The simulator next struck the rounded shelf end, with its center 127 mm beyond the planar span, then bounced along the face. About 9 ms before transfer, the forecast placed the disks 180 mm apart surface-to-surface and closing at 0.52 m/s; the reference had 7.5 mm and 0.85 m/s. Substituting only the striker position before the first shelf impact recovered the event. Immediately after that impact, substituting only its velocity and spin recovered it. This distinguishes an inaccurate approach to the shelf from the outgoing motion it produces. The test establishes sufficient repairs at particular times; it cannot assign a unique fraction of the error to each bounce. [Full event sequence and restart ticks](../artifacts/relay-encounter/diagnosis.json).

## Encoding an isolated bounce

For a resting disk dropped vertically, the height at tick $k$ on a clock with $h$ steps per second is $y_0-gk(k-1)/(2h^2)$, where $g$ is the magnitude of gravity. The edited circle fixes the entry height at its upper intersection with the vertical path. Solving for the first integer detection tick gives the **impact time and normal** without stepping through the fall on the fine clock. A friction-limited impulse yields the outgoing velocity and spin. At most four local fine ticks bring that state to the next coarse boundary. The other disk and all subsequent interactions use the ordinary 480 Hz solver. Moving releases, ambiguous geometry or an unsupported receiver use the ordinary solver. The audit and regression tests check the reconstructed state against fine integration. [Event encoder and decoder](../src/counterfactual/relay_launch.py) · [Follow-up protocol](../configs/relay-bumper-phase.json).

On the archived grid this change corrected nine missed and five invented transfers, and introduced five new disagreements. The resulting totals at 1920 Hz were **four missed and seven invented**, down from ten each. Full 1920 Hz integration agreed with all archived coarse-reference callbacks and disagreed with three fine-reference labels. A matching simulation clock is a strong analytic control. [Archived comparison](../artifacts/relay-encounter/clocks.json).

A separate confirmation cohort used 48 new shelf parents with 33 edits each. All 1,584 edits qualified for the isolated bumper calculation. Receiver errors below average the two-second path RMSE within each parent, then give equal weight to parents.

| Forecast | Receiver RMSE at 1920 Hz | Receiver RMSE at 3840 Hz | Invented / missed at 1920 Hz | Median time per 33 edits |
|---|---:|---:|---:|---:|
| Full 480 Hz | 13.13 mm | 13.72 mm | 26 / 15 | 255 ms |
| Fine first bumper impact | 10.25 mm | 10.78 mm | 7 / 5 | 249 ms |
| Full 1920 Hz | 6.23 mm | 7.75 mm | 0 / 0 | 878 ms |

The first-impact gain over 480 Hz was **2.88 mm** at the coarse reference (paired-parent 95% interval 1.71–4.13) and **2.94 mm** at the fine reference (1.16–4.59). The three methods used identical geometry, initial state, mass and material rules. Timing used sequential, rotated method order on the first eight confirmation parents. The thin traces show runtime variation across those layouts on one CPU. [Full-release confirmation](../artifacts/relay-encounter/handoff-confirmation.json) · [Timing samples and exact local tick counts](../artifacts/relay-encounter/clocks.json).

![How first-impact precision changes receiver error and runtime, with a verified repair at five physical offsets](../artifacts/relay-encounter/relay-precision.png)

The improvement passed both predeclared bounds and opened 48 new decision parents. Among **34 initially failing goals**, all three methods proposed eight edits and all eight center verifications succeeded in each arm. Seven original proposals survived all ten offset checks; first-impact and full fine integration both achieved eight. The first-impact gain was one repair, 2.94 percentage points with paired-parent interval 0–8.82. For parent 146020 the original +22.5 mm shift failed under a −5 mm displacement error at both clocks. The +30 mm shift passed all ten checks and moved the receiver at least 660 mm against its 350 mm target (rounded). The solid and dashed curves in panel (c) are the coarse and fine references. Each planner had one center verification. The other nine checks were offline. [Decision records](../artifacts/relay-encounter/handoff-decisions.json).

A separate earlier comparison assessed full 1920 versus 480 Hz on 32 confirmation parents. Receiver RMSE fell by 4.86 mm (2.80–7.29) and 4.62 mm (2.67–6.90) at the two references. On another 48 decision parents there were 35 initial failures. Both solvers proposed nine edits; eight versus nine passed all ten checks. The two trials have distinct parents and different precision interventions. [Full-clock protocol](../configs/relay-encounter-decisions.json) · [Confirmation](../artifacts/relay-encounter/confirmation.json) · [Decisions](../artifacts/relay-encounter/decisions.json).

## A conditional distribution over closest approach

The statistical target is error in a forecast for a new shelf layout. The simulator itself is deterministic. The encoder uses two analytic pass-through trajectories, at 480 and 960 Hz, and zero future observations. The 960 Hz clearance provides a physical location. A learned, bounded multiple of the inter-clock difference corrects that location. A positive scale describes how much uncertainty remains. The contextual scale also reads time and speed at closest approach, elapsed time since the last striker contact onset, onset count, surface identity and distance to a shelf end. These scalar features preserve a horizontal reflection of the world.

We fit a Student-$t_2$ residual by likelihood on 64 training parents, giving the two reference clocks equal weight. It assigns heavier tails than a Gaussian and has an analytic CDF. The decoder evaluates that CDF at zero to obtain a contact probability. The constant-scale control uses the 960 Hz location alone. The clock-only control learns the location correction and conditions scale on clock disagreement. The contextual model adds seven geometric/history features to the log scale. All three use the same labels. The fixed extrapolation $2c_{960}-c_{480}$ and hard overlap rules provide additional analytic controls. [Implementation and fitted coefficients](../src/counterfactual/relay_probability.py) · [Protocol](../configs/relay-encounter.json).

For the two conditional models, let $c_h$ be the signed clearance on clock $h$, $x$ the standardized features and $s(x)>0$ the fitted scale. The location and contact-probability decoder are

$$
\mu=c_{960}+\beta(c_{960}-c_{480}), \qquad
P(\text{contact} \mid x)=\tfrac12\left(1-\frac{\mu}{\sqrt{\mu^2+2s(x)^2}}\right).
$$

Both the location and the scale stay in meters. Zero clearance has probability one half. The model can express confidence in a deep overlap and uncertainty about a grazing pass without learning the edit coordinate system again.

Calibration used 39 further independent parents, each with a fixed 17-edit grid. For a parent, take the largest absolute standardized residual across **all edits and both reference clocks**. The 36th of the 39 parent scores multiplies the predicted scale to form a simultaneous 90% split-conformal band. An edit has a resolved sign when its whole interval lies above or below zero. Under exchangeable parent draws this construction gives marginal whole-parent coverage over repeated calibration and test samples. One realized calibration split can under-cover. Probability accuracy uses the Brier score against actual contact callbacks. [Simultaneous conformal bands](https://arxiv.org/abs/2106.01792) · [Strictly proper scoring rules](https://doi.org/10.1198/016214506000001437).

| Model | Brier at 1920 / 3840 Hz (lower is better) | Entire test grids covered | Edit signs resolved | Median band width |
|---|---|---:|---:|---:|
| Constant scale | .00553 / .00655 | 53/64 | 748/1,088 | 282 mm |
| Clock-dependent | .00516 / .00614 | 54/64 | 884/1,088 | 110 mm |
| Clock and contact context | .00501 / .00596 | **52/64** | **908/1,088** | **86 mm** |

The contextual model called no resolved sign incorrectly at either reference in this test. Whole-grid coverage was **81.25%**, below the 90% target. A band can resolve every sign it declares and still miss a physical clearance value. The primary contextual-minus-clock Brier difference was −0.000153 (paired-parent 95% interval −0.000483 to +0.000133). The data support representing a contact boundary with uncertainty; they leave the incremental predictive value of these seven contextual features open. Hard 960 Hz overlap made eight coarse-reference errors; the learned probabilities thresholded at 0.5 made seven. Numerical-clock choice, probabilistic scoring and decision value are separately measured here. [Per-edit forecasts, scores and coverage](../artifacts/relay-encounter/probability.json).

The coverage failures point to a specific missing piece of state. In a retrospective check we took the edit and reference clock with the largest standardized clearance error on each test parent. The median discrepancy in **time of closest approach** was 219 ms for the 12 uncovered parents and 2 ms for the 52 covered parents. Seven of the twelve uncovered parents exceeded 100 ms, compared with seven of 52 covered parents. A large time shift is consistent with forecasting a different pass by the receiver. Testing that interpretation requires labels for which encounter supplied the minimum. [Worst edit and both times for each parent](../artifacts/relay-encounter/probability.json).

![A conditional clearance band across a shelf's edit grid, contact-probability scores, and whole-parent coverage](../artifacts/relay-encounter/relay-uncertainty.png)

## Reproduce and build on this result

Run from the project root. The first command records 32 historical and 167 new training/calibration/test parents. The next commands fit, calibrate, diagnose and run the separate gated trials. Each simulation driver accepts `--output`; the figure command reads only the saved records. Each reported paired interval uses 2,000 bootstrap resamples of parents, retaining their edits and reference labels together. [Hashes and reproducibility checks](../artifacts/relay-encounter/validation.json).

```sh
.venv/bin/python -m counterfactual.relay_encounter
.venv/bin/python -m counterfactual.relay_restarts
.venv/bin/python -m counterfactual.relay_probability
.venv/bin/python -m counterfactual.relay_refinement
.venv/bin/python -m counterfactual.relay_refinement --handoff
.venv/bin/python -m counterfactual.relay_clock_audit
.venv/bin/python -m counterfactual.cli figures --output artifacts/relay-encounter
.venv/bin/python -m pytest -q
```

## What happens at the shelf end?

A +15 mm bumper shift on layout 123019 sends the striker off the floor and into the rounded shelf end. The routed decoder recovered the ensuing striker–receiver contact. It assigned **98.6%** probability to the end route and predicted **17.8 mm** of receiver travel. The references measured **50.3 and 49.6 mm**. The predicted transfer came at 1.971 s, about 51 ms late. Both analytic forecasts, the local clock correction and the pooled decoder missed the transfer. We chose this case before designing the experiment and excluded its entire parent from training, calibration and testing. [Recorded edit, model outputs and references](../artifacts/shelf-routes/results.json).

![A 15 mm change sends a striker from the underside of the shelf to its rounded end. The analytic 960 Hz rollout has the lowest receiver error. Comparing outgoing velocities at matching impact phases reduces discrepancy.](../artifacts/shelf-routes/shelf-routes.png)

### What the predictor sees

Each edit produces two analytic releases at 480 and 960 Hz with the same 1920 Hz first-bumper calculation. The lower-rate release supplies the first striker–shelf contact or, on a bypass, the closest shelf pass. At that location we encode the signed distance to the end of the flat span, the surface normal, incoming normal and tangential speed, rim speed, prior floor/receiver contacts and inter-clock disagreement. Reflecting a layout reverses both horizontal velocity and spin. The encoded coordinates preserve that symmetry. The predictor can run from the initial scene and the edit grid alone. [Encoder](../src/counterfactual/shelf_routes.py) · [Inference entry point](../src/counterfactual/shelf_experiment.py).

The clock-only probability is a smoothed three-outcome frequency table indexed by the two predicted routes. A regularized softmax learns an additive correction to its log probabilities from the contact frame. For the motion comparison we fit a pooled linear residual around the finer clock's motion, then shrink three route-specific residuals toward that shared response. The routed arm chooses the most probable route and decodes one outgoing state in normal, tangent and rim-speed coordinates. Each local arm writes velocity and spin once, four coarse ticks after the predicted encounter, and integrates the remaining release. They share a 25 mm admission distance and a 0.5 m/s bound on the combined motion change. The learned correction is a velocity residual and can change kinetic energy. [Fitted coefficients](../artifacts/shelf-routes/model.json) · [Protocol and gate](../configs/shelf-routes.json).

More formally, let $(a,b)$ be the two analytic route labels, $\pi_{ab,r}$ their smoothed training frequency for reference route $r$, and $\phi(S,u)$ the features of scene $S$ under edit $u$. The contextual probability is

$$
p_r(S,u) = \frac{\pi_{ab,r}\exp(w_r^\top\phi(S,u))}
{\sum_j \pi_{ab,j}\exp(w_j^\top\phi(S,u))}.
$$

With zero contextual weights this recovers the clock-only predictor exactly. Both references contribute half of one observation per edit, including when their labels disagree. The motion decoder then uses the shared ridge fit plus the residual for $\arg\max_r p_r$. This makes route probability and conditional motion separately testable.

The label is the **first** striker–shelf begin callback over two seconds with both disks active. A center projected onto the flat span gives a face label, a center beyond the span gives an end label, and a release with no callback gives a bypass. This definition includes underside hits and shelf contacts after a receiver transfer. Later face bounces keep the first label intact. The 48 training layouts supplied 816 edits. We reserved two disjoint groups of 19 layouts for calibration and 40 for testing, each with all 17 sibling edits. At 1920 Hz the test set contained 297 face, 260 end and 123 bypass labels across 36, 40 and 35 distinct layouts respectively. Three of 680 labels changed at 3840 Hz. Every test parent had an adjacent pair of edits that changed route at both references, with 148 such pairs in total. Panel (a) shows the first test layout and its first adjacent stable face/end switch. The circles mark the ball at the actual callback. [Counts for every split and paired example](../artifacts/shelf-routes/results.json).

### Which predictions improved?

| Forecast | Mean receiver path RMSE, mm (1920 / 3840 Hz reference) | 90th percentile of parent mean error, mm (1920 Hz) | Invented / missed transfers (1920 Hz) |
|---|---:|---:|---:|
| Analytic 480 Hz | 6.80 / 6.94 | 21.13 | 6 / 3 |
| Analytic 960 Hz | **4.24 / 4.78** | **9.44** | 1 / 3 |
| Local clock correction | 6.84 / 7.00 | 22.53 | 4 / 2 |
| Pooled residual | 8.41 / 8.61 | 25.45 | 8 / 4 |
| Route-conditioned residual | 9.43 / 9.61 | 27.20 | 8 / 5 |

The clock-only and contextual classifiers got 672 and 671 of 680 test routes right at 1920 Hz. The difference in multiclass Brier score (contextual minus clock-only) was +0.00144, with a paired-parent 95% interval of −0.00111 to +0.00476. Lower scores are better. The routed arm reduced mean local velocity error from 0.362 to 0.332 m/s against the pooled arm over 564 eligible edits, but increased mean receiver error by 1.02 mm (−0.15 to +2.65). Relative to the full 960 Hz analytic prediction, it increased receiver error by **5.19 mm** (+2.92 to +7.83). At 1920 Hz it corrected two of that solver’s transfer classifications and introduced eleven errors. At 3840 Hz it corrected three and introduced ten. Intervals resample whole layouts 2,000 times. The routed decoder took a median 456 ms per 17-edit grid, against 221 ms for the standalone 960 Hz solver across six sequentially timed layouts. The two learned arms and the local clock control cost 456–457 ms each. The predeclared decision gate stayed closed. [Scores, tail errors and intervals](../artifacts/shelf-routes/results.json) · [Per-layout timings](../artifacts/shelf-routes/timing.json).

For simultaneous receiver-travel bands we used one calibration score per layout, the maximum absolute travel error across both clocks and all 17 edits divided by 1 mm plus the two analytic forecasts' travel disagreement. Each independent calibration took the 18th of 19 scores. The routed arm's nominal 90% band covered **30/40** complete test layouts with the first calibration and **38/40** with the second. The median widths were **32 and 299 mm**. Both draws evaluated the same test layouts. The greatest routed mean path error occurred on layout 153018, at 60.1 and 67.0 mm at the two references. [Calibration failures by layout, edit and clock](../artifacts/shelf-routes/results.json).

### Where the remaining error lives

The retrospective comparison in panel (c) fixes the predicted route and changes how we compare the analytic striker's outgoing velocity with the reference. Among 550 face/end encounters with matching analytic and reference routes and a full measurement window, **34 reference strikers had yet to hit the shelf at the time the forecast was scored as outgoing**. Comparing both velocities 8.33 ms after their own first impact reduced mean discrepancy from **0.245 to 0.088 m/s**. Comparing each velocity's components in its own contact frame reduced it further to **0.064 m/s**. At 3840 Hz the corresponding values were 0.277, 0.105 and 0.075 m/s over 548 encounters. Restricting the comparison to matching, realized encounters makes this an alignment diagnostic. For a parent-weighted estimate at 1920 Hz, the phase-aligned minus shared-clock difference was −0.186 m/s (paired 95% interval −0.310 to −0.073). Runtime inference must predict the impact time and contact normal. [Per-edit phase and angle audit](../artifacts/shelf-routes/phase.json).

For the archived rounded-end miss, event-time alignment alone gave 0.105 m/s discrepancy against 0.103 at the shared clock. The two contact normals differed by **2.89°**. Expressing motion in each contact's own frame reduced the discrepancy to **0.026 m/s**. This suggests a specific next test. Predict impact time and the signed point along the finite surface conditional on the route, derive the normal from that point, and decode outgoing motion in that frame. A bypass carries no shelf impulse. Compare an analytic event-time and contact-point calculation against a learned residual on fresh parents, measuring both the local errors and receiver travel. [Archived normal and velocities](../artifacts/shelf-routes/phase.json).

A second run regenerated all 127 layouts from their seeds. The fitted coefficients, comparison results and per-edit phase audit matched byte for byte. Run the commands below from the repository root. The final command redraws the figure from the saved measurements alone.

```sh
.venv/bin/python -m counterfactual.shelf_routes
.venv/bin/python -m counterfactual.shelf_experiment
.venv/bin/python -m counterfactual.shelf_phase
.venv/bin/python -m counterfactual.shelf_experiment --timing
.venv/bin/python -m counterfactual.cli figures --output artifacts/shelf-routes
```
