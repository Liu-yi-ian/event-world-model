# Results (checkpoint `ewm-2026-12-02`)

## Setting

The task is DOMINO `move_can_pot`, run in closed loop.
- Each scene gets one try of at most 12 s.
- Physics pauses while the system computes (`--protocol sync`).
- The action-cost weight is λ_a = 2.

A success follows DOMINO's own check:
- the first grasp succeeded;
- the can stands upright beside the pot;
- both grippers are open.

Scenes that DOMINO marks successful at initialisation are excluded.

## Validation

44 validation scenes.

| Configuration | Success | Lifted |
|---|---|---|
| Planner, F only | 6 | 12 |
| Planner, V at every decision | 6 | 11 |

## On-demand V thresholds

V is called when any of these conditions holds:

| Condition | Threshold |
|---|---|
| ε, the error of F's forecast of the present relative to assuming no change | > 1 |
| Advantage of F's best candidate over the current plan | > e |
| Contact probability within the horizon, and F's top-two score gap | > 0.5 and < e |
| Time since the last V call | ≥ 0.768 s |

e is F's median scoring error for the difference between two candidates, with V as the reference: the median of |(J_F,i − J_F,j) − (J_V,i − J_V,j)| over candidate pairs.

Measured on the validation run with V at every decision (44 scenes, 5,079 decisions, 161,084 candidate pairs):

| Quantity | Value |
|---|---|
| e | 0.0104 (quartiles 0.0015 and 0.0375) |
| Decisions with ε > 1 | 58 % |
| Decisions with advantage > e | 52 % |
| Decisions with contact probability > 0.5 and gap < e | 49 % |
| Decisions that call V | 91 % |

At this call rate, a fixed-period schedule calls V at every decision.

## Test

20 held-out test scenes. 2 are excluded as successful at initialisation, leaving 18.

| Configuration | Success | Lifted | Decisions that call V |
|---|---|---|---|
| P executed alone | 2 | 8 | — |
| Planner, F only | 0 | 4 | 0 % |
| Planner, V at every decision | 4 | 5 | 100 % |
| Planner, V on demand | 3 | 5 | 88 % |

Paired exact McNemar tests on success:

| Comparison | Only the first succeeds | Only the second succeeds | p |
|---|---|---|---|
| V at every decision vs F only | 4 | 0 | 0.125 |
| V on demand vs F only | 3 | 0 | 0.25 |
| V at every decision vs P alone | 4 | 2 | 0.69 |

## Trial outcomes

| Outcome | Validation, F only | Validation, V at every decision | Test, P alone | Test, F only | Test, V at every decision | Test, V on demand |
|---|---|---|---|---|---|---|
| Success | 6 | 6 | 2 | 0 | 4 | 3 |
| Lifted the can but did not place it | 6 | 5 | 6 | 4 | 1 | 2 |
| Touched the can but did not lift it | 29 | 32 | 7 | 12 | 11 | 11 |
| Never touched the can | 3 | 1 | 3 | 2 | 2 | 2 |
| Scenes | 44 | 44 | 18 | 18 | 18 | 18 |

## Forecast error on held-out expert trajectories

The error is relative to assuming no change (1 = no better), measured at the end of training.

| Query time | 0.096 s | 0.192 s | 0.384 s | 0.768 s | 1.536 s |
|---|---|---|---|---|---|
| F, head and wrist | 0.482 | 0.297 | 0.216 | 0.173 | 0.140 |
| V, head and wrist | 0.430 | 0.268 | 0.196 | 0.159 | 0.130 |
| F, head | 0.385 | 0.219 | 0.144 | 0.105 | 0.078 |
| V, head | 0.326 | 0.185 | 0.123 | 0.091 | 0.069 |

Error of the present-state estimate 96 ms after an RGB-D frame:

| Input | Error |
|---|---|
| With events | 0.62 |
| Without events | 0.79 |

## Compute per planning decision

Measured on one NVIDIA RTX 5090 running a single evaluation process. The run is "V at every decision" on the 18 test scenes (1,897 decisions). Its trial outcomes are identical to the test run above.

| Part | Time per decision | Candidates |
|---|---|---|
| RGB-D encoding (frozen LeWM, head and wrist) | 4.5 ms | |
| Event aggregation and update (G, U) | 1.5 ms | |
| Proposal (P) | 1.3 ms | |
| F rollouts | 91.9 ms | 195 |
| Task and value readouts (S) | 1.6 ms | |
| V rescoring (per call) | 4.0 ms | 8.4 |

Time per decision for each configuration, summed from the parts it runs:

| Configuration | Time per decision |
|---|---|
| P executed alone | 7.3 ms |
| Planner, F only | 100.7 ms |
| Planner, V at every decision | 104.7 ms |
| Planner, V on demand (88 % of decisions call V) | 104.2 ms |

The replanning period is 96 ms.

## Current issues

- **Low success rate.** In most failed trials the gripper touches the can but does not lift it.
- **Slower than real time.** A planning decision takes 100–105 ms, longer than the 96 ms replanning period, so only the protocol that pauses physics has been evaluated.
- **Small evaluation.** There is one try per scene, and only 18 test scenes.
