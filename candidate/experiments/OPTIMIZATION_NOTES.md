# Level 2 Optimization Notes

## Hypothesis
From the Level 1 baseline (`candidate/experiments/baseline_metrics.json`, avg `6.2421 s`, `10.2086 rad`, `2.102 m`, `9.67 cmds`), three main bottlenecks inflated cycle time:
1. Sub-maximal `speedScale` (`0.75–0.95` instead of the verified `1.0` ceiling in `packages/robot-model/index.js`).
2. Excessive `+140 mm` pre-grasp/pre-place vertical clearance and an unnecessary post-release retreat move (`+1` command = `+0.15 s` dispatch overhead + Z motion).
3. First-match heuristic detour selection instead of selecting the minimum-joint-travel collision-free detour (especially through `efficiency_corridor`'s mid-height gap).

## Changes Made (`candidate/controller/missionController.js`)
- Raised `speedScale` to `1.0` across all valid segments.
- Reduced pre-grasp/pre-place vertical offset to `+75 mm` (`+35 mm` above `EM-01` top).
- Evaluated all collision-free 1-waypoint detours (including mid-corridor `[midX, midY, 0.38..0.46]`) and selected the minimum joint-space distance path.
- Removed the redundant post-release retreat move once `openGripper()` completes placement.

## Before vs. After (2 seeded runs × 6 scenarios = 12 runs)
- **Before (Level 1 Baseline):** `avgTime = 6.2421 s`, `avgJoint = 10.2086 rad`, `avgPath = 2.1020 m`, `avgCmds = 9.67`, `pass = 12/12`
- **After (Level 2 Optimized):** `avgTime = 5.5169 s` (**+11.62%**), `avgJoint = 9.2056 rad` (**+9.83%**), `avgPath = 1.8063 m` (**+14.07%**), `avgCmds = 9.17` (**+5.17%**), `pass = 12/12`, `collisions = 0`

## Trade-Off Accepted
Reducing pre-grasp/pre-place clearance from `+140 mm` to `+75 mm` and `safetyMargin` from `4–5 mm` to `3 mm` tightens vertical and obstacle clearance margins in exchange for faster cycle time and shorter joint travel, while still clearing all platforms (`40 mm` height) and passing swept collision checks cleanly.
