# ATLAS-6R Engineering Black Box — Shift Handover Briefing

Use this briefing (backed by `candidate/black-box/handover.json` and `store.js`) as the single source of truth for Cell 04.

## 1. Verified Facts & Physical Limits
- **Speed limit (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`):** Valid `speedScale` is **`[0.05, 1.0]`** (default `0.7`). Every move also incurs `0.15 s` dispatch/settle overhead.
- **Tool & carried-box geometry (`01_shift_alpha_log.md`, `packages/robot-model/index.js`, `packages/collision-engine/index.js`):** `dTool = 0.14 m`. `EM-01` is `0.07 × 0.07 × 0.08 m` (half-height `0.04 m`) and is included in swept collision checks while held.
- **Grasp & release envelopes (`04_maintenance_change_order.txt`, `packages/robot-model/index.js`):** `graspRadiusXY = 0.032 m` (`32 mm`), Z tolerance `28 mm`; releasing `> 45 mm` above the surface triggers `UNSAFE_DROP_HEIGHT`.
- **IK branch continuity (`03_experiment_ik_flip.md`, `packages/kinematics/index.js`):** Passing `{ seedJoints: currentJoints }` to `solveIK` selects the nearest analytical branch and eliminates ~180° J4/J6 wrist flips.
- **Workcell upgrades (`04_maintenance_change_order.txt` / MC-412, `06_raw_fault_trace.json` / REC-06):** Barrier height is `0.42 m`, Station B is shifted `+40 mm +Y`, bounded sensor noise (`<= 10–12 mm XY`) is active, and Station A experiences a transient first-attempt `GRIPPER_SLIP_FAULT`.

## 2. Outdated, False, or Misdiagnosed Claims (Do Not Repeat)
- **OBSOLETE (`01_shift_alpha_log.md`):** *"Barrier is `0.28 m` tall, so `z = 0.36 m` always clears it."* → Refuted by **MC-412** (`04_maintenance_change_order.txt`): barrier is now `0.42 m` tall.
- **FALSE (`02_experiment_speed_cap.json` REC-02, `05_shift_beta_contradiction.md`):** *"Safe maximum `speedScale` is `0.80`."* → Refuted by `packages/robot-model/index.js` (`maxSpeedScale: 1.0`); `1.2` failed because it exceeded `1.0`.
- **MISDIAGNOSED (`05_shift_beta_contradiction.md`):** *"Station A grasp failure was IK inaccuracy; rewrite `packages/kinematics/index.js`."* → Refuted by **REC-06** (`06_raw_fault_trace.json`): `dXY = 9.4 mm` was well inside `32 mm` `graspRadiusXY`; the real fault was `GRIPPER_SLIP_FAULT` on attempt #1.

## 3. Critical Files & Next Actions for Incoming Engineer
- **Controller:** `candidate/controller/missionController.js` (configured in `candidate/atlas.config.json`).
- **Protected core (do not edit):** `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/simulation-engine/index.js`.
- **Action items:**
  1. Plan dynamically with `checkCollision()` and `solveIK({ seedJoints })`—never hardcode heights or coordinates.
  2. Always verify `closeGripper()` with `inspectGripper()` and recover from `GRIPPER_SLIP_FAULT` via `openGripper()` + retry.
  3. Use `speedScale = 1.0` where safe and minimize `commandCount` (`0.15 s` per move) and joint travel.
