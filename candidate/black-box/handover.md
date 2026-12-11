# ATLAS-6R Engineering Black Box Handover

Machine-readable record: [`handover.json`](./handover.json)

## 1. Verified Facts & Physical Limits
- **Wrist-to-TCP offset (`01_shift_alpha_log.md`)**: `dTool = 0.14 m` (`packages/robot-model/index.js:34`).
- **Carried module OBB (`01_shift_alpha_log.md`)**: `EM-01` is `0.07 × 0.07 × 0.08 m` (`scenarios/public/baseline.json:39`) and its OBB is included in swept collision checks (`packages/collision-engine/index.js:559-644`).
- **Safe release height (`01_shift_alpha_log.md`)**: Releasing `> 45 mm` above the surface triggers `UNSAFE_DROP_HEIGHT` (`packages/simulation-engine/index.js:1015-1029`).
- **Speed cap (`REC-02`)**: `speedScale` is bounded to `[0.05, 1.0]` (`packages/robot-model/index.js:112-113`); `1.2` fails with `SPEED_LIMIT_EXCEEDED`, while `1.0` succeeds (`SimulationEngine.moveJoints(..., { speedScale: 1.0 })`).
- **IK branch selection (`REC-03`)**: `solveIK` sorts valid branches by `jointSpaceDistance(branch, seedJoints)`, defaulting to `homeJoints` in `packages/kinematics/index.js:393-395, 537` (and `engine.getJointPositions()` in `packages/robot-tools/index.js:59`).
- **Workcell changes (`MC-412`, `REC-06`, `REC-07`)**: `0.42 m` barrier in `obstacle_barrier` / `soak_test_fault`, Station B at `Y = 0.38` in `soak_test_fault`, `graspRadiusXY = 0.032 m` (`packages/robot-model/index.js:97`), `maxPositionError = 0.010 m`, and `GRIPPER_SLIP_FAULT` on attempt #1 (`packages/simulation-engine/index.js:917-936`).
- **Controller status (`REC-07`)**: Slip recovery (`candidate/controller/missionController.js:138-161`) and post-grasp noise compensation (`candidate/controller/missionController.js:231-244`) are implemented and pass `soak_test_fault` (`seed=77`, `0.00 mm` error) and `custom_dual_gate` (`seed=101`).

## 2. Outdated / False Claims (Do Not Repeat)
- **`01_shift_alpha_log.md` ("`z = 0.36 m` clears any central barrier")**: **OUTDATED/FALSE** — barriers in `obstacle_barrier.json` and `soak_test_fault.json` are `0.42 m` tall, and `obstacle_pillar_shifted.json` has a `0.88 m` column.
- **`REC-02` & `05_shift_beta_contradiction.md` ("max safe `speedScale` is `0.80`")**: **OUTDATED/FALSE** — `ROBOT_MODEL.timing.maxSpeedScale` is `1.0` (`packages/robot-model/index.js:112`).
- **`05_shift_beta_contradiction.md` ("IK inaccuracy caused `closeGripper()` failure; rewrite `packages/kinematics/index.js`")**: **OUTDATED/FALSE** — `06_raw_fault_trace.json:24-47` shows `dXY = 9.4 mm <= 32 mm` and `GRIPPER_SLIP_FAULT` on attempt #1.
- **`MC-412` ("slip recovery NOT YET IMPLEMENTED")**: **OUTDATED/FALSE** — implemented in `candidate/controller/missionController.js:138-161`.

## 3. Unknown Claims
- **`REC-03` ("`~1.1 rad` reduction on `obstacle_pillar_shifted` seed 42")**: **UNKNOWN** — the intermediate waypoints from that experiment are not recorded in `03_experiment_ik_flip.md`, so the exact delta cannot be reproduced.

## 4. Next Actions
1. Optimize `candidate/controller/missionController.js` and `candidate/strategies/planner.js` using `npm run benchmark -- --compare-baseline` without modifying `packages/` or `scenarios/public/`.
2. Preserve `110 mm` open-jaw checks and `25/10/3 mm` transit margins across all scenarios.
