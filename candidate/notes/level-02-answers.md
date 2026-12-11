# Level 2 Engineering Questionnaire Answers

1. **Black Box Design**:
   I stored the handover in `candidate/black-box/handover.json` (machine-readable claim list with `VERIFIED`, `OUTDATED/FALSE`, and `UNKNOWN` labels and exact file/line or command citations) paired with a concise `candidate/black-box/handover.md` summary. This format persists on disk across sessions, requires zero runtime setup, and lets a fresh AI chat or engineer immediately see what was verified against `packages/` vs. what was debunked.

2. **Contradictions Caught**:
   - `REC-02` and `05_shift_beta_contradiction.md` claimed `speedScale` must not exceed `0.80`; `packages/robot-model/index.js:112` sets `maxSpeedScale: 1.0`, which I also verified directly with `SimulationEngine.moveJoints(..., { speedScale: 1.0 })`.
   - `05_shift_beta_contradiction.md` blamed `closeGripper()` failure on IK inaccuracy and proposed rewriting `packages/kinematics/index.js`, whereas `06_raw_fault_trace.json:24-47` and `packages/simulation-engine/index.js:917-936` show `dXY = 9.4 mm <= 32 mm` and a transient `GRIPPER_SLIP_FAULT` on attempt #1.

3. **Optimization Hypothesis & Result**:
   I targeted `DEFAULT_SPEED_SCALE = 0.85` (15% below `maxSpeedScale = 1.0`). Setting `DEFAULT_SPEED_SCALE = 1.0` across the 6 official scenarios (`18/18` pass, `startSeed=100`) reduced mean `simTime` from `6.7107s` to `6.3251s` (**+5.75%** faster, e.g. `baseline` `5.4965s -> 5.1729s`, `efficiency_corridor` `6.8496s -> 6.4461s`, `soak_test_fault` `7.8178s -> 7.3892s`) while keeping `10.0871 rad`, `2.1794 m`, and `9.83` commands unchanged. I kept the post-release retract to `prePlaceJoints` (explicitly checked for collision and `110 mm` open-jaw clearance before moving) rather than skipping it, because leaving the open jaws around the module at surface height risks clipping the module or station on any follow-up motion.

4. **Trade-Offs & Continuity**:
   Operating at `speedScale = 1.0` trades higher motor speeds for faster cycle times while keeping the checked post-release retract, `110 mm` open-jaw checks, and `25/10/3 mm` transit margins intact (`0` collisions, `0` violations). A fresh session reading `candidate/black-box/handover.md` and `handover.json` gets every verified physical limit, debunked shift assumption, and workcell change with exact citations without re-reading raw logs.
