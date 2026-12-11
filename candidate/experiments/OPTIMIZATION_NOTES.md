# Level 2 Optimization Notes

## Baseline Profile (6 Official Scenarios, 3 runs/scenario, `startSeed=100`)
- `DEFAULT_SPEED_SCALE = 0.85` left 15% of motor velocity/acceleration unused (`ROBOT_MODEL.timing.maxSpeedScale = 1.0`).
- **Why the post-release retract stays**: After `openGripper()`, we keep the explicit retract to `prePlaceJoints` (collision- and `110 mm` open-jaw-checked via `isSegmentFree` before moving). Leaving the open jaws parked around the placed module at surface height saves 1 command (~`0.6 s`) but creates a real risk of clipping the module or station on any follow-up motion; keeping the checked retract ensures the cell is left in a safe, clear state.

## Iterations Tested (`--compare-baseline`, keeping `110 mm` open-jaw & `25/10/3 mm` margins)
1. **Change 1 (`DEFAULT_SPEED_SCALE = 1.0` with checked retract kept)**:
   - 6-scenario aggregate: `6.7107s -> 6.3251s` (**+5.75%** faster), `18/18` pass, `0` collisions, `0` violations.
2. **Change 2 (Removing post-release retract — REVERTED)**:
   - Improved time further (`6.0103s` across 7 scenarios), but was reverted so the arm always retracts safely above the placed module.
3. **Change 3 (Shorter `0.09 m` hover height — REVERTED)**:
   - Regressed `obstacle_inner_block` (`5.1318s -> 7.0743s`) by forcing an RRT-Connect fallback.

## Per-Scenario Before vs. After (6 Official Scenarios, `runs=3`, `startSeed=100`)
| Scenario | Before (`simTime` / `joint` / `path` / `cmds`) | After (`simTime` / `joint` / `path` / `cmds`) |
|---|---|---|
| `baseline` | `5.4965s` / `7.411rad` / `1.8303m` / `8` | `5.1729s` / `7.411rad` / `1.8303m` / `8` |
| `obstacle_barrier` | `7.1183s` / `10.381rad` / `2.5019m` / `10` | `6.6915s` / `10.381rad` / `2.5018m` / `10` |
| `obstacle_pillar_shifted` | `6.9037s` / `11.2293rad` / `1.9946m` / `10` | `6.5115s` / `11.2293rad` / `1.9946m` / `10` |
| `obstacle_inner_block` | `6.078s` / `9.8968rad` / `2.0837m` / `9` | `5.7393s` / `9.8968rad` / `2.0836m` / `9` |
| `efficiency_corridor` | `6.8496s` / `10.6702rad` / `2.1196m` / `10` | `6.4461s` / `10.6702rad` / `2.1195m` / `10` |
| `soak_test_fault` | `7.8178s` / `10.9342rad` / `2.5465m` / `12` | `7.3892s` / `10.9342rad` / `2.5464m` / `12` |
| **6-Scenario Mean** | **`6.7107s` / `10.0871rad` / `2.1794m` / `9.83`** | **`6.3251s` (`+5.75%`) / `10.0871rad` / `2.1794m` / `9.83`** |
