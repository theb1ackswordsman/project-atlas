/**
 * Forces "no path while holding" at all 3 `returnModuleAndRetract` call sites in `missionController.js`:
 *   1. `liftJoints` null (`Failed to find collision-free lift pose after grasp.`)
 *   2. `placePair` null (`Failed to find collision-free place IK.`)
 *   3. `transferPlan` null (`Failed to plan collision-free transfer path.`)
 *
 * Verifies module ends at source, gripper is open, and collisions/violations are 0.
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { executeCandidateController } from '../../cli/runner.js';
import { loadScenario } from '../../cli/scenarios.js';
import { SimulationEngine } from '../../packages/simulation-engine/index.js';
import { createRobotTools } from '../../packages/robot-tools/index.js';
import { runMission } from '../controller/missionController.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');

function makeBase() {
  return JSON.parse(JSON.stringify(loadScenario('baseline', REPO_ROOT)));
}

function assertAbortResult(name, controllerResult, ms, srcPos, expectedErr) {
  const finalPos = ms.targetObjectPosition;
  const dxySrc = Math.hypot(finalPos[0] - srcPos[0], finalPos[1] - srcPos[1]);
  const dzSrc = Math.abs(finalPos[2] - srcPos[2]);
  const ok =
    controllerResult?.ok === false &&
    String(controllerResult?.error || '').includes(expectedErr) &&
    ms.criteria.gripperReleased === true &&
    dxySrc < 0.015 &&
    dzSrc < 0.002 &&
    ms.criteria.noCollisions === true &&
    ms.criteria.noConstraintViolations === true;

  console.log(
    `${name}: ok=${ok} | err="${controllerResult?.error}" | gripperReleased=${ms.criteria.gripperReleased} | dxySrc=${(dxySrc * 1000).toFixed(2)}mm | dzSrc=${(dzSrc * 1000).toFixed(2)}mm | collisions=${ms.metrics.collisionCount} | violations=${ms.metrics.constraintViolationCount}`
  );
  if (!ok) throw new Error(`Abort verification failed for ${name}`);
}

async function main() {
  // Case 2 (via executeCandidateController): Obstacle blocks destination -> placePair null
  const scPlaceBlocked = makeBase();
  scPlaceBlocked.obstacles = [
    { id: 'dest_blocker', type: 'box', position: [0.46, 0.34, 0.25], size: [0.16, 0.16, 0.40], yaw: 0 },
  ];
  const res2 = await executeCandidateController({ scenario: scPlaceBlocked, seed: 42, repoRoot: REPO_ROOT });
  assertAbortResult('Case 2 (placePair null)', res2.controllerResult, res2.missionStatus, scPlaceBlocked.objects[0].position, 'Failed to find collision-free place IK');

  // Case 1 (liftJoints null): wrap checkCollision so lifting while holding is blocked
  {
    const sc = makeBase();
    const eng = new SimulationEngine(sc, { seed: 42 });
    const realTools = createRobotTools(eng);
    const wrappedTools = {
      ...realTools,
      checkCollision(config, opts) {
        const res = realTools.checkCollision(config, opts);
        if (realTools.inspectGripper().data.holdingObjectId && config && typeof config === 'object' && !Array.isArray(config) && config.toJoints) {
          const zEnd = realTools.computeFK(config.toJoints).data.tcp.position[2];
          if (zEnd > 0.12) {
            return { ok: true, code: 'OK', data: { colliding: true, contacts: [{ link: 'held', obstacle: 'forced_ceiling' }], minClearance: -0.01 } };
          }
        }
        return res;
      },
    };
    const cr = await runMission(wrappedTools, { scenarioId: sc.id, seed: 42 });
    assertAbortResult('Case 1 (liftJoints null)', cr, eng.getMissionStatus(), sc.objects[0].position, 'Failed to find collision-free lift pose');
  }

  // Case 3 (transferPlan null): wrap checkCollision so any transfer segment crossing y > -0.10 while holding is blocked
  {
    const sc = makeBase();
    const eng = new SimulationEngine(sc, { seed: 42 });
    const realTools = createRobotTools(eng);
    const wrappedTools = {
      ...realTools,
      checkCollision(config, opts) {
        const res = realTools.checkCollision(config, opts);
        if (realTools.inspectGripper().data.holdingObjectId && config && typeof config === 'object' && !Array.isArray(config) && config.toJoints) {
          const pFrom = realTools.computeFK(config.fromJoints).data.tcp.position;
          const pTo = realTools.computeFK(config.toJoints).data.tcp.position;
          // Allow vertical lift at source (y < -0.25) and vertical descent at dest (|y - 0.34| < 0.02), block any other segment
          const atSource = pFrom[1] < -0.25 && pTo[1] < -0.25;
          const atDest = Math.abs(pFrom[1] - 0.34) < 0.02 && Math.abs(pTo[1] - 0.34) < 0.02;
          if (!atSource && !atDest) {
            return { ok: true, code: 'OK', data: { colliding: true, contacts: [{ link: 'held', obstacle: 'forced_wall' }], minClearance: -0.01 } };
          }
        }
        return res;
      },
    };
    const cr = await runMission(wrappedTools, { scenarioId: sc.id, seed: 42 });
    assertAbortResult('Case 3 (transferPlan null)', cr, eng.getMissionStatus(), sc.objects[0].position, 'Failed to plan collision-free transfer path');
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
