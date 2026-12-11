/**
 * Level 1 Audit: 200-Scenario Stress Test + Independent Frame Checker
 *
 * Read-only audit script under candidate/experiments/.
 * Does NOT modify controller, helpers, packages/, or scenarios/public/.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { executeCandidateController } from '../../cli/runner.js';
import { loadScenario } from '../../cli/scenarios.js';
import { ROBOT_MODEL } from '../../packages/robot-model/index.js';
import {
  computeFK,
  solveIK,
  vecAdd,
  vecSub,
  vecDist,
  mat3Mul,
  mat3Vec,
  rotZ,
} from '../../packages/kinematics/index.js';
import {
  checkConfigurationCollision,
  normalizeObstacle,
  obbToOBBOverlap,
  segmentToCylinderDistance,
} from '../../packages/collision-engine/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');

function createRng(seed) {
  let a = (seed >>> 0) || 1;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randRange(rng, lo, hi) {
  return lo + rng() * (hi - lo);
}

function randInt(rng, lo, hi) {
  return lo + Math.floor(rng() * (hi - lo + 1));
}

function wrapAngleMod(diff, period) {
  let x = ((diff % period) + period) % period;
  if (x > period * 0.5) x -= period;
  return Math.abs(x);
}

function getTopDownYaw(R) {
  return Math.atan2(-R[1][0], -R[0][0]);
}

// ---------------------------------------------------------------------------
// Part C: Independent Frame Checker (checks things the simulator ignores)
// ---------------------------------------------------------------------------

export function checkFramesIndependently(scenario, frames, targetTransitClearance = 0.025) {
  const obstacles = (scenario.obstacles || []).map(normalizeObstacle);
  const dest = scenario.destination;
  const targetObjSpec = (scenario.objects || []).find((o) => o.id === dest.targetObjectId) || scenario.objects[0];
  const otherObjects = (scenario.objects || []).filter((o) => o.id !== targetObjSpec.id);

  // 1. Check 110 mm open jaws against obstacles during approach, placement, and retreat
  let openJawCollisions = 0;
  let firstOpenJawHit = null;
  for (let idx = 0; idx < frames.length; idx++) {
    const f = frames[idx];
    if (f.gripperState !== 'open') continue;
    const fk = computeFK(f.joints);
    const R_tcp = fk.tcp.orientation.rotationMatrix;
    // Open jaws span 110 mm (0.11 m) along TCP Y-axis, ~24 mm thick along X, ~44 mm tall along -Z (from tcp toward flange)
    const jawCenter = vecAdd(fk.tcp.position, mat3Vec(R_tcp, [0, 0, -0.022]));
    const jawObb = {
      id: 'open_jaws_110mm',
      center: jawCenter,
      halfExtents: [0.014, 0.055, 0.022],
      rotation: R_tcp,
    };

    for (const obs of obstacles) {
      let hit = false;
      if (obs.type === 'box') {
        hit = obbToOBBOverlap(jawObb, obs).colliding;
      } else {
        // Check jaw span segment along TCP Y-axis against cylinder
        const yAxis = [R_tcp[0][1], R_tcp[1][1], R_tcp[2][1]];
        const segA = vecSub(jawCenter, [yAxis[0] * 0.055, yAxis[1] * 0.055, yAxis[2] * 0.055]);
        const segB = vecAdd(jawCenter, [yAxis[0] * 0.055, yAxis[1] * 0.055, yAxis[2] * 0.055]);
        const res = segmentToCylinderDistance(segA, segB, obs);
        hit = res.distance < 0.018;
      }
      if (hit) {
        openJawCollisions++;
        if (!firstOpenJawHit) {
          firstOpenJawHit = { frameIdx: idx, event: f.event, obstacle: obs.id, tcp: fk.tcp.position };
        }
      }
    }
  }

  // 2. Check placement spot overlapping an obstacle or another object
  const placeObb = {
    id: 'placed_target',
    center: [...dest.position],
    halfExtents: targetObjSpec.size.map((s) => s * 0.5),
    rotation: rotZ(dest.yaw || 0),
  };
  const placementOverlaps = [];
  for (const obs of obstacles) {
    if (obs.type === 'box') {
      if (obbToOBBOverlap(placeObb, obs).colliding) placementOverlaps.push(obs.id);
    } else {
      const approxR = Math.hypot(placeObb.halfExtents[0], placeObb.halfExtents[1]);
      const segA = [placeObb.center[0], placeObb.center[1], placeObb.center[2] - placeObb.halfExtents[2]];
      const segB = [placeObb.center[0], placeObb.center[1], placeObb.center[2] + placeObb.halfExtents[2]];
      if (segmentToCylinderDistance(segA, segB, obs).distance < approxR) {
        placementOverlaps.push(obs.id);
      }
    }
  }
  for (const other of otherObjects) {
    const otherObb = {
      id: other.id,
      center: [...other.position],
      halfExtents: other.size.map((s) => s * 0.5),
      rotation: rotZ(other.yaw || 0),
    };
    if (obbToOBBOverlap(placeObb, otherObb).colliding) {
      placementOverlaps.push(`object:${other.id}`);
    }
  }

  // 3. Minimum clearance during transit (exclude frames within 5 cm of pick/place platform contact)
  let minTransitClearance = Infinity;
  const pickPos = targetObjSpec.position;
  for (const f of frames) {
    const dPick = vecDist(f.tcpPosition, pickPos);
    const dPlace = vecDist(f.tcpPosition, dest.position);
    if (dPick < 0.06 || dPlace < 0.06) continue;

    let heldObject = null;
    if (f.holdingObjectId) {
      const objSnap = f.objects[f.holdingObjectId];
      const fk = computeFK(f.joints);
      const R_tcp = fk.tcp.orientation.rotationMatrix;
      const R_tcpT = [
        [R_tcp[0][0], R_tcp[1][0], R_tcp[2][0]],
        [R_tcp[0][1], R_tcp[1][1], R_tcp[2][1]],
        [R_tcp[0][2], R_tcp[1][2], R_tcp[2][2]],
      ];
      heldObject = {
        id: f.holdingObjectId,
        size: objSnap.size,
        localOffset: mat3Vec(R_tcpT, vecSub(objSnap.position, fk.tcp.position)),
        localRotation: mat3Mul(R_tcpT, rotZ(objSnap.yaw)),
      };
    }

    const col = checkConfigurationCollision(f.joints, {
      obstacles: scenario.obstacles,
      platforms: scenario.platforms,
      workspace: scenario.workspace,
      heldObject,
    });
    if (col.minClearance < minTransitClearance) {
      minTransitClearance = col.minClearance;
    }
  }

  // 4. Jaw yaw aligned with module faces at pickup
  let graspYawErrorRad = null;
  const graspFrame = frames.find((f) => f.event === 'gripper_grasped');
  if (graspFrame) {
    const fk = computeFK(graspFrame.joints);
    const tcpYaw = getTopDownYaw(fk.tcp.orientation.rotationMatrix);
    const objYaw = targetObjSpec.yaw || 0;
    const isSquare = Math.abs(targetObjSpec.size[0] - targetObjSpec.size[1]) < 1e-4;
    const period = isSquare ? Math.PI * 0.5 : Math.PI;
    graspYawErrorRad = wrapAngleMod(tcpYaw - objYaw, period);
  }

  return {
    openJawCollisions,
    firstOpenJawHit,
    placementOverlaps,
    minTransitClearance: Number.isFinite(minTransitClearance) ? minTransitClearance : null,
    transitBelowTarget: Number.isFinite(minTransitClearance) && minTransitClearance < targetTransitClearance,
    graspYawErrorRad,
    graspYawMisaligned: graspYawErrorRad !== null && graspYawErrorRad > 0.0873, // > 5 deg
  };
}

// ---------------------------------------------------------------------------
// Part B: 200 Seeded Random Layouts Generator + Validity Pre-Check
// ---------------------------------------------------------------------------

function generateRandomScenario(index) {
  const seed = 1000 + index;
  const rng = createRng(seed);

  const behindBase = index % 5 === 0; // 20% with stations behind the base
  const hasExtraObjects = index % 4 === 0; // 25% with extra distractor objects

  const pickAngle = behindBase
    ? randRange(rng, 2.0, 2.75) * (rng() < 0.5 ? 1 : -1)
    : randRange(rng, -1.35, -0.35);
  const placeAngle = behindBase
    ? randRange(rng, -1.2, 1.2)
    : randRange(rng, 0.35, 1.35);

  const pickR = randRange(rng, 0.36, 0.62);
  const placeR = randRange(rng, 0.36, 0.62);

  const platH_A = randRange(rng, 0.02, 0.09);
  const platH_B = randRange(rng, 0.02, 0.09);
  const objSize = [
    randRange(rng, 0.055, 0.085),
    randRange(rng, 0.055, 0.085),
    randRange(rng, 0.06, 0.10),
  ];
  const objYaw = randRange(rng, -Math.PI, Math.PI);

  const posA = [pickR * Math.cos(pickAngle), pickR * Math.sin(pickAngle), platH_A * 0.5];
  const posB = [placeR * Math.cos(placeAngle), placeR * Math.sin(placeAngle), platH_B * 0.5];

  const objPosA = [posA[0], posA[1], platH_A + objSize[2] * 0.5];
  const destPosB = [posB[0], posB[1], platH_B + objSize[2] * 0.5];

  const objects = [
    { id: 'EM-01', name: 'Energy Module 01', position: objPosA, yaw: objYaw, size: objSize },
  ];
  if (hasExtraObjects) {
    const extraCount = randInt(rng, 1, 2);
    for (let e = 0; e < extraCount; e++) {
      const ang = randRange(rng, -2.5, 2.5);
      const rad = randRange(rng, 0.35, 0.65);
      objects.push({
        id: `EM-0${e + 2}`,
        name: `Distractor ${e + 2}`,
        position: [rad * Math.cos(ang), rad * Math.sin(ang), 0.04],
        yaw: randRange(rng, -Math.PI, Math.PI),
        size: [0.07, 0.07, 0.08],
      });
    }
  }

  const obsCount = randInt(rng, 0, 3);
  const obstacles = [];
  for (let o = 0; o < obsCount; o++) {
    const isCyl = rng() < 0.4;
    const r = randRange(rng, 0.24, 0.64);
    const a = randRange(rng, -2.2, 2.2);
    const h = isCyl ? randRange(rng, 0.25, 0.85) : randRange(rng, 0.18, 0.55);
    if (isCyl) {
      obstacles.push({
        id: `rand_cyl_${o}`,
        type: 'cylinder',
        position: [r * Math.cos(a), r * Math.sin(a), h * 0.5],
        radius: randRange(rng, 0.04, 0.08),
        height: h,
      });
    } else {
      obstacles.push({
        id: `rand_box_${o}`,
        type: 'box',
        position: [r * Math.cos(a), r * Math.sin(a), h * 0.5],
        size: [randRange(rng, 0.08, 0.24), randRange(rng, 0.06, 0.16), h],
        yaw: randRange(rng, -Math.PI, Math.PI),
      });
    }
  }

  // Vary start joints (50% home, 50% perturbed valid joints)
  let initialJoints = [...ROBOT_MODEL.homeJoints];
  if (index % 2 === 1) {
    initialJoints = [
      randRange(rng, -1.2, 1.2),
      randRange(rng, -0.4, 0.4),
      randRange(rng, -0.4, 0.4),
      0,
      Math.PI / 2,
      randRange(rng, -0.5, 0.5),
    ];
  }

  const noiseEnabled = rng() < 0.6;
  const slipAttempts = randInt(rng, 1, 3);

  return {
    id: `stress_${index}`,
    name: `Stress Layout #${index}`,
    level: 1,
    workspace: { ...ROBOT_MODEL.workspace },
    initialJoints,
    platforms: [
      { id: 'source_station', label: 'A', role: 'source', position: posA, size: [0.18, 0.18, platH_A], yaw: 0 },
      { id: 'destination_station', label: 'B', role: 'destination', position: posB, size: [0.18, 0.18, platH_B], yaw: 0 },
    ],
    objects,
    destination: {
      id: 'destination_station',
      targetObjectId: 'EM-01',
      position: destPosB,
      surfaceZ: platH_B,
      tolerance: 0.025,
      zTolerance: 0.012,
      yawTolerance: null,
    },
    obstacles,
    sensorNoise: {
      enabled: noiseEnabled,
      maxPositionError: noiseEnabled ? randRange(rng, 0.002, 0.010) : 0,
      maxYawError: noiseEnabled ? randRange(rng, 0.01, 0.08) : 0,
    },
    faultInjection: {
      enabled: true,
      gripperSlipAttempts: slipAttempts,
    },
  };
}

function classifyLayoutValidity(scenario) {
  const scene = {
    obstacles: scenario.obstacles,
    platforms: scenario.platforms,
    workspace: scenario.workspace,
  };
  // 1. Start joints must be collision-free
  if (checkConfigurationCollision(scenario.initialJoints, scene).colliding) {
    return { valid: false, reason: 'start_colliding' };
  }
  // 2. Source & destination must not overlap too closely
  const pA = scenario.objects[0].position;
  const pB = scenario.destination.position;
  if (Math.hypot(pA[0] - pB[0], pA[1] - pB[1]) < 0.20) {
    return { valid: false, reason: 'stations_overlap' };
  }
  // 3. Pick pose must have a collision-free IK
  const ikPick = solveIK({ position: pA, yaw: scenario.objects[0].yaw });
  if (!ikPick.ok || !ikPick.solutions.some((s) => !checkConfigurationCollision(s.joints, scene).colliding)) {
    return { valid: false, reason: 'pick_unreachable_or_blocked' };
  }
  // 4. Place pose must have a collision-free IK with held object
  const ikPlace = solveIK({ position: pB, yaw: scenario.objects[0].yaw });
  const heldScene = {
    ...scene,
    heldObject: {
      id: 'EM-01',
      size: scenario.objects[0].size,
      localOffset: [0, 0, 0],
      localRotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    },
  };
  if (!ikPlace.ok || !ikPlace.solutions.some((s) => !checkConfigurationCollision(s.joints, heldScene).colliding)) {
    return { valid: false, reason: 'place_unreachable_or_blocked' };
  }
  return { valid: true, reason: 'ok' };
}

async function main() {
  console.log('=== PART C: Independent Frame Check on Public + Custom Scenarios ===');
  const namedScenarios = [
    loadScenario('baseline', REPO_ROOT),
    loadScenario('obstacle_barrier', REPO_ROOT),
    loadScenario('obstacle_pillar_shifted', REPO_ROOT),
    loadScenario('obstacle_inner_block', REPO_ROOT),
    loadScenario('soak_test_fault', REPO_ROOT),
    JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'candidate/experiments/custom_dual_gate.json'), 'utf8')),
  ];

  const baselineMetrics = [];
  for (const sc of namedScenarios) {
    const seed = sc.id === 'soak_test_fault' ? 77 : (sc.id === 'custom_dual_gate' ? 101 : 42);
    const res = await executeCandidateController({ scenario: sc, seed, repoRoot: REPO_ROOT });
    const fc = checkFramesIndependently(sc, res.frames, 0.025);
    console.log(
      `${sc.id}: simPass=${res.missionStatus.success} | margins=${res.controllerResult?.approachMarginMm ?? '?'}/${res.controllerResult?.transferMarginMm ?? '?'}mm | openJawHits=${fc.openJawCollisions} | placeOverlap=${fc.placementOverlaps.length} | minTransitClr=${fc.minTransitClearance?.toFixed(4)}m | graspYawErr=${fc.graspYawErrorRad !== null ? (fc.graspYawErrorRad * 180 / Math.PI).toFixed(2) + 'deg' : 'n/a'}`
    );
    if (sc.id !== 'custom_dual_gate') {
      baselineMetrics.push(res.missionStatus.metrics);
    }
  }

  const avg = (arr, k) => arr.reduce((s, m) => s + m[k], 0) / arr.length;
  console.log('\n=== Level 2 Baseline Averages (5 Public Scenarios) ===');
  console.log(
    `avgSimTime=${avg(baselineMetrics, 'simTime').toFixed(4)}s | avgJointMovement=${avg(baselineMetrics, 'totalJointMovement').toFixed(4)}rad | avgCommandCount=${avg(baselineMetrics, 'commandCount').toFixed(2)}`
  );

  console.log('\n=== PART B: 200 Seeded Random Layouts Stress Test ===');
  const counts = {
    total: 200,
    noTopdownSolutionFound: 0,
    validLayoutPass: 0,
    correctRefusals: 0,
    controllerFailed: 0,
    unknownPlanFailure: 0,
  };
  const stageFailures = {};
  const independentIssues = { openJawHits: 0, placeOverlaps: 0, transitBelow25mm: 0, graspYawMisaligned: 0 };
  const marginStats = { approach: {}, transfer: {} };

  for (let i = 0; i < 200; i++) {
    const seed = 1000 + i;
    const sc = generateRandomScenario(i);
    const validity = classifyLayoutValidity(sc);
    if (!validity.valid) {
      counts.noTopdownSolutionFound++;
      continue;
    }

    const res = await executeCandidateController({ scenario: sc, seed, repoRoot: REPO_ROOT });
    if (res.missionStatus.success) {
      counts.validLayoutPass++;
      const aM = String(res.controllerResult?.approachMarginMm ?? 'unknown');
      const tM = String(res.controllerResult?.transferMarginMm ?? 'unknown');
      marginStats.approach[aM] = (marginStats.approach[aM] || 0) + 1;
      marginStats.transfer[tM] = (marginStats.transfer[tM] || 0) + 1;
      const fc = checkFramesIndependently(sc, res.frames, 0.025);
      if (fc.openJawCollisions > 0) independentIssues.openJawHits++;
      if (fc.placementOverlaps.length > 0) independentIssues.placeOverlaps++;
      if (fc.transitBelowTarget) independentIssues.transitBelow25mm++;
      if (fc.graspYawMisaligned) independentIssues.graspYawMisaligned++;
    } else {
      const errMsg = typeof res.controllerResult?.error === 'string'
        ? res.controllerResult.error
        : (res.controllerResult?.error?.code || res.missionStatus.reason);

      const isCorrectRefusal = errMsg.startsWith('Placement spot overlaps object');
      const isPlanningGap =
        errMsg.includes('Failed to plan') ||
        errMsg.includes('Failed to find collision-free');

      if (isCorrectRefusal) {
        counts.correctRefusals++;
      } else if (isPlanningGap) {
        counts.unknownPlanFailure++;
      } else {
        counts.controllerFailed++;
      }

      if (!stageFailures[errMsg]) {
        stageFailures[errMsg] = { count: 0, sampleSeeds: [] };
      }
      stageFailures[errMsg].count++;
      if (stageFailures[errMsg].sampleSeeds.length < 3) {
        stageFailures[errMsg].sampleSeeds.push(seed);
      }
    }
  }

  console.log('Summary:', JSON.stringify(counts, null, 2));
  console.log('Transit margins used (mm):', JSON.stringify(marginStats, null, 2));
  console.log('Failures by stage:', JSON.stringify(stageFailures, null, 2));
  console.log('Independent frame issues on passing runs:', JSON.stringify(independentIssues, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
