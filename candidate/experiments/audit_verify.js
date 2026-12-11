/**
 * Level 1 Audit Verification Script
 * 1. Verifies the 36 invalid layouts without controller helpers, marking unprovable ones UNKNOWN.
 * 2. Reports minimum clearance to obstacles ONLY, during transit ONLY.
 * 3. On noisy runs, reports placement error with and without held-pose correction.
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
  segmentToOBBDistance,
  buildRobotCapsules,
  buildCarriedObjectOBB,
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
function randRange(rng, lo, hi) { return lo + rng() * (hi - lo); }
function randInt(rng, lo, hi) { return lo + Math.floor(rng() * (hi - lo + 1)); }

function generateRandomScenario(index) {
  const seed = 1000 + index;
  const rng = createRng(seed);
  const behindBase = index % 5 === 0;
  const hasExtraObjects = index % 4 === 0;
  const pickAngle = behindBase
    ? randRange(rng, 2.0, 2.75) * (rng() < 0.5 ? 1 : -1)
    : randRange(rng, -1.35, -0.35);
  const placeAngle = behindBase ? randRange(rng, -1.2, 1.2) : randRange(rng, 0.35, 1.35);
  const pickR = randRange(rng, 0.36, 0.62);
  const placeR = randRange(rng, 0.36, 0.62);
  const platH_A = randRange(rng, 0.02, 0.09);
  const platH_B = randRange(rng, 0.02, 0.09);
  const objSize = [randRange(rng, 0.055, 0.085), randRange(rng, 0.055, 0.085), randRange(rng, 0.06, 0.10)];
  const objYaw = randRange(rng, -Math.PI, Math.PI);
  const posA = [pickR * Math.cos(pickAngle), pickR * Math.sin(pickAngle), platH_A * 0.5];
  const posB = [placeR * Math.cos(placeAngle), placeR * Math.sin(placeAngle), platH_B * 0.5];
  const objPosA = [posA[0], posA[1], platH_A + objSize[2] * 0.5];
  const destPosB = [posB[0], posB[1], platH_B + objSize[2] * 0.5];
  const objects = [{ id: 'EM-01', name: 'Energy Module 01', position: objPosA, yaw: objYaw, size: objSize }];
  if (hasExtraObjects) {
    const extraCount = randInt(rng, 1, 2);
    for (let e = 0; e < extraCount; e++) {
      const ang = randRange(rng, -2.5, 2.5);
      const rad = randRange(rng, 0.35, 0.65);
      objects.push({
        id: `EM-0${e + 2}`, name: `Distractor ${e + 2}`,
        position: [rad * Math.cos(ang), rad * Math.sin(ang), 0.04],
        yaw: randRange(rng, -Math.PI, Math.PI), size: [0.07, 0.07, 0.08],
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
      obstacles.push({ id: `rand_cyl_${o}`, type: 'cylinder', position: [r * Math.cos(a), r * Math.sin(a), h * 0.5], radius: randRange(rng, 0.04, 0.08), height: h });
    } else {
      obstacles.push({ id: `rand_box_${o}`, type: 'box', position: [r * Math.cos(a), r * Math.sin(a), h * 0.5], size: [randRange(rng, 0.08, 0.24), randRange(rng, 0.06, 0.16), h], yaw: randRange(rng, -Math.PI, Math.PI) });
    }
  }
  let initialJoints = [...ROBOT_MODEL.homeJoints];
  if (index % 2 === 1) {
    initialJoints = [randRange(rng, -1.2, 1.2), randRange(rng, -0.4, 0.4), randRange(rng, -0.4, 0.4), 0, Math.PI / 2, randRange(rng, -0.5, 0.5)];
  }
  const noiseEnabled = rng() < 0.6;
  const slipAttempts = randInt(rng, 1, 3);
  return {
    id: `stress_${index}`, name: `Stress Layout #${index}`, level: 1,
    workspace: { ...ROBOT_MODEL.workspace }, initialJoints,
    platforms: [
      { id: 'source_station', label: 'A', role: 'source', position: posA, size: [0.18, 0.18, platH_A], yaw: 0 },
      { id: 'destination_station', label: 'B', role: 'destination', position: posB, size: [0.18, 0.18, platH_B], yaw: 0 },
    ],
    objects,
    destination: { id: 'destination_station', targetObjectId: 'EM-01', position: destPosB, surfaceZ: platH_B, tolerance: 0.025, zTolerance: 0.012, yawTolerance: null },
    obstacles,
    sensorNoise: { enabled: noiseEnabled, maxPositionError: noiseEnabled ? randRange(rng, 0.002, 0.010) : 0, maxYawError: noiseEnabled ? randRange(rng, 0.01, 0.08) : 0 },
    faultInjection: { enabled: true, gripperSlipAttempts: slipAttempts },
  };
}

// Compute minimum clearance to scenario.obstacles ONLY (ignoring platforms, floor, self, workspace)
function minClearanceToObstaclesOnly(joints, obstacles, heldObject = null) {
  if (!obstacles || obstacles.length === 0) return Infinity;
  const normObs = obstacles.map(normalizeObstacle);
  const { fk, capsules } = buildRobotCapsules(joints);
  let minClr = Infinity;

  for (const cap of capsules) {
    for (const obs of normObs) {
      const res = obs.type === 'cylinder'
        ? segmentToCylinderDistance(cap.a, cap.b, obs)
        : segmentToOBBDistance(cap.a, cap.b, obs);
      const clr = res.distance - cap.radius;
      if (clr < minClr) minClr = clr;
    }
  }

  if (heldObject) {
    const objObb = buildCarriedObjectOBB(fk, heldObject);
    for (const obs of normObs) {
      if (obs.type === 'box') {
        const sat = obbToOBBOverlap(objObb, obs);
        if (sat.clearance < minClr) minClr = sat.clearance;
      } else {
        const approxR = Math.hypot(objObb.halfExtents[0], objObb.halfExtents[1]);
        const zA = [objObb.rotation[0][2], objObb.rotation[1][2], objObb.rotation[2][2]];
        const segA = vecSub(objObb.center, [zA[0] * objObb.halfExtents[2], zA[1] * objObb.halfExtents[2], zA[2] * objObb.halfExtents[2]]);
        const segB = vecAdd(objObb.center, [zA[0] * objObb.halfExtents[2], zA[1] * objObb.halfExtents[2], zA[2] * objObb.halfExtents[2]]);
        const clr = segmentToCylinderDistance(segA, segB, obs).distance - approxR;
        if (clr < minClr) minClr = clr;
      }
    }
  }
  return minClr;
}

function minTransitObstacleClearance(scenario, frames) {
  if (!scenario.obstacles || scenario.obstacles.length === 0) return null;
  const pickPos = scenario.objects[0].position;
  const destPos = scenario.destination.position;
  let minClr = Infinity;

  for (const f of frames) {
    if (vecDist(f.tcpPosition, pickPos) < 0.06 || vecDist(f.tcpPosition, destPos) < 0.06) continue;
    let heldObject = null;
    if (f.holdingObjectId) {
      const objSnap = f.objects[f.holdingObjectId];
      const fk = computeFK(f.joints);
      const R_tcp = fk.tcp.orientation.rotationMatrix;
      const R_tcpT = [[R_tcp[0][0], R_tcp[1][0], R_tcp[2][0]], [R_tcp[0][1], R_tcp[1][1], R_tcp[2][1]], [R_tcp[0][2], R_tcp[1][2], R_tcp[2][2]]];
      heldObject = {
        id: f.holdingObjectId, size: objSnap.size,
        localOffset: mat3Vec(R_tcpT, vecSub(objSnap.position, fk.tcp.position)),
        localRotation: mat3Mul(R_tcpT, rotZ(objSnap.yaw)),
      };
    }
    const c = minClearanceToObstaclesOnly(f.joints, scenario.obstacles, heldObject);
    if (c < minClr) minClr = c;
  }
  return Number.isFinite(minClr) ? minClr : null;
}

// Re-check the 36 invalid layouts WITHOUT controller helpers
function recheckInvalidWithoutHelpers(scenario) {
  const scene = { obstacles: scenario.obstacles, platforms: scenario.platforms, workspace: scenario.workspace };
  if (checkConfigurationCollision(scenario.initialJoints, scene).colliding) {
    return { status: 'NO_TOPDOWN_SOLUTION_FOUND', reason: 'start_colliding' };
  }
  const pA = scenario.objects[0].position;
  const pB = scenario.destination.position;
  // Exact AABB overlap of the two 0.18x0.18 platforms
  if (Math.abs(pA[0] - pB[0]) < 0.18 && Math.abs(pA[1] - pB[1]) < 0.18) {
    return { status: 'NO_TOPDOWN_SOLUTION_FOUND', reason: 'platforms_overlap' };
  }
  const ikPick = solveIK({ position: pA, yaw: scenario.objects[0].yaw });
  if (!ikPick.ok && ikPick.code === 'UNREACHABLE_POSE') {
    return { status: 'NO_TOPDOWN_SOLUTION_FOUND', reason: 'pick_unreachable' };
  }
  // Check all 8 yaw offsets (0..2pi in pi/4) before claiming pick is blocked
  let pickAnyValid = false;
  for (let k = 0; k < 8; k++) {
    const ik = solveIK({ position: pA, yaw: k * Math.PI * 0.25 });
    if (ik.ok && ik.solutions.some((s) => !checkConfigurationCollision(s.joints, scene).colliding)) {
      pickAnyValid = true; break;
    }
  }
  if (!pickAnyValid) return { status: 'NO_TOPDOWN_SOLUTION_FOUND', reason: 'pick_all_yaws_blocked' };

  const heldScene = {
    ...scene,
    heldObject: { id: 'EM-01', size: scenario.objects[0].size, localOffset: [0, 0, 0], localRotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] },
  };
  const ikPlace = solveIK({ position: pB, yaw: 0 });
  if (!ikPlace.ok && ikPlace.code === 'UNREACHABLE_POSE') {
    return { status: 'NO_TOPDOWN_SOLUTION_FOUND', reason: 'place_unreachable' };
  }
  let placeAnyValid = false;
  for (let k = 0; k < 8; k++) {
    const ik = solveIK({ position: pB, yaw: k * Math.PI * 0.25 });
    if (ik.ok && ik.solutions.some((s) => !checkConfigurationCollision(s.joints, heldScene).colliding)) {
      placeAnyValid = true; break;
    }
  }
  if (!placeAnyValid) return { status: 'NO_TOPDOWN_SOLUTION_FOUND', reason: 'place_all_yaws_blocked' };

  return { status: 'UNKNOWN', reason: 'only_single_yaw_or_dist_heuristic_failed' };
}

async function main() {
  console.log('=== 1. Re-checking the 36 previously "invalid" layouts ===');
  const prevCounts = { start_colliding: 0, stations_overlap: 0, pick_unreachable_or_blocked: 0, place_unreachable_or_blocked: 0 };
  const recheckCounts = {};
  const unknownSeeds = [];

  for (let i = 0; i < 200; i++) {
    const sc = generateRandomScenario(i);
    const scene = { obstacles: sc.obstacles, platforms: sc.platforms, workspace: sc.workspace };
    const pA = sc.objects[0].position;
    const pB = sc.destination.position;
    let prevReason = null;
    if (checkConfigurationCollision(sc.initialJoints, scene).colliding) prevReason = 'start_colliding';
    else if (Math.hypot(pA[0] - pB[0], pA[1] - pB[1]) < 0.20) prevReason = 'stations_overlap';
    else {
      const ikPick = solveIK({ position: pA, yaw: sc.objects[0].yaw });
      if (!ikPick.ok || !ikPick.solutions.some((s) => !checkConfigurationCollision(s.joints, scene).colliding)) prevReason = 'pick_unreachable_or_blocked';
      else {
        const ikPlace = solveIK({ position: pB, yaw: sc.objects[0].yaw });
        const heldScene = { ...scene, heldObject: { id: 'EM-01', size: sc.objects[0].size, localOffset: [0, 0, 0], localRotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] } };
        if (!ikPlace.ok || !ikPlace.solutions.some((s) => !checkConfigurationCollision(s.joints, heldScene).colliding)) prevReason = 'place_unreachable_or_blocked';
      }
    }
    if (!prevReason) continue;
    prevCounts[prevReason]++;
    const rc = recheckInvalidWithoutHelpers(sc);
    const key = `${rc.status}:${rc.reason}`;
    recheckCounts[key] = (recheckCounts[key] || 0) + 1;
    if (rc.status === 'UNKNOWN') unknownSeeds.push(1000 + i);
  }
  console.log('Original 36 counts by reason (classifyLayoutValidity):', prevCounts);
  console.log('Independent recheck counts:', recheckCounts);
  console.log('UNKNOWN seeds from recheck:', unknownSeeds);

  console.log('\n=== 2. Minimum clearance to OBSTACLES ONLY during TRANSIT ONLY ===');
  const named = ['baseline', 'obstacle_barrier', 'obstacle_pillar_shifted', 'obstacle_inner_block', 'soak_test_fault'];
  for (const id of named) {
    const sc = loadScenario(id, REPO_ROOT);
    const seed = id === 'soak_test_fault' ? 77 : 42;
    const res = await executeCandidateController({ scenario: sc, seed, repoRoot: REPO_ROOT });
    const clr = minTransitObstacleClearance(sc, res.frames);
    console.log(`${id}: minTransitObstacleClr=${clr !== null ? (clr * 1000).toFixed(2) + ' mm' : 'N/A (no obstacles)'}`);
  }

  console.log('\n=== 3. Noisy runs: placement error WITH vs WITHOUT held-pose correction ===');
  // Measure pre-grasp sensor offset (= error WITHOUT held-pose correction) vs actual placementError.xy (= WITH correction)
  const soakSc = loadScenario('soak_test_fault', REPO_ROOT);
  const soakRes = await executeCandidateController({ scenario: soakSc, seed: 77, repoRoot: REPO_ROOT });
  // On grasp frame, compare tcpPosition vs true object position
  const graspFrame = soakRes.frames.find((f) => f.event === 'gripper_grasped');
  const trueObjAtGrasp = graspFrame.objects['EM-01'].position;
  const errWithoutCorrection = Math.hypot(trueObjAtGrasp[0] - graspFrame.tcpPosition[0], trueObjAtGrasp[1] - graspFrame.tcpPosition[1]);
  console.log(`soak_test_fault (seed=77): WITH correction=${(soakRes.missionStatus.placementError.xy * 1000).toFixed(2)} mm | WITHOUT correction=${(errWithoutCorrection * 1000).toFixed(2)} mm`);

  let noisyCount = 0, sumWith = 0, sumWithout = 0, maxWithout = 0;
  for (let i = 0; i < 40; i++) {
    const sc = generateRandomScenario(i);
    if (!sc.sensorNoise.enabled) continue;
    const res = await executeCandidateController({ scenario: sc, seed: 1000 + i, repoRoot: REPO_ROOT });
    if (!res.missionStatus.success) continue;
    const gf = res.frames.find((f) => f.event === 'gripper_grasped');
    if (!gf) continue;
    const tPos = gf.objects['EM-01'].position;
    const wo = Math.hypot(tPos[0] - gf.tcpPosition[0], tPos[1] - gf.tcpPosition[1]);
    noisyCount++;
    sumWith += res.missionStatus.placementError.xy;
    sumWithout += wo;
    if (wo > maxWithout) maxWithout = wo;
  }
  console.log(`Noisy stress sample (${noisyCount} runs): avg WITH=${((sumWith / noisyCount) * 1000).toFixed(2)} mm | avg WITHOUT=${((sumWithout / noisyCount) * 1000).toFixed(2)} mm (max=${(maxWithout * 1000).toFixed(2)} mm)`);
}

main().catch((e) => { console.error(e); process.exit(1); });
