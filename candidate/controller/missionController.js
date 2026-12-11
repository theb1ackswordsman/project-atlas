/**
 * PROJECT ATLAS — Level 1 Fault-Resilient Mission Controller
 *
 * Pure ES module with zero Node-only imports, zero hardcoded scenario IDs/obstacles/waypoints,
 * and deterministic seeded planning.
 */

import {
  createSeededRng,
  isSegmentFree,
  planJointPath,
  solveFreeIK,
} from '../strategies/planner.js';

const DEFAULT_HOVER_HEIGHTS = [0.14, 0.18, 0.10, 0.22];
const DEFAULT_SPEED_SCALE = 0.85;
const MAX_GRASP_ATTEMPTS = 5;

function executeJointPath(tools, path, speedScale = DEFAULT_SPEED_SCALE) {
  const waypointsXYZ = [];
  for (const q of path) {
    waypointsXYZ.push(tools.computeFK(q).data.tcp.position);
  }
  tools.setPlannedPath(waypointsXYZ);

  for (let i = 1; i < path.length; i++) {
    const res = tools.moveJoints(path[i], { speedScale });
    if (!res.ok) {
      return res;
    }
  }
  return { ok: true, code: 'OK' };
}

function findPickPair(tools, pickPos, pickYaw, startJoints, safetyMargin = 0.001) {
  const pickJoints = solveFreeIK(
    tools,
    { position: pickPos, yaw: pickYaw },
    startJoints,
    safetyMargin
  );
  if (!pickJoints) return null;

  for (const h of DEFAULT_HOVER_HEIGHTS) {
    const prePickPos = [pickPos[0], pickPos[1], pickPos[2] + h];
    const prePickJoints = solveFreeIK(
      tools,
      { position: prePickPos, yaw: pickYaw },
      pickJoints,
      safetyMargin
    );
    if (prePickJoints && isSegmentFree(tools, prePickJoints, pickJoints, safetyMargin)) {
      return { pickJoints, prePickJoints, hoverHeight: h };
    }
  }
  return null;
}

function findPlacePair(tools, placeTcpPos, tcpYaw, seedJoints, safetyMargin = 0.001) {
  const placeJoints = solveFreeIK(
    tools,
    { position: placeTcpPos, yaw: tcpYaw },
    seedJoints,
    safetyMargin
  );
  if (!placeJoints) return null;

  for (const h of DEFAULT_HOVER_HEIGHTS) {
    const prePlacePos = [placeTcpPos[0], placeTcpPos[1], placeTcpPos[2] + h];
    const prePlaceJoints = solveFreeIK(
      tools,
      { position: prePlacePos, yaw: tcpYaw },
      placeJoints,
      safetyMargin
    );
    if (prePlaceJoints && isSegmentFree(tools, prePlaceJoints, placeJoints, safetyMargin)) {
      return { placeJoints, prePlaceJoints, hoverHeight: h };
    }
  }
  return null;
}

function getTopDownYaw(tcpPose) {
  const R = tcpPose?.orientation?.rotationMatrix;
  if (!R) return 0;
  // topDownRotationMatrix(yaw) has column 0 = [-cos(yaw), -sin(yaw), 0]
  return Math.atan2(-R[1][0], -R[0][0]);
}

function findSafeLiftJoints(tools, currentJoints, safetyMargin = 0.001) {
  const curTcp = tools.computeFK(currentJoints).data.tcp;
  const curYaw = getTopDownYaw(curTcp);
  for (const h of DEFAULT_HOVER_HEIGHTS) {
    const liftPos = [curTcp.position[0], curTcp.position[1], curTcp.position[2] + h];
    const liftJoints = solveFreeIK(
      tools,
      { position: liftPos, yaw: curYaw },
      currentJoints,
      safetyMargin
    );
    if (liftJoints && isSegmentFree(tools, currentJoints, liftJoints, safetyMargin)) {
      return liftJoints;
    }
  }
  return null;
}

function graspWithSlipRecovery(tools) {
  for (let attempt = 1; attempt <= MAX_GRASP_ATTEMPTS; attempt++) {
    const closeRes = tools.closeGripper();
    const grip = tools.inspectGripper().data;
    if (closeRes.ok && grip.holdingObjectId) {
      return { ok: true, attempts: attempt, grip };
    }

    if (closeRes.code === 'GRIPPER_SLIP_FAULT' || (grip.contactDetected && !grip.holdingObjectId)) {
      const openRes = tools.openGripper();
      if (!openRes.ok) {
        return { ok: false, error: openRes };
      }
      continue;
    }

    return { ok: false, error: closeRes };
  }

  return {
    ok: false,
    error: { ok: false, code: 'GRASP_FAILED', message: `Failed to grasp after ${MAX_GRASP_ATTEMPTS} attempts.` },
  };
}

/**
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number }} [context]
 */
export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const seed = context.seed ?? env.seed ?? 42;
  const rng = createSeededRng(seed);

  const dest = env.destination;
  const targetObj = env.objects.find((o) => o.id === dest.targetObjectId) || env.objects[0];
  if (!targetObj) {
    return { ok: false, error: 'No target object found in environment.', missionStatus: tools.getMissionStatus().data };
  }

  const startJoints = tools.getJointPositions().data;
  const pickPos = [...targetObj.position];
  const pickYaw = targetObj.yaw || 0;

  // 1. Solve pick & pre-pick configurations
  const pickPair = findPickPair(tools, pickPos, pickYaw, startJoints);
  if (!pickPair) {
    return { ok: false, error: 'Failed to find collision-free pick IK.', missionStatus: tools.getMissionStatus().data };
  }

  // 2. Plan & execute collision-free path from start -> prePick -> pick
  const approachPath = planJointPath(tools, startJoints, pickPair.prePickJoints, {
    workspace: env.workspace,
    rng,
    yawHint: pickYaw,
  });
  if (!approachPath) {
    return { ok: false, error: 'Failed to plan collision-free approach path.', missionStatus: tools.getMissionStatus().data };
  }

  const approachRes = executeJointPath(tools, [...approachPath, pickPair.pickJoints]);
  if (!approachRes.ok) {
    return { ok: false, error: approachRes, missionStatus: tools.getMissionStatus().data };
  }

  // 3. Grasp with transient slip fault recovery
  const graspRes = graspWithSlipRecovery(tools);
  if (!graspRes.ok) {
    return { ok: false, error: graspRes.error, missionStatus: tools.getMissionStatus().data };
  }

  // 4. Compensate for any pre-grasp sensor uncertainty using the now-held object pose
  const heldObj = tools.getObjectPose(targetObj.id).data;
  const curTcpPose = tools.getEndEffectorPose().data;
  const graspOffset = [
    heldObj.position[0] - curTcpPose.position[0],
    heldObj.position[1] - curTcpPose.position[1],
    heldObj.position[2] - curTcpPose.position[2],
  ];

  const curTcpYaw = getTopDownYaw(curTcpPose);
  const deltaYaw = dest.yawTolerance != null ? (dest.yaw || 0) - heldObj.yaw : 0;
  const targetTcpYaw = curTcpYaw + deltaYaw;
  const cosD = Math.cos(deltaYaw);
  const sinD = Math.sin(deltaYaw);
  const rotOffX = graspOffset[0] * cosD - graspOffset[1] * sinD;
  const rotOffY = graspOffset[0] * sinD + graspOffset[1] * cosD;
  const rotOffZ = graspOffset[2];

  const placeTcpPos = [
    dest.position[0] - rotOffX,
    dest.position[1] - rotOffY,
    dest.position[2] - rotOffZ,
  ];

  // 5. Lift from pick while holding object (checks held-object swept collision)
  const postPickJoints = tools.getJointPositions().data;
  const liftJoints = findSafeLiftJoints(tools, postPickJoints);
  if (!liftJoints) {
    return { ok: false, error: 'Failed to find collision-free lift pose after grasp.', missionStatus: tools.getMissionStatus().data };
  }

  // 6. Solve place & pre-place configurations (checks held-object collision)
  const placePair = findPlacePair(tools, placeTcpPos, targetTcpYaw, liftJoints);
  if (!placePair) {
    return { ok: false, error: 'Failed to find collision-free place IK.', missionStatus: tools.getMissionStatus().data };
  }

  // 7. Plan collision-free transfer path from liftJoints -> prePlaceJoints (with held object)
  const transferPath = planJointPath(tools, liftJoints, placePair.prePlaceJoints, {
    workspace: env.workspace,
    rng,
    yawHint: targetTcpYaw,
  });
  if (!transferPath) {
    return { ok: false, error: 'Failed to plan collision-free transfer path.', missionStatus: tools.getMissionStatus().data };
  }

  const transferRes = executeJointPath(tools, [postPickJoints, ...transferPath, placePair.placeJoints]);
  if (!transferRes.ok) {
    return { ok: false, error: transferRes, missionStatus: tools.getMissionStatus().data };
  }

  // 8. Release object and retract cleanly
  const releaseRes = tools.openGripper();
  if (!releaseRes.ok) {
    return { ok: false, error: releaseRes, missionStatus: tools.getMissionStatus().data };
  }

  const retractRes = tools.moveJoints(placePair.prePlaceJoints, { speedScale: DEFAULT_SPEED_SCALE });
  if (!retractRes.ok) {
    return { ok: false, error: retractRes, missionStatus: tools.getMissionStatus().data };
  }

  return {
    controller: 'atlas-l1-dynamic-planner',
    scenarioId: env.scenarioId,
    seed,
    graspAttempts: graspRes.attempts,
    missionStatus: tools.getMissionStatus().data,
  };
}

export default runMission;
