/**
 * PROJECT ATLAS — Level 1 Fault-Resilient Mission Controller
 *
 * Pure ES module with zero Node-only imports, zero hardcoded scenario IDs/obstacles/waypoints,
 * and deterministic seeded planning.
 */

import {
  createSeededRng,
  isPlacementSpotFree,
  isSegmentFree,
  planJointPath,
  solveFreeIK,
} from '../strategies/planner.js';

const DEFAULT_HOVER_HEIGHTS = [0.14, 0.18, 0.10, 0.22];
const DEFAULT_SPEED_SCALE = 1.0;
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

function getPickYawCandidates(baseYaw, objSize) {
  const isSquare = Array.isArray(objSize) && Math.abs(objSize[0] - objSize[1]) < 1e-4;
  return isSquare
    ? [baseYaw, baseYaw + Math.PI * 0.5, baseYaw - Math.PI * 0.5, baseYaw + Math.PI]
    : [baseYaw, baseYaw + Math.PI];
}

function findPickPair(tools, pickPos, pickYaw, objSize, startJoints, openJawObstacles, safetyMargin = 0.001) {
  const yawCandidates = getPickYawCandidates(pickYaw, objSize);
  for (const yaw of yawCandidates) {
    const pickJoints = solveFreeIK(
      tools,
      { position: pickPos, yaw },
      startJoints,
      safetyMargin,
      openJawObstacles
    );
    if (!pickJoints) continue;

    for (const h of DEFAULT_HOVER_HEIGHTS) {
      const prePickPos = [pickPos[0], pickPos[1], pickPos[2] + h];
      const prePickJoints = solveFreeIK(
        tools,
        { position: prePickPos, yaw },
        pickJoints,
        safetyMargin,
        openJawObstacles
      );
      if (prePickJoints && isSegmentFree(tools, prePickJoints, pickJoints, safetyMargin, openJawObstacles)) {
        return { pickJoints, prePickJoints, hoverHeight: h, yaw };
      }
    }
  }
  return null;
}

function findPlacePair(tools, destPos, graspOffset, curTcpYaw, dest, heldObjYaw, seedJoints, openJawObstacles, safetyMargin = 0.001) {
  const yawOffsets = dest.yawTolerance != null
    ? [(dest.yaw || 0) - heldObjYaw]
    : [0, Math.PI * 0.5, -Math.PI * 0.5, Math.PI];

  for (const deltaYaw of yawOffsets) {
    const targetTcpYaw = curTcpYaw + deltaYaw;
    const cosD = Math.cos(deltaYaw);
    const sinD = Math.sin(deltaYaw);
    const rotOffX = graspOffset[0] * cosD - graspOffset[1] * sinD;
    const rotOffY = graspOffset[0] * sinD + graspOffset[1] * cosD;
    const placeTcpPos = [
      destPos[0] - rotOffX,
      destPos[1] - rotOffY,
      destPos[2] - graspOffset[2],
    ];

    const placeJoints = solveFreeIK(
      tools,
      { position: placeTcpPos, yaw: targetTcpYaw },
      seedJoints,
      safetyMargin
    );
    if (!placeJoints) continue;

    for (const h of DEFAULT_HOVER_HEIGHTS) {
      const prePlacePos = [placeTcpPos[0], placeTcpPos[1], placeTcpPos[2] + h];
      const prePlaceJoints = solveFreeIK(
        tools,
        { position: prePlacePos, yaw: targetTcpYaw },
        placeJoints,
        safetyMargin
      );
      if (
        prePlaceJoints &&
        isSegmentFree(tools, prePlaceJoints, placeJoints, safetyMargin) &&
        isSegmentFree(tools, placeJoints, prePlaceJoints, safetyMargin, openJawObstacles)
      ) {
        return { placeJoints, prePlaceJoints, hoverHeight: h, targetTcpYaw };
      }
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

function returnModuleAndRetract(tools, currentJoints, approachPath, openJawObstacles) {
  const openRes = tools.openGripper();
  if (!openRes.ok) {
    return { ok: false, error: openRes };
  }
  const reverseWaypoints = [...approachPath].reverse();
  let prevQ = currentJoints;
  for (const nextQ of reverseWaypoints) {
    if (!isSegmentFree(tools, prevQ, nextQ, 0.001, openJawObstacles)) {
      return { ok: false, error: 'Return path blocked while retracting.' };
    }
    const moveRes = tools.moveJoints(nextQ, { speedScale: DEFAULT_SPEED_SCALE });
    if (!moveRes.ok) {
      return { ok: false, error: moveRes };
    }
    prevQ = nextQ;
  }
  return { ok: true };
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

  // 0. Pre-check placement spot against other objects before picking up
  const spotCheck = isPlacementSpotFree(dest, targetObj, env.objects);
  if (!spotCheck.free) {
    return {
      ok: false,
      error: `Placement spot overlaps object "${spotCheck.blockingObjectId}".`,
      missionStatus: tools.getMissionStatus().data,
    };
  }

  const startJoints = tools.getJointPositions().data;
  const pickPos = [...targetObj.position];
  const pickYaw = targetObj.yaw || 0;

  // 1. Solve pick & pre-pick configurations (with 110 mm open-jaw obstacle check)
  const pickPair = findPickPair(tools, pickPos, pickYaw, targetObj.size, startJoints, env.obstacles);
  if (!pickPair) {
    return { ok: false, error: 'Failed to find collision-free pick IK.', missionStatus: tools.getMissionStatus().data };
  }

  // 2. Plan & execute collision-free path from start -> prePick -> pick (25/10/3mm transit margins)
  const approachPlan = planJointPath(tools, startJoints, pickPair.prePickJoints, {
    workspace: env.workspace,
    rng,
    yawHint: pickPair.yaw,
    openJawObstacles: env.obstacles,
  });
  if (!approachPlan) {
    return { ok: false, error: 'Failed to plan collision-free approach path.', missionStatus: tools.getMissionStatus().data };
  }

  const approachRes = executeJointPath(tools, [...approachPlan.path, pickPair.pickJoints]);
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

  // 5. Lift from pick while holding object (checks held-object swept collision)
  const postPickJoints = tools.getJointPositions().data;
  const liftJoints = findSafeLiftJoints(tools, postPickJoints);
  if (!liftJoints) {
    returnModuleAndRetract(tools, postPickJoints, approachPlan.path, env.obstacles);
    return { ok: false, error: 'Failed to find collision-free lift pose after grasp.', missionStatus: tools.getMissionStatus().data };
  }

  // 6. Solve place & pre-place configurations (checks held-object collision + open-jaw retreat)
  const placePair = findPlacePair(
    tools,
    dest.position,
    graspOffset,
    curTcpYaw,
    dest,
    heldObj.yaw,
    liftJoints,
    env.obstacles
  );
  if (!placePair) {
    returnModuleAndRetract(tools, postPickJoints, approachPlan.path, env.obstacles);
    return { ok: false, error: 'Failed to find collision-free place IK.', missionStatus: tools.getMissionStatus().data };
  }

  // 7. Plan collision-free transfer path from liftJoints -> prePlaceJoints (25/10/3mm transit margins)
  const transferPlan = planJointPath(tools, liftJoints, placePair.prePlaceJoints, {
    workspace: env.workspace,
    rng,
    yawHint: placePair.targetTcpYaw,
  });
  if (!transferPlan) {
    returnModuleAndRetract(tools, postPickJoints, approachPlan.path, env.obstacles);
    return { ok: false, error: 'Failed to plan collision-free transfer path.', missionStatus: tools.getMissionStatus().data };
  }

  const transferRes = executeJointPath(tools, [postPickJoints, ...transferPlan.path, placePair.placeJoints]);
  if (!transferRes.ok) {
    return { ok: false, error: transferRes, missionStatus: tools.getMissionStatus().data };
  }

  // 8. Release object and retract cleanly (collision & 110 mm open-jaw checked)
  const releaseRes = tools.openGripper();
  if (!releaseRes.ok) {
    return { ok: false, error: releaseRes, missionStatus: tools.getMissionStatus().data };
  }

  if (!isSegmentFree(tools, placePair.placeJoints, placePair.prePlaceJoints, 0.001, env.obstacles)) {
    return { ok: false, error: 'Post-release retract path blocked.', missionStatus: tools.getMissionStatus().data };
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
    approachMarginMm: Math.round(approachPlan.usedMargin * 1000),
    transferMarginMm: Math.round(transferPlan.usedMargin * 1000),
    missionStatus: tools.getMissionStatus().data,
  };
}

export default runMission;
