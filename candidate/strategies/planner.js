/**
 * Deterministic Collision-Free Motion Planner for ATLAS-6R.
 *
 * Pure ES module (no Node-only imports, no Math.random, no wall-clock).
 * Combines:
 *   1. Direct joint-space segment check
 *   2. Geometry-aware 1- and 2-waypoint Cartesian detour candidates (high-arc & radial inner/outer)
 *   3. Seeded Joint-Space RRT-Connect with greedy path shortcutting as a general fallback
 */

const JOINT_LIMITS = [
  [-2.9671, 2.9671], // J1
  [-1.7453, 2.0944], // J2
  [-2.2689, 2.0944], // J3
  [-3.1416, 3.1416], // J4
  [-2.0944, 2.0944], // J5
  [-3.1416, 3.1416], // J6
];

/**
 * Deterministic Mulberry32 PRNG.
 * @param {number} seed
 */
export function createSeededRng(seed = 42) {
  let a = (seed >>> 0) || 1;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function jointDist(a, b) {
  let s = 0;
  for (let i = 0; i < 6; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

function lerpJoints(a, b, t) {
  const out = new Array(6);
  for (let i = 0; i < 6; i++) {
    out[i] = a[i] + (b[i] - a[i]) * t;
  }
  return out;
}

function wrapAngle(a) {
  let x = ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  if (x <= -Math.PI) x += 2 * Math.PI;
  return x;
}

function vecSub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function vecAdd(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function vecDot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function vecCross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function mat3Vec(A, v) {
  return [
    A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
    A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
    A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
  ];
}
function rotZ(a) {
  const c = Math.cos(a), s = Math.sin(a);
  return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
}

function obbOverlap(A, B) {
  const axesA = [
    [A.rotation[0][0], A.rotation[1][0], A.rotation[2][0]],
    [A.rotation[0][1], A.rotation[1][1], A.rotation[2][1]],
    [A.rotation[0][2], A.rotation[1][2], A.rotation[2][2]],
  ];
  const axesB = [
    [B.rotation[0][0], B.rotation[1][0], B.rotation[2][0]],
    [B.rotation[0][1], B.rotation[1][1], B.rotation[2][1]],
    [B.rotation[0][2], B.rotation[1][2], B.rotation[2][2]],
  ];
  const tVec = vecSub(B.center, A.center);
  const testAxes = [...axesA, ...axesB];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      const c = vecCross(axesA[i], axesB[j]);
      const n = Math.hypot(c[0], c[1], c[2]);
      if (n > 1e-6) testAxes.push([c[0] / n, c[1] / n, c[2] / n]);
    }
  }
  for (const axis of testAxes) {
    const pA = A.halfExtents[0] * Math.abs(vecDot(axesA[0], axis)) + A.halfExtents[1] * Math.abs(vecDot(axesA[1], axis)) + A.halfExtents[2] * Math.abs(vecDot(axesA[2], axis));
    const pB = B.halfExtents[0] * Math.abs(vecDot(axesB[0], axis)) + B.halfExtents[1] * Math.abs(vecDot(axesB[1], axis)) + B.halfExtents[2] * Math.abs(vecDot(axesB[2], axis));
    if (pA + pB - Math.abs(vecDot(tVec, axis)) <= 0) return false;
  }
  return true;
}

function segToCylDist(a, b, cyl) {
  const [cx, cy, cz] = cyl.position;
  const zMin = cz - cyl.height * 0.5;
  const zMax = cz + cyl.height * 0.5;
  let best = Infinity;
  for (let k = 0; k <= 8; k++) {
    const t = k / 8;
    const px = a[0] + (b[0] - a[0]) * t;
    const py = a[1] + (b[1] - a[1]) * t;
    const pz = a[2] + (b[2] - a[2]) * t;
    const dr = Math.max(0, Math.hypot(px - cx, py - cy) - cyl.radius);
    const dz = pz < zMin ? zMin - pz : (pz > zMax ? pz - zMax : 0);
    const d = Math.hypot(dr, dz);
    if (d < best) best = d;
  }
  return best;
}

/**
 * Check whether placing `targetObj` at `dest.position` overlaps any other object in `allObjects`.
 */
export function isPlacementSpotFree(dest, targetObj, allObjects) {
  const placeObb = {
    center: dest.position,
    halfExtents: targetObj.size.map((s) => s * 0.5),
    rotation: rotZ(dest.yaw ?? targetObj.yaw ?? 0),
  };
  for (const other of allObjects || []) {
    if (other.id === targetObj.id) continue;
    const otherObb = {
      center: other.position,
      halfExtents: (other.size || [0.07, 0.07, 0.08]).map((s) => s * 0.5),
      rotation: rotZ(other.yaw || 0),
    };
    if (obbOverlap(placeObb, otherObb)) {
      return { free: false, blockingObjectId: other.id };
    }
  }
  return { free: true, blockingObjectId: null };
}

/**
 * Check 110 mm open gripper jaws (along TCP Y-axis) against obstacles.
 */
export function isOpenJawFree(tools, joints, obstacles) {
  if (!obstacles || obstacles.length === 0) return true;
  const fk = tools.computeFK(joints).data;
  const R_tcp = fk.tcp.orientation.rotationMatrix;
  const jawCenter = vecAdd(fk.tcp.position, mat3Vec(R_tcp, [0, 0, -0.022]));
  const jawObb = {
    center: jawCenter,
    halfExtents: [0.014, 0.055, 0.022],
    rotation: R_tcp,
  };
  const yAxis = [R_tcp[0][1], R_tcp[1][1], R_tcp[2][1]];
  const segA = vecSub(jawCenter, [yAxis[0] * 0.055, yAxis[1] * 0.055, yAxis[2] * 0.055]);
  const segB = vecAdd(jawCenter, [yAxis[0] * 0.055, yAxis[1] * 0.055, yAxis[2] * 0.055]);

  for (const obs of obstacles) {
    if (obs.type === 'cylinder') {
      if (segToCylDist(segA, segB, obs) < 0.018) return false;
    } else {
      const sz = obs.size || [0.1, 0.1, 0.1];
      const boxObb = {
        center: obs.position,
        halfExtents: [sz[0] * 0.5, sz[1] * 0.5, sz[2] * 0.5],
        rotation: rotZ(obs.yaw || 0),
      };
      if (obbOverlap(jawObb, boxObb)) return false;
    }
  }
  return true;
}

export function isSegmentFree(tools, fromJoints, toJoints, safetyMargin = 0.005, openJawObstacles = null) {
  const res = tools.checkCollision(
    { fromJoints, toJoints },
    { safetyMargin }
  );
  if (!res.ok || !res.data || res.data.colliding) return false;
  if (openJawObstacles && openJawObstacles.length > 0) {
    let maxDq = 0;
    for (let i = 0; i < 6; i++) maxDq = Math.max(maxDq, Math.abs(toJoints[i] - fromJoints[i]));
    const steps = Math.max(2, Math.ceil(maxDq / 0.03));
    for (let k = 0; k <= steps; k++) {
      if (!isOpenJawFree(tools, lerpJoints(fromJoints, toJoints, k / steps), openJawObstacles)) {
        return false;
      }
    }
  }
  return true;
}

export function isConfigFree(tools, joints, safetyMargin = 0.005, openJawObstacles = null) {
  const res = tools.checkCollision(joints, { safetyMargin });
  if (!res.ok || !res.data || res.data.colliding) return false;
  if (openJawObstacles && openJawObstacles.length > 0) {
    return isOpenJawFree(tools, joints, openJawObstacles);
  }
  return true;
}

/**
 * Find the first collision-free IK branch for a target pose, trying yawCandidates if provided.
 * @returns {number[] | null}
 */
export function solveFreeIK(tools, targetPose, seedJoints, safetyMargin = 0.005, openJawObstacles = null) {
  const yaws = targetPose.yawCandidates && targetPose.yawCandidates.length > 0
    ? targetPose.yawCandidates
    : [targetPose.yaw ?? 0];

  for (const yaw of yaws) {
    const ik = tools.solveIK({ position: targetPose.position, yaw }, { seedJoints });
    if (!ik.ok || !ik.data) continue;
    const solutions = ik.data.allSolutions || [{ joints: ik.data.joints }];
    for (const sol of solutions) {
      if (isConfigFree(tools, sol.joints, safetyMargin, openJawObstacles)) {
        return sol.joints;
      }
    }
  }
  return null;
}

/**
 * Generate geometry-derived Cartesian waypoint candidates between start TCP and goal TCP.
 * Uses only workspace bounds and start/goal positions (no scenario/obstacle hardcoding).
 */
function buildCartesianDetourCandidates(pStart, pGoal, yawMid, workspace) {
  const candidates = [];
  const midX = 0.5 * (pStart[0] + pGoal[0]);
  const midY = 0.5 * (pStart[1] + pGoal[1]);

  const aStart = Math.atan2(pStart[1], pStart[0]);
  const aGoal = Math.atan2(pGoal[1], pGoal[0]);
  const diff = wrapAngle(aGoal - aStart);
  const aMid = wrapAngle(aStart + 0.5 * diff);
  const aMidOpp = wrapAngle(aMid + Math.PI);

  const clampZ = (z) => Math.max(0.10, Math.min((workspace?.zMax ?? 1.15) - 0.12, z));
  const clampXY = (x, y) => [
    Math.max((workspace?.xMin ?? -0.75) + 0.08, Math.min((workspace?.xMax ?? 0.85) - 0.08, x)),
    Math.max((workspace?.yMin ?? -0.80) + 0.08, Math.min((workspace?.yMax ?? 0.80) - 0.08, y)),
  ];

  // 1. High-altitude flyover waypoints (clears low/mid barriers)
  for (const zFly of [0.55, 0.70, 0.78, 0.86, 0.94]) {
    const z = clampZ(zFly);
    candidates.push([[midX, midY, z]]);
    candidates.push([
      [pStart[0], pStart[1], z],
      [pGoal[0], pGoal[1], z],
    ]);
  }

  // 2. Radial detours (inner corridor near base vs outer corridor) at varied Z
  const rStart = Math.hypot(pStart[0], pStart[1]);
  const rGoal = Math.hypot(pGoal[0], pGoal[1]);
  const rAvg = 0.5 * (rStart + rGoal);
  const radii = [
    Math.max(0.16, rAvg - 0.24),
    Math.max(0.20, rAvg - 0.14),
    Math.min(0.68, rAvg + 0.14),
    Math.min(0.72, rAvg + 0.22),
  ];

  for (const zTest of [Math.max(pStart[2], pGoal[2], 0.28), 0.45, 0.65]) {
    const z = clampZ(zTest);
    for (const r of radii) {
      const [wx, wy] = clampXY(r * Math.cos(aMid), r * Math.sin(aMid));
      candidates.push([[wx, wy, z]]);
    }
    // Also try going behind the base if front is blocked
    const [bx, by] = clampXY(0.38 * Math.cos(aMidOpp), 0.38 * Math.sin(aMidOpp));
    candidates.push([
      [pStart[0], pStart[1], clampZ(0.45)],
      [bx, by, clampZ(0.55)],
      [pGoal[0], pGoal[1], clampZ(0.45)],
    ]);
  }

  // 3. Lateral X/Y shifts around midpoint
  for (const dx of [-0.20, 0.20, -0.30, 0.30]) {
    const [wx, wy] = clampXY(midX + dx, midY);
    candidates.push([[wx, wy, clampZ(0.32)]]);
    candidates.push([[wx, wy, clampZ(0.52)]]);
  }

  return candidates.map((wps) => wps.map((pos) => ({ position: pos, yaw: yawMid })));
}

/**
 * Try connecting qStart -> qGoal via a small list of pose waypoints.
 * Returns joint path [qStart, ..., qGoal] or null.
 */
function tryPoseWaypoints(tools, qStart, qGoal, poseWaypoints, safetyMargin, openJawObstacles) {
  const path = [qStart];
  let prevQ = qStart;
  for (const pose of poseWaypoints) {
    const qNext = solveFreeIK(tools, pose, prevQ, safetyMargin, openJawObstacles);
    if (!qNext) return null;
    if (!isSegmentFree(tools, prevQ, qNext, safetyMargin, openJawObstacles)) return null;
    path.push(qNext);
    prevQ = qNext;
  }
  if (!isSegmentFree(tools, prevQ, qGoal, safetyMargin, openJawObstacles)) return null;
  path.push(qGoal);
  return path;
}

/**
 * Deterministic Joint-Space RRT-Connect planner.
 */
function rrtConnect(tools, qStart, qGoal, rng, options = {}) {
  const safetyMargin = options.safetyMargin ?? 0.005;
  const maxIter = options.maxIter ?? 1200;
  const stepSize = options.stepSize ?? 0.45; // rad in joint space
  const openJawObstacles = options.openJawObstacles || null;

  const treeA = [{ q: qStart, parent: -1 }];
  const treeB = [{ q: qGoal, parent: -1 }];

  const sampleConfig = () => {
    // 15% goal-biased sampling around midpoint/goal
    if (rng() < 0.15) {
      return lerpJoints(qStart, qGoal, rng());
    }
    const q = new Array(6);
    for (let i = 0; i < 6; i++) {
      const [lo, hi] = JOINT_LIMITS[i];
      // Keep J4/J6 near start/goal range to avoid unnecessary full rotations
      if (i === 3 || i === 5) {
        const span = 0.6;
        const mid = 0.5 * (qStart[i] + qGoal[i]);
        const minV = Math.max(lo, mid - span);
        const maxV = Math.min(hi, mid + span);
        q[i] = minV + rng() * (maxV - minV);
      } else {
        q[i] = lo + rng() * (hi - lo);
      }
    }
    return q;
  };

  const nearestIdx = (tree, target) => {
    let bestI = 0;
    let bestD = Infinity;
    for (let i = 0; i < tree.length; i++) {
      const d = jointDist(tree[i].q, target);
      if (d < bestD) {
        bestD = d;
        bestI = i;
      }
    }
    return bestI;
  };

  const extend = (tree, target) => {
    const idx = nearestIdx(tree, target);
    const qNear = tree[idx].q;
    const d = jointDist(qNear, target);
    if (d < 1e-6) return { status: 'reached', idx };

    const qNew = d <= stepSize ? target : lerpJoints(qNear, target, stepSize / d);
    if (!isSegmentFree(tools, qNear, qNew, safetyMargin, openJawObstacles)) {
      return { status: 'trapped', idx };
    }
    const newIdx = tree.length;
    tree.push({ q: qNew, parent: idx });
    return { status: d <= stepSize ? 'reached' : 'advanced', idx: newIdx };
  };

  const connect = (tree, target) => {
    let res;
    for (let k = 0; k < 20; k++) {
      res = extend(tree, target);
      if (res.status !== 'advanced') return res;
    }
    return res;
  };

  const extractPath = (tree, idx) => {
    const out = [];
    let cur = idx;
    while (cur !== -1) {
      out.push(tree[cur].q);
      cur = tree[cur].parent;
    }
    out.reverse();
    return out;
  };

  let swapped = false;
  for (let iter = 0; iter < maxIter; iter++) {
    const tA = swapped ? treeB : treeA;
    const tB = swapped ? treeA : treeB;

    const qRand = sampleConfig();
    const extA = extend(tA, qRand);
    if (extA.status !== 'trapped') {
      const qNew = tA[extA.idx].q;
      const connB = connect(tB, qNew);
      if (connB.status === 'reached') {
        const pathA = extractPath(tA, extA.idx);
        const pathB = extractPath(tB, connB.idx);
        const full = swapped
          ? [...pathB, ...pathA.slice(0, -1).reverse()]
          : [...pathA, ...pathB.slice(0, -1).reverse()];
        return shortcutPath(tools, full, safetyMargin, openJawObstacles);
      }
    }
    swapped = !swapped;
  }

  return null;
}

/**
 * Greedy deterministic path shortcutting to remove redundant RRT zig-zags.
 */
function shortcutPath(tools, path, safetyMargin, openJawObstacles) {
  if (path.length <= 2) return path;
  let current = [...path];
  let improved = true;
  while (improved && current.length > 2) {
    improved = false;
    for (let i = 0; i < current.length - 2; i++) {
      for (let j = current.length - 1; j > i + 1; j--) {
        if (isSegmentFree(tools, current[i], current[j], safetyMargin, openJawObstacles)) {
          current = [...current.slice(0, i + 1), ...current.slice(j)];
          improved = true;
          break;
        }
      }
      if (improved) break;
    }
  }
  return current;
}

/**
 * Plan a collision-free joint-space trajectory from `qStart` to `qGoal`
 * trying a descending list of transit safety margins (default [25mm, 10mm, 3mm]).
 *
 * @param {object} tools
 * @param {number[]} qStart
 * @param {number[]} qGoal
 * @param {{ workspace?: object, rng?: () => number, transitMargins?: number[], yawHint?: number, openJawObstacles?: object[] }} [options]
 * @returns {{ path: number[][], usedMargin: number } | null}
 */
export function planJointPath(tools, qStart, qGoal, options = {}) {
  const margins = options.transitMargins || [0.025, 0.010, 0.003];
  const rng = options.rng || createSeededRng(42);
  const yawHint = options.yawHint ?? 0;
  const openJawObstacles = options.openJawObstacles || null;

  const pStart = tools.computeFK(qStart).data.tcp.position;
  const pGoal = tools.computeFK(qGoal).data.tcp.position;
  const candidates = buildCartesianDetourCandidates(pStart, pGoal, yawHint, options.workspace);

  for (const margin of margins) {
    // 1. Direct joint-space move
    if (isSegmentFree(tools, qStart, qGoal, margin, openJawObstacles)) {
      return { path: [qStart, qGoal], usedMargin: margin };
    }

    // 2. Geometry-derived 1-2 waypoint Cartesian detours
    for (const wps of candidates) {
      const path = tryPoseWaypoints(tools, qStart, qGoal, wps, margin, openJawObstacles);
      if (path) return { path, usedMargin: margin };
    }

    // 3. General seeded RRT-Connect fallback at this margin
    const rrtPath = rrtConnect(tools, qStart, qGoal, rng, { safetyMargin: margin, openJawObstacles });
    if (rrtPath) return { path: rrtPath, usedMargin: margin };
  }

  return null;
}
