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

export function isSegmentFree(tools, fromJoints, toJoints, safetyMargin = 0.005) {
  const res = tools.checkCollision(
    { fromJoints, toJoints },
    { safetyMargin }
  );
  return Boolean(res.ok && res.data && !res.data.colliding);
}

export function isConfigFree(tools, joints, safetyMargin = 0.005) {
  const res = tools.checkCollision(joints, { safetyMargin });
  return Boolean(res.ok && res.data && !res.data.colliding);
}

/**
 * Find the first collision-free IK branch for a target pose.
 * @returns {number[] | null}
 */
export function solveFreeIK(tools, targetPose, seedJoints, safetyMargin = 0.005) {
  const ik = tools.solveIK(targetPose, { seedJoints });
  if (!ik.ok || !ik.data) return null;
  const solutions = ik.data.allSolutions || [{ joints: ik.data.joints }];
  for (const sol of solutions) {
    if (isConfigFree(tools, sol.joints, safetyMargin)) {
      return sol.joints;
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
function tryPoseWaypoints(tools, qStart, qGoal, poseWaypoints, safetyMargin) {
  const path = [qStart];
  let prevQ = qStart;
  for (const pose of poseWaypoints) {
    const qNext = solveFreeIK(tools, pose, prevQ, safetyMargin);
    if (!qNext) return null;
    if (!isSegmentFree(tools, prevQ, qNext, safetyMargin)) return null;
    path.push(qNext);
    prevQ = qNext;
  }
  if (!isSegmentFree(tools, prevQ, qGoal, safetyMargin)) return null;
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
    if (!isSegmentFree(tools, qNear, qNew, safetyMargin)) {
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
        return shortcutPath(tools, full, safetyMargin);
      }
    }
    swapped = !swapped;
  }

  return null;
}

/**
 * Greedy deterministic path shortcutting to remove redundant RRT zig-zags.
 */
function shortcutPath(tools, path, safetyMargin) {
  if (path.length <= 2) return path;
  let current = [...path];
  let improved = true;
  while (improved && current.length > 2) {
    improved = false;
    for (let i = 0; i < current.length - 2; i++) {
      for (let j = current.length - 1; j > i + 1; j--) {
        if (isSegmentFree(tools, current[i], current[j], safetyMargin)) {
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
 * Plan a collision-free joint-space trajectory from `qStart` to `qGoal`.
 *
 * @param {object} tools
 * @param {number[]} qStart
 * @param {number[]} qGoal
 * @param {{ workspace?: object, rng?: () => number, safetyMargin?: number, yawHint?: number }} [options]
 * @returns {number[][] | null} Array of joint configurations [qStart, ..., qGoal]
 */
export function planJointPath(tools, qStart, qGoal, options = {}) {
  const safetyMargin = options.safetyMargin ?? 0.003;
  const rng = options.rng || createSeededRng(42);
  const yawHint = options.yawHint ?? 0;

  // 1. Direct joint-space move
  if (isSegmentFree(tools, qStart, qGoal, safetyMargin)) {
    return [qStart, qGoal];
  }

  // 2. Geometry-derived 1-2 waypoint Cartesian detours
  const pStart = tools.computeFK(qStart).data.tcp.position;
  const pGoal = tools.computeFK(qGoal).data.tcp.position;
  const candidates = buildCartesianDetourCandidates(pStart, pGoal, yawHint, options.workspace);
  for (const wps of candidates) {
    const path = tryPoseWaypoints(tools, qStart, qGoal, wps, safetyMargin);
    if (path) return path;
  }

  // 3. General seeded RRT-Connect fallback
  const rrtPath = rrtConnect(tools, qStart, qGoal, rng, { safetyMargin });
  if (rrtPath) return rrtPath;

  // 4. Retry RRT-Connect with zero extra margin if 3 mm was too strict
  if (safetyMargin > 0) {
    return rrtConnect(tools, qStart, qGoal, rng, { safetyMargin: 0, maxIter: 1500 });
  }

  return null;
}
