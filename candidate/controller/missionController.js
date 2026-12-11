/**
 * PROJECT ATLAS — Optimized Mission Controller (Level 2)
 * Dynamic, collision-free 3D motion planner minimizing cycle time, joint travel,
 * and command count while preserving 100% reliability and fault recovery.
 */

function createRng(seed = 12345) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function jointDist(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

function lerpJoints(a, b, t) {
  return a.map((v, i) => v + (b[i] - v) * t);
}

function isSegmentClear(tools, fromJoints, toJoints, safetyMargin = 0.004) {
  const res = tools.checkCollision({ fromJoints, toJoints }, { safetyMargin });
  return res.ok && res.data && !res.data.colliding;
}

function isPoseClear(tools, joints, safetyMargin = 0.004) {
  const res = tools.checkCollision(joints, { safetyMargin });
  return res.ok && res.data && !res.data.colliding;
}

function solveClearIK(tools, targetPose, seedJoints, safetyMargin = 0.004) {
  const ik = tools.solveIK(targetPose, { seedJoints });
  if (!ik.ok || !ik.data) return null;

  const candidates = [];
  if (ik.data.joints) candidates.push(ik.data.joints);
  if (Array.isArray(ik.data.allSolutions)) {
    for (const sol of ik.data.allSolutions) {
      candidates.push(sol);
    }
  }

  for (const joints of candidates) {
    if (isPoseClear(tools, joints, safetyMargin)) {
      return joints;
    }
  }
  return null;
}

function shortcutPath(tools, path, safetyMargin = 0.004) {
  if (path.length <= 2) return path;
  const pruned = [path[0]];
  let i = 0;
  while (i < path.length - 1) {
    let furthest = i + 1;
    for (let j = path.length - 1; j > i + 1; j--) {
      if (isSegmentClear(tools, path[i], path[j], safetyMargin)) {
        furthest = j;
        break;
      }
    }
    pruned.push(path[furthest]);
    i = furthest;
  }
  return pruned;
}

/**
 * Plan minimum-joint-travel collision-free path:
 * 1. Direct segment check.
 * 2. Evaluate all 1-waypoint Cartesian detours (mid-corridor, overhead, outer/inner arcs)
 *    and select the collision-free candidate with minimum total joint distance.
 * 3. Deterministic RRT-Connect + greedy shortcut pruning as general fallback.
 */
function planJointPath(tools, startJoints, goalJoints, startPos, goalPos, yaw, workspace, seed = 42) {
  const safetyMargin = 0.003;

  if (isSegmentClear(tools, startJoints, goalJoints, safetyMargin)) {
    return [startJoints, goalJoints];
  }

  const midX = (startPos[0] + goalPos[0]) * 0.5;
  const midY = (startPos[1] + goalPos[1]) * 0.5;
  const detourPositions = [
    // Mid-height corridor candidates (ideal for efficiency_corridor)
    [midX, midY, 0.38],
    [midX, midY, 0.46],
    [midX - 0.08, midY, 0.36],
    // Overhead candidates
    [midX, midY, 0.54],
    [midX, midY, 0.62],
    [midX, midY, 0.74],
    [midX, midY, 0.85],
    // Inner / outer lateral arcs
    [0.32, midY, 0.32],
    [0.24, midY, 0.36],
    [0.22, midY, 0.52],
    [0.62, midY, 0.28],
    [0.66, 0.0, 0.30],
    [0.68, midY, 0.36],
    [0.72, midY, 0.26],
    [0.36, 0.0, 0.78],
  ];

  let bestPath = null;
  let bestCost = Infinity;

  for (const pos of detourPositions) {
    if (
      pos[0] < workspace.xMin + 0.05 || pos[0] > workspace.xMax - 0.05 ||
      pos[1] < workspace.yMin + 0.05 || pos[1] > workspace.yMax - 0.05 ||
      pos[2] < 0.10 || pos[2] > workspace.zMax - 0.05
    ) {
      continue;
    }
    const midJoints = solveClearIK(tools, { position: pos, yaw }, startJoints, safetyMargin);
    if (!midJoints) continue;
    if (
      isSegmentClear(tools, startJoints, midJoints, safetyMargin) &&
      isSegmentClear(tools, midJoints, goalJoints, safetyMargin)
    ) {
      const cost = jointDist(startJoints, midJoints) + jointDist(midJoints, goalJoints);
      if (cost < bestCost) {
        bestCost = cost;
        bestPath = [startJoints, midJoints, goalJoints];
      }
    }
  }

  if (bestPath) {
    return bestPath;
  }

  // Deterministic RRT-Connect fallback
  const rng = createRng(seed + 997);
  const treeA = [{ joints: startJoints, parent: -1 }];
  const treeB = [{ joints: goalJoints, parent: -1 }];

  const findNearest = (tree, q) => {
    let bestIdx = 0;
    let bestD = Infinity;
    for (let i = 0; i < tree.length; i++) {
      const d = jointDist(tree[i].joints, q);
      if (d < bestD) {
        bestD = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  };

  const reconstruct = (nodeAIdx, nodeBIdx, aIsStart) => {
    const pathA = [];
    let cur = nodeAIdx;
    while (cur !== -1) {
      pathA.push(treeA[cur].joints);
      cur = treeA[cur].parent;
    }
    pathA.reverse();

    const pathB = [];
    cur = nodeBIdx;
    while (cur !== -1) {
      pathB.push(treeB[cur].joints);
      cur = treeB[cur].parent;
    }

    const combined = aIsStart ? [...pathA, ...pathB] : [...pathB.reverse(), ...pathA.reverse()];
    return shortcutPath(tools, combined, safetyMargin);
  };

  let aIsStart = true;
  for (let iter = 0; iter < 220; iter++) {
    const x = 0.15 + rng() * 0.60;
    const y = -0.62 + rng() * 1.24;
    const z = 0.14 + rng() * 0.78;
    const seedQ = treeA[Math.floor(rng() * treeA.length)].joints;

    const qSample = solveClearIK(tools, { position: [x, y, z], yaw }, seedQ, safetyMargin);
    if (!qSample) continue;

    const idxA = findNearest(treeA, qSample);
    const qFromA = treeA[idxA].joints;
    let qNewA = qSample;
    if (!isSegmentClear(tools, qFromA, qNewA, safetyMargin)) {
      const qHalf = lerpJoints(qFromA, qSample, 0.5);
      if (!isPoseClear(tools, qHalf, safetyMargin) || !isSegmentClear(tools, qFromA, qHalf, safetyMargin)) {
        continue;
      }
      qNewA = qHalf;
    }

    const newAIdx = treeA.length;
    treeA.push({ joints: qNewA, parent: idxA });

    const idxB = findNearest(treeB, qNewA);
    const qFromB = treeB[idxB].joints;
    if (isSegmentClear(tools, qFromB, qNewA, safetyMargin)) {
      return reconstruct(newAIdx, idxB, aIsStart);
    }

    const qHalfB = lerpJoints(qFromB, qNewA, 0.5);
    if (isPoseClear(tools, qHalfB, safetyMargin) && isSegmentClear(tools, qFromB, qHalfB, safetyMargin)) {
      const newBIdx = treeB.length;
      treeB.push({ joints: qHalfB, parent: idxB });
      if (isSegmentClear(tools, qHalfB, qNewA, safetyMargin)) {
        return reconstruct(newAIdx, newBIdx, aIsStart);
      }
    }

    const tmp = treeA.splice(0, treeA.length, ...treeB);
    treeB.splice(0, treeB.length, ...tmp);
    aIsStart = !aIsStart;
  }

  throw new Error('Failed to find collision-free path between waypoints');
}

function executeJointPath(tools, path, speedScale = 1.0) {
  for (let i = 1; i < path.length; i++) {
    const res = tools.moveJoints(path[i], { speedScale });
    if (!res.ok) {
      throw new Error(`moveJoints failed at segment ${i}: ${res.code} — ${res.message}`);
    }
  }
}

export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const seed = context.seed ?? env.seed ?? 42;
  const workspace = env.workspace;

  const destination = env.destination;
  const targetId = destination.targetObjectId || env.objects[0]?.id;
  const obj = tools.getObjectPose(targetId).data;

  const objPos = obj.position;
  const objYaw = obj.yaw ?? 0;
  const destPos = destination.position;
  const destYaw = destination.yawTolerance != null ? (destination.yaw ?? 0) : objYaw;

  // Compact vertical clearance (+75 mm) to minimize unnecessary Z travel
  const preGraspZ = Math.min(workspace.zMax - 0.10, objPos[2] + 0.075);
  const preGraspPos = [objPos[0], objPos[1], preGraspZ];

  const prePlaceZ = Math.min(workspace.zMax - 0.10, destPos[2] + 0.075);
  const prePlacePos = [destPos[0], destPos[1], prePlaceZ];
  const placePos = [destPos[0], destPos[1], destPos[2] + 0.002];

  if (tools.inspectGripper().data.state !== 'open') {
    tools.openGripper();
  }

  // 1. Approach Pre-Grasp at full valid speedScale (1.0)
  const startJoints = tools.getJointPositions().data;
  const startPos = tools.getEndEffectorPose().data.position;
  const preGraspJoints = solveClearIK(tools, { position: preGraspPos, yaw: objYaw }, startJoints);
  if (!preGraspJoints) {
    throw new Error('UNREACHABLE_POSE: Cannot solve IK for pre-grasp pose');
  }
  const approachPath = planJointPath(tools, startJoints, preGraspJoints, startPos, preGraspPos, objYaw, workspace, seed);
  executeJointPath(tools, approachPath, 1.0);

  // 2. Descend to Grasp & Recover from GRIPPER_SLIP_FAULT if triggered
  let grasped = false;
  for (let attempt = 0; attempt < 5; attempt++) {
    const curPose = tools.getObjectPose(targetId).data;
    const targetGrasp = [curPose.position[0], curPose.position[1], curPose.position[2]];
    const moveRes = tools.moveToPose({ position: targetGrasp, yaw: curPose.yaw ?? objYaw }, { mode: 'linear', speedScale: 1.0 });
    if (!moveRes.ok) {
      throw new Error(`Descend to grasp failed: ${moveRes.code} — ${moveRes.message}`);
    }

    const closeRes = tools.closeGripper();
    const grip = tools.inspectGripper().data;
    if (closeRes.ok && grip.holdingObjectId === targetId) {
      grasped = true;
      break;
    }

    tools.openGripper();
    tools.moveToPose({ position: preGraspPos, yaw: objYaw }, { mode: 'linear', speedScale: 1.0 });
  }

  if (!grasped) {
    throw new Error('Failed to grasp target object after retries');
  }

  // 3. Lift to Pre-Grasp
  const liftRes = tools.moveToPose({ position: preGraspPos, yaw: objYaw }, { mode: 'linear', speedScale: 1.0 });
  if (!liftRes.ok) {
    throw new Error(`Lift failed: ${liftRes.code} — ${liftRes.message}`);
  }

  // 4. Plan & Execute Minimum-Joint-Travel Collision-Free Transit
  const heldJoints = tools.getJointPositions().data;
  const prePlaceJoints = solveClearIK(tools, { position: prePlacePos, yaw: destYaw }, heldJoints);
  if (!prePlaceJoints) {
    throw new Error('UNREACHABLE_POSE: Cannot solve IK for pre-place pose');
  }

  const transitPath = planJointPath(tools, heldJoints, prePlaceJoints, preGraspPos, prePlacePos, destYaw, workspace, seed + 1);
  if (typeof tools.setPlannedPath === 'function') {
    const previewPts = transitPath
      .map((q) => {
        const d = tools.computeFK(q).data || {};
        return d.tcpPosition || d.endEffectorPose?.position || d.endEffector?.position || d.position;
      })
      .filter(Boolean);
    tools.setPlannedPath(previewPts);
  }

  executeJointPath(tools, transitPath, 1.0);

  // 5. Descend & Release cleanly (mission completes upon release)
  const placeRes = tools.moveToPose({ position: placePos, yaw: destYaw }, { mode: 'linear', speedScale: 1.0 });
  if (!placeRes.ok) {
    throw new Error(`Descend to place failed: ${placeRes.code} — ${placeRes.message}`);
  }

  const openRes = tools.openGripper();
  if (!openRes.ok) {
    throw new Error(`Release failed: ${openRes.code} — ${openRes.message}`);
  }

  return {
    controller: 'atlas-optimized-planner-v2',
    scenarioId: env.scenarioId,
    seed,
    missionStatus: tools.getMissionStatus().data,
  };
}

export default runMission;
