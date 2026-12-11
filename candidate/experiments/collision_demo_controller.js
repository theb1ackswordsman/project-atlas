/**
 * Demo-only controller that deliberately attempts a colliding motion.
 * Never use for Level 1 validation or a real robot.
 */
export async function runMission(tools) {
  const state = tools.getJointPositions();
  if (!state.ok) return state;

  const targetJoints = [...state.data];
  targetJoints[0] = 0.8;
  return tools.moveJoints(targetJoints, { speedScale: 1.0 });
}
