/**
 * PROJECT ATLAS — Dashboard Controller
 *
 * Uses the EXACT same `SimulationEngine`, `createRobotTools`, and
 * `candidate/controller/missionController.js` as headless CLI execution.
 */

import { SimulationEngine, DEFAULT_BASELINE_SCENARIO } from '../../../packages/simulation-engine/index.js';
import { createRobotTools } from '../../../packages/robot-tools/index.js';
import { runMission } from '../../../candidate/controller/missionController.js';
import { runMission as runCollisionDemo } from '../../../candidate/experiments/collision_demo_controller.js';
import * as blackBoxStore from '../../../candidate/black-box/store.js';
import { AtlasScene3D } from './scene3d.js';

const scene3d = new AtlasScene3D(document.getElementById('scene-container'));

// UI refs
const elScenario = document.getElementById('select-scenario');
const elSeed = document.getElementById('input-seed');
const elSpeed = document.getElementById('select-speed');
const elExecPill = document.getElementById('exec-pill');
const elExecMsg = document.getElementById('exec-message');
const elHudScenario = document.getElementById('hud-scenario');
const elHudTime = document.getElementById('hud-time');
const elHudCollision = document.getElementById('hud-collision');
const elLogOutput = document.getElementById('log-output');

const elTelTcp = document.getElementById('tel-tcp');
const elTelGripper = document.getElementById('tel-gripper');
const elTelHeld = document.getElementById('tel-held');
const elTelCol = document.getElementById('tel-collision');
const elTelClearance = document.getElementById('tel-clearance');
const elTelLastCmd = document.getElementById('tel-last-cmd');
const elTelJoints = document.getElementById('tel-joints');
const elTelCriteria = document.getElementById('tel-criteria');

const elMTime = document.getElementById('m-time');
const elMPath = document.getElementById('m-path');
const elMJoint = document.getElementById('m-joint');
const elMCmds = document.getElementById('m-cmds');
const elMCol = document.getElementById('m-col');
const elMRate = document.getElementById('m-rate');
const elBaselineBox = document.getElementById('baseline-box');

let scenarios = [{ id: 'baseline', name: DEFAULT_BASELINE_SCENARIO.name, level: 1, scenario: DEFAULT_BASELINE_SCENARIO }];
let currentEngine = null;
let playbackFrames = [];
let playbackIdx = 0;
let playbackPaused = false;
let playbackTimer = null;
let sessionRuns = 0;
let sessionPasses = 0;
let savedBaseline = null;

// Assessment 180-minute countdown timer
let timerRemainingSec = 180 * 60;
let timerInterval = null;

function formatHMS(sec) {
  const s = Math.max(0, Math.floor(sec));
  const h = String(Math.floor(s / 3600)).padStart(2, '0');
  const m = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
  const r = String(s % 60).padStart(2, '0');
  return `${h}:${m}:${r}`;
}

document.getElementById('btn-timer-toggle').addEventListener('click', (e) => {
  if (timerInterval) {
    clearInterval(timerInterval);
    timerInterval = null;
    e.target.textContent = 'Resume';
  } else {
    e.target.textContent = 'Pause';
    timerInterval = setInterval(() => {
      timerRemainingSec = Math.max(0, timerRemainingSec - 1);
      document.getElementById('assessment-timer').textContent = formatHMS(timerRemainingSec);
    }, 1000);
  }
});

// Tabs
document.querySelectorAll('.tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
  });
});

document.getElementById('btn-reset-cam').addEventListener('click', () => scene3d.resetCamera());

function buildActiveScenario() {
  const chosen = scenarios.find((s) => s.id === elScenario.value) || scenarios[0];
  const sc = JSON.parse(JSON.stringify(chosen.scenario));

  // Apply permitted local experimentation offsets
  const dx = (Number(document.getElementById('adj-dx').value) || 0) / 1000;
  const dy = (Number(document.getElementById('adj-dy').value) || 0) / 1000;
  const yawDeg = Number(document.getElementById('adj-yaw').value) || 0;
  const destDy = (Number(document.getElementById('adj-dest-dy').value) || 0) / 1000;

  if (sc.objects && sc.objects[0]) {
    sc.objects[0].position[0] += dx;
    sc.objects[0].position[1] += dy;
    sc.objects[0].yaw = (sc.objects[0].yaw || 0) + (yawDeg * Math.PI) / 180;
  }
  if (sc.destination && destDy !== 0) {
    sc.destination.position[1] += destDy;
    const destPlat = (sc.platforms || []).find((p) => p.role === 'destination');
    if (destPlat) destPlat.position[1] += destDy;
  }
  return sc;
}

function setExecState(pillClass, pillText, message) {
  elExecPill.className = `pill ${pillClass}`;
  elExecPill.textContent = pillText;
  elExecMsg.textContent = message;
}

function renderTelemetryFromFrame(frame, finalStatus, logs) {
  scene3d.updateRobotPose(frame.joints, frame.jawWidth, frame.objects);

  elHudTime.textContent = `t = ${frame.simTime.toFixed(3)} s`;
  elTelTcp.textContent = `[${frame.tcpPosition.map((v) => v.toFixed(3)).join(', ')}]`;
  elTelGripper.textContent = `${frame.gripperState.toUpperCase()} (${(frame.jawWidth * 1000).toFixed(0)} mm)`;
  elTelHeld.textContent = frame.holdingObjectId || 'None';

  if (frame.collision) {
    const c0 = frame.collision.contacts?.[0];
    elHudCollision.textContent = 'COLLISION';
    elHudCollision.className = 'hud-bad';
    elTelCol.textContent = c0 ? `${c0.link} <-> ${c0.obstacle}` : 'Detected';
    if (c0?.point) scene3d.setCollisionMarker(c0.point);
  } else {
    elHudCollision.textContent = 'CLEAR';
    elHudCollision.className = 'hud-ok';
    elTelCol.textContent = finalStatus.metrics.collisionCount > 0
      ? `${finalStatus.metrics.collisionCount} event(s)`
      : 'Clear';
  }

  elTelJoints.innerHTML = frame.joints
    .map((q, i) => {
      const deg = ((q * 180) / Math.PI).toFixed(1);
      return `<div class="joint-cell"><span>J${i + 1}</span><span>${q.toFixed(2)} (${deg}°)</span></div>`;
    })
    .join('');

  elTelClearance.textContent = finalStatus.metrics.minObservedClearance != null
    ? `${(finalStatus.metrics.minObservedClearance * 1000).toFixed(1)} mm`
    : '—';

  const lastLog = logs[logs.length - 1];
  elTelLastCmd.textContent = lastLog ? `${lastLog.command} [${lastLog.code}]` : '—';

  elTelCriteria.innerHTML = Object.entries(finalStatus.criteria || {})
    .map(([k, ok]) => `<li><span>${k}</span><span class="${ok ? 'crit-ok' : 'crit-no'}">${ok ? 'PASS' : 'PENDING'}</span></li>`)
    .join('');
}

function renderPerformance(status) {
  const m = status.metrics;
  elMTime.textContent = `${m.simTime.toFixed(3)} s`;
  elMPath.textContent = `${m.endEffectorPathLength.toFixed(3)} m`;
  elMJoint.textContent = `${m.totalJointMovement.toFixed(3)} rad`;
  elMCmds.textContent = String(m.commandCount);
  elMCol.textContent = String(m.collisionCount);
  elMRate.textContent = `${sessionPasses} / ${sessionRuns}`;

  if (savedBaseline?.aggregate) {
    const b = savedBaseline.aggregate;
    const pct = (cur, old) => (old > 0 ? (((old - cur) / old) * 100).toFixed(1) : '0.0');
    elBaselineBox.innerHTML =
      `Baseline Time : ${b.avgSimTime}s -> ${m.simTime}s (${pct(m.simTime, b.avgSimTime)}%)<br/>` +
      `Baseline Joint: ${b.avgJointMovement}rad -> ${m.totalJointMovement}rad (${pct(m.totalJointMovement, b.avgJointMovement)}%)<br/>` +
      `Baseline Path : ${b.avgPathLength}m -> ${m.endEffectorPathLength}m (${pct(m.endEffectorPathLength, b.avgPathLength)}%)`;
  }
}

function renderLogs(logs) {
  elLogOutput.innerHTML = logs
    .map(
      (l) =>
        `<div class="log-entry ${l.ok ? 'ok' : 'err'}">[${l.simTime.toFixed(3)}s] <strong>${l.command}</strong> (${l.code}) — ${l.message}</div>`
    )
    .join('');
  elLogOutput.scrollTop = elLogOutput.scrollHeight;
}

function stopPlayback() {
  if (playbackTimer) {
    clearTimeout(playbackTimer);
    playbackTimer = null;
  }
}

function resetScene() {
  stopPlayback();
  playbackPaused = false;
  document.getElementById('btn-pause').textContent = 'Pause';
  const sc = buildActiveScenario();
  const seed = Number(elSeed.value) || 42;
  currentEngine = new SimulationEngine(sc, {
    seed,
    scenarioResolver: (id) => scenarios.find((s) => s.id === id)?.scenario || null,
  });
  scene3d.loadScenarioVisuals(sc);
  elHudScenario.textContent = `Scenario: ${sc.id} (seed=${seed})`;

  const frames = currentEngine.getFrames();
  const status = currentEngine.getMissionStatus();
  const logs = currentEngine.getExecutionLogs();
  renderTelemetryFromFrame(frames[0], status, logs);
  renderPerformance(status);
  renderLogs(logs);
  setExecState('pill-idle', 'IDLE', 'Simulation reset cleanly.');
}

async function runCandidateMission() {
  resetScene();
  const sc = currentEngine.getScenario();
  const seed = currentEngine.getSeed();

  setExecState('pill-run', 'RUNNING', 'Executing candidate controller...');

  let status;
  let logs;
  let plannedPath = [];
  let runtimeError = null;

  // Check if candidate configured an external language (Python, C++, Go, etc.) in candidate/atlas.config.json
  let useServerRunner = false;
  try {
    const cfgRes = await fetch('/api/config');
    const cfgJson = await cfgRes.json();
    if (cfgJson.ok && cfgJson.config?.mode === 'command') {
      useServerRunner = true;
    }
  } catch {
    // Fallback to direct in-browser JS execution
  }

  if (sc.id === 'demo_collision_showcase') {
    const tools = createRobotTools(currentEngine);
    try {
      await runCollisionDemo(tools, { scenarioId: sc.id, seed });
    } catch (err) {
      runtimeError = err;
    }
    status = currentEngine.getMissionStatus();
    logs = currentEngine.getExecutionLogs();
    playbackFrames = currentEngine.getFrames();
  } else if (useServerRunner) {
    try {
      const resp = await fetch('/api/run-controller', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scenario: sc, seed }),
      });
      const json = await resp.json();
      if (!json.ok) throw new Error(json.error || 'Server runner error');
      const r = json.result;
      status = r.missionStatus;
      logs = r.logs || [];
      playbackFrames = r.frames || [];
      plannedPath = r.plannedPath || [];
      if (r.runtimeError) runtimeError = new Error(r.runtimeError.message);
    } catch (err) {
      runtimeError = err;
      status = currentEngine.getMissionStatus();
      logs = currentEngine.getExecutionLogs();
      playbackFrames = currentEngine.getFrames();
    }
  } else {
    const tools = createRobotTools(currentEngine);
    try {
      await runMission(tools, { scenarioId: sc.id, seed });
    } catch (err) {
      runtimeError = err;
    }
    status = currentEngine.getMissionStatus();
    logs = currentEngine.getExecutionLogs();
    playbackFrames = currentEngine.getFrames();
    plannedPath = currentEngine.getPlannedPath();
  }

  scene3d.setPlannedPath(plannedPath);

  sessionRuns++;
  if (status.success && !runtimeError) sessionPasses++;

  renderLogs(logs);
  renderPerformance(status);

  const speed = Number(elSpeed.value);
  if (speed === 0 || playbackFrames.length <= 1) {
    scene3d.setExecutedPath(playbackFrames.map((f) => f.tcpPosition));
    renderTelemetryFromFrame(playbackFrames[playbackFrames.length - 1], status, logs);
    finishPlaybackBanner(status, runtimeError);
    return;
  }

  playbackIdx = 0;
  playbackPaused = false;
  const executedPoints = [];

  const stepFrame = () => {
    if (playbackPaused) {
      playbackTimer = setTimeout(stepFrame, 100);
      return;
    }
    const frame = playbackFrames[playbackIdx];
    executedPoints.push(frame.tcpPosition);
    scene3d.setExecutedPath(executedPoints);
    renderTelemetryFromFrame(frame, status, logs);

    if (playbackIdx >= playbackFrames.length - 1) {
      finishPlaybackBanner(status, runtimeError);
      return;
    }
    const dt = Math.max(0.02, playbackFrames[playbackIdx + 1].simTime - frame.simTime);
    playbackIdx++;
    playbackTimer = setTimeout(stepFrame, Math.max(16, (dt * 1000) / speed));
  };
  stepFrame();
}

function finishPlaybackBanner(status, runtimeError) {
  if (runtimeError) {
    setExecState('pill-fail', 'ERROR', `Controller threw: ${runtimeError.message}`);
  } else if (
    currentEngine?.getScenario()?.id === 'demo_collision_showcase' &&
    status.metrics.collisionCount > 0
  ) {
    setExecState(
      'pill-fail',
      'DEMO ONLY',
      `Expected collision detected and halted (${status.metrics.collisionCount} event). Not an L1 pass.`
    );
  } else if (status.success) {
    setExecState('pill-pass', 'PASS', `Mission complete in ${status.metrics.simTime.toFixed(3)}s.`);
  } else {
    setExecState('pill-fail', 'FAIL', status.reason);
  }
}

async function loadScenariosAndProgress() {
  try {
    const res = await fetch('/api/scenarios');
    const json = await res.json();
    if (json.ok && json.scenarios.length) {
      scenarios = json.scenarios;
    }
  } catch {
    // Fallback to default baseline
  }

  const prevVal = elScenario.value;
  elScenario.innerHTML = scenarios
    .map((s) => `<option value="${s.id}">[L${s.level}] ${s.id} — ${s.name}</option>`)
    .join('');
  if (prevVal && scenarios.some((s) => s.id === prevVal)) elScenario.value = prevVal;

  try {
    const bRes = await fetch('/api/baseline');
    const bJson = await bRes.json();
    if (bJson.ok) savedBaseline = bJson.baseline;
  } catch {
    // ignore
  }

  try {
    const pRes = await fetch('/api/progress');
    const pJson = await pRes.json();
    if (pJson.ok) renderProgress(pJson.progress);
  } catch {
    // ignore
  }

  resetScene();
}

function renderProgress(progress) {
  const cur = progress.levels.find((l) => l.level === progress.currentLevel) || progress.levels[0];
  document.getElementById('header-level').textContent = `Level ${cur.level} — ${cur.title}`;

  document.getElementById('levels-list').innerHTML = progress.levels
    .map((l) => {
      const cls = l.completed ? 'done' : l.level === progress.currentLevel ? 'active' : l.unlocked ? '' : 'locked';
      const tag = l.completed ? 'DONE' : l.independent ? 'INDEPENDENT' : l.unlocked ? 'OPEN' : 'LOCKED';
      return `<div class="level-item ${cls}"><span>L${l.level}: ${l.title}</span><strong>${tag}</strong></div>`;
    })
    .join('');

  document.getElementById('current-objective').innerHTML =
    `<strong>Current Objective (L${cur.level} · ${cur.timeMinutes}m):</strong><br/>${cur.objective}` +
    (progress.tamperDetected ? `<br/><span style="color:#ef4444">Warning: unverified unlock receipt rejected.</span>` : '');
}

// Wire buttons
document.getElementById('btn-run').addEventListener('click', runCandidateMission);
document.getElementById('btn-reset').addEventListener('click', resetScene);
document.getElementById('btn-pause').addEventListener('click', (e) => {
  playbackPaused = !playbackPaused;
  e.target.textContent = playbackPaused ? 'Resume' : 'Pause';
});
document.getElementById('btn-refresh-progress').addEventListener('click', loadScenariosAndProgress);
elScenario.addEventListener('change', resetScene);

// Level 2 Black Box scaffold hooks
document.getElementById('btn-bb-load').addEventListener('click', async () => {
  const res = await blackBoxStore.listEntries();
  document.getElementById('blackbox-output').textContent = JSON.stringify(res, null, 2);
});
document.getElementById('btn-bb-export').addEventListener('click', async () => {
  const res = await blackBoxStore.exportHandover();
  document.getElementById('blackbox-output').textContent = JSON.stringify(res, null, 2);
});

loadScenariosAndProgress();
