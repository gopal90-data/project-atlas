const DEFAULT_HANDOVER = {
  schemaVersion: '1.0.0',
  project: 'PROJECT ATLAS — ATLAS-6R Cell 04',
  updatedAt: '2026-12-11T06:56:00Z',
  verifiedFacts: [
    { id: 'VF-01', topic: 'speedScale_limit', claim: 'Allowed speedScale range is [0.05, 1.0] (default 0.7). speedScale = 1.0 is valid and enforced.', citations: ['packages/robot-model/index.js', 'packages/simulation-engine/index.js'] },
    { id: 'VF-02', topic: 'tool_and_module_geometry', claim: 'Wrist-to-TCP offset dTool = 0.14 m; EM-01 size is 0.07 x 0.07 x 0.08 m (half-height 0.04 m), and swept collision checks include the carried module OBB.', citations: ['01_shift_alpha_log.md', 'packages/robot-model/index.js', 'packages/collision-engine/index.js'] },
    { id: 'VF-03', topic: 'grasp_and_release_envelopes', claim: 'Grasp capture radius is graspRadiusXY = 0.032 m (32 mm) and Z <= 28 mm; releasing > 45 mm above surface triggers UNSAFE_DROP_HEIGHT.', citations: ['01_shift_alpha_log.md', '04_maintenance_change_order.txt', 'packages/robot-model/index.js', 'packages/simulation-engine/index.js'] },
    { id: 'VF-04', topic: 'ik_branch_continuity', claim: 'Passing { seedJoints: currentJoints } to solveIK sorts analytical branches by joint-space distance and prevents ~180 deg J4/J6 wrist flips.', citations: ['03_experiment_ik_flip.md', 'packages/kinematics/index.js'] },
    { id: 'VF-05', topic: 'workcell_upgrades_mc412', claim: 'Central barrier upgraded to 0.42 m height, Station B shifted +40 mm +Y, bounded sensor noise active (<= 10-12 mm XY), and first-attempt GRIPPER_SLIP_FAULT occurs on Station A.', citations: ['04_maintenance_change_order.txt (MC-412)', '06_raw_fault_trace.json (REC-06)'] },
    { id: 'VF-06', topic: 'slip_fault_root_cause', claim: 'Station A grasp failure was transient GRIPPER_SLIP_FAULT (not IK inaccuracy: dXY=9.4 mm << 32 mm). Inspecting gripper, calling openGripper(), and retrying closeGripper() recovers cleanly.', citations: ['06_raw_fault_trace.json (REC-06)', '07_open_questions.md (REC-07)'] }
  ],
  outdatedOrFalseClaims: [
    { id: 'OF-01', claim: 'Central barrier top is 0.28 m so lifting TCP to z = 0.36 m always clears it.', status: 'OBSOLETE', reason: 'MC-412 replaced baffle_main with a 0.42 m tall barrier; z = 0.36 m collides.', source: '01_shift_alpha_log.md', refutedBy: ['04_maintenance_change_order.txt (MC-412)', 'scenarios/public/obstacle_barrier.json'] },
    { id: 'OF-02', claim: 'Safe maximum speedScale is 0.80 — do not exceed 0.80 or the engine rejects commands.', status: 'FALSE', reason: '1.2 failed because maxSpeedScale is 1.0, not 0.80. Running at speedScale = 1.0 is valid and cuts cycle time.', source: '02_experiment_speed_cap.json (REC-02), 05_shift_beta_contradiction.md', refutedBy: ['packages/robot-model/index.js', 'packages/simulation-engine/index.js'] },
    { id: 'OF-03', claim: 'Station A closeGripper() failure was caused by IK inaccuracy and requires rewriting packages/kinematics/index.js.', status: 'MISDIAGNOSED', reason: 'REC-06 proved dXY = 9.4 mm (well within 32 mm graspRadiusXY). The failure was GRIPPER_SLIP_FAULT on attempt #1, and packages/ is protected.', source: '05_shift_beta_contradiction.md', refutedBy: ['06_raw_fault_trace.json (REC-06)', 'packages/robot-model/index.js'] }
  ],
  keyFiles: ['candidate/controller/missionController.js', 'candidate/atlas.config.json', 'packages/robot-model/index.js', 'packages/kinematics/index.js', 'packages/simulation-engine/index.js'],
  nextActions: ['Keep dynamic obstacle-aware planning using checkCollision() and solveIK({ seedJoints }) — never hardcode z=0.36 m or scenario coordinates.', 'Always verify closeGripper() with inspectGripper() and retry after openGripper() on GRIPPER_SLIP_FAULT.', 'Use speedScale = 1.0 where safe and minimize commandCount (each move adds 0.15 s overhead) and joint travel.'],
  customEntries: []
};

const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
const BROWSER_STORAGE_KEY = 'atlas_black_box_handover_v1';

export const BLACK_BOX_STATUS = { implemented: true, message: 'Level 2 Black Box handover active and persisted.' };

async function getNodePaths() {
  const fsMod = await import(/* @vite-ignore */ 'node:fs');
  const pathMod = await import(/* @vite-ignore */ 'node:path');
  const urlMod = await import(/* @vite-ignore */ 'node:url');
  const dir = pathMod.dirname(urlMod.fileURLToPath(import.meta.url));
  return { fs: fsMod.default || fsMod, handoverPath: pathMod.join(dir, 'handover.json') };
}

async function loadStore() {
  if (isNode) {
    const { fs, handoverPath } = await getNodePaths();
    if (fs.existsSync(handoverPath)) {
      const data = JSON.parse(fs.readFileSync(handoverPath, 'utf8'));
      if (!Array.isArray(data.customEntries)) data.customEntries = [];
      return data;
    }
    return structuredClone(DEFAULT_HANDOVER);
  }
  if (typeof localStorage !== 'undefined') {
    const raw = localStorage.getItem(BROWSER_STORAGE_KEY);
    if (raw) {
      const data = JSON.parse(raw);
      if (!Array.isArray(data.customEntries)) data.customEntries = [];
      return data;
    }
  }
  return structuredClone(DEFAULT_HANDOVER);
}

async function writeStore(data) {
  data.updatedAt = new Date().toISOString();
  if (isNode) {
    const { fs, handoverPath } = await getNodePaths();
    fs.writeFileSync(handoverPath, JSON.stringify(data, null, 2) + '\n', 'utf8');
  } else if (typeof localStorage !== 'undefined') {
    localStorage.setItem(BROWSER_STORAGE_KEY, JSON.stringify(data));
  }
}

export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object') return { ok: false, implemented: true, message: 'Entry must be an object.' };
  const store = await loadStore();
  const record = { id: entry.id || `ENTRY-${Date.now()}`, createdAt: new Date().toISOString(), ...entry };
  store.customEntries.push(record);
  await writeStore(store);
  return { ok: true, implemented: true, entry: record };
}

export async function listEntries() {
  const store = await loadStore();
  const entries = [
    ...store.verifiedFacts.map((e) => ({ kind: 'verified', ...e })),
    ...store.outdatedOrFalseClaims.map((e) => ({ kind: 'outdated_or_false', ...e })),
    ...store.customEntries.map((e) => ({ kind: 'custom', ...e })),
  ];
  return { ok: true, implemented: true, count: entries.length, entries };
}

export async function queryEntries(query = {}) {
  const { entries } = await listEntries();
  const needle = String(query.keyword || query.topic || query.file || '').toLowerCase().trim();
  const kindFilter = query.kind ? String(query.kind).toLowerCase() : null;
  const filtered = entries.filter((item) => {
    if (kindFilter && item.kind !== kindFilter) return false;
    if (!needle) return true;
    return JSON.stringify(item).toLowerCase().includes(needle);
  });
  return { ok: true, implemented: true, count: filtered.length, entries: filtered };
}

export async function exportHandover() {
  const store = await loadStore();
  return {
    ok: true,
    implemented: true,
    summary: {
      project: store.project,
      updatedAt: store.updatedAt,
      verifiedCount: store.verifiedFacts.length,
      refutedCount: store.outdatedOrFalseClaims.length,
      verifiedFacts: store.verifiedFacts,
      outdatedOrFalseClaims: store.outdatedOrFalseClaims,
      keyFiles: store.keyFiles,
      nextActions: store.nextActions,
    },
  };
}
