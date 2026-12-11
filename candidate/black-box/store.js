/**
 * PROJECT ATLAS — Persistent Engineering Black Box Store (Level 2)
 * Persists verified facts, refuted claims, and shift handover records to disk.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const HANDOVER_PATH = path.join(__dirname, 'handover.json');

export const BLACK_BOX_STATUS = {
  implemented: true,
  storePath: HANDOVER_PATH,
  message: 'Level 2 Black Box handover active and persisted on disk.',
};

function loadStore() {
  if (!fs.existsSync(HANDOVER_PATH)) {
    return { schemaVersion: '1.0.0', verifiedFacts: [], outdatedOrFalseClaims: [], keyFiles: [], nextActions: [], customEntries: [] };
  }
  const data = JSON.parse(fs.readFileSync(HANDOVER_PATH, 'utf8'));
  if (!Array.isArray(data.customEntries)) data.customEntries = [];
  return data;
}

function writeStore(data) {
  data.updatedAt = new Date().toISOString();
  fs.writeFileSync(HANDOVER_PATH, JSON.stringify(data, null, 2) + '\n', 'utf8');
}

export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object') {
    return { ok: false, implemented: true, message: 'Entry must be an object.' };
  }
  const store = loadStore();
  const record = {
    id: entry.id || `ENTRY-${Date.now()}`,
    createdAt: new Date().toISOString(),
    ...entry,
  };
  store.customEntries.push(record);
  writeStore(store);
  return { ok: true, implemented: true, entry: record };
}

export async function listEntries() {
  const store = loadStore();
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
  const store = loadStore();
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
