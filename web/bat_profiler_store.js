/**
 * BAT Profiler — per-workflow persistent store
 * ============================================
 *
 * Two jobs, both of which are the reason the panel is useful rather
 * than merely pretty:
 *
 * 1. **Isolation.** A profile belongs to the workflow it was run from.
 *    Open five tabs and each sees only its own history — the analysis
 *    of a WAN render must never show up in an unrelated comp graph.
 *    Runs are bucketed by a stable workflow key (see `workflowKey`).
 *
 * 2. **Survival.** The backend keeps its run history in RAM, so it
 *    loses everything if the server dies — which is exactly the crash
 *    you are trying to diagnose. This store is the copy that outlives
 *    it: node records are written to localStorage as they stream in,
 *    so after an OOM kill you reload the page and the last thing the
 *    graph did is still sitting there, with the node that did it at
 *    the top of the list.
 *
 * Deliberately free of any ComfyUI import so it can be exercised
 * head-less (see tests/verify_profiler.py, which runs this file
 * under quickjs against a stub storage).
 */

// v2 keeps one storage key per run; v1 kept every run of a workflow in
// one key. v1 data is moved over (and its keys removed) on first use.
export const NS = "bat.profiler.v2";
const LEGACY_NS = "bat.profiler.v1";
const INDEX_KEY = `${NS}.index`;

// Retention. A 200-node run is ~90 KB of node records plus up to
// MAX_SAMPLES_PER_RUN samples (~100 KB), so the run and workflow counts
// alone allowed 24 x 6 such runs — ~30 MB, six times the ~5 MB origin
// quota this shares with ComfyUI's own workflow drafts and BAT's preview
// caches. Profiling four or five workflows filled it, and the quota
// fallback then threw away half the history, crash records included.
// STORE_BUDGET_CHARS is the cap that actually holds: past it the oldest
// runs go first, and the newest run and the newest crash record go last.
export const MAX_RUNS_PER_WORKFLOW = 6;
export const MAX_SAMPLES_PER_RUN = 900;
export const MAX_WORKFLOWS = 24;
/** Characters (UTF-16 units, as bat_lifecycle.js counts) — ~2 MB. */
export const STORE_BUDGET_CHARS = 1_000_000;

/**
 * A record worth keeping when space runs out: a run that never ended
 * (the OOM-kill signature, before the panel relabels it "lost") or one
 * that ended in a failure. This is what the crash report is built from.
 */
export function isCrashRecord(run) {
  if (!run) return false;
  return run.status === "lost" || run.status === "error"
    || (run.status === "running" && !run.ended);
}

/** FNV-1a — short, stable, collision-tolerable key for a workflow path. */
export function hashKey(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = (h + ((h << 1) + (h << 4) + (h << 7) + (h << 8) + (h << 24))) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}

/**
 * Resolve the active workflow to a stable identity.
 *
 * `path` is preferred because it survives a rename of the tab and a
 * reload of the browser. Unsaved workflows have no path, so we fall
 * back through the workflow store's own key/id before finally using
 * the display name — at which point two unsaved tabs both called
 * "Unsaved Workflow" would share a bucket, which is the least-bad
 * outcome available and self-corrects the moment either is saved.
 */
export function workflowKey(wf) {
  if (!wf) return null;
  const id = wf.path || wf.key || wf.id || (wf.name ? `unsaved:${wf.name}` : null);
  return id ? String(id) : null;
}

export class ProfilerStore {
  constructor(storage) {
    this.storage = storage || (typeof localStorage !== "undefined" ? localStorage : null);
    this.cache = new Map();      // wfKey -> bucket {workflow, runs: [run, ...]}
    this.dirty = new Set();      // wfKeys whose run list awaits a flush
    this.dirtyRuns = new Map();  // prompt_id -> wfKey, records awaiting a flush
    this.removed = new Set();    // prompt_ids to delete from storage at the flush
    this.migrated = false;
    this.flushTimer = null;
    this.flushDelay = 1000;
  }

  // ── raw storage ────────────────────────────────────────────────
  _read(key) {
    if (!this.storage || typeof key !== "string") return null;
    try {
      const raw = this.storage.getItem(key);
      return raw ? JSON.parse(raw) : null;
    } catch (e) {
      return null;
    }
  }

  _trySet(key, payload) {
    if (!this.storage) return false;
    try {
      this.storage.setItem(key, payload);
      return true;
    } catch (e) {
      return false;
    }
  }

  _remove(key) {
    try { this.storage && this.storage.removeItem(key); } catch (e) { /* ignore */ }
  }

  /**
   * Write under quota pressure. The origin quota is shared with ComfyUI
   * and every other pack, so it can run out while we are still inside
   * our own budget. Shed our own oldest run, one at a time, and retry —
   * the old fallback dropped half of all workflows at once. Gives up
   * silently rather than throwing inside a websocket handler.
   */
  _write(key, payload, idx, keep) {
    for (;;) {
      if (this._trySet(key, payload)) return true;
      if (!idx || !this._evictOne(idx, keep)) return false;
    }
  }

  _bucketKey(wfKey) {
    return `${NS}.wf.${hashKey(wfKey)}`;
  }

  _runKey(promptId) {
    return `${NS}.run.${promptId}`;
  }

  // ── index ──────────────────────────────────────────────────────
  // workflows: LRU across workflows; runs: every stored run's size, start
  // time and crash flag, so the budget can be enforced without reading
  // runs back out of storage.
  index() {
    const idx = this._read(INDEX_KEY) || {};
    if (!idx.workflows || typeof idx.workflows !== "object") idx.workflows = {};
    if (!idx.runs || typeof idx.runs !== "object") idx.runs = {};
    return idx;
  }

  _writeIndex(idx) {
    return this._write(INDEX_KEY, JSON.stringify(idx), idx, null);
  }

  touch(wfKey) {
    const idx = this.index();
    idx.workflows[wfKey] = { ...(idx.workflows[wfKey] || {}), seen: Date.now(),
                             bucket: this._bucketKey(wfKey) };
    const entries = Object.entries(idx.workflows).sort((a, b) => b[1].seen - a[1].seen);
    if (entries.length > MAX_WORKFLOWS) {
      for (const [k, v] of entries.slice(MAX_WORKFLOWS)) {
        this._remove(v.bucket);
        for (const [pid, e] of Object.entries(idx.runs)) {
          if (e.wf === k) this._dropRun(idx, pid);
        }
        delete idx.workflows[k];
        this.cache.delete(k);
        this.dirty.delete(k);
      }
    }
    this._writeIndex(idx);
  }

  _total(idx) {
    let n = INDEX_KEY.length + JSON.stringify(idx).length;
    for (const e of Object.values(idx.runs)) n += e.n || 0;
    for (const w of Object.values(idx.workflows)) n += w.n || 0;
    return n;
  }

  /**
   * Remove the oldest stored run, except the newest run (it is usually
   * the live one) and the newest crash record other than it — a re-run
   * after an OOM kill must not push out the record of the kill. `keep`
   * is a run being written right now. False when nothing may go.
   */
  _evictOne(idx, keep) {
    const ids = Object.keys(idx.runs);
    const t = (pid) => Number(idx.runs[pid].t) || 0;
    let newest = null;
    for (const pid of ids) if (newest === null || t(pid) > t(newest)) newest = pid;
    let crash = null;
    for (const pid of ids) {
      if (pid === newest || !idx.runs[pid].crash) continue;
      if (crash === null || t(pid) > t(crash)) crash = pid;
    }
    let victim = null;
    for (const pid of ids) {
      if (pid === newest || pid === crash || pid === keep) continue;
      if (victim === null || t(pid) < t(victim)) victim = pid;
    }
    if (victim === null) return false;
    this._dropRun(idx, victim);
    return true;
  }

  _dropRun(idx, pid) {
    const e = idx.runs[pid];
    delete idx.runs[pid];
    this._remove(this._runKey(pid));
    const b = e && this.cache.get(e.wf);
    if (b) {
      const i = b.runs.findIndex((r) => String(r.prompt_id) === pid);
      if (i >= 0) {
        b.runs.splice(i, 1);
        this.dirty.add(e.wf);
      }
    }
  }

  // ── v1 -> v2 ───────────────────────────────────────────────────
  /**
   * Move v1 data (one key per workflow, every run inside it) into v2.
   * Every v1 key is removed first — the quota may be full of them — and
   * the runs are then filed newest first, so the budget keeps the newest
   * ones. Anything unreadable is dropped rather than failing the load.
   */
  _migrate() {
    if (this.migrated) return;
    this.migrated = true;
    const old = this._read(`${LEGACY_NS}.index`);
    if (!old || typeof old !== "object") return;
    const runs = [];
    const seen = {};
    for (const [wfKey, v] of Object.entries(old.workflows || {})) {
      const bucket = v && this._read(v.bucket);
      if (v && typeof v.bucket === "string") this._remove(v.bucket);
      seen[wfKey] = (v && v.seen) || 0;
      if (!bucket || !Array.isArray(bucket.runs)) continue;
      for (const r of bucket.runs) {
        if (r && typeof r === "object" && r.prompt_id) runs.push([wfKey, r]);
      }
    }
    this._remove(`${LEGACY_NS}.index`);
    if (!runs.length) return;
    runs.sort((a, b) => (Number(b[1].started) || 0) - (Number(a[1].started) || 0));
    for (const [wfKey, r] of runs) {
      const b = this.bucket(wfKey);
      if (b.runs.length >= MAX_RUNS_PER_WORKFLOW) continue;
      if (b.runs.some((x) => x.prompt_id === r.prompt_id)) continue;
      b.runs.push(r);
      this.markDirty(wfKey, r.prompt_id);
    }
    const idx = this.index();
    for (const wfKey of Object.keys(seen)) {
      if (!this.cache.has(wfKey)) continue;
      idx.workflows[wfKey] = { ...(idx.workflows[wfKey] || {}), seen: seen[wfKey],
                               bucket: this._bucketKey(wfKey) };
    }
    this._writeIndex(idx);
    this.flush();
  }

  // ── buckets ────────────────────────────────────────────────────
  bucket(wfKey) {
    if (!wfKey) wfKey = "__unattributed__";
    this._migrate();
    if (this.cache.has(wfKey)) return this.cache.get(wfKey);
    const stored = this._read(this._bucketKey(wfKey));
    const runs = [];
    if (stored && Array.isArray(stored.ids)) {
      for (const pid of stored.ids) {
        // Missing means evicted (by this tab or another one) — skip it.
        const r = this._read(this._runKey(pid));
        if (r && typeof r === "object" && r.prompt_id) runs.push(r);
      }
    }
    const b = { workflow: wfKey, runs };
    this.cache.set(wfKey, b);
    return b;
  }

  /**
   * Queue a write. With `promptId` only that run is rewritten; without
   * it, every run of the workflow is (the cost the v1 layout paid on
   * every flush).
   */
  markDirty(wfKey, promptId) {
    const key = wfKey || "__unattributed__";
    this.dirty.add(key);
    if (promptId !== undefined && promptId !== null) {
      this.dirtyRuns.set(String(promptId), key);
    } else {
      const b = this.cache.get(key);
      if (b) for (const r of b.runs) this.dirtyRuns.set(String(r.prompt_id), key);
    }
    if (this.flushTimer) return;
    // Debounced: a hard crash costs at most one second of records, and
    // the record that matters — the last node to complete before the
    // process died — has virtually always already landed.
    this.flushTimer = setTimeout(() => {
      this.flushTimer = null;
      this.flush();
    }, this.flushDelay);
  }

  flush() {
    if (this.flushTimer) {
      clearTimeout(this.flushTimer);
      this.flushTimer = null;
    }
    this._migrate();
    if (!this.storage) {
      this.dirty.clear();
      this.dirtyRuns.clear();
      this.removed.clear();
      return;
    }
    const idx = this.index();
    for (const pid of this.removed) this._dropRun(idx, pid);
    this.removed.clear();

    // Size everything first, so the budget is enforced before a write
    // rather than discovered by the browser's quota after one.
    const pending = [];
    for (const [pid, wfKey] of this.dirtyRuns) {
      const b = this.cache.get(wfKey);
      const run = b && b.runs.find((r) => String(r.prompt_id) === pid);
      if (!run) continue;     // dropped by the per-workflow cap, or cleared
      const key = this._runKey(pid);
      const payload = JSON.stringify(run);
      idx.runs[pid] = { wf: wfKey, n: key.length + payload.length,
                        t: Number(run.started) || 0, crash: isCrashRecord(run) };
      pending.push([pid, key, payload]);
    }
    this.dirtyRuns.clear();
    while (this._total(idx) > STORE_BUDGET_CHARS && this._evictOne(idx, null)) { /* evicting */ }

    for (const [pid, key, payload] of pending) {
      if (!idx.runs[pid]) continue;   // evicted just above
      if (!this._write(key, payload, idx, pid)) {
        // Not even alone does it fit: no copy is better than a stale one.
        delete idx.runs[pid];
        this._remove(key);
      }
    }
    for (const wfKey of this.dirty) {
      const b = this.cache.get(wfKey);
      if (!b) continue;
      const payload = JSON.stringify({ workflow: wfKey, ids: b.runs.map((r) => r.prompt_id) });
      const key = this._bucketKey(wfKey);
      if (idx.workflows[wfKey]) idx.workflows[wfKey].n = key.length + payload.length;
      this._write(key, payload, idx, null);
    }
    this.dirty.clear();
    this._writeIndex(idx);
  }

  // ── run lifecycle ──────────────────────────────────────────────
  beginRun(wfKey, summary) {
    const b = this.bucket(wfKey);
    let run = b.runs.find((r) => r.prompt_id === summary.prompt_id);
    if (!run) {
      run = {
        prompt_id: summary.prompt_id,
        workflow: wfKey,
        started: summary.started || Date.now() / 1000,
        ended: null,
        status: "running",
        baseline: summary.baseline || {},
        config: summary.config || null,
        nodes: {},
        order: [],
        samples: [],
        titles: {},
      };
      b.runs.unshift(run);
      for (const r of b.runs.splice(MAX_RUNS_PER_WORKFLOW)) this.removed.add(String(r.prompt_id));
    }
    this.touch(wfKey || "__unattributed__");
    this.markDirty(wfKey, run.prompt_id);
    return run;
  }

  findRun(promptId) {
    for (const [wfKey, b] of this.cache) {
      const run = b.runs.find((r) => r.prompt_id === promptId);
      if (run) return { wfKey, run };
    }
    // Stored but not loaded: after a reload mid-run the live run sits in
    // whichever workflow submitted it, which no panel may have listed
    // yet. The index knows which one — load that bucket rather than
    // reporting the run missing (and its events dropped, or filed twice).
    if (promptId === null || promptId === undefined) return null;
    this._migrate();
    const e = this.index().runs[String(promptId)];
    if (!e || this.cache.has(e.wf)) return null;
    const run = this.bucket(e.wf).runs.find((r) => r.prompt_id === promptId);
    return run ? { wfKey: e.wf, run } : null;
  }

  upsertNode(promptId, record, title) {
    const hit = this.findRun(promptId);
    if (!hit) return null;
    const { wfKey, run } = hit;
    if (!(record.node_id in run.nodes)) run.order.push(record.node_id);
    run.nodes[record.node_id] = record;
    if (title) run.titles[record.node_id] = title;
    this.markDirty(wfKey, promptId);
    return run;
  }

  pushSamples(promptId, samples) {
    const hit = this.findRun(promptId);
    if (!hit) return null;
    const { wfKey, run } = hit;
    for (const s of samples) run.samples.push(s);
    // Halve resolution over the whole series rather than dropping the
    // head, so a long run keeps its full shape as it ages. Loops until
    // actually under budget: one pass only halves, so a burst larger
    // than twice the cap would otherwise leave the buffer over budget
    // for good. The newest sample is always kept — it is the one the
    // live chart is drawing.
    while (run.samples.length > MAX_SAMPLES_PER_RUN) {
      const last = run.samples[run.samples.length - 1];
      const kept = [];
      for (let i = 0; i < run.samples.length; i += 2) kept.push(run.samples[i]);
      if (kept[kept.length - 1] !== last) kept.push(last);
      run.samples = kept;
    }
    this.markDirty(wfKey, promptId);
    return run;
  }

  endRun(promptId, summary) {
    const hit = this.findRun(promptId);
    if (!hit) return null;
    const { wfKey, run } = hit;
    run.ended = summary.ended || Date.now() / 1000;
    run.status = summary.status || "ok";
    if (summary.error) run.error = summary.error;
    if (summary.config) run.config = summary.config;
    this.markDirty(wfKey, promptId);
    this.flush();   // run boundaries are cheap and worth persisting at once
    return run;
  }

  listRuns(wfKey) {
    return this.bucket(wfKey).runs;
  }

  clear(wfKey) {
    const key = wfKey || "__unattributed__";
    for (const r of this.bucket(key).runs) this.removed.add(String(r.prompt_id));
    this.cache.set(key, { workflow: key, runs: [] });
    this.markDirty(key);
    this.flush();
  }
}
