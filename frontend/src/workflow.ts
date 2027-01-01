import { useEffect, useRef, useState } from 'react';
import { readHistory, removeHistory, writeHistory } from './historyDb';
import type { BuildResult, Intent } from './api';

export interface WorkflowConfig {
  gaudi: boolean;
  auto_screen?: boolean;
  mock: boolean;
  planner: string;
  embedding: string;
}
export interface Profile {
  name: string;
  script: string;
  min_atoms?: number;
  max_atoms?: number;
  max_kpoints?: number;
  max_encut?: number;
  max_work?: number;
}
export interface Settings {
  task: 'relax' | 'static';
  geometry: 'auto' | 'bulk' | 'slab' | 'molecule';
  encut?: number;
  spacing: number;
  spacing_locked?: boolean;
  generate_submit?: boolean;
  potentials?: Record<string, string>;
  enmax?: Record<string, number>;
  spin?: boolean;
}
export interface Options {
  mode: 'screen' | 'relax' | 'off';
  research: boolean;
  settings: Settings;
  keep: number;
  batch: number;
  auto_batch?: boolean;
  fmax: number;
  model: 'matpes' | 'omat' | 'r2scan' | 'surface' | 'molecule';
  cell: 'fixed' | 'bulk';
  seed?: number;
}
interface PoscarInput { name: string; poscar: string }
interface WorkflowRequest extends Options {
  research_mode: 'vasp';
  restage?: boolean;
  text: string;
  parent_id?: string;
  base?: Intent;
  inputs?: PoscarInput[];
  profiles: Profile[];
}
interface Row {
  id: string;
  label: string;
  status: string;
  formula?: string;
  nsites?: number;
  energy_eV?: number | null;
  delta_eV?: number | null;
  selection?: string;
  profile?: string | null;
  error?: string;
  group?: string;
}
interface Tuning {
  worker: number;
  batch_size: number;
  best_size: number;
  splits: number;
  batches: number;
}
interface MethodValue {
  reference: number;
  material: string;
  scope: 'formula' | 'family';
  geometry: string;
  tag: string;
  value: number | number[];
  quote: string;
  section: string;
}
export interface Run extends Options {
  research_mode?: 'legacy' | 'vasp';
  settings_evidence?: MethodValue[];
  applied_count?: number;
  staged?: number;
  updated: number;
  tool_activity?: {tool: string; detail: string; status: 'running' | 'ok' | 'retry' | 'error'}[];
  choices?: string[];
  alloy_request?: string;
  cache_bundle?: boolean;
  id: string;
  text: string;
  parent_id: string | null;
  status: 'queued' | 'running' | 'complete' | 'partial' | 'failed' | 'cancelled' | 'clarify';
  stage: string;
  done: number;
  total: number;
  notes: string[];
  cases: Row[];
  papers: {title: string; url: string; year: number | null; summary: string}[];
  review: string;
  pre_review?: string;
  post_review?: string;
  post_summary?: {
    converged: number;
    groups: number;
    geometry_flags: number;
    changed_pairs_cases: number;
    leads: {id: string; formula: string; members: number; runner_up_id?: string | null; runner_up_delta_eV?: number | null}[];
  };
  question?: string | null;
  seed: number;
  gaudi_id: string | null;
  plan: { series?: object[] } | null;
  mock: boolean;
  queries?: string[];
  studio?: {
    workers?: number;
    batch_tuning?: Tuning[];
    batches?: { job: string; batch_tuning?: Tuning[] }[];
    options: { model: string; fmax: number; mode: string } };
}
export interface Detail {
  build: BuildResult;
  vasp: {
    applied?: Record<string, number>;
    generated_submit?: boolean;
    spacing?: number;
    incar: string;
    kpoints: string;
    full_kpoints: number;
    geometry: string;
    work: number;
    encut: number;
    potentials: string[];
    profile: string | null;
    reasons: string[];
    warnings: string[];
  } | null;
  original: string;
  mlip?: {
    force?: number; steps?: number; note?: string;
    geometry_change?: {
      max_displacement_A: number;
      cell_strain_pct: number;
      volume_change_pct: number;
      geometry_flag: boolean;
    };
  } | null;
}

const DEFAULTS: Options = {
  research: true, mode: 'off', keep: 5, batch: 3, auto_batch: true, fmax: 0.05,
  model: 'matpes', cell: 'fixed',
  settings: { task: 'relax', geometry: 'auto', spacing: 0.22, generate_submit: true },
};
const HISTORY = 'poscar-jarvis:workflows';
const SCRIPTS = 'poscar-jarvis:profiles';
const API = '/api/workflows';
const path = (id: string) => API + '/' + encodeURIComponent(id);

export function busy(run: Run | null) {
  return run?.status === 'queued' || run?.status === 'running';
}

class WorkflowHttpError extends Error {
  constructor(readonly status: number, message: string) { super(message); }
}

function message(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}

// Never echo the unvalidated input in FastAPI's 422 response (may contain scripts).
async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, { cache: 'no-store', ...init });
  if (!res.ok) {
    const { detail } = await res.json().catch(() => ({}));
    if (Array.isArray(detail)) {
      throw new WorkflowHttpError(res.status, detail.slice(0, 4).map(item =>
        [item.loc?.slice(1).join('.'), item.msg].filter(Boolean).join(' · ')).join('\n'));
    }
    throw new WorkflowHttpError(res.status, typeof detail === 'string' ? detail : 'Request failed (HTTP ' + res.status + ')');
  }
  return res.status === 204 ? undefined as T : res.json();
}

function missingRun(err: unknown) {
  // Only the backend's status response can establish that a run is absent.
  return err instanceof WorkflowHttpError && err.status === 404 && err.message === 'Run or candidate not found';
}

async function readRun(id: string, signal: AbortSignal, rows: Row[]): Promise<Run> {
  const status = API + '/status?uid=' + encodeURIComponent(id);
  const delta = status + '&append_after=' + rows.length;
  // Retry an unsupported delta with the full query before the legacy path.
  // A proxy may accept the query route and reject the path (or vice versa).
  for (const url of rows.length >= 1000 ? [delta, status] : [status]) {
    try {
      const {case_offset, ...data} = await request<Run & {case_offset?: number}>(url, {signal});
      if (case_offset !== undefined) {
        if (url !== delta || case_offset !== rows.length || data.id !== id ||
            data.status !== 'running' || !Array.isArray(data.cases)) continue;
        data.cases = data.cases.length ? rows.concat(data.cases) : rows;
      }
      return data;
    } catch (err) {
      if (!(err instanceof WorkflowHttpError) || ![404, 422].includes(err.status) || missingRun(err)) throw err;
    }
  }
  return request<Run>(path(id), {signal});
}

const PAGE_SIZE = 8;
const historyPage = (index: number) => 'page-' + (index - index % PAGE_SIZE);
async function savedCase(run: Run, cid: string, key: string): Promise<Detail> {
  const page = historyPage(run.cases.findIndex(c => c.id === cid));
  const batch = await readHistory<Record<string, Detail>>(run.id, page);
  const item = batch?.[cid] ?? await readHistory<Detail>(run.id, 'preview-' + key);
  if (!item) throw new Error('This structure was not saved before the server became unavailable.');
  return item;
}

// Copy previews in small pages to keep browser transactions bounded.
const saving = new Map<string, AbortController>();
async function cacheRun(run: Run): Promise<string> {
  const {id, cases, updated} = run;
  saving.get(id)?.abort();
  const ac = new AbortController();
  saving.set(id, ac);
  const {signal} = ac;
  try {
    await writeHistory(id, 'run', run);
    if (busy(run)) return 'Progress saved in this browser';
    const hasZip = ['partial', 'complete'].includes(run.status);
    if (await readHistory<number>(id, 'ready') !== updated || !updated) {
      let incomplete = false;
      // Fetch small structures together, retaining the eight-row IndexedDB
      // layout so a previous browser backup can still be opened.
      let batchSize = 64;
      for (let offset = 0; offset < cases.length;) {
        if (signal.aborted) return '';
        const batch = cases.slice(offset, offset + batchSize);
        const large = batch.some(c => c.formula && (!c.nsites || c.nsites > 128));
        const limit = large || batch.length <= PAGE_SIZE ? PAGE_SIZE : batchSize;
        const rows = batch.slice(0, limit);
        if (rows.some(c => c.formula)) {
          const url = path(id) + '/history?offset=' + offset;
          let page: Record<string, Detail>;
          try {
            page = await request(limit === PAGE_SIZE ? url : url + '&limit=' + limit, {signal});
            if (rows.some(c => c.formula && !page[c.id]?.build?.poscar)) throw new Error('Incomplete page');
          } catch (err) {
            if (signal.aborted) return '';
            // An older server may ignore limit. Retry the same offset on
            // its original API, including when it only returned eight rows.
            if (limit > PAGE_SIZE) {
              batchSize = PAGE_SIZE;
              continue;
            }
            incomplete = true;
            if (err instanceof WorkflowHttpError && err.status === 404) break;
            offset += limit;
            continue;
          }
          for (let i = 0; i < rows.length; i += PAGE_SIZE) {
            if (signal.aborted) return '';
            const group = rows.slice(i, i + PAGE_SIZE).filter(c => c.formula);
            if (!group.length) continue;
            const records = Object.fromEntries(group.map(c => [c.id, page[c.id]]));
            try {
              await writeHistory(id, historyPage(offset + i), records);
            } catch {
              incomplete = true;
            }
          }
        }
        offset += limit;
      }
      // Only the server can attest that this archive contains no submit scripts.
      if (hasZip && run.cache_bundle) {
        const response = await fetch(path(id) + '/bundle', {signal, cache: 'no-store'});
        if (!response.ok || !response.headers.get('Content-Type')?.includes('application/zip')) throw new Error('ZIP unavailable');
        const zip = await response.blob();
        if (signal.aborted) return '';
        await writeHistory(id, 'bundle', zip);
      }
      if (signal.aborted) return '';
      if (incomplete) return 'Some previews could not be saved · export available results';
      await writeHistory(id, 'ready', updated);
    }
    return hasZip && !run.cache_bundle ? 'Details saved · export ZIP separately to keep scripts' : 'Saved in this browser';
  } finally {
    if (saving.get(id) === ac) saving.delete(id);
  }
}

function loadList<T>(key: string, valid: (value: T) => boolean): T[] {
  try {
    const value = JSON.parse(localStorage.getItem(key) ?? '[]');
    return Array.isArray(value) ? value.filter(valid) : [];
  } catch { return []; }
}

function safeName(name: string) {
  return name.replace(/[^A-Za-z0-9_.-]+/g, '-').replace(/^[-_.]+/, '').slice(0, 60);
}

function readProfiles() {
  return loadList<Profile>(SCRIPTS, p => typeof p?.name === 'string' && typeof p.script === 'string');
}

export function useWorkflow(
  active: boolean,
  base: Intent | null,
  baseSeed: number | null,
  onFinish: (run: Run) => void,
) {
  const [config, setConfig] = useState<WorkflowConfig | null>(null);
  const [options, setOptions] = useState<Options>(DEFAULTS);
  const [profiles, setProfiles] = useState<Profile[]>(readProfiles);
  const [remember, setRemember] = useState(() => profiles.length > 0);
  const [inputs, setInputs] = useState<PoscarInput[]>([]);
  const [useBase, setUseBase] = useState(false);
  const [recent, setRecent] = useState(() =>
    loadList<string>(HISTORY, id => typeof id === 'string' && /^[0-9a-f]{32}$/.test(id)));
  const [id, setId] = useState('');
  const [run, setRun] = useState<Run | null>(null);
  const [archived, setArchived] = useState(false);
  const [missing, setMissing] = useState(false);
  const [backup, setBackup] = useState('');
  const [savedUrl, setSavedUrl] = useState('');
  const hydrated = useRef('');
  const [selected, select] = useState('');
  const [preview, setPreview] = useState<{ key: string; item: Detail } | null>(null);
  const [previewError, setPreviewError] = useState('');
  const [error, setError] = useState('');
  const [configError, setConfigError] = useState('');
  const [connection, setConnection] = useState('');
  const [attempt, retry] = useState(0);
  const [statusCheck, checkStatus] = useState(0);
  const latest = useRef(run);
  latest.current = run;
  const sending = useRef(false);
  const [sendingLabel, setSendingLabel] = useState('');
  const notify = useRef('');
  const finish = useRef(onFinish);
  finish.current = onFinish;
  const running = !archived && busy(run);
  const pending = !!sendingLabel || (!!id && !run && !connection && !missing);
  const locked = pending || running || archived || missing;
  const current = run?.cases.find(c => c.id === selected) ??
    run?.cases.find(c => c.formula && !c.error) ?? run?.cases.find(c => c.formula);
  const detailKey = current?.formula && run ? JSON.stringify(
    [run.id, current.id, current.status, current.selection, current.energy_eV, run.status],
  ) : '';
  const detail = preview?.key === detailKey ? preview.item : null;

  useEffect(() => {
    if (!active || config) return;
    const ac = new AbortController();
    request<WorkflowConfig>(API + '/config', {signal: ac.signal}).then(data => {
      if (ac.signal.aborted) return;
      setConfigError('');
      setConfig(data);
      if (!id) setOptions(prev => ({ ...prev, mode: prev.seed == null && data.gaudi && data.auto_screen !== false ? 'screen' : 'off' }));
    }).catch(err => {
      if (!ac.signal.aborted) setConfigError(message(err));
    });
    return () => ac.abort();
  }, [active, attempt, config, id]);

  useEffect(() => {
    if (!id || !active) return;
    const ac = new AbortController();
    let timer = 0;
    let previousUpdate: number | undefined;
    // Scoped to this poll loop. A reload or run switch requests a full snapshot.
    let rows: Row[] = [];
    async function poll() {
      try {
        const data = await readRun(id, ac.signal, rows);
        if (ac.signal.aborted) return;
        if (data.id !== id || !Array.isArray(data.cases)) throw new Error('Invalid workflow status response');
        rows = data.cases;
        setArchived(false);
        setMissing(false);
        setRun(data);
        if (!data.updated || data.updated !== previousUpdate) {
          previousUpdate = data.updated;
          const report = (value: string) => {
            if (!ac.signal.aborted && previousUpdate === data.updated) setBackup(value);
          };
          report('Saving to browser…');
          void cacheRun(data).then(report).catch(() =>
            report('Browser copy incomplete · keep this page open and export available results'));
        }
        if (hydrated.current !== id && !busy(data) && config) {
          // Preserve the user's choices. Uploaded scripts remain browser-managed.
          const {model, cell, mode, keep, batch, fmax, seed, settings, research} = data;
          setOptions({model, cell, mode: config?.gaudi ? mode : 'off', keep, batch, fmax, seed, settings, research, auto_batch: data.auto_batch ?? true});
          hydrated.current = id;
        }
        setConnection('');
        if (busy(data)) {
          // Each status includes the entire case list. Give large sweeps time
          // to make progress between snapshots, including the browser backup.
          timer = window.setTimeout(poll, document.hidden ? 6000 : data.cases.length >= 1000 ? 4000 : 1200);
        } else if (notify.current === id) {
          notify.current = '';
          finish.current(data);
        }
      } catch (err) {
        if (ac.signal.aborted) return;
        const lost = missingRun(err);
        // A browser backup can lag the open tab or fail when storage is full.
        const copy = latest.current?.id === id ? latest.current :
          await readHistory<Run>(id, 'run').catch(() => undefined);
        if (ac.signal.aborted) return;
        if (copy?.id === id) {
          setRun(copy);
          setArchived(true);
          setMissing(false);
          const {model, cell, mode, keep, batch, fmax, seed, settings, research} = copy;
          setOptions({model, cell, mode, keep, batch, fmax, seed, settings, research, auto_batch: copy.auto_batch ?? true});
          hydrated.current = '';
        } else if (lost) {
          setRun(null);
          setMissing(true);
        }
        if (lost) {
          setConnection('');
          return;
        }
        const reason = err instanceof WorkflowHttpError && err.status === 404
          ? 'Workflow status unavailable (HTTP 404)' : message(err);
        setConnection(reason + ' · retrying this run in 6 seconds');
        timer = window.setTimeout(poll, 6000);
      }
    }
    void poll();
    return () => { ac.abort(); window.clearTimeout(timer); };
  }, [active, attempt, config, id, statusCheck]);

  useEffect(() => {
    if (!archived || !id) return;
    let abandoned = false;
    let url = '';
    void readHistory<Blob>(id, 'bundle').then(zip => {
      if (zip && !abandoned) {
        url = URL.createObjectURL(zip);
        setSavedUrl(url);
      }
    }).catch(() => undefined);
    return () => { abandoned = true; if (url) URL.revokeObjectURL(url); setSavedUrl(''); };
  }, [archived, id]);

  // Always match the case and stage before showing a structure.
  useEffect(() => {
    setPreviewError('');
    if (!active || !detailKey || !current) return;
    const ac = new AbortController();
    const load = archived && run
      ? savedCase(run, current.id, detailKey)
      : request<Detail>(path(id) + '/cases/' + encodeURIComponent(current.id), {signal: ac.signal});
    load.then(item => {
        if (ac.signal.aborted) return;
        setPreview({key: detailKey, item});
        if (!archived) void writeHistory(id, 'preview-' + detailKey, item).catch(() => undefined);
      })
      .catch(err => {
        if (ac.signal.aborted) return;
        if (!archived && err instanceof WorkflowHttpError && err.status === 404 && run) {
          // A missing preview is not a missing run. Recheck the status once
          // if polling has finished, without triggering another preview GET.
          if (!busy(run)) checkStatus(n => n + 1);
          void savedCase(run, current.id, detailKey).then(item => {
            if (ac.signal.aborted) return;
            setPreview({key: detailKey, item});
            setPreviewError('Showing the saved preview for this case (HTTP 404).');
          }).catch(() => {
            if (!ac.signal.aborted) setPreviewError('This case has no available preview (HTTP 404).');
          });
        } else setPreviewError(message(err));
      });
    return () => ac.abort();
  }, [active, archived, attempt, current?.id, detailKey, id, running]);

  useEffect(() => {
    try {
      if (remember && profiles.length) localStorage.setItem(SCRIPTS, JSON.stringify(profiles));
      else localStorage.removeItem(SCRIPTS);
    } catch {
      if (remember) setError('Could not save these profiles on this device.');
    }
  }, [profiles, remember]);

  function saveRecent(next: string[]) {
    for (const old of recent) {
      if (!next.includes(old)) {
        saving.get(old)?.abort();
        void removeHistory(old).catch(() => setError('Could not clear browser history. Clear site data in your browser.'));
      }
    }
    setRecent(next);
    try { localStorage.setItem(HISTORY, JSON.stringify(next)); }
    catch { setError('Run IDs are available only until this page closes.'); }
  }

  function open(next: string, created = false) {
    if (next === id) return;
    notify.current = created ? next : '';
    setError('');
    setConnection('');
    setRun(null);
    setBackup('');
    setMissing(false);
    setArchived(false);
    setPreview(null);
    setInputs([]);
    setUseBase(false);
    select('');
    hydrated.current = '';
    if (!next) setOptions({...DEFAULTS, mode: config?.gaudi && config.auto_screen !== false ? 'screen' : 'off'});
    setId(next);
    if (created) saveRecent([next, ...recent.filter(item => item !== next)].slice(0, 40));
  }

  function forget() {
    open('');
    saveRecent(recent.filter(item => item !== id));
  }

  function restore() {
    if (!archived || !run) return;
    const {model, cell, keep, batch, fmax, seed, settings, research} = run;
    open('');
    setOptions({model, cell, mode: 'off', keep, batch, fmax, seed, settings, research, auto_batch: run.auto_batch ?? true});
  }

  function accept(result: {id: string; initial?: Run}) {
    open(result.id, true);
    if (result.initial?.id === result.id) {
      setRun(result.initial);
      void writeHistory(result.id, 'run', result.initial).catch(() => undefined);
    }
  }

  async function action(label: string, fn: () => Promise<void>) {
    if (sending.current) return;
    sending.current = true;
    setSendingLabel(label);
    setError('');
    try { await fn(); }
    catch (err) { setError(message(err)); }
    finally { setSendingLabel(''); sending.current = false; }
  }

  async function submit(text: string, onSent: () => void, restage = false) {
    if (!config || locked || !text.trim() || (id && !run)) return;
    await action('Starting', async () => {
      const payload: WorkflowRequest = {
        ...options, research_mode: 'vasp', text: text.trim(), profiles, restage,
        ...(run ? { parent_id: run.id } : useBase && base ? { base, seed: options.seed ?? baseSeed ?? undefined } : {}),
        ...(inputs.length ? { inputs } : {}),
      };
      const result = await request<{id: string; initial?: Run}>(API, {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
      });
      accept(result);
      onSent();
    });
  }

  function cancel() {
    return action('Cancelling', async () => {
      await request(path(id) + '/cancel', {method: 'POST'});
      retry(n => n + 1);
    });
  }

  function importResults(file: File) {
    return action('Checking results', async () => {
      if (file.size > 64 * 1024 ** 2) throw new Error('Studio results must be 64 MiB or smaller.');
      const body = new FormData();
      body.append('file', file);
      const result = await request<{id: string; initial?: Run}>(path(id) + '/import', {method:'POST', body});
      accept(result);
    });
  }

  function attach(files: File[], kind: 'poscar' | 'script' | 'folder') {
    return action('Reading files', async () => {
      if (kind === 'folder') files = files.filter(f => f.name === 'POSCAR');
      if (!files.length) throw new Error('No POSCAR files found in this folder.');
      if (kind === 'script') {
        if (profiles.length + files.length > 32) throw new Error('A workflow supports up to 32 scripts.');
        if (files.some(f => f.size > 65536)) throw new Error('Use shell scripts smaller than 64 KiB.');
        const incoming = await Promise.all(files.map(async f => ({
          name: safeName(f.name), script: await f.text(),
        })));
        const names = [...profiles, ...incoming].map(p => p.name);
        if (names.includes('') || new Set(names).size !== names.length)
          throw new Error('Give each submit script a unique filename.');
        setProfiles(prev => [...prev, ...incoming]);
        return;
      }
      if (files.some(f => f.size > 500000)) throw new Error('Keep each POSCAR under 500 kB.');
      if (files.reduce((total, f) => total + f.size, 0) > 32 * 1024 ** 2)
        throw new Error('Upload structure files in batches smaller than 32 MiB.');
      const batch = await Promise.all(files.map(async (f, i) => {
        const stem = f.webkitRelativePath?.split('/').slice(0, -1).join('-') || f.name;
        return {name: String(i + 1).padStart(3, '0') + '-' + safeName(stem), poscar: await f.text()};
      }));
      setInputs(batch);
      setUseBase(false);
    });
  }

  return {
    archived, missing, reconnecting: !!connection, forget, restore, backup,
    config, run, id, open, submit, cancel, recent, clearRecent: () => saveRecent([]),
    options, setOptions, inputs, setInputs, attach, profiles, setProfiles, remember, setRemember,
    useBase, setUseBase, running, pending, locked, sendingLabel, current, select,
    detail, previewError, error, setError, connection: configError || connection, retry: () => retry(n => n + 1),
    importResults, bundle: archived ? savedUrl : path(id) + '/bundle',
  };
}

export type Workflow = ReturnType<typeof useWorkflow>;
