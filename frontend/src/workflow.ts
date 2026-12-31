import { useEffect, useRef, useState } from 'react';
import type { BuildResult, Intent } from './api';

export interface WorkflowConfig {
  gaudi: boolean;
  auto_screen?: boolean;
  mock: boolean;
  planner: string;
  embedding: string;
  limit: number;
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
  fmax: number;
  model: 'matpes' | 'omat' | 'r2scan' | 'surface' | 'molecule';
  cell: 'fixed' | 'bulk';
  seed?: number;
}
interface PoscarInput { name: string; poscar: string }
interface WorkflowRequest extends Options {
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
export interface Run extends Options {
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
  question?: string | null;
  seed: number;
  gaudi_id: string | null;
  plan: { series?: object[] } | null;
  mock: boolean;
  queries?: string[];
  studio?: { options: { model: string; fmax: number; mode: string } };
}
export interface Detail {
  build: BuildResult;
  vasp: {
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
  mlip?: { force?: number; steps?: number; note?: string } | null;
}

const DEFAULTS: Options = {
  research: true, mode: 'off', keep: 5, batch: 3, fmax: 0.05,
  model: 'matpes', cell: 'fixed',
  settings: { task: 'relax', geometry: 'auto', spacing: 0.22 },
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
      throw new Error(detail.slice(0, 4).map(item =>
        [item.loc?.slice(1).join('.'), item.msg].filter(Boolean).join(' · ')).join('\n'));
    }
    throw new WorkflowHttpError(res.status, typeof detail === 'string' ? detail : 'Request failed (HTTP ' + res.status + ')');
  }
  return res.status === 204 ? undefined as T : res.json();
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
    loadList<string>(HISTORY, id => typeof id === 'string' && /^[\w-]+$/.test(id)));
  const [id, setId] = useState('');
  const [run, setRun] = useState<Run | null>(null);
  const hydrated = useRef('');
  const [selected, select] = useState('');
  const [preview, setPreview] = useState<{ key: string; item: Detail } | null>(null);
  const [previewError, setPreviewError] = useState('');
  const [error, setError] = useState('');
  const [connection, setConnection] = useState('');
  const [attempt, retry] = useState(0);
  const sending = useRef(false);
  const [sendingLabel, setSendingLabel] = useState('');
  const notify = useRef('');
  const finish = useRef(onFinish);
  finish.current = onFinish;
  const running = busy(run);
  const pending = !!sendingLabel || (!!id && !run && !connection);
  const locked = pending || running;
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
      setConnection('');
      setConfig(data);
      setOptions(prev => ({ ...prev, mode: data.gaudi && data.auto_screen !== false ? 'screen' : 'off' }));
    }).catch(err => {
      if (!ac.signal.aborted) setConnection(message(err));
    });
    return () => ac.abort();
  }, [active, attempt, config]);

  useEffect(() => {
    if (!config || !id || !active) return;
    const ac = new AbortController();
    let timer = 0;
    async function poll() {
      try {
        const data = await request<Run>(API + '/status?uid=' + encodeURIComponent(id), {signal: ac.signal});
        if (ac.signal.aborted) return;
        setRun(data);
        if (hydrated.current !== id && !busy(data)) {
          // Restore the options that produced this revision. Shell scripts are
          // supplied only by the browser, never by the planner or a paper.
          const {model, cell, mode, keep, batch, fmax, seed, settings, research} = data;
          setOptions({model, cell, mode: config?.gaudi ? mode : 'off', keep, batch, fmax, seed, settings, research});
          hydrated.current = id;
        }
        setConnection('');
        if (busy(data)) {
          timer = window.setTimeout(poll, document.hidden ? 6000 : 1200);
        } else if (notify.current === id) {
          notify.current = '';
          finish.current(data);
        }
      } catch (err) {
        if (ac.signal.aborted) return;
        if (err instanceof WorkflowHttpError && err.status === 404) {
          setRun(previous => previous ? {...previous, status: 'failed', stage: 'Run unavailable'} : null);
          setConnection('This run could not be found. If the pod restarted, check Studio for an existing job before starting a new run.');
          return;
        }
        setConnection(message(err));
        timer = window.setTimeout(poll, 6000);
      }
    }
    void poll();
    return () => { ac.abort(); window.clearTimeout(timer); };
  }, [active, attempt, config, id]);

  // Only request coordinates for the visible row. Never display a stale structure
  // while a second selection or a completed Gaudi result is being fetched.
  useEffect(() => {
    setPreviewError('');
    if (!active || !detailKey || !current) return;
    const ac = new AbortController();
    request<Detail>(path(id) + '/cases/' + encodeURIComponent(current.id), {signal: ac.signal})
      .then(item => {
        if (!ac.signal.aborted) setPreview({key: detailKey, item});
      })
      .catch(err => {
        if (!ac.signal.aborted) setPreviewError(message(err));
      });
    return () => ac.abort();
  }, [active, attempt, current?.id, detailKey, id]);

  useEffect(() => {
    try {
      if (remember && profiles.length) localStorage.setItem(SCRIPTS, JSON.stringify(profiles));
      else localStorage.removeItem(SCRIPTS);
    } catch {
      if (remember) setError('Could not save these profiles on this device.');
    }
  }, [profiles, remember]);

  function saveRecent(next: string[]) {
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
    setPreview(null);
    setInputs([]);
    setUseBase(false);
    select('');
    hydrated.current = '';
    if (!next) setOptions({...DEFAULTS, mode: config?.gaudi && config.auto_screen !== false ? 'screen' : 'off'});
    setId(next);
    if (created) saveRecent([next, ...recent.filter(item => item !== next)].slice(0, 40));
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
        ...options, text: text.trim(), profiles, restage,
        ...(run ? { parent_id: run.id } : useBase && base ? { base, seed: options.seed ?? baseSeed ?? undefined } : {}),
        ...(inputs.length ? { inputs } : {}),
      };
      const result = await request<{ id: string }>(API, {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
      });
      open(result.id, true);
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
      const result = await request<{id: string}>(path(id) + '/import', {method:'POST', body});
      open(result.id, true);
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
      if (files.length > (config?.limit ?? 0)) throw new Error('Too many structures in this batch.');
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
    config, run, id, open, submit, cancel, recent, clearRecent: () => saveRecent([]),
    options, setOptions, inputs, setInputs, attach, profiles, setProfiles, remember, setRemember,
    useBase, setUseBase, running, pending, locked, sendingLabel, current, select,
    detail, previewError, error, setError, connection, retry: () => retry(n => n + 1),
    importResults, bundle: path(id) + '/bundle',
  };
}

export type Workflow = ReturnType<typeof useWorkflow>;
