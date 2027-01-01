import { useMemo, useState } from 'react';
import AnalysisPanel from './AnalysisPanel';
import type { Options, Profile, Run, Settings, Workflow } from '../workflow';

const control = 'min-w-0 w-full rounded border border-neutral-700 bg-neutral-900 px-2 py-1.5 font-mono text-xs text-neutral-100 outline-none focus:border-cyan-400 disabled:opacity-50';
const small = 'font-mono text-[10px] uppercase tracking-[0.18em] text-neutral-400';
const link = 'text-cyan-300 transition-colors hover:text-white disabled:text-neutral-600';
const action = 'rounded border border-cyan-400/50 bg-cyan-400/10 px-2.5 py-1.5 font-mono text-xs text-cyan-200 hover:bg-cyan-400/20 disabled:opacity-40';
const drawer = 'cursor-pointer select-none py-3 text-xs font-semibold text-neutral-200 hover:text-cyan-300';
const mono = 'max-h-60 overflow-auto rounded border border-neutral-800 bg-black/50 p-2 font-mono text-xs text-neutral-200';
const row = 'flex items-center justify-between gap-2';

function Tabs<T extends string>({items, active, select}: {
  items: readonly T[]; active: T; select: (tab: T) => void;
}) {
  return (
    <div className="flex shrink-0 gap-0.5 border-b border-neutral-800 px-2">
      {items.map(item => (
        <button type="button" key={item} onClick={() => select(item)} aria-pressed={active === item}
          className={`flex-1 border-b-2 px-1.5 py-3 text-xs font-medium ${active === item
            ? 'border-cyan-400 text-cyan-300' : 'border-transparent text-neutral-400 hover:text-white'}`}>
          {item}
        </button>
      ))}
    </div>
  );
}

function NumberInput({label, value, change, min = 1, max, step = 1, optional = false, placeholder}: {
  label: string; value?: number; change: (value: number | undefined) => void;
  min?: number; max?: number; step?: number | 'any'; optional?: boolean; placeholder?: string;
}) {
  return (
    <label className="block min-w-0">
      <span className="mb-1 block">{label}</span>
      <input type="number" className={control} value={value ?? ''} placeholder={placeholder}
        min={min} max={max} step={step} required={!optional} form="command-bar"
        onChange={e => change(e.target.value === '' ? undefined : e.target.valueAsNumber)} />
    </label>
  );
}

function Upload({label, accept, folder, multiple, select}: {
  label: string; accept?: string; folder?: boolean; multiple?: boolean; select: (files: File[]) => void;
}) {
  return (
    <label className={action + ' cursor-pointer focus-within:ring-1 focus-within:ring-cyan-300'}>
      {label}
      <input type="file" className="sr-only" multiple={multiple} accept={accept}
        {...(folder ? {webkitdirectory: ''} : {})}
        onChange={e => {
          const files = Array.from(e.target.files ?? []);
          if (files.length) select(files);
          e.target.value = '';
        }} />
    </label>
  );
}

function Profiles({w}: {w: Workflow}) {
  const update = (idx: number, patch: Partial<Profile>) =>
    w.setProfiles(prev => prev.map((p, i) => i === idx ? { ...p, ...patch } : p));
  return (
    <details>
      <summary className={drawer}>Slurm scripts · {w.profiles.length}</summary>
      <div className="space-y-3 pb-4">
        {!w.profiles.length && <>
          <label className={row}>
            <span className="text-neutral-200">Generate Phoenix CPU script</span>
            <input type="checkbox" className="h-4 w-4 accent-cyan-400" checked={!!w.options.settings.generate_submit}
              onChange={e => {
                const generate_submit = e.target.checked;
                w.setOptions(prev => ({...prev, settings: {...prev.settings, generate_submit}}));
              }}/>
          </label>
          {w.options.settings.generate_submit && <p>Include a submit.sh draft with each VASP input set. Check resources and the VASP module before submitting.</p>}
        </>}
        {!!w.profiles.length && <p>Your scripts take priority. Cases outside their limits receive no script.</p>}
        <p>Upload only trusted scripts with a shebang, Unix line endings and #SBATCH directives. Remove credentials, arrays and --chdir.</p>
        <div className="flex"><Upload label="Add scripts" multiple select={files => void w.attach(files, 'script')} /></div>
        {w.profiles.length > 0 && <>
          <label className="flex items-start gap-2">
            <input type="checkbox" className="mt-0.5 accent-cyan-400" checked={w.remember}
              onChange={e => w.setRemember(e.target.checked)} />
            Save scripts and rules on this device
          </label>
          <p>Leave limits blank for no restriction. The tightest fit wins by work, k points, ENCUT and atom count, then upload order.</p>
          <p>Work ≈ atoms × full mesh points × plane waves × spin channels. Check the VASP tab to calibrate limits.</p>
        </>}
        {w.profiles.map((profile, i) => (
          <div key={profile.name} className="space-y-2 border-t border-neutral-800 pt-2">
            <div className={row}>
              <strong className="break-all font-mono text-cyan-200">{profile.name}</strong>
              <button type="button" className={link} onClick={() => w.setProfiles(prev => prev.filter((_, j) => j !== i))}>
                Remove
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <NumberInput optional label="Min atoms" value={profile.min_atoms} change={min_atoms => update(i, {min_atoms})}/>
              <NumberInput optional label="Max atoms" value={profile.max_atoms} change={max_atoms => update(i, {max_atoms})}/>
              <NumberInput optional label="Max k points" value={profile.max_kpoints} change={max_kpoints => update(i, {max_kpoints})}/>
              <NumberInput optional label="Max ENCUT · eV" step="any" max={10000} value={profile.max_encut} change={max_encut => update(i, {max_encut})}/>
            </div>
            <NumberInput optional label="Max estimated work" value={profile.max_work} change={max_work => update(i, {max_work})}/>
            <details><summary className="cursor-pointer py-1">View script</summary><pre className={mono}>{profile.script}</pre></details>
          </div>
        ))}
      </div>
    </details>
  );
}

function Potentials({settings, change}: {settings: Settings; change: (patch: Partial<Settings>) => void}) {
  const [symbol, setSymbol] = useState('');
  const [label, setLabel] = useState('');
  const [max, setMax] = useState('');
  function edit(key: string, remove = false) {
    const enmax = {...settings.enmax};
    const potentials = {...settings.potentials};
    delete enmax[key];
    delete potentials[key];
    if (!remove) {
      potentials[key] = label.trim() || key;
      if (max) enmax[key] = Number(max);
    }
    change({enmax, potentials});
    setSymbol(''); setLabel(''); setMax('');
  }
  return (
    <details>
      <summary className={drawer}>PAW labels &amp; ENMAX</summary>
      <div className="space-y-2 pb-4">
        <p>Enter labels and ENMAX values from your own potentials. The licensed files stay on the cluster.</p>
        {Object.entries(settings.potentials ?? {}).map(([element, name]) => (
          <div key={element} className={row}>
            <span className="break-all">{element} · {name} · {settings.enmax?.[element] ?? '—'} eV</span>
            <button type="button" className={link} onClick={() => edit(element, true)}>Remove</button>
          </div>
        ))}
        <div className="grid grid-cols-[3rem_1fr_1fr] gap-1">
          <input className={control} value={symbol} placeholder="Ni" maxLength={2} aria-label="Element" onChange={e => setSymbol(e.target.value)}/>
          <input className={control} value={label} placeholder="Ni_pv" aria-label="PAW label" onChange={e => setLabel(e.target.value)}/>
          <input className={control} value={max} type="number" placeholder="eV" aria-label="ENMAX in eV" onChange={e => setMax(e.target.value)}/>
        </div>
        <button type="button" className={action} onClick={() => edit(symbol)}
          disabled={!/^[A-Z][a-z]?$/.test(symbol) || (!!max && Number(max) <= 0)}>
          Add or replace
        </button>
      </div>
    </details>
  );
}

type Check = { name: string; status: 'ok' | 'error' | 'skipped'; detail: string };
type CheckReport = { mode: 'live' | 'mock'; checks: Check[] };

// Only the check endpoint's public fields belong in a report. Never include
// raw errors, response bodies, settings, uploads or the current request.
function checkText(text: string) {
  return text.replace(/\s+/g, ' ').trim()
    .replace(/https?:\/\/\S+|bearer\s+\S+|(?:key|token|secret|password)\s*[:=]\s*\S+|[\w-]{32,}/gi, '[redacted]')
    .slice(0, 300);
}

function ConnectionChecks({mock}: {mock: boolean}) {
  const [report, setReport] = useState<CheckReport | null>(null);
  const [checking, setChecking] = useState(false);
  const [failed, setFailed] = useState(false);
  const [copy, setCopy] = useState<'ready' | 'copied' | 'manual'>('ready');
  const summary = report ? [
    `POSCAR-JARVIS connection checks · ${report.mode}`,
    ...report.checks.map(c => `[${c.status}] ${c.name} · ${c.detail}`),
  ].join('\n') : '';

  async function test() {
    setChecking(true);
    setFailed(false);
    setReport(null);
    setCopy('ready');
    try {
      const res = await fetch('/api/workflows/checks', {
        method: 'POST', cache: 'no-store', headers: { 'X-Jarvis-Check': '1' },
      });
      if (!res.ok) throw new Error();
      const {mode, checks}: CheckReport = await res.json();
      if (!['live', 'mock'].includes(mode) || !Array.isArray(checks) || !checks.length) throw new Error();
      setReport({mode, checks: checks.map(({name, status, detail}) => {
        if (!['ok', 'error', 'skipped'].includes(status)) throw new Error();
        return {name: checkText(name), status, detail: checkText(detail)};
      })});
    } catch {
      setFailed(true);
    } finally {
      setChecking(false);
    }
  }

  async function copySummary() {
    try {
      await navigator.clipboard.writeText(summary);
      setCopy('copied');
    } catch {
      setCopy('manual');
    }
  }

  return (
    <details>
      <summary className={drawer}>Connection checks</summary>
      <div className="space-y-3 pb-4">
        <p>{mock ? 'Mock mode skips live API calls.' : 'Testing makes small live API calls.'} No HPU or Slurm jobs are started.</p>
        <button type="button" className={action} disabled={checking} onClick={test}>
          {checking ? 'Checking…' : 'Test connections'}
        </button>
        {failed && <p role="alert" className="text-rose-300">Couldn’t load checks. Verify the backend and try again.</p>}
        {report && <div className="space-y-2" aria-live="polite">
          <div className={row}>
            <span className={report.mode === 'mock' ? 'text-amber-300' : 'text-cyan-300'}>
              {report.mode === 'mock' ? 'Mock results' : 'Live results'}
            </span>
            <button type="button" className={link} onClick={copySummary}>
              {copy === 'copied' ? 'Copied ✓' : 'Copy summary'}
            </button>
          </div>
          {copy === 'manual' && <textarea readOnly className={control} rows={4} value={summary}
            aria-label="Select and copy summary" onFocus={e => e.currentTarget.select()} />}
          {report.checks.map((check, i) => (
            <div key={i} className="break-words border-t border-neutral-800 pt-2">
              <div className={row}>
                <span className="min-w-0 text-neutral-200">{check.name}</span>
                <span className={`font-mono text-[11px] uppercase ${check.status === 'ok' ? 'text-cyan-300'
                  : check.status === 'error' ? 'text-rose-300' : 'text-amber-200'}`}>{check.status}</span>
              </div>
              <p>{check.detail}</p>
            </div>
          ))}
        </div>}
      </div>
    </details>
  );
}

function Setup({w, baseFormula}: {w: Workflow; baseFormula?: string}) {
  const { config, options: o, inputs } = w;
  const s = o.settings;
  const update = (patch: Partial<Options>) => w.setOptions(prev => ({...prev, ...patch}));
  const settings = (patch: Partial<Settings>) => update({settings: {...s, ...patch}});
  return (
    <fieldset disabled={!config || w.locked} className="min-w-0 divide-y divide-neutral-800 px-4 text-xs leading-relaxed text-neutral-400 disabled:opacity-60">
      {!w.id && <div className="space-y-2 py-3">
        <div className={row}>
          <h3 className={small}>Starting material</h3>
          {inputs.length > 0 && <button type="button" className={link} onClick={() => w.setInputs([])}>Clear</button>}
        </div>
        {baseFormula && !inputs.length && <label className="flex items-center gap-2">
          <input type="checkbox" className="accent-cyan-400" checked={w.useBase} onChange={e => w.setUseBase(e.target.checked)} />
          Use {baseFormula} from Builder
        </label>}
        {inputs.length > 0
          ? <details><summary className="cursor-pointer text-cyan-200">{inputs.length} {inputs.length === 1 ? 'structure' : 'structures'} loaded</summary>
              <ul className="max-h-24 overflow-auto">{inputs.map(input => <li className="truncate" key={input.name}>{input.name}</li>)}</ul>
            </details>
          : <p>Describe a structure or load existing POSCARs.</p>}
        <div className="flex flex-wrap gap-2">
          <Upload label="Files" multiple select={files => void w.attach(files, 'poscar')} />
          <Upload label="Folder" multiple folder select={files => void w.attach(files, 'folder')} />
        </div>
      </div>}
      <div className="space-y-3 py-3">
        <label className={row}>
          <span className="text-neutral-200">Literature review</span>
          <input type="checkbox" className="h-4 w-4 accent-cyan-400" checked={o.research} onChange={e => update({research:e.target.checked})}/>
        </label>
        {o.research && <p>Find published VASP settings for the material or family. Apply compatible values where you leave settings on auto. Your overrides take priority.</p>}
        {o.research && config && !config.mock && <p>OpenAlex and Europe PMC receive formulas, elements and search terms. Your prompt stays out of public searches.</p>}
        <label className="block">
          <span className="mb-1 block text-neutral-200">Gaudi MLIP</span>
          <select className={control} value={o.mode} disabled={!config?.gaudi}
            onChange={e => update({mode:e.target.value as Options['mode']})}>
            <option value="off">Skip · export Studio inputs</option>
            <option value="screen">Screen and shortlist</option>
            <option value="relax">Pre-relax all</option>
          </select>
        </label>
        {config && !config.gaudi && <p>Studio is offline here. Export the inputs and import the results ZIP when ready.</p>}
        {o.mode !== 'off' && <>
          <select className={control} aria-label="MACE model" value={o.model} onChange={e => {
            const model = e.target.value as Options['model'];
            update({model, ...(['surface','molecule'].includes(model) ? {cell:'fixed' as const} : {})});
          }}>
            <option value="matpes">MACE · MatPES PBE</option><option value="omat">MACE · OMAT</option>
            <option value="r2scan">MACE · r²SCAN</option><option value="surface">MACE · Surface</option>
            <option value="molecule">MACE · Molecule</option>
          </select>
          <select className={control} aria-label="MLIP cell" value={o.cell} disabled={['molecule','surface'].includes(o.model)}
            onChange={e => update({cell:e.target.value as Options['cell']})}>
            <option value="fixed">Fixed cell</option>
            <option value="bulk">Relax cell · bulk only</option>
          </select>
          <div className="grid grid-cols-2 gap-2">
            <NumberInput label="Force · eV/Å" min={0.005} max={1} step="any" value={o.fmax} change={fmax => update({fmax})}/>
            <label>Batch per HPU
              <select className={control} value={o.auto_batch ? 'auto' : 'manual'}
                onChange={e => update({auto_batch:e.target.value === 'auto', batch:e.target.value === 'auto' ? 3 : o.batch})}>
                <option value="auto">Auto</option><option value="manual">Manual</option>
              </select>
            </label>
            {!o.auto_batch && <NumberInput label="Batch size" max={16} value={o.batch} change={batch => update({batch})}/>}
          </div>
          {o.auto_batch && <p>Each worker tunes its batch size using throughput and available memory.</p>}
          <p>Studio uses up to 4 HPUs automatically. Each structure gets up to 1,000 FIRE steps to reach its target.</p>
          {o.mode === 'screen' && <NumberInput label="Keep per comparison group" max={100} value={o.keep} change={keep => update({keep})}/>}
        </>}
      </div>
      <details>
        <summary className={drawer}>VASP settings</summary>
        {w.run?.studio && <div className="my-3 space-y-1">
          <button type="button" className={action} onClick={() => void w.submit('Restage VASP', () => {}, true)}>
            Reuse Studio results
          </button>
          <p>Apply settings and scripts to this selection without rerunning Gaudi. The plan, seed and MLIP settings stay fixed.</p>
        </div>}
        <div className="space-y-2 pb-4">
          <div className="grid grid-cols-2 gap-2">
            <label>Task
              <select className={control} value={s.task} onChange={e => settings({task:e.target.value as Settings['task']})}>
                <option value="relax">Relax</option><option value="static">Static</option>
              </select>
            </label>
            <label>Geometry
              <select className={control} value={s.geometry} onChange={e => settings({geometry:e.target.value as Settings['geometry']})}>
                <option value="auto">Auto</option><option value="bulk">Bulk</option>
                <option value="slab">Slab · c</option><option value="molecule">Molecule</option>
              </select>
            </label>
            <NumberInput optional label="ENCUT · eV" placeholder="Auto" max={10000} step="any" value={s.encut} change={encut => settings({encut})} />
            <NumberInput optional label="Δk · Å⁻¹" placeholder="Auto · 0.22" min={0.001} max={10} step="any"
              value={s.spacing_locked || s.spacing !== 0.22 ? s.spacing : undefined}
              change={spacing => settings({spacing:spacing ?? 0.22, spacing_locked:spacing != null})} />
          </div>
          <label className="block">Spin polarization
            <select className={control} value={s.spin == null ? 'auto' : String(s.spin)}
              onChange={e => settings({spin:e.target.value === 'auto' ? undefined : e.target.value === 'true'})}>
              <option value="auto">Auto</option><option value="true">Enabled</option><option value="false">Disabled</option>
            </select>
          </label>
        </div>
      </details>
      <Potentials settings={s} change={settings}/>
      <Profiles w={w}/>
      <details>
        <summary className={drawer}>Reproducibility</summary>
        <div className="space-y-1 pb-4">
          <NumberInput label="Random seed" min={0} max={4294967295} optional placeholder="Auto" value={o.seed} change={seed => update({seed})}/>
          <p>The seed is recorded with each run.</p>
        </div>
      </details>
      {config && <ConnectionChecks mock={config.mock}/>}
    </fieldset>
  );
}

const pageSize = 50;

function selectionLabel(c: Run['cases'][number]) {
  return c.status === 'review' && c.selection === 'awaiting Studio' ? 'No Studio result' : c.selection;
}

function Cases({w, run}: {w: Workflow; run: Run}) {
  const [query, setQuery] = useState('');
  const [page, setPage] = useState(1);
  const q = query.trim().toLowerCase();
  // Filter the full sweep but only mount one page of cards in the DOM.
  const cases = useMemo(() => !q ? run.cases : run.cases.filter(c =>
    [c.id, c.label, c.formula, selectionLabel(c), c.status, c.profile, c.group]
      .some(x => x?.toLowerCase().includes(q))), [run.cases, q]);
  const pages = Math.max(1, Math.ceil(cases.length / pageSize));
  const currentPage = Math.min(page, pages);
  const offset = (currentPage - 1) * pageSize;
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="space-y-2 p-3">
        <input className={control} type="search" placeholder="Filter cases, groups, scripts…" aria-label="Filter cases"
          value={query} onChange={e => {setQuery(e.target.value); setPage(1);}} />
        <p className={small}>
          {q ? `${cases.length} matches in ${run.cases.length} cases` :
            `${run.cases.length} of ${Math.max(run.total, run.cases.length)} cases`}
        </p>
        {pages > 1 && <nav aria-label="Case pages" className={row}>
          <button type="button" className={link} disabled={currentPage === 1}
            onClick={() => setPage(currentPage - 1)}>← Prev</button>
          <label className="flex items-center gap-1 font-mono text-[11px] text-neutral-400">
            Page
            <input type="number" min={1} max={pages} aria-label="Case page" value={currentPage}
              className="w-16 rounded border border-neutral-700 bg-neutral-900 px-1 py-1 text-center text-neutral-100 focus:border-cyan-400"
              onFocus={e => e.currentTarget.select()}
              onChange={e => setPage(Math.max(1, Math.min(pages, Math.trunc(+e.target.value))))} />
            / {pages}
          </label>
          <button type="button" className={link} disabled={currentPage === pages}
            onClick={() => setPage(currentPage + 1)}>Next →</button>
        </nav>}
      </div>
      <div key={currentPage} className="max-h-72 min-h-0 flex-1 overflow-y-auto px-2 pb-3 lg:max-h-none">
        {cases.length === 0 && <p className="p-2 text-xs text-neutral-400">{q ? 'No matching cases.' : run.stage}</p>}
        {cases.slice(offset, offset + pageSize).map(c => (
          <button key={c.id} onClick={() => w.select(c.id)} type="button" disabled={!c.formula}
            aria-pressed={c.id === w.current?.id} title={c.label}
            className={`mb-1 block w-full rounded border p-2.5 text-left font-mono text-xs leading-relaxed
              ${c.id === w.current?.id ? 'border-cyan-400/60 bg-cyan-400/10' : 'border-transparent bg-neutral-900/60 enabled:hover:border-neutral-600'}`}>
            <span className={row}>
              <span className="truncate font-semibold text-cyan-100">{c.formula || c.id}</span>
              <span className="shrink-0 text-neutral-400">{c.nsites ? c.nsites + ' atoms' : c.status}</span>
            </span>
            <span className="block truncate text-neutral-300">{c.label}</span>
            {(c.selection || c.formula) && <span className="block break-words text-[11px] text-neutral-400">
              {c.status}{c.selection && c.selection !== c.status && ' · ' + selectionLabel(c)}{c.profile && ' · ' + c.profile}
            </span>}
            {c.delta_eV != null && <span className="block text-[11px] text-cyan-300">
              ΔE {c.delta_eV.toFixed(4)} eV · {c.group?.slice(0, 7)}
            </span>}
            {c.error && <span className="block break-words text-rose-300">{c.error}</span>}
          </button>
        ))}
      </div>
      {run.cases.some(c => c.delta_eV != null) && (
        <p className="border-t border-neutral-800 p-3 text-xs text-amber-200">Compare MLIP ΔE only within the same group.</p>
      )}
    </div>
  );
}

export function WorkflowSidebar({w, baseFormula, open}: {
  w: Workflow; baseFormula?: string; open: (id: string) => void;
}) {
  const [tab, setTab] = useState<'Cases'|'Settings'>('Cases');
  const {run} = w;
  return (
    <aside className="order-2 flex min-h-0 flex-col border-y border-neutral-800 bg-neutral-950/85 text-xs lg:order-1 lg:border-t-0 lg:w-72 lg:shrink-0 lg:border-b-0 lg:border-r">
      <div className="space-y-2 border-b border-neutral-800 px-4 py-3">
        <div className={row}>
          <h2 className="font-mono text-[11px] uppercase tracking-[0.25em] text-cyan-400">Workflow</h2>
          {(run?.mock ?? w.config?.mock) && <span className="text-amber-300">Mock mode</span>}
        </div>
        {w.recent.length > 0 && <div className={row}>
          <select className={control} aria-label="Recent workflows" value={w.id} disabled={w.pending}
            onChange={e => open(e.target.value)}>
            <option value="">New workflow</option>
            {w.recent.map((id, i) => <option key={id} value={id}>Run {w.recent.length - i} · {id.slice(0, 10)}</option>)}
          </select>
          {!w.id && <button type="button" onClick={w.clearRecent} title="Forget local history" className={link}>Clear</button>}
        </div>}
        {w.archived && run && <div className="space-y-1 rounded border border-amber-400/30 bg-amber-400/5 p-2 leading-relaxed text-amber-100">
          <div className={small}>{w.reconnecting ? 'Reconnecting' : 'Saved copy'} · read-only</div>
          {!!run.updated && <p>Last update · {new Date(run.updated * 1000).toLocaleString()}</p>}
          <p>{w.reconnecting ? 'Checking the same run automatically.' : 'This server can’t find the run. Temporary storage may have been cleared.'}</p>
          {(run.status === 'queued' || run.status === 'running') && <p>Progress may have changed. Check Studio before starting again.</p>}
          <button type="button" className={link} onClick={w.retry}>Check server</button>
        </div>}
        {run && <p title={run.text} className="max-h-20 overflow-y-auto break-words leading-relaxed text-neutral-300">{run.text}</p>}
        {run?.parent_id && <button type="button" className={link} onClick={() => open(run.parent_id!)}>← Previous revision</button>}
      </div>
      {run && <Tabs items={['Cases','Settings']} active={tab} select={setTab} />}
      {run && tab === 'Cases' ? <Cases w={w} run={run} /> :
        <div className="min-h-0 overflow-y-auto">
          {run && !w.archived && <p className="px-4 pt-3 text-neutral-400">Changes apply to the next revision. Rerun keeps the plan and skips the planner.</p>}
          <Setup w={w} baseFormula={baseFormula}/>
        </div>}
    </aside>
  );
}

function Papers({run, inspect}: {run: Run; inspect: (id: string) => void}) {
  const stats = run.post_summary;
  const leads = stats?.leads ?? [];
  // The first paragraph holds the local measurements, even if research failed.
  const [measured, ...advice] = (run.post_review ?? '').split('\n\n');
  return (
    <div className="space-y-4 overflow-y-auto p-4 text-sm leading-relaxed text-neutral-300">
      {run.research_mode === 'vasp' && run.research && <section className="space-y-2">
        <h3 className={small}>Published VASP settings</h3>
        {run.applied_count != null && <p className="text-cyan-200">
          {run.staged === 1 ? (run.applied_count ? 'This case uses cited settings.' : 'This case uses your settings and defaults.')
            : run.applied_count.toLocaleString() + ' of ' + (run.staged?.toLocaleString() ?? '—') + ' prepared cases use cited settings.'}
        </p>}
        {!!run.settings_evidence?.length ? <>
          <p className="text-xs text-neutral-400">Reported values across the batch. See VASP for the values used in this case.</p>
          {run.settings_evidence.map((m, i) => (
            <details key={i} className="rounded border border-neutral-800 px-2 py-1.5 text-xs">
              <summary className="cursor-pointer break-words">
                <span className="font-mono text-cyan-200">[{m.reference}] {m.tag === 'MESH' ? 'Mesh' : m.tag} · {Array.isArray(m.value) ? m.value.join(' × ') : m.value + (m.tag === 'EDIFFG' ? ' eV/Å' : m.tag === 'KSPACING' ? ' Å⁻¹' : ' eV')}</span>
                <span className="mt-1 block text-neutral-400">{m.material} · {m.scope}{m.geometry !== 'unknown' && ' · ' + m.geometry}</span>
              </summary>
              <p className="mt-2 break-words text-neutral-300">{m.section} · “{m.quote}”</p>
              {/^https?:\/\//i.test(run.papers[m.reference - 1]?.url ?? '') &&
                <a className={link + ' mt-2 block break-words'} href={run.papers[m.reference - 1].url} target="_blank" rel="noreferrer">
                  {run.papers[m.reference - 1].title} ↗
                </a>}
              {m.tag === 'MESH' && <p className="mt-1 text-amber-200">Reference only. The mesh depends on the simulation cell.</p>}
            </details>
          ))}
        </> : run.pre_review && <p>No verified settings found. Check the defaults and your overrides in VASP.</p>}
      </section>}
      {run.post_review && <section className="space-y-2">
        <h3 className={small}>After relaxation</h3>
        {stats && <div className="space-y-1 font-mono text-xs">
          <p>Eligible · {stats.converged.toLocaleString()} · Groups · {stats.groups.toLocaleString()}</p>
          {!!(stats.geometry_flags || stats.changed_pairs_cases) && <p className="text-amber-200">
            Inspect motion or strain · {stats.geometry_flags}<br/>Excluded for bond changes · {stats.changed_pairs_cases}
          </p>}
        </div>}
        {leads.length > 0 && <div className="space-y-1 rounded border border-neutral-800 bg-neutral-900/50 p-2 text-xs">
          <p className="mb-2 text-neutral-400">Sampled groups · compare energies within each group only.</p>
          {leads.map(item => <div key={item.id} className="border-t border-neutral-800 py-1">
            <button type="button" className={link + ' block w-full break-words py-1 text-left'}
              onClick={() => inspect(item.id)}>
              {item.id} · {item.formula} · {item.members > 1 ? 'lowest of ' + item.members : 'single case'} →
            </button>
            {item.runner_up_id && item.runner_up_delta_eV != null && <button type="button"
              className={link + ' block w-full break-words text-left'}
              onClick={() => inspect(item.runner_up_id!)}>
              {item.runner_up_id} · +{item.runner_up_delta_eV.toPrecision(3)} eV/cell →
            </button>}
          </div>)}
        </div>}
        {advice.length > 0 ? <>
          <details className="space-y-2">
            <summary className={drawer}>Measurements and screening criteria</summary>
            <p className="whitespace-pre-wrap break-words text-xs leading-relaxed">{measured}</p>
          </details>
          {advice.map((part, i) => <p key={i} className="whitespace-pre-wrap break-words">{part}</p>)}
        </> : <p className="whitespace-pre-wrap break-words">{measured}</p>}
      </section>}
      {run.pre_review ? <details className="space-y-2" open={!run.post_review && !run.settings_evidence?.length}>
        <summary className={drawer}>{run.research_mode === 'vasp' ? 'Methods review' : 'Initial review · phases and methods'}</summary>
        <p className="whitespace-pre-wrap break-words">{run.pre_review}</p>
      </details> : !run.post_review && <>
        <h3 className={small}>Literature review</h3>
        <p className="whitespace-pre-wrap break-words">{run.review || (run.research
          ? 'No review available yet.' : 'Literature review was off for this run.')}</p>
      </>}
      {!!run.papers.length && <h3 className={small}>Sources · {run.papers.length}</h3>}
      {!!run.queries?.length && <details>
        <summary className={drawer}>Public searches</summary>
        {run.queries.map(q => <p key={q} className="break-words text-xs text-neutral-400">{q}</p>)}
      </details>}
      {run.papers.map((p, i) => (
        <article key={i} className="space-y-1.5 border-t border-neutral-800 pt-3">
          <div className={small}>[{i + 1}] {p.year ?? ''}</div>
          {/^https?:\/\//i.test(p.url)
            ? <a className={link + ' block break-words'} href={p.url} target="_blank" rel="noreferrer">{p.title} ↗</a>
            : <h4>{p.title}</h4>}
          <p className="break-words text-xs leading-relaxed text-neutral-400">{p.summary}</p>
        </article>
      ))}
    </div>
  );
}

function Deck({w, papers}: {w: Workflow; papers: () => void}) {
  const v = w.detail?.vasp;
  if (!v) return <p className="p-4 text-xs leading-relaxed text-neutral-400">No VASP inputs for this case yet. See the run notes for any issues.</p>;
  return (
    <div className="space-y-4 overflow-y-auto p-4 text-xs leading-relaxed text-neutral-300">
      <h3 className={small}>Suggested VASP inputs</h3>
      {w.run?.research_mode === 'vasp' && w.run.research && <div className="space-y-1.5 rounded border border-neutral-800 p-2.5">
        <p className={small}>Settings from papers</p>
        {v.applied && Object.keys(v.applied).length ? Object.entries(v.applied).map(([tag, ref]) => (
          <div key={tag} className={row}><span className="font-mono text-cyan-200">{tag}</span> <span>Source [{ref}]</span></div>
        )) : <p>No published values applied. Using your settings and defaults.</p>}
        <button type="button" className={link} onClick={papers}>Inspect paper excerpts →</button>
      </div>}
      {w.run?.post_review && <div className="space-y-1 rounded border border-neutral-800 p-2">
        <p>Paper comparisons are advisory. Your inputs stay unchanged.</p>
        <button type="button" className={link} onClick={papers}>Review relaxation and VASP checks →</button>
      </div>}
      <dl className="grid grid-cols-2 gap-y-1.5 font-mono text-xs">
        <dt>Geometry</dt><dd>{v.geometry}</dd>
        {v.spacing != null && <><dt>Δk</dt><dd>{v.spacing} Å⁻¹</dd></>}
        <dt>Full k points</dt><dd>{v.full_kpoints}</dd>
        <dt>ENCUT</dt><dd>{v.encut} eV</dd>
        <dt>Work estimate</dt><dd className="break-all">{v.work?.toLocaleString()}</dd>
      </dl>
      <div className="break-words">Submit script · <strong className="text-cyan-200">{v.profile || 'Unassigned'}</strong></div>
      {v.warnings.map((warning, i) => <p key={i} className="text-amber-200">{warning}</p>)}
      <div>
        <div className={small}>Potential order</div>
        <p className="mt-1 break-words font-mono text-neutral-100">{v.potentials.join('  ')}</p>
      </div>
      {[['KPOINTS', v.kpoints], ['INCAR', v.incar]].map(([name, text]) => (
        <div key={name}><h4 className={small + ' mb-1'}>{name}</h4><pre className={mono}>{text}</pre></div>
      ))}
      <details open>
        <summary className={drawer}>How these settings were chosen</summary>
        <ul className="list-disc space-y-2 pl-3.5 marker:text-cyan-400">
          {v.reasons.map((reason, i) => <li key={i}>{reason}</li>)}
        </ul>
      </details>
    </div>
  );
}

const activityStyle = {
  running: 'text-cyan-300',
  ok: 'text-emerald-300',
  retry: 'text-amber-300',
  error: 'text-rose-300',
};

function ToolActivity({events}: {events: Run['tool_activity']}) {
  const [expanded, setExpanded] = useState(false);
  if (!events?.length) return null;
  const latest = events[events.length - 1];
  const recent = 3;
  const visible = events.slice(expanded ? 0 : -recent).reverse();
  return (
    <section aria-label="Tool activity" className="space-y-2">
      <div className={row}>
        <h3 className={small}>Tool activity</h3>
        <span className="text-[11px] text-neutral-400">Newest first</span>
      </div>
      <p role="status" className="sr-only">{latest.tool} · {latest.status} · {latest.detail}</p>
      <ol className="space-y-3">
        {visible.map((event, i) => (
          <li key={events.length - i} className="border-l border-neutral-700 pl-2.5">
            <div className={row}>
              <span className="min-w-0 font-medium text-neutral-100">{event.tool}</span>
              <span className={'shrink-0 font-mono text-[10px] uppercase tracking-widest ' + activityStyle[event.status]}>
                {event.status}
              </span>
            </div>
            {event.detail && <p className="mt-0.5 text-neutral-400">{event.detail}</p>}
          </li>
        ))}
      </ol>
      {events.length > recent && <button type="button" aria-expanded={expanded} className={link}
        onClick={() => setExpanded(!expanded)}>
        {expanded ? 'Show recent only' : `Show ${events.length - recent} earlier`}
      </button>}
    </section>
  );
}

function Report({w, run}: {w: Workflow; run: Run}) {
  const { current: c, detail } = w;
  const change = detail?.mlip?.geometry_change;
  const [showPlan, setShowPlan] = useState(false);
  return (
    <div className="space-y-4 overflow-y-auto break-words p-4 text-xs leading-relaxed text-neutral-300">
      <ToolActivity events={run.tool_activity}/>
      {c && <div className="space-y-1">
        <h3 className={small}>{c.id} · {c.status}</h3>
        <p className="text-sm font-semibold text-cyan-200">{c.label}</p>
        {c.selection && <p>{selectionLabel(c)}</p>}
        {c.energy_eV != null && <p>MLIP energy · {c.energy_eV.toFixed(5)} eV</p>}
        {detail?.mlip?.force != null && <p>Final force · {detail.mlip.force.toPrecision(4)} eV/Å after {detail.mlip.steps} steps</p>}
        {change && <>
          <p>Max displacement · {change.max_displacement_A.toFixed(3)} Å</p>
          <p>Cell strain · {change.cell_strain_pct.toFixed(2)}% · ΔV {change.volume_change_pct.toFixed(2)}%</p>
          {change.geometry_flag && <p className="text-amber-200">Inspect the change in geometry before DFT.</p>}
        </>}
        {detail?.mlip?.note && <p>{detail.mlip.note}</p>}
        {c.group && <p>Group · {c.group}</p>}
        {c.error && <p className="text-rose-300">{c.error}</p>}
        {detail && <details>
          <summary className="cursor-pointer py-1 text-cyan-300">Original POSCAR</summary>
          <pre className={mono}>{detail.original}</pre>
        </details>}
      </div>}
      <div className="space-y-1 border-t border-neutral-800 pt-3">
        <h3 className={small}>Run details</h3>
        <p className="break-all font-mono">{run.id}</p>
        <p>Seed · {run.seed}</p>
        {run.studio && <p>Studio · {run.studio.options.mode} · {run.studio.options.model} · {run.studio.options.fmax} eV/Å</p>}
        {run.studio && (run.studio.batches ?? [run.studio]).map((part, i) => part.batch_tuning?.length ? (
          <details key={i} open={!i}>
            <summary className={drawer}>Auto batch{run.studio?.batches && ' · upload ' + (i + 1)}</summary>
            {part.batch_tuning.map(t => <p key={t.worker} className="font-mono text-[11px]">
              W{t.worker} · {t.batches} batches · recent best {t.best_size || '—'}{t.splits ? ' · splits ' + t.splits : ''}
            </p>)}
          </details>
        ) : null)}
        {!!run.studio?.workers && <p>Studio workers · {run.studio.workers}</p>}
        {run.gaudi_id && <p className="break-all">Gaudi · {run.gaudi_id}</p>}
      </div>
      {run.notes.length > 0 && <div className="space-y-2">
        <h3 className={small}>Run notes</h3>
        {run.notes.map((note, i) => <p className="whitespace-pre-wrap border-l border-amber-300/50 pl-2.5" key={i}>{note}</p>)}
      </div>}
      {run.plan && <details onToggle={e => setShowPlan(e.currentTarget.open)}>
        <summary className={drawer}>View plan</summary>
        {showPlan && <pre className={mono}>{JSON.stringify(run.plan, null, 2)}</pre>}
      </details>}
      {!w.archived && !run.studio && ['complete', 'partial'].includes(run.status) && run.cases.some(item => item.formula) &&
        <div className="space-y-3 border-t border-neutral-800 pt-3">
          <h3 className={small}>Gaudi Studio</h3>
          <p>Run the exported studio folder in Studio. Load its results ZIP to create another revision.</p>
          <fieldset disabled={w.locked} className="flex">
            <Upload label="Import Studio ZIP" accept=".zip" select={files => void w.importResults(files[0])}/>
          </fieldset>
        </div>}
    </div>
  );
}

export function WorkflowInspector({w}: {w: Workflow}) {
  const [tab, setTab] = useState<'Run'|'Analysis'|'VASP'|'Papers'>('Run');
  const { config, run, options: o } = w;
  return (
    <aside className="flex h-[30rem] min-h-0 flex-col border-t border-neutral-800 bg-neutral-950/85 lg:h-auto lg:w-72 lg:shrink-0 lg:border-l lg:border-t-0 xl:w-80">
      {!run ? <div className="space-y-5 overflow-y-auto p-4 text-xs leading-relaxed text-neutral-400">
        <h2 className="font-mono text-[11px] uppercase tracking-[0.25em] text-cyan-400">Run sequence</h2>
        {[
          ['Build & validate', w.inputs.length ? w.inputs.length + (w.inputs.length === 1 ? ' uploaded structure' : ' uploaded structures') : 'Expand your request into individual cases.'],
          ['Literature', o.research ? 'Find cited VASP parameters for the same material or family.' : 'Skipped'],
          ['Gaudi', o.mode === 'off' ? 'Export Studio inputs for a separate run.' :
            o.mode === 'screen' ? 'Shortlist distinct results within each compatible group.' : 'Pre-relax every candidate.'],
          ['VASP & Slurm', w.profiles.length
            ? 'Match each case against your ' + w.profiles.length + (w.profiles.length === 1 ? ' script profile.' : ' script profiles.') : o.settings.generate_submit
              ? 'Prepare INCAR, KPOINTS and a Phoenix submit.sh draft for each selected POSCAR.'
              : 'Prepare INCAR and KPOINTS for each selected POSCAR.'],
        ].map(([title, body], i) => (
          <div className="flex gap-3" key={title}>
            <span className="font-mono text-cyan-400">0{i + 1}</span>
            <div><p className="mb-0.5 font-medium text-neutral-200">{title}</p><p>{body}</p></div>
          </div>
        ))}
        <p className="border-t border-neutral-800 pt-3">Inspect the inputs and export a ZIP. Slurm submission stays on the cluster.</p>
        {config && <div className="space-y-2 break-all font-mono text-[11px]">
          <p>Planner · {config.mock ? 'Mock' : config.planner}</p>
          {o.research && <p>Embedding · {config.mock ? 'Mock' : config.embedding || 'Off'}</p>}
        </div>}
      </div> : <>
        <Tabs items={['Run','Analysis','VASP','Papers']} active={tab} select={setTab} />
        {tab === 'Run' && <Report w={w} run={run} />}
        {tab === 'Analysis' && <AnalysisPanel result={w.detail?.build ?? null} loading={!!w.current && !w.detail && !w.previewError}/>}
        {tab === 'VASP' && <Deck w={w} papers={() => setTab('Papers')}/>}
        {tab === 'Papers' && <Papers run={run} inspect={id => { w.select(id); setTab('Run'); }}/>}
      </>}
    </aside>
  );
}

export function WorkflowBar({w, fill}: {w: Workflow; fill: (choice: string) => void}) {
  const {run, error, connection, previewError} = w;
  return (
    <div className="shrink-0 space-y-2 border-t border-neutral-800 bg-neutral-950/95 px-4 py-3 font-mono text-xs text-neutral-300">
      {(run || w.pending) && <div className={row}>
        <div className="min-w-0 space-y-1">
          <div role="status" className="break-words text-cyan-200">
            {w.sendingLabel || run?.stage || 'Loading workflow…'}
          </div>
          {run && <div className={small}>{w.archived ? 'Last known · ' : ''}{run.status}
            {run.total > 0 ? ' · ' + run.done + ' / ' + run.total + ' cases' : ''}
          </div>}
          {run && !w.archived && w.backup && <p className="text-[11px] text-neutral-400">{w.backup}</p>}
        </div>
        {run && w.bundle && ['complete','partial'].includes(run.status) &&
          <a className={action + ' shrink-0'} href={w.bundle} download={'jarvis-' + run.id.slice(0,10) + '.zip'}>Export ZIP ↓</a>}
      </div>}
      {!!run?.choices?.length && !w.locked && !connection && <div className="flex flex-wrap items-center gap-2">
        <span className="text-neutral-400">Pick a batch, then press Revise</span>
        {run.choices.map(choice => <button type="button" key={choice} className={action}
          onClick={() => fill(choice)}>{choice}</button>)}
      </div>}
      {w.running && run && <progress aria-label="Workflow progress" className="block h-1 w-full accent-cyan-400"
        value={run.total > 0 ? Math.min(run.done,run.total) : undefined} max={run.total || 1}/>}
      {run?.status === 'partial' && run.notes.length > 0 &&
        <p className="max-h-20 overflow-y-auto break-words text-amber-200">{run.notes[run.notes.length - 1]}</p>}
      {(connection || previewError || error) && <div role="alert" className={row}>
        <span className="max-h-24 overflow-auto whitespace-pre-wrap break-words text-rose-300">
          {connection || previewError || error}
        </span>
        {connection || previewError ? <button type="button" className={link} onClick={w.retry}>Retry</button>
          : <button type="button" className={link} onClick={() => w.setError('')}>Dismiss</button>}
      </div>}
      {!w.id && !w.pending && <p>
        {w.inputs.length ? w.inputs.length + ' loaded · run as is or describe changes' :
          w.useBase ? 'Using the current Builder intent' : 'New workflow · describe one structure or an entire batch'}
      </p>}
    </div>
  );
}

export function WorkflowFailure({run, edit}: {run: Run; edit: () => void}) {
  return (
    <div role="alert" className="space-y-2 rounded-md border border-amber-400/30 bg-neutral-950/95 px-4 py-3 text-left">
      <h3 className="font-mono text-xs uppercase tracking-widest text-amber-300">Workflow stopped</h3>
      <p className="max-h-32 overflow-auto whitespace-pre-wrap break-words text-sm leading-relaxed text-neutral-100">
        {run.notes[run.notes.length - 1] || run.stage}
      </p>
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" className={action} onClick={edit}>Edit request</button>
        <span className="text-xs text-neutral-400">New draft · Gaudi off · reattach any files</span>
      </div>
    </div>
  );
}

const stackExample = 'Build a 3x3x1 WS2 monolayer on O-terminated 2x2x2 alpha-quartz (001) with shared strain matching, max strain 3%, exactly 99 atoms, 3.3 Å gap, 20 Å vacuum';
const sweepExample = 'build a 2x2x2 Ni FCC base structure then replace with FeNiZnCr for all compositions and do 3 arrangements per composition';

export function StackExample({fill}: {fill: (text: string) => void}) {
  return (
    <button type="button" className={action} title={stackExample} onClick={() => fill(stackExample)}>
      WS₂ on O-terminated quartz · 99 atoms
    </button>
  );
}

export function WorkflowStart({w, fill}: {w: Workflow; fill: (text: string) => void}) {
  const demo = w.config?.mock ? 'Ni Cu catalyst sweep' :
    'Build a 4×4×3 Ni(111) catalyst slab with 18 Å of vacuum. Replace 0, 25, 50, 75 and 100% of Ni with Cu. Try two random orderings per composition.';
  const text = w.inputs.length ? 'use uploads' : w.useBase
    ? 'Use the current structure and make 3 distinct arrangements' : demo;
  return (
    <div className="flex h-full items-center justify-center overflow-y-auto px-6 py-4">
      <div className="my-auto max-w-md space-y-4">
        <div className="font-mono text-[10px] uppercase tracking-[0.18em] text-cyan-300">Batch workspace</div>
        <h2 className="text-2xl font-medium tracking-tight text-neutral-100 sm:text-3xl">
          {w.inputs.length ? 'Process your POSCARs' : 'Explore a material series'}
        </h2>
        <p className="text-sm leading-relaxed text-neutral-400">
          {w.inputs.length
            ? 'Run each file as a case, or reference the files by number to build an interface. Give the Miller face for a bulk substrate.'
            : 'Speak or type a request below. Select any case to inspect its structure, then refine the whole batch in your next message.'}
        </p>
        {w.inputs.length === 1 && <button type="button" className={action}
          onClick={() => fill('WS2 on upload 1 (001) with shared strain matching')}>
          WS₂ on file 1 (001)
        </button>}
        {w.inputs.length === 2 && <button type="button" className={action}
          onClick={() => fill('upload 2 on upload 1 (001) with shared strain matching')}>
          Sheet from file 2 on file 1 (001)
        </button>}
        {!w.inputs.length && !w.useBase && <div className="flex flex-wrap gap-2">
          <button type="button" className={action} title={sweepExample} onClick={() => fill(sweepExample)}>
            FeNiZnCr · 2×2×2 FCC · 19,635 requested cases
          </button>
          <StackExample fill={fill}/>
        </div>}
        <button type="button" onClick={() => fill(text)}
          className="group block w-full rounded-md border border-cyan-400/30 bg-cyan-400/[0.04] px-4 py-3 text-left transition-colors hover:border-cyan-400/70 hover:bg-cyan-400/10">
          <span className={row + ' mb-2 font-mono text-[11px] uppercase tracking-widest text-cyan-300'}>
            Use example <span aria-hidden="true">↘</span>
          </span>
          <span className="block text-sm leading-relaxed text-neutral-200">{text}</span>
        </button>
      </div>
    </div>
  );
}
