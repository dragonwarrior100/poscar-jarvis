import { useEffect, useState } from 'react';
import type { BuildResult } from '../api';

/**
 * AnalysisPanel — right-hand "Analysis" readout (AGENTS.md §9).
 *
 * Shows formula, spacegroup, atom count, lattice parameters and (when present)
 * a link to the Materials Project entry for the source structure. The AI's
 * assumptions are listed and editable: switching to edit mode turns them into
 * a one-per-line textarea; saving emits `onAssumptionsChange` so the parent
 * can re-build from the amended interpretation. Warnings render in amber.
 *
 * Handles three states: empty (no build yet), loading, and built.
 */

export interface AnalysisPanelProps {
  /** Latest build result; null before the first build. */
  result: BuildResult | null;
  /** True while a build is in flight — dims the readout. */
  loading?: boolean;
  /** Called with the edited assumptions when the user saves. */
  onAssumptionsChange?: (assumptions: string[]) => void;
  /** Extra Tailwind classes for the root element. */
  className?: string;
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

/** Lattice lengths to 3 decimals; angles to 2, with a degree sign. */
function fmtLen(v: number): string {
  return Number.isFinite(v) ? v.toFixed(3) : '—';
}
function fmtAngle(v: number): string {
  return Number.isFinite(v) ? `${v.toFixed(2)}°` : '—';
}

/** One label + value row in the readout. */
function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1.5">
      <dt className="shrink-0 font-mono text-[11px] uppercase tracking-widest text-neutral-500">
        {label}
      </dt>
      <dd className="min-w-0 break-words text-right font-mono text-sm text-neutral-100">
        {value}
      </dd>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Assumptions sub-section (editable)
// ---------------------------------------------------------------------------

function Assumptions({
  assumptions,
  onChange,
}: {
  assumptions: string[];
  onChange?: (assumptions: string[]) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const editable = typeof onChange === 'function';

  // Re-seed the draft whenever we enter edit mode or the list changes.
  useEffect(() => {
    if (editing) setDraft(assumptions.join('\n'));
  }, [editing, assumptions]);

  if (editing) {
    const save = () => {
      const next = draft
        .split('\n')
        .map((line) => line.trim())
        .filter((line) => line.length > 0);
      onChange?.(next);
      setEditing(false);
    };
    const cancel = () => setEditing(false);
    const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        cancel();
      }
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        save();
      }
    };
    return (
      <div className="mt-2 space-y-2">
        <textarea
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={handleKeyDown}
          rows={Math.min(10, Math.max(3, draft.split('\n').length + 1))}
          aria-label="Edit assumptions, one per line"
          className="w-full resize-y rounded border border-cyan-500/40 bg-neutral-950 px-2 py-1.5 font-mono text-xs leading-relaxed text-neutral-200 outline-none focus:border-cyan-400"
        />
        <div className="flex gap-2">
          <button
            type="button"
            onClick={save}
            className="rounded border border-cyan-400/60 bg-cyan-400/10 px-2.5 py-1 font-mono text-[11px] uppercase tracking-widest text-cyan-300 transition-colors hover:bg-cyan-400/20"
          >
            Save
          </button>
          <button
            type="button"
            onClick={cancel}
            className="rounded border border-neutral-700 px-2.5 py-1 font-mono text-[11px] uppercase tracking-widest text-neutral-400 transition-colors hover:border-neutral-500 hover:text-neutral-200"
          >
            Cancel
          </button>
        </div>
      </div>
    );
  }

  if (assumptions.length === 0) {
    return (
      <p className="mt-2 font-mono text-xs text-neutral-600">
        No assumptions recorded.
      </p>
    );
  }

  return (
    <ul className="mt-2 space-y-1.5">
      {assumptions.map((text, i) => (
        <li
          key={`${i}-${text}`}
          className="flex gap-2 font-mono text-xs leading-relaxed text-neutral-300"
        >
          <span aria-hidden="true" className="shrink-0 text-cyan-500/70">
            ›
          </span>
          <span>{text}</span>
        </li>
      ))}
      {editable && (
        <li>
          <button
            type="button"
            onClick={() => setEditing(true)}
            className="mt-1 font-mono text-[11px] uppercase tracking-widest text-neutral-500 underline decoration-dotted underline-offset-4 transition-colors hover:text-cyan-300"
          >
            Edit assumptions
          </button>
        </li>
      )}
    </ul>
  );
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

function AnalysisPanel({
  result,
  loading = false,
  onAssumptionsChange,
  className = '',
}: AnalysisPanelProps) {
  return (
    <section
      aria-label="Analysis readout"
      className={`flex h-full min-h-0 flex-col overflow-y-auto border-neutral-800 bg-neutral-950/80 ${className}`}
    >
      <header className="sticky top-0 z-10 border-b border-neutral-800 bg-neutral-950/95 px-4 py-3 backdrop-blur">
        <h2 className="font-mono text-[11px] uppercase tracking-[0.3em] text-cyan-400">
          Analysis
        </h2>
      </header>

      <div
        className={`space-y-4 px-4 py-4 transition-opacity ${
          loading ? 'pointer-events-none opacity-40' : ''
        }`}
      >
        {!result ? (
          <p className="py-8 text-center font-mono text-xs leading-relaxed text-neutral-500">
            {loading
              ? 'Interpreting request…'
              : 'No analysis yet.\nAsk for a structure and its readout appears here.'}
          </p>
        ) : (
          <>
            {/* Headline: formula + atom count */}
            <div>
              <p className="font-mono text-2xl font-semibold tracking-tight text-cyan-300">
                {result.formula}
              </p>
              <p className="mt-0.5 font-mono text-xs text-neutral-500">
                {result.nsites} {result.nsites === 1 ? 'atom' : 'atoms'} · job{' '}
                <span className="text-neutral-400">{result.job_id}</span>
              </p>
            </div>

            {/* Readout */}
            <dl className="divide-y divide-neutral-800/70 rounded border border-neutral-800 bg-neutral-900/40 px-3 py-1">
              <Row
                label="Spacegroup"
                value={result.spacegroup ?? '— (not determined)'}
              />
              <Row
                label="a / b / c"
                value={
                  <>
                    {fmtLen(result.lattice.a)} / {fmtLen(result.lattice.b)} /{' '}
                    {fmtLen(result.lattice.c)} Å
                  </>
                }
              />
              <Row
                label="α / β / γ"
                value={
                  <>
                    {fmtAngle(result.lattice.alpha)} /{' '}
                    {fmtAngle(result.lattice.beta)} /{' '}
                    {fmtAngle(result.lattice.gamma)}
                  </>
                }
              />
              <Row
                label="Source"
                value={
                  result.mp_id ? (
                    <a
                      href={`https://materialsproject.org/materials/${encodeURIComponent(result.mp_id)}/`}
                      target="_blank"
                      rel="noreferrer"
                      className="text-cyan-400 underline decoration-cyan-800 underline-offset-4 transition-colors hover:text-cyan-300 hover:decoration-cyan-500"
                    >
                      {result.mp_id}
                      <span aria-hidden="true" className="ml-1 text-neutral-500">
                        ↗
                      </span>
                    </a>
                  ) : (
                    'prototype / molecule'
                  )
                }
              />
              <Row label="Seed" value={String(result.seed)} />
            </dl>

            {/* Warnings — amber per spec */}
            {result.warnings.length > 0 && (
              <div>
                <h3 className="font-mono text-[11px] uppercase tracking-widest text-amber-400">
                  Warnings
                </h3>
                <ul className="mt-2 space-y-1.5">
                  {result.warnings.map((text, i) => (
                    <li
                      key={`${i}-${text}`}
                      className="rounded border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 font-mono text-xs leading-relaxed text-amber-300"
                    >
                      {text}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {/* Assumptions — editable */}
            <div>
              <h3 className="font-mono text-[11px] uppercase tracking-widest text-neutral-500">
                Assumptions
              </h3>
              <Assumptions
                assumptions={result.assumptions}
                onChange={onAssumptionsChange}
              />
            </div>
          </>
        )}
      </div>
    </section>
  );
}

export default AnalysisPanel;
