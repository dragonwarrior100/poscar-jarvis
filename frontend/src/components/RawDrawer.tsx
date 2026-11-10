import { useEffect, useRef, useState } from 'react';

/**
 * RawDrawer — "View raw" drawer (AGENTS.md §9 top-right actions).
 *
 * Slides in from the right over a dimmed backdrop and shows the raw POSCAR
 * text with line numbers, plus the job id. Closes on the backdrop, the
 * Escape key, or its close button; focus moves to the close button when it
 * opens so keyboard users are not stranded behind the backdrop.
 *
 * States: closed, open-with-poscar (renders the text), open-without-poscar
 * (empty message).
 */

export interface RawDrawerProps {
  /** True while the drawer is open. The parent owns this state. */
  open: boolean;
  /** Close the drawer (backdrop click, Escape, close button). */
  onClose: () => void;
  /** Raw POSCAR text from the latest BuildResult; null before the first build. */
  poscar: string | null;
  /** Formula for the drawer subtitle, when available. */
  formula?: string | null;
  /** Job id for the drawer subtitle, when available. */
  jobId?: string | null;
}

export default function RawDrawer({
  open,
  onClose,
  poscar,
  formula = null,
  jobId = null,
}: RawDrawerProps) {
  const closeRef = useRef<HTMLButtonElement | null>(null);
  const [copied, setCopied] = useState(false);

  // Escape closes; focus the close button on open.
  useEffect(() => {
    if (!open) return;
    closeRef.current?.focus();
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [open, onClose]);

  // Reset the copied flag when the drawer (re)opens or the text changes.
  useEffect(() => {
    setCopied(false);
  }, [open, poscar]);

  const copyPoscar = async () => {
    if (!poscar) return;
    try {
      await navigator.clipboard.writeText(poscar);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };

  if (!open) return null;

  const lines = poscar ? poscar.replace(/\n$/, '').split('\n') : [];

  return (
    <div className="fixed inset-0 z-40">
      {/* Backdrop */}
      <button
        type="button"
        aria-label="Close raw POSCAR view"
        onClick={onClose}
        className="absolute inset-0 h-full w-full cursor-default bg-neutral-950/70 backdrop-blur-[1px]"
      />

      {/* Panel */}
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="Raw POSCAR"
        className="absolute inset-y-0 right-0 flex w-full max-w-2xl flex-col border-l border-cyan-500/30 bg-neutral-950 shadow-[0_0_40px_rgba(34,211,238,0.08)]"
      >
        <header className="flex items-start justify-between gap-3 border-b border-neutral-800 px-4 py-3">
          <div className="min-w-0">
            <h2 className="font-mono text-[11px] uppercase tracking-[0.3em] text-cyan-400">
              Raw POSCAR
            </h2>
            {(formula || jobId) && (
              <p className="mt-1 truncate font-mono text-xs text-neutral-500">
                {formula ? <span className="text-neutral-300">{formula}</span> : null}
                {formula && jobId ? ' · ' : null}
                {jobId ? <span>job {jobId}</span> : null}
              </p>
            )}
          </div>
          <div className="flex shrink-0 gap-2">
            <button
              type="button"
              onClick={copyPoscar}
              disabled={!poscar}
              className="rounded border border-neutral-700 bg-neutral-900/70 px-2.5 py-1 font-mono text-[11px] uppercase tracking-widest text-neutral-400 transition-colors hover:border-neutral-500 hover:text-neutral-200 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {copied ? 'Copied ✓' : 'Copy'}
            </button>
            <button
              ref={closeRef}
              type="button"
              onClick={onClose}
              className="rounded border border-neutral-700 bg-neutral-900/70 px-2.5 py-1 font-mono text-[11px] uppercase tracking-widest text-neutral-400 transition-colors hover:border-neutral-500 hover:text-neutral-200"
            >
              Close ✕
            </button>
          </div>
        </header>

        <div className="min-h-0 flex-1 overflow-auto px-4 py-3">
          {poscar ? (
            <pre className="font-mono text-xs leading-relaxed">
              <code>
                {lines.map((line, i) => (
                  <span key={i} className="block whitespace-pre">
                    <span
                      aria-hidden="true"
                      className="mr-4 inline-block w-8 select-none text-right text-neutral-700"
                    >
                      {i + 1}
                    </span>
                    <span className={i === 0 ? 'text-cyan-300' : 'text-neutral-200'}>
                      {line || ' '}
                    </span>
                  </span>
                ))}
              </code>
            </pre>
          ) : (
            <p className="py-8 text-center font-mono text-xs text-neutral-500">
              Nothing to show yet — build a structure first.
            </p>
          )}
        </div>
      </aside>
    </div>
  );
}
