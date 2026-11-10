/**
 * HistoryPanel — left-hand session history (AGENTS.md §9, Task 6).
 *
 * Builds are grouped under a header per chat session (chatId); within a group
 * the render order is the parent's choice (newest first). Clicking an entry
 * reloads that build (parent reacts to `onSelect`); the active build is
 * highlighted in cyan. Includes an empty state for a fresh session and an
 * optional clear-history action.
 */

export interface HistoryEntry {
  /** BuildResult.job_id — the reload key. */
  jobId: string;
  /** Chat session this build belongs to; entries sharing an id form one group. */
  chatId: string;
  /** Hill formula, e.g. "TiO2". */
  formula: string;
  /** The original English request, shown as the entry's context line. */
  request: string;
  /** Atom count of the built structure. */
  nsites: number;
  /** When the build finished, epoch ms. */
  createdAt: number;
}

export interface HistoryPanelProps {
  /** Builds from this session; render order is the parent's choice. */
  entries: HistoryEntry[];
  /** Job id of the currently loaded build, if any. */
  selectedJobId?: string | null;
  /** Load the clicked build. */
  onSelect: (jobId: string) => void;
  /** Provide to show a "clear history" action. */
  onClear?: () => void;
  /** Extra Tailwind classes for the root element. */
  className?: string;
}

interface ChatGroup {
  chatId: string;
  /** 1-based display label, ordered by first appearance in `entries`. */
  index: number;
  entries: HistoryEntry[];
}

/**
 * Group entries into consecutive chatId runs. History is newest-first, so a
 * chat's builds are adjacent; interleaving cannot happen in practice, but this
 * also tolerates it by starting a new run.
 */
function groupByChat(entries: HistoryEntry[]): ChatGroup[] {
  const groups: ChatGroup[] = [];
  for (const entry of entries) {
    const last = groups[groups.length - 1];
    if (last && last.chatId === entry.chatId) {
      last.entries.push(entry);
    } else {
      groups.push({ chatId: entry.chatId, index: groups.length + 1, entries: [entry] });
    }
  }
  return groups;
}

function formatTime(epochMs: number): string {
  const d = new Date(epochMs);
  return Number.isNaN(d.getTime())
    ? ''
    : d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function truncate(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

export default function HistoryPanel({
  entries,
  selectedJobId = null,
  onSelect,
  onClear,
  className = '',
}: HistoryPanelProps) {
  return (
    <section
      aria-label="Session history"
      className={`flex h-full min-h-0 flex-col border-neutral-800 bg-neutral-950/80 ${className}`}
    >
      <header className="flex items-center justify-between gap-2 border-b border-neutral-800 px-4 py-3">
        <h2 className="font-mono text-[11px] uppercase tracking-[0.3em] text-cyan-400">
          History
        </h2>
        <span className="font-mono text-[11px] text-neutral-600">
          {entries.length} {entries.length === 1 ? 'build' : 'builds'}
        </span>
      </header>

      <div className="min-h-0 flex-1 overflow-y-auto px-2 py-2">
        {entries.length === 0 ? (
          <p className="px-2 py-8 text-center font-mono text-xs leading-relaxed text-neutral-500">
            No builds yet this session.
            <br />
            Your requests will appear here.
          </p>
        ) : (
          <ul className="space-y-2">
            {groupByChat(entries).map((group) => (
              <li key={group.chatId}>
                <div className="flex items-baseline justify-between gap-2 px-3 pb-1 pt-1">
                  <span className="font-mono text-[10px] uppercase tracking-[0.25em] text-cyan-500/70">
                    Chat {group.index}
                  </span>
                  <span className="font-mono text-[10px] text-neutral-700">
                    {group.entries.length} {group.entries.length === 1 ? 'build' : 'builds'}
                  </span>
                </div>
                <ul className="space-y-1">
                  {group.entries.map((entry) => {
                    const selected = entry.jobId === selectedJobId;
                    return (
                      <li key={entry.jobId}>
                        <button
                          type="button"
                          onClick={() => onSelect(entry.jobId)}
                          aria-current={selected ? 'true' : undefined}
                          className={`w-full rounded border px-3 py-2 text-left transition-colors ${
                            selected
                              ? 'border-cyan-400/60 bg-cyan-400/10'
                              : 'border-transparent bg-neutral-900/40 hover:border-neutral-700 hover:bg-neutral-900/70'
                          }`}
                        >
                          <span className="flex items-baseline justify-between gap-2">
                            <span
                              className={`font-mono text-sm font-semibold ${
                                selected ? 'text-cyan-300' : 'text-neutral-200'
                              }`}
                            >
                              {entry.formula}
                            </span>
                            <span className="shrink-0 font-mono text-[11px] text-neutral-500">
                              {entry.nsites} {entry.nsites === 1 ? 'atom' : 'atoms'}
                            </span>
                          </span>
                          <span className="mt-0.5 block truncate font-mono text-[11px] text-neutral-500">
                            {entry.request ? truncate(entry.request, 60) : '—'}
                          </span>
                          <span className="mt-0.5 block font-mono text-[11px] text-neutral-700">
                            {formatTime(entry.createdAt)}
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </li>
            ))}
          </ul>
        )}
      </div>

      {entries.length > 0 && onClear && (
        <footer className="border-t border-neutral-800 px-4 py-2">
          <button
            type="button"
            onClick={onClear}
            className="font-mono text-[11px] uppercase tracking-widest text-neutral-600 underline decoration-dotted underline-offset-4 transition-colors hover:text-neutral-300"
          >
            Clear history
          </button>
        </footer>
      )}
    </section>
  );
}
