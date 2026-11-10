import { useCallback, useEffect, useRef, useState } from 'react';
import { download, generate } from './api';
import type { BuildResult } from './api';
import AnalysisPanel from './components/AnalysisPanel';
import HistoryPanel, { type HistoryEntry } from './components/HistoryPanel';
import RawDrawer from './components/RawDrawer';
import Viewer3D from './components/Viewer3D';
import useVoice from './hooks/useVoice';

// ---------------------------------------------------------------------------
// Constants & small helpers
// ---------------------------------------------------------------------------

const MUTE_KEY = 'poscar-jarvis:mute';
const MAX_HISTORY = 50;
const CLARIFYING_MIC_DELAY_MS = 500;
const COPY_RESET_MS = 2000;

/** History entry that also keeps the full build for one-click reload. */
interface SessionEntry extends HistoryEntry {
  result: BuildResult;
}

function readStoredMute(): boolean {
  try {
    return window.localStorage.getItem(MUTE_KEY) === '1';
  } catch {
    return false;
  }
}

function storeMute(value: boolean): void {
  try {
    window.localStorage.setItem(MUTE_KEY, value ? '1' : '0');
  } catch {
    /* private mode etc. — mute just won't persist */
  }
}

/**
 * Pull a clarifying question out of a failed /api/generate error message.
 * The backend signals ambiguity with HTTP 422 and a body containing
 * `"clarifying_question": "…"`. checkResponse flattens that body into the
 * Error message, so parse it back out of the text.
 */
function extractClarifyingQuestion(message: string): string | null {
  // Primary: properly JSON-encoded value inside the response body.
  const jsonMatch = message.match(/"clarifying_question"\s*:\s*"((?:[^"\\]|\\.)*)"/);
  if (jsonMatch) {
    try {
      return JSON.parse(`"${jsonMatch[1]}"`) as string;
    } catch {
      return jsonMatch[1];
    }
  }
  // Fallback: loose "clarifying_question: <text>" marker.
  const idx = message.toLowerCase().indexOf('clarifying_question');
  if (idx >= 0) {
    const after = message
      .slice(idx)
      .replace(/^clarifying_question[\s:=>-]*/i, '')
      .replace(/^[^\w]+/, '')
      .replace(/["'}\]]+$/, '')
      .trim();
    if (after && !/^null\b/i.test(after)) return after;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Inline icons (Feather-style, stroke-based)
// ---------------------------------------------------------------------------

function MicIcon({ className = '' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
      <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
      <line x1="12" y1="19" x2="12" y2="23" />
      <line x1="8" y1="23" x2="16" y2="23" />
    </svg>
  );
}

function VolumeIcon({ muted, className = '' }: { muted: boolean; className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
      {muted ? (
        <>
          <line x1="23" y1="9" x2="17" y2="15" />
          <line x1="17" y1="9" x2="23" y2="15" />
        </>
      ) : (
        <>
          <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
          <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
        </>
      )}
    </svg>
  );
}

function DownloadIcon({ className = '' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
      <polyline points="7 10 12 15 17 10" />
      <line x1="12" y1="15" x2="12" y2="3" />
    </svg>
  );
}

function CopyIcon({ className = '' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
    </svg>
  );
}

function CodeIcon({ className = '' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <polyline points="16 18 22 12 16 6" />
      <polyline points="8 6 2 12 8 18" />
    </svg>
  );
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

function App() {
  // --- Core state ----------------------------------------------------------
  const [result, setResult] = useState<BuildResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [clarifying, setClarifying] = useState<string | null>(null);
  const [text, setText] = useState('');
  const [history, setHistory] = useState<SessionEntry[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [assumptions, setAssumptions] = useState<string[]>([]);
  const [rawOpen, setRawOpen] = useState(false);
  const [mute, setMute] = useState<boolean>(() => readStoredMute());

  // --- Transient UI state --------------------------------------------------
  const [downloading, setDownloading] = useState(false);
  const [copied, setCopied] = useState(false);
  const copyTimer = useRef<number | null>(null);
  const clarifyingTimer = useRef<number | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  /** Synchronous in-flight guard: a mic-finalize and an Enter press must not double-build. */
  const inFlightRef = useRef(false);

  // --- Voice output (speechSynthesis) --------------------------------------
  // Warm the voice list once; some browsers populate it asynchronously.
  useEffect(() => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    const synth = window.speechSynthesis;
    const warm = () => {
      synth.getVoices();
    };
    warm();
    synth.addEventListener('voiceschanged', warm);
    return () => {
      synth.removeEventListener('voiceschanged', warm);
      synth.cancel();
    };
  }, []);

  const speak = useCallback(
    (message: string) => {
      if (mute || !message) return;
      if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
      const synth = window.speechSynthesis;
      synth.cancel();
      const utterance = new SpeechSynthesisUtterance(message);
      const voice = synth
        .getVoices()
        .find((v) => v.lang && v.lang.toLowerCase().startsWith('en'));
      if (voice) utterance.voice = voice;
      utterance.lang = voice?.lang ?? 'en-US';
      utterance.rate = 1.05;
      synth.speak(utterance);
    },
    [mute],
  );

  const toggleMute = useCallback(() => {
    setMute((prev) => {
      const next = !prev;
      storeMute(next);
      if (next && typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
      return next;
    });
  }, []);

  // --- Voice input ----------------------------------------------------------
  // useVoice keeps onFinal in a ref, so the indirection via submitRef avoids
  // a useVoice(submit) → submit(start) → useVoice(start) dependency cycle.
  const submitRef = useRef<(t: string) => void>(() => {});
  const { supported, listening, interim, level, start, stop, toggle } = useVoice({
    onFinal: (finalText) => submitRef.current(finalText),
  });

  // --- Submit pipeline ------------------------------------------------------
  const submit = useCallback(
    async (raw: string) => {
      const request = raw.trim();
      if (!request || inFlightRef.current) return;
      inFlightRef.current = true;
      setError(null);
      setClarifying(null);
      if (clarifyingTimer.current !== null) {
        window.clearTimeout(clarifyingTimer.current);
        clarifyingTimer.current = null;
      }
      setLoading(true);
      try {
        const built = await generate(request);
        setResult(built);
        setAssumptions(built.assumptions);
        setSelectedJobId(built.job_id);
        setHistory((prev) =>
          [
            {
              jobId: built.job_id,
              formula: built.formula,
              request,
              nsites: built.nsites,
              createdAt: Date.now(),
              result: built,
            },
            ...prev,
          ].slice(0, MAX_HISTORY),
        );
        setText('');
        speak(built.narration);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        const question = extractClarifyingQuestion(message);
        if (question) {
          // Ambiguous request: speak the question, show it, reopen the mic.
          setClarifying(question);
          speak(question);
          if (supported) {
            clarifyingTimer.current = window.setTimeout(() => {
              clarifyingTimer.current = null;
              start();
            }, CLARIFYING_MIC_DELAY_MS);
          }
        } else {
          setError(message);
        }
      } finally {
        inFlightRef.current = false;
        setLoading(false);
        inputRef.current?.focus();
      }
    },
    [speak, supported, start],
  );
  submitRef.current = submit;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (listening) stop();
    void submit(text);
  };

  // --- History ---------------------------------------------------------------
  const selectHistory = useCallback(
    (jobId: string) => {
      const entry = history.find((h) => h.jobId === jobId);
      if (!entry) return;
      setSelectedJobId(jobId);
      setResult(entry.result);
      setAssumptions(entry.result.assumptions);
      setText(entry.request);
      setError(null);
      setClarifying(null);
    },
    [history],
  );

  const clearHistory = useCallback(() => {
    setHistory([]);
    // Keep the currently displayed build, just deselect the list.
    setSelectedJobId(null);
  }, []);

  // --- Top-right actions ------------------------------------------------------
  const handleDownload = async () => {
    if (!result || downloading) return;
    setDownloading(true);
    try {
      const blob = await download(result.job_id);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `POSCAR_${result.formula}_${result.job_id}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloading(false);
    }
  };

  const handleCopy = async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.poscar);
      setCopied(true);
      if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
      copyTimer.current = window.setTimeout(() => setCopied(false), COPY_RESET_MS);
    } catch {
      setError('Clipboard write failed — your browser may require HTTPS or a user gesture.');
    }
  };

  // --- Cleanup ----------------------------------------------------------------
  useEffect(
    () => () => {
      if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
      if (clarifyingTimer.current !== null) window.clearTimeout(clarifyingTimer.current);
    },
    [],
  );

  // --- Derived ------------------------------------------------------------------
  const ringScale = 1 + Math.max(0, Math.min(1, level)) * 0.9;
  const status = loading ? 'BUILDING…' : result ? `JOB ${result.job_id}` : 'IDLE';

  return (
    <div className="relative flex min-h-screen flex-col bg-neutral-950 text-neutral-100 lg:h-screen lg:overflow-hidden">
      {/* Animated HUD grid background */}
      <div aria-hidden="true" className="hud-grid pointer-events-none fixed inset-0 z-0" />

      {/* ------------------------------------------------------------------ */}
      {/* Header                                                              */}
      {/* ------------------------------------------------------------------ */}
      <header className="relative z-10 flex items-center justify-between gap-4 border-b border-neutral-800 bg-neutral-950/70 px-4 py-3 backdrop-blur lg:px-6">
        <h1 className="font-mono text-lg font-bold tracking-[0.2em] text-cyan-400 drop-shadow-[0_0_10px_rgba(34,211,238,0.5)]">
          POSCAR<span className="text-neutral-500">·</span>JARVIS
        </h1>
        <p className="hidden font-mono text-[11px] uppercase tracking-[0.3em] text-neutral-600 md:block">
          materials · on · demand
        </p>
        <p
          className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.25em] text-neutral-400"
          aria-live="polite"
        >
          <span
            aria-hidden="true"
            className={`h-2 w-2 rounded-full ${
              loading
                ? 'animate-pulse bg-amber-400 shadow-[0_0_8px_rgba(251,191,36,0.8)]'
                : result
                  ? 'bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,0.8)]'
                  : 'bg-neutral-600'
            }`}
          />
          {status}
        </p>
      </header>

      {/* ------------------------------------------------------------------ */}
      {/* Three-column body                                                   */}
      {/* ------------------------------------------------------------------ */}
      <div className="relative z-10 flex min-h-0 flex-1 flex-col lg:flex-row">
        {/* Left: session history (stacks below the viewer on narrow screens) */}
        <div className="order-2 h-44 shrink-0 border-b border-neutral-800 lg:order-1 lg:h-auto lg:w-64 lg:min-h-0 lg:border-b-0 lg:border-r">
          <HistoryPanel
            entries={history}
            selectedJobId={selectedJobId}
            onSelect={selectHistory}
            onClear={clearHistory}
          />
        </div>

        {/* Center: viewer + banners + command bar */}
        <main className="order-1 flex min-w-0 flex-1 flex-col lg:order-2">
          <div className="relative h-[55vh] shrink-0 lg:h-auto lg:min-h-0 lg:flex-1">
            <Viewer3D
              cif={result?.cif ?? null}
              formula={result?.formula ?? null}
              loading={loading}
            />

            {/* Top-right floating actions */}
            <div className="absolute right-3 top-3 z-10 flex flex-col items-end gap-2">
              <button
                type="button"
                onClick={() => void handleDownload()}
                disabled={!result || downloading}
                className="flex items-center gap-2 rounded border border-cyan-400/60 bg-cyan-400/10 px-4 py-2 font-mono text-xs font-semibold uppercase tracking-widest text-cyan-200 shadow-[0_0_20px_rgba(34,211,238,0.18)] transition-colors hover:bg-cyan-400/20 disabled:cursor-not-allowed disabled:border-neutral-700 disabled:bg-neutral-900/60 disabled:text-neutral-500 disabled:shadow-none"
              >
                <DownloadIcon className="h-4 w-4" />
                {downloading ? 'Fetching…' : 'Download POSCAR'}
              </button>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => void handleCopy()}
                  disabled={!result}
                  className={`flex items-center gap-1.5 rounded border px-2.5 py-1.5 font-mono text-[11px] uppercase tracking-widest transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                    copied
                      ? 'border-cyan-400/60 bg-cyan-400/10 text-cyan-300'
                      : 'border-neutral-700 bg-neutral-950/80 text-neutral-400 hover:border-neutral-500 hover:text-neutral-200'
                  }`}
                >
                  <CopyIcon className="h-3.5 w-3.5" />
                  {copied ? 'Copied ✓' : 'Copy'}
                </button>
                <button
                  type="button"
                  onClick={() => setRawOpen(true)}
                  disabled={!result}
                  className="flex items-center gap-1.5 rounded border border-neutral-700 bg-neutral-950/80 px-2.5 py-1.5 font-mono text-[11px] uppercase tracking-widest text-neutral-400 transition-colors hover:border-neutral-500 hover:text-neutral-200 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <CodeIcon className="h-3.5 w-3.5" />
                  View raw
                </button>
              </div>
            </div>
          </div>

          {/* Banners: clarifying question + error, terminal-style */}
          {(clarifying || error) && (
            <div className="space-y-2 border-t border-neutral-800 bg-neutral-950/80 px-4 py-2.5">
              {clarifying && (
                <div
                  role="status"
                  className="flex items-start justify-between gap-3 rounded border border-cyan-400/50 bg-cyan-400/10 px-3 py-2 font-mono text-xs leading-relaxed text-cyan-200"
                >
                  <span>
                    <span className="mr-2 font-semibold uppercase tracking-widest text-cyan-400">
                      Clarify ▸
                    </span>
                    {clarifying}
                    <span className="mt-1 block text-cyan-500/80">
                      Speak or type your answer — the mic reopens automatically.
                    </span>
                  </span>
                  <button
                    type="button"
                    onClick={() => setClarifying(null)}
                    aria-label="Dismiss clarifying question"
                    className="shrink-0 rounded border border-cyan-400/40 px-1.5 text-cyan-300 transition-colors hover:bg-cyan-400/20"
                  >
                    ✕
                  </button>
                </div>
              )}
              {error && (
                <div
                  role="alert"
                  className="flex items-start justify-between gap-3 rounded border border-rose-500/50 bg-rose-500/10 px-3 py-2 font-mono text-xs leading-relaxed text-rose-300"
                >
                  <span className="max-h-24 overflow-y-auto break-words">{error}</span>
                  <button
                    type="button"
                    onClick={() => setError(null)}
                    aria-label="Dismiss error"
                    className="shrink-0 rounded border border-rose-400/40 px-1.5 text-rose-300 transition-colors hover:bg-rose-500/20"
                  >
                    ✕
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Command bar */}
          <div className="border-t border-neutral-800 bg-neutral-950/80 px-4 py-3 backdrop-blur">
            <form onSubmit={handleSubmit} className="flex items-center gap-3">
              <span
                aria-hidden="true"
                className="hidden shrink-0 font-mono text-sm text-cyan-500/80 md:block"
              >
                jarvis&nbsp;❯
              </span>
              <input
                ref={inputRef}
                type="text"
                value={listening ? interim || text : text}
                onChange={(e) => setText(e.target.value)}
                readOnly={listening}
                placeholder={
                  listening
                    ? 'Listening…'
                    : 'e.g. a 3×3×1 supercell of anatase TiO2 with one oxygen vacancy'
                }
                aria-label="Structure request"
                autoFocus
                className={`min-w-0 flex-1 rounded-full border bg-neutral-900/60 px-4 py-2.5 font-mono text-sm outline-none transition-colors placeholder:text-neutral-600 ${
                  listening
                    ? 'border-cyan-400/70 text-cyan-200 shadow-[0_0_14px_rgba(34,211,238,0.25)]'
                    : 'border-neutral-700 text-neutral-100 focus:border-cyan-400/70 focus:shadow-[0_0_14px_rgba(34,211,238,0.15)]'
                }`}
              />
              <button
                type="submit"
                disabled={loading || !text.trim()}
                className="shrink-0 rounded-full border border-cyan-400/60 bg-cyan-400/10 px-4 py-2.5 font-mono text-xs font-semibold uppercase tracking-widest text-cyan-200 transition-colors hover:bg-cyan-400/20 disabled:cursor-not-allowed disabled:border-neutral-700 disabled:bg-neutral-900/60 disabled:text-neutral-500"
              >
                {loading ? 'Building…' : 'Build'}
              </button>
              <button
                type="button"
                onClick={toggleMute}
                aria-pressed={mute}
                aria-label={mute ? 'Unmute voice replies' : 'Mute voice replies'}
                title={mute ? 'Voice replies muted' : 'Voice replies on'}
                className={`shrink-0 rounded-full border p-2 transition-colors ${
                  mute
                    ? 'border-neutral-700 text-neutral-500 hover:border-neutral-500 hover:text-neutral-300'
                    : 'border-cyan-400/50 bg-cyan-400/10 text-cyan-300 hover:bg-cyan-400/20'
                }`}
              >
                <VolumeIcon muted={mute} className="h-4 w-4" />
              </button>
              {supported && (
                <button
                  type="button"
                  onClick={toggle}
                  aria-pressed={listening}
                  aria-label={listening ? 'Stop listening' : 'Start listening, or hold Space'}
                  title={listening ? 'Stop listening' : 'Start listening — or hold Space'}
                  className={`relative flex h-12 w-12 shrink-0 items-center justify-center rounded-full border transition-colors ${
                    listening
                      ? 'border-cyan-300 bg-cyan-400/20 text-cyan-200 shadow-[0_0_18px_rgba(34,211,238,0.45)]'
                      : 'border-neutral-700 bg-neutral-900/60 text-neutral-400 hover:border-cyan-400/60 hover:text-cyan-300'
                  }`}
                >
                  {listening && (
                    <span
                      aria-hidden="true"
                      className="absolute inset-0 rounded-full border-2 border-cyan-400/70 transition-transform duration-75"
                      style={{ transform: `scale(${ringScale})` }}
                    />
                  )}
                  {listening && (
                    <span
                      aria-hidden="true"
                      className="absolute inset-0 animate-ping rounded-full bg-cyan-400/15"
                    />
                  )}
                  <MicIcon className="relative h-5 w-5" />
                </button>
              )}
            </form>
            <p className="mt-2 px-1 font-mono text-[11px] leading-relaxed text-neutral-600">
              {supported ? (
                <>
                  hold <span className="text-neutral-400">SPACE</span> or click the mic — it
                  submits after 1.2 s of silence · press{' '}
                  <span className="text-neutral-400">ENTER</span> to build
                </>
              ) : (
                <>voice input unavailable in this browser — type commands and press ENTER</>
              )}
            </p>
          </div>
        </main>

        {/* Right: analysis readout (stacks at the bottom on narrow screens) */}
        <div className="order-3 h-80 shrink-0 border-t border-neutral-800 lg:h-auto lg:w-80 lg:min-h-0 lg:border-t-0 lg:border-l">
          <AnalysisPanel
            result={result ? { ...result, assumptions } : null}
            loading={loading}
            onAssumptionsChange={setAssumptions}
          />
        </div>
      </div>

      {/* Raw POSCAR drawer */}
      <RawDrawer
        open={rawOpen}
        onClose={() => setRawOpen(false)}
        poscar={result?.poscar ?? null}
        formula={result?.formula}
        jobId={result?.job_id}
      />
    </div>
  );
}

export default App;
