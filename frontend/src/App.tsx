import { useCallback, useEffect, useRef, useState } from 'react';
import {
  BUILD_STAGES,
  build,
  generateStream,
  interpret,
  refine,
  refineStream,
  stageLabel,
} from './api';
import type { BuildResult, Intent, StageTiming, StreamEvent } from './api';
import AnalysisPanel from './components/AnalysisPanel';
import HistoryPanel, { type HistoryEntry } from './components/HistoryPanel';
import RawDrawer from './components/RawDrawer';
import VoiceSettings from './components/VoiceSettings';
import Viewer3D from './components/Viewer3D';
import useSpeech from './hooks/useSpeech';
import useVoice from './hooks/useVoice';
import { readHistory, removeHistory, writeHistory } from './historyDb';
import { useWorkflow } from './workflow';
import { StackExample, WorkflowBar, WorkflowFailure, WorkflowInspector, WorkflowSidebar, WorkflowStart } from './components/Workflow';

// ---------------------------------------------------------------------------
// Constants & small helpers
// ---------------------------------------------------------------------------

const MUTE_KEY = 'poscar-jarvis:mute';
const MAX_HISTORY = 50;
const MAX_TRANSCRIPT = 30;
/** How many transcript lines stay visible in the session strip. */
const TRANSCRIPT_WINDOW = 6;
const CLARIFYING_MIC_DELAY_MS = 500;
const COPY_RESET_MS = 2000;

/** One line of the chat transcript shown above the command bar. */
interface TranscriptLine {
  role: 'user' | 'jarvis' | 'note';
  text: string;
}

/** History entry that also keeps the full build for one-click reload. */
interface SessionEntry extends HistoryEntry {
  result: BuildResult;
  /** Intent that produced this build. Older servers may omit it. */
  intent: Intent | null;
  /** BuildResult.seed — reused when the user refines from this build. */
  seed: number | null;
}

function prependBuild(entry: SessionEntry, entries: SessionEntry[]) {
  return [entry, ...entries.filter(e => e.jobId !== entry.jobId)].slice(0, MAX_HISTORY);
}

/** Persist only explicit additions and clears. Hydration and selection never
 * write stale snapshots back to IndexedDB, including during StrictMode mounts. */
function useBuilderHistory() {
  const [history, setHistory] = useState<SessionEntry[]>([]);
  const [status, setStatus] = useState<'loading' | 'saving' | 'saved' | 'memory' | 'clearFailed'>('loading');
  const generation = useRef(0);
  const queue = useRef(Promise.resolve());
  const memoryOnly = useRef(false);

  // undefined loads, null clears, a new entry adds one completed version.
  const update = useCallback((entry?: SessionEntry | null) => {
    const revision = ++generation.current;
    if (entry !== undefined) {
      setHistory(prev => entry ? prependBuild(entry, prev) : []);
      setStatus('saving');
    }
    async function commit() {
      if (entry === null) {
        await removeHistory('builder');
        return [];
      }
      // Read under the lock so a different tab's clear cannot be undone by
      // saving this tab's older list. Only the new build is carried forward.
      const stored = await readHistory<SessionEntry[]>('builder', 'entries');
      const saved = Array.isArray(stored) ? stored.slice(0, MAX_HISTORY) : [];
      if (!entry) return saved;
      const next = prependBuild(entry, saved);
      await writeHistory('builder', 'entries', next);
      return next;
    }
    queue.current = queue.current.then(async () => {
      if (memoryOnly.current && entry !== null) {
        if (revision === generation.current) setStatus('memory');
        return;
      }
      try {
        const saved = navigator.locks
          ? await navigator.locks.request('poscar-jarvis:builder', commit)
          : await commit();
        memoryOnly.current = false;
        if (revision === generation.current) {
          setHistory(saved);
          setStatus('saved');
        }
      } catch {
        // Keep all new builds available in memory, even if storage is denied
        // or full. Do not replace them with an older list on the next save.
        memoryOnly.current = true;
        if (revision === generation.current) setStatus(entry === null ? 'clearFailed' : 'memory');
      }
    });
  }, []);

  useEffect(() => {
    update();
    return () => { generation.current++; };
  }, [update]);

  return {history, status, update};
}

/** Opaque per-chat id; groups history entries and ties refinements to a session. */
function makeChatId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `chat-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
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

/**
 * True when the error is a fetch/stream abort (Task 8 CANCEL): the browser
 * rejects an aborted fetch with a DOMException named 'AbortError'.
 */
function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError';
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

function UndoIcon({ className = '' }: { className?: string }) {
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
      <polyline points="1 4 1 10 7 10" />
      <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
    </svg>
  );
}

function NewChatIcon({ className = '' }: { className?: string }) {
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
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
      <line x1="12" y1="7" x2="12" y2="13" />
      <line x1="9" y1="10" x2="15" y2="10" />
    </svg>
  );
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

function App() {
  // --- Core state ----------------------------------------------------------
  const [workflowMode, setWorkflowMode] = useState(false);
  const [workflowText, setWorkflowText] = useState('');
  const [single, setResult] = useState<BuildResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [clarifying, setClarifying] = useState<string | null>(null);
  const [builderText, setText] = useState('');
  const text = workflowMode ? workflowText : builderText;
  const {history, status: historyStatus, update: updateHistory} = useBuilderHistory();
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [assumptions, setAssumptions] = useState<string[]>([]);
  const [rawOpen, setRawOpen] = useState(false);
  const [mute, setMute] = useState<boolean>(() => readStoredMute());

  // --- Chat session state (Task 6) ------------------------------------------
  // The current chat's intent lineage. `currentIntent` non-null means the next
  // request is a refinement (POST /api/refine); null means a fresh chat
  // (POST /api/generate). `versions` holds every build of this chat, oldest
  // first, and `versionIndex` points at the one being displayed.
  const [currentIntent, setCurrentIntent] = useState<Intent | null>(null);
  const [currentSeed, setCurrentSeed] = useState<number | null>(null);
  const [versions, setVersions] = useState<(BuildResult & {snapshot: Intent | null})[]>([]);
  const pendingRequest = useRef("");
  const [versionIndex, setVersionIndex] = useState(0);
  const [transcript, setTranscript] = useState<TranscriptLine[]>([]);
  const [chatId, setChatId] = useState<string | null>(null);

  // --- Build progress (Task 8) ------------------------------------------------
  // One checklist row per streamed/simulated stage, in arrival order; the
  // last row is the in-flight stage. `buildStage` mirrors it for the header.
  const [buildStages, setBuildStages] = useState<StageTiming[]>([]);
  const [buildStage, setBuildStage] = useState<string | null>(null);
  /** Aborts the in-flight stream / fallback request (CANCEL button). */
  const abortRef = useRef<AbortController | null>(null);

  // --- Transient UI state --------------------------------------------------
  const [copied, setCopied] = useState(false);
  const copyTimer = useRef<number | null>(null);
  const clarifyingTimer = useRef<number | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  /** Synchronous in-flight guard: a mic-finalize and an Enter press must not double-build. */
  const inFlightRef = useRef(false);
  const transcriptEndRef = useRef<HTMLDivElement | null>(null);

  // --- Voice output (speechSynthesis, Task 9) --------------------------------
  // useSpeech loads the voice list (async voiceschanged), picks the default
  // voice by priority, and persists voice / rate / pitch in localStorage.
  const {
    supported: speechSupported,
    voices: speechVoices,
    voiceURI,
    selectVoice,
    rate: speechRate,
    setRate: setSpeechRate,
    pitch: speechPitch,
    setPitch: setSpeechPitch,
    speak,
  } = useSpeech({ muted: mute });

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

  const wf = useWorkflow(workflowMode, currentIntent, currentSeed, run => {
    speak(run.question || `Workflow ${run.status}. ${run.done} of ${run.total} cases.`);
    if (run.question && supported) {
      clarifyingTimer.current = window.setTimeout(() => {
        clarifyingTimer.current = null;
        start();
      }, CLARIFYING_MIC_DELAY_MS);
    }
  });
  const result = workflowMode ? wf.detail?.build ?? null : single;
  const readOnly = workflowMode && (wf.archived || wf.missing);
  const canRepeat = !!wf.run?.plan?.series?.length && !wf.run.question;
  const hideViewer = workflowMode && !result;
  useEffect(() => {
    setCopied(false);
  }, [result?.job_id]);

  useEffect(() => {
    if (!readOnly) return;
    if (listening) stop();
    // useVoice also listens for push-to-talk globally.
    const blockVoice = (event: KeyboardEvent) => {
      if (event.code === 'Space') event.stopPropagation();
    };
    window.addEventListener('keydown', blockVoice, true);
    return () => window.removeEventListener('keydown', blockVoice, true);
  }, [readOnly, listening, stop]);

  function focusCommand() {
    inputRef.current?.focus();
  }

  function resetTransient() {
    if (clarifyingTimer.current !== null) window.clearTimeout(clarifyingTimer.current);
    setError(null);
    setClarifying(null);
    setRawOpen(false);
    setCopied(false);
    focusCommand();
  }

  function openWorkflow(id: string) {
    resetTransient();
    setWorkflowText('');
    wf.open(id);
  }

  function restoreSavedRequest() {
    resetTransient();
    setWorkflowText(wf.run?.alloy_request ?? wf.run?.text ?? '');
    if (wf.archived) {
      wf.restore();
    } else {
      // A failed run may already have reached Studio. Open a separate draft
      // with the same seed and settings, leaving remote compute disabled.
      wf.open('');
      wf.setOptions({...wf.options, mode: 'off'});
    }
    requestAnimationFrame(focusCommand);
  }

  // --- Chat transcript --------------------------------------------------------
  const pushTranscript = useCallback((role: TranscriptLine['role'], line: string) => {
    setTranscript((prev) => [...prev, { role, text: line }].slice(-MAX_TRANSCRIPT));
  }, []);

  // Keep the newest exchange in view when the transcript grows.
  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ block: 'nearest' });
  }, [transcript]);

  // --- Submit pipeline (Task 8: streamed, cancellable, with fallback) --------
  // The server echoes the exact intent and changes alongside a streamed
  // result. Do not ask an LLM to independently infer the same request twice.

  /** Show, speak and (in voice mode) re-open the mic for a clarifying question. */
  const askClarifying = useCallback(
    (question: string) => {
      setClarifying(question);
      pushTranscript('jarvis', question);
      speak(question);
      if (supported) {
        clarifyingTimer.current = window.setTimeout(() => {
          clarifyingTimer.current = null;
          start();
        }, CLARIFYING_MIC_DELAY_MS);
      }
    },
    [pushTranscript, speak, start, supported],
  );

  /** Commit a finished build: versions, history, transcript, narration. */
  const applyBuild = useCallback(
    (built: BuildResult, intent: Intent | null, request: string, freshChat: boolean) => {
      const cid = freshChat ? makeChatId() : chatId ?? makeChatId();
      // Viewing an older version and refining drops the superseded branch
      // (standard undo/redo semantics); a fresh chat starts at v1.
      const branch = freshChat ? [] : versions.slice(0, versionIndex + 1);
      const nextVersions = [...branch, {...built, snapshot: intent}];
      setCurrentIntent(intent);
      setCurrentSeed(built.seed);
      setChatId(cid);
      setVersions(nextVersions);
      setVersionIndex(nextVersions.length - 1);
      setResult(built);
      setAssumptions(built.assumptions);
      setSelectedJobId(built.job_id);
      updateHistory({
        jobId: built.job_id,
        chatId: cid,
        formula: built.formula,
        request,
        nsites: built.nsites,
        createdAt: Date.now(),
        result: built,
        intent,
        seed: built.seed,
      });
      pushTranscript('jarvis', built.narration);
      setText('');
      speak(built.narration);
    },
    [chatId, pushTranscript, speak, updateHistory, versionIndex, versions],
  );

  /** CANCEL (Task 8): abort the in-flight request; the HUD closes via the
   *  AbortError path in submit's catch. */
  const cancelBuild = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const submit = useCallback(
    async (raw: string) => {
      const reply = raw.trim();
      if (!reply || inFlightRef.current) return;
      const request = clarifying && pendingRequest.current
        ? pendingRequest.current + '\nQuestion: ' + clarifying + '\nAnswer: ' + reply
        : reply;
      pendingRequest.current = request;
      const seed = /\bre[- ]?roll\b/i.test(reply) ? undefined : currentSeed ?? undefined;
      inFlightRef.current = true;
      setError(null);
      setClarifying(null);
      if (clarifyingTimer.current !== null) {
        window.clearTimeout(clarifyingTimer.current);
        clarifyingTimer.current = null;
      }
      // Fresh progress checklist and abort handle per build (Task 8).
      setBuildStages([]);
      setBuildStage(null);
      const controller = new AbortController();
      abortRef.current = controller;
      setLoading(true);
      pushTranscript('user', reply);

      // A frame's elapsed_ms is the time spent in the *previous* stage, so
      // attach it to the last checklist row before appending the new stage.
      const completed: { intent?: Intent; changes?: string[]; error?: string } = {};
      const onStreamEvent = (event: StreamEvent) => {
        if (event.stage === 'done') {
          completed.intent = event.intent;
          completed.changes = event.changes;
          // 'done' carries the duration of writing_poscar.
          setBuildStages((prev) =>
            prev.length === 0
              ? prev
              : [...prev.slice(0, -1), { ...prev[prev.length - 1], elapsed_ms: event.elapsed_ms }],
          );
          return;
        }
        if (event.stage === 'error') {
          completed.error = event.error || 'The build failed.';
          return;
        }
        setBuildStage(event.stage);
        setBuildStages((prev) => {
          const rows =
            prev.length === 0
              ? []
              : [...prev.slice(0, -1), { ...prev[prev.length - 1], elapsed_ms: event.elapsed_ms }];
          return [...rows, { stage: event.stage, elapsed_ms: 0 }];
        });
      };

      try {
        const built = currentIntent
          ? await refineStream(request, currentIntent, seed, onStreamEvent, controller.signal)
          : await generateStream(request, undefined, onStreamEvent, controller.signal);
        for (const change of completed.changes ?? []) pushTranscript('note', `▸ ${change}`);
        applyBuild(built, completed.intent ?? null, request, !currentIntent);
        return;
      } catch (streamErr) {
        if (isAbortError(streamErr)) {
          // CANCEL: not an error — just stop. The request text stays in the
          // input so the user can edit and resubmit.
          pushTranscript('note', '▸ build cancelled');
          return;
        }
        const streamMessage = streamErr instanceof Error ? streamErr.message : String(streamErr);
        const question = extractClarifyingQuestion(streamMessage);
        if (question) {
          // Ambiguity arrives as a stream `error` frame — ask, don't fall back.
          askClarifying(question);
          return;
        }
        if (completed.error) {
          setError(completed.error);
          pushTranscript('jarvis', `Build failed: ${completed.error}`);
          return;
        }
        // --- Task 8 fallback: the stream failed (endpoint missing, proxy
        // buffering, mid-stream error). Retry the non-streaming endpoints
        // while a timed simulated stage sequence advances the HUD.
        const sim = { timer: null as number | null };
        const runSimStage = (i: number) => {
          if (i >= BUILD_STAGES.length) return;
          const stage = BUILD_STAGES[i];
          const wait = 350 + Math.round(Math.random() * 400);
          setBuildStage(stage);
          setBuildStages((prev) => [...prev, { stage, elapsed_ms: 0 }]);
          sim.timer = window.setTimeout(() => {
            setBuildStages((prev) =>
              prev.length === 0
                ? prev
                : [...prev.slice(0, -1), { ...prev[prev.length - 1], elapsed_ms: wait }],
            );
            runSimStage(i + 1);
          }, wait);
        };
        setBuildStages([]);
        runSimStage(0);
        try {
          let built: BuildResult;
          let intent: Intent | null;
          let freshChat = false;
          if (currentIntent) {
            const refined = await refine(
              request,
              currentIntent,
              seed,
              controller.signal,
            );
            if (refined.clarifying_question) {
              askClarifying(refined.clarifying_question);
              return;
            }
            intent = refined.intent;
            for (const change of refined.changes) pushTranscript('note', `▸ ${change}`);
            // Reuse the session seed so random choices stay reproducible.
            built = await build(intent, seed, controller.signal);
          } else {
            freshChat = true;
            const interpretation = await interpret(request, controller.signal);
            if (interpretation.clarifying_question) {
              askClarifying(interpretation.clarifying_question);
              return;
            }
            intent = interpretation.intent;
            built = await build(intent, undefined, controller.signal);
          }
          applyBuild(built, intent, request, freshChat);
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          const retryQuestion = extractClarifyingQuestion(message);
          if (retryQuestion) {
            askClarifying(retryQuestion);
          } else {
            setError(message);
            pushTranscript('jarvis', `Build failed: ${message}`);
          }
        } finally {
          if (sim.timer !== null) window.clearTimeout(sim.timer);
        }
      } finally {
        inFlightRef.current = false;
        abortRef.current = null;
        setLoading(false);
        inputRef.current?.focus();
      }
    },
    [applyBuild, askClarifying, clarifying, currentIntent, currentSeed, pushTranscript],
  );
  const runCommand = (value: string) => {
    if (!workflowMode) return submit(value);
    if (readOnly) return;
    if (inputRef.current?.form?.reportValidity() === false) return;
    const request = value.trim() || (wf.inputs.length ? 'use uploads' : canRepeat ? 'repeat plan' : '');
    void wf.submit(request, () => {
      setWorkflowText('');
      resetTransient();
    });
  };
  submitRef.current = runCommand;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (listening) stop();
    runCommand(text);
  };

  // --- History ---------------------------------------------------------------
  // Selecting a history entry reloads that build AND restores its chat context
  // (intent, seed, versions) so a follow-up refinement applies to the right
  // session instead of whatever was on screen.
  const selectHistory = useCallback(
    (jobId: string) => {
      const entry = history.find((h) => h.jobId === jobId);
      if (!entry) return;
      // Rebuild that chat's version list from the log (history is newest-first).
      const chatVersions = history
        .filter((h) => h.chatId === entry.chatId)
        .reverse()
        .map((h) => ({...h.result, snapshot: h.intent}));
      const idx = chatVersions.findIndex((v) => v.job_id === jobId);
      setSelectedJobId(jobId);
      setResult(entry.result);
      setAssumptions(entry.result.assumptions);
      setText(entry.request);
      setChatId(entry.chatId);
      setCurrentIntent(entry.intent);
      setCurrentSeed(entry.seed);
      setVersions(chatVersions);
      setVersionIndex(Math.max(0, idx));
      setError(null);
      setClarifying(null);
    },
    [history],
  );

  const clearHistory = useCallback(() => {
    updateHistory(null);
    // Keep the currently displayed build, just deselect the list.
    setSelectedJobId(null);
  }, [updateHistory]);

  // --- Chat session controls (Task 6) ------------------------------------------
  /** NEW CHAT: drop the session (intent, versions, transcript); keep history. */
  const startNewChat = useCallback(() => {
    if (clarifyingTimer.current !== null) {
      window.clearTimeout(clarifyingTimer.current);
      clarifyingTimer.current = null;
    }
    setCurrentIntent(null);
    setCurrentSeed(null);
    setVersions([]);
    setVersionIndex(0);
    setTranscript([]);
    setChatId(null);
    setResult(null);
    setAssumptions([]);
    setSelectedJobId(null);
    setClarifying(null);
    setError(null);
    inputRef.current?.focus();
  }, []);

  /** Load an earlier version of the current chat (v1…vN chips, Undo). */
  const loadVersion = useCallback(
    (index: number) => {
      if (index < 0 || index >= versions.length) return;
      const version = versions[index];
      setVersionIndex(index);
      setCurrentIntent(version.snapshot);
      setCurrentSeed(version.seed);
      setResult(version);
      setAssumptions(version.assumptions);
      setSelectedJobId(version.job_id);
      setError(null);
      setClarifying(null);
    },
    [versions],
  );

  const undo = useCallback(() => {
    loadVersion(versionIndex - 1);
  }, [loadVersion, versionIndex]);

  // --- Top-right actions ------------------------------------------------------
  const handleDownload = () => {
    if (!result) return;
    try {
      // The displayed POSCAR is authoritative even if the server cache expired.
      const blob = new Blob([result.poscar], {type: 'text/plain;charset=utf-8'});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `POSCAR_${result.formula}_${result.job_id}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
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
      abortRef.current?.abort();
    },
    [],
  );

  // --- Derived ------------------------------------------------------------------
  const ringScale = 1 + Math.max(0, Math.min(1, level)) * 0.9;
  const failure = workflowMode && wf.run?.status === 'failed'
    ? <WorkflowFailure run={wf.run} edit={restoreSavedRequest} /> : null;
  const status = workflowMode
    ? wf.reconnecting ? 'Reconnecting' : wf.missing ? 'Unavailable' : wf.archived ? 'Saved' : wf.sendingLabel || wf.run?.status || 'Idle'
    : loading
    ? buildStage
      ? `BUILDING · ${stageLabel(buildStage).toUpperCase()}`
      : 'BUILDING…'
    : result
      ? `JOB ${result.job_id}`
      : 'IDLE';

  return (
    <div className="relative flex min-h-screen flex-col bg-neutral-950 text-neutral-100 lg:h-screen lg:overflow-hidden">
      {/* Animated HUD grid background */}
      <div aria-hidden="true" className="hud-grid pointer-events-none fixed inset-0 z-0" />

      {/* ------------------------------------------------------------------ */}
      {/* Header                                                              */}
      {/* ------------------------------------------------------------------ */}
      <header className="relative z-10 flex flex-wrap items-center justify-between gap-2 border-b border-neutral-800 bg-neutral-950/70 px-4 py-3 backdrop-blur lg:px-6">
        <h1 className="font-mono text-lg font-bold tracking-[0.2em] text-cyan-400 drop-shadow-[0_0_10px_rgba(34,211,238,0.5)]">
          POSCAR<span className="text-neutral-500">·</span>JARVIS
        </h1>
        <nav aria-label="Workspace" className="order-3 flex w-full rounded-md border border-neutral-800 bg-neutral-900/60 p-0.5 sm:order-none sm:w-auto">
          {['Builder','Workflow'].map((label, index) => (
            <button key={label} type="button" aria-pressed={workflowMode === (index === 1)}
              disabled={loading || listening || !!wf.sendingLabel}
              onClick={() => { resetTransient(); setWorkflowMode(index === 1); }}
              className={`flex-1 rounded px-4 py-1.5 font-mono text-xs transition-colors disabled:opacity-60 ${workflowMode === (index === 1)
                ? 'bg-cyan-400/10 text-cyan-200 ring-1 ring-cyan-400/40' : 'text-neutral-400 hover:text-white'}`}>
              {label}
            </button>
          ))}
        </nav>
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={() => workflowMode ? openWorkflow('') : startNewChat()}
            disabled={workflowMode ? !wf.id || (wf.pending && !readOnly) : !chatId && versions.length === 0 && transcript.length === 0}
            title={workflowMode ? 'Start a fresh workflow' : 'Start a new chat — keeps the build history'}
            className="flex shrink-0 items-center gap-1.5 rounded border border-cyan-400/60 bg-cyan-400/10 px-3 py-1.5 font-mono text-[11px] font-semibold uppercase tracking-[0.2em] text-cyan-200 shadow-[0_0_14px_rgba(34,211,238,0.18)] transition-colors hover:bg-cyan-400/20 disabled:cursor-not-allowed disabled:border-neutral-700 disabled:bg-neutral-900/60 disabled:text-neutral-500 disabled:shadow-none"
          >
            <NewChatIcon className="h-3.5 w-3.5" />
            {workflowMode ? 'NEW RUN' : 'NEW CHAT'}
          </button>
          <p
            className="hidden max-w-80 items-center gap-2 truncate font-mono text-[11px] uppercase tracking-[0.15em] text-neutral-400 xl:flex"
            title={status}
            aria-live="polite"
          >
            <span
              aria-hidden="true"
              className={`h-2 w-2 shrink-0 rounded-full ${
                loading || (workflowMode && !readOnly && wf.locked)
                  ? 'animate-pulse bg-amber-400 shadow-[0_0_8px_rgba(251,191,36,0.8)]'
                  : result
                    ? 'bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,0.8)]'
                    : 'bg-neutral-600'
              }`}
            />
            <span className="truncate">{status}</span>
          </p>
        </div>
      </header>

      {/* ------------------------------------------------------------------ */}
      {/* Three-column body                                                   */}
      {/* ------------------------------------------------------------------ */}
      <div className="relative z-10 flex min-h-0 flex-1 flex-col lg:flex-row">
        {/* Left: session history (stacks below the viewer on narrow screens) */}
        {workflowMode ? (
          <WorkflowSidebar key={wf.id} w={wf} baseFormula={currentIntent ? single?.formula : undefined} open={openWorkflow} />
        ) : (
        <div className="order-2 h-44 shrink-0 border-b border-neutral-800 lg:order-1 lg:h-auto lg:w-64 lg:min-h-0 lg:border-b-0 lg:border-r">
          <HistoryPanel
            entries={history}
            storage={historyStatus}
            selectedJobId={selectedJobId}
            onSelect={selectHistory}
            onClear={clearHistory}
          />
        </div>
        )}

        {/* Center: viewer + banners + command bar */}
        <main className="order-1 flex min-w-0 flex-1 flex-col lg:order-2">
          <div className={`relative shrink-0 lg:h-auto lg:min-h-0 lg:flex-1 ${workflowMode && !wf.id ? 'min-h-[35vh] lg:min-h-0' : 'h-[55vh]'}`}>
            {workflowMode && !wf.id ? <WorkflowStart w={wf} fill={request => {
              setWorkflowText(request);
              focusCommand();
            }}/> : <>
            {hideViewer && failure && (
              <div className="absolute inset-0 flex items-center justify-center overflow-y-auto p-4">
                <div className="my-auto w-full max-w-lg">{failure}</div>
              </div>
            )}
            {hideViewer && !failure && (
              <div className="absolute inset-0 flex items-center justify-center px-6">
                <div className="max-w-md space-y-3 text-center">
                  <div className="font-mono text-xs uppercase tracking-widest text-cyan-300">
                    {wf.missing ? 'Run unavailable' : wf.current?.formula ?? wf.run?.stage ??
                      (wf.connection ? 'Connection lost' : 'Loading workflow…')}
                  </div>
                  <p className="max-h-48 overflow-auto whitespace-pre-wrap break-words text-sm leading-relaxed text-neutral-300">
                    {wf.missing ? 'Only the run ID remains. Check Gaudi Studio for an existing job before starting again.'
                      : wf.previewError || wf.connection || wf.run?.question ||
                        (wf.archived && !wf.current ? 'This saved run has no structure preview.'
                        : wf.current ? 'Loading structure…' : wf.running || wf.pending
                        ? 'Previews appear as soon as the first case passes validation.'
                        : 'Check the run notes and revise the request below.')}
                  </p>
                  {wf.missing && (
                    <button type="button" className="rounded border border-neutral-700 px-3 py-2 text-xs text-neutral-300 hover:border-cyan-400"
                      onClick={() => { resetTransient(); setWorkflowText(''); wf.forget(); }}>
                      Forget this run
                    </button>
                  )}
                </div>
              </div>
            )}
            <Viewer3D
              className={hideViewer ? 'invisible' : ''}
              cif={result?.cif ?? null}
              formula={result?.formula ?? null}
              loading={loading}
              loadingStages={buildStages}
              onCancel={cancelBuild}
            />

            {/* Top-right floating actions */}
            <div className={`absolute right-3 top-12 z-10 ${hideViewer ? 'hidden' : 'flex'} flex-col items-end gap-2 sm:top-3 lg:top-12 xl:top-3`}>
              <button
                type="button"
                onClick={handleDownload}
                disabled={!result}
                className="flex items-center gap-2 rounded border border-cyan-400/60 bg-cyan-400/10 px-4 py-2 font-mono text-xs font-semibold uppercase tracking-widest text-cyan-200 shadow-[0_0_20px_rgba(34,211,238,0.18)] transition-colors hover:bg-cyan-400/20 disabled:cursor-not-allowed disabled:border-neutral-700 disabled:bg-neutral-900/60 disabled:text-neutral-500 disabled:shadow-none"
              >
                <DownloadIcon className="h-4 w-4" />
                Download POSCAR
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
            </>}
          </div>

          {/* If a build survived the failure, keep its 3D preview interactive. */}
          {!hideViewer && failure}
          {workflowMode && <WorkflowBar w={wf} fill={choice => { setWorkflowText(choice); focusCommand(); }}/>}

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

          {/* Session strip: version chips + undo (Task 6) */}
          {!workflowMode && versions.length > 0 && (
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 border-t border-neutral-800 bg-neutral-950/60 px-4 py-2">
              <span
                aria-hidden="true"
                className="font-mono text-[10px] uppercase tracking-[0.25em] text-neutral-600"
              >
                Versions
              </span>
              <div
                role="group"
                aria-label="Build versions in this chat"
                className="flex flex-wrap items-center gap-1.5"
              >
                {versions.map((version, i) => {
                  const active = i === versionIndex;
                  return (
                    <button
                      key={version.job_id}
                      type="button"
                      onClick={() => loadVersion(i)}
                      aria-current={active ? 'true' : undefined}
                      aria-label={`Load version ${i + 1} of ${versions.length}`}
                      title={version.formula}
                      className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] transition-colors ${
                        active
                          ? 'border-cyan-400/60 bg-cyan-400/10 text-cyan-300 shadow-[0_0_10px_rgba(34,211,238,0.2)]'
                          : 'border-neutral-700 bg-neutral-900/50 text-neutral-500 hover:border-neutral-500 hover:text-neutral-300'
                      }`}
                    >
                      v{i + 1}
                    </button>
                  );
                })}
              </div>
              <button
                type="button"
                onClick={undo}
                disabled={versionIndex === 0}
                className="flex items-center gap-1 rounded border border-neutral-700 bg-neutral-900/50 px-2.5 py-0.5 font-mono text-[11px] uppercase tracking-widest text-neutral-400 transition-colors hover:border-neutral-500 hover:text-neutral-200 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <UndoIcon className="h-3 w-3" />
                Undo
              </button>
            </div>
          )}

          {/* Chat transcript: the last few user/JARVIS exchanges */}
          {!workflowMode && transcript.length > 0 && (
            <div
              role="log"
              aria-label="Chat transcript"
              className="max-h-24 space-y-0.5 overflow-y-auto border-t border-neutral-800 bg-neutral-950/60 px-4 py-2 font-mono text-[11px] leading-relaxed"
            >
              {transcript.slice(-TRANSCRIPT_WINDOW).map((line, i) => {
                const absoluteIndex = Math.max(0, transcript.length - TRANSCRIPT_WINDOW) + i;
                return (
                  <p
                    key={absoluteIndex}
                    className="whitespace-pre-wrap break-words"
                  >
                    {line.role === 'user' && (
                      <>
                        <span className="text-neutral-500">you ❯ </span>
                        <span className="text-neutral-300">{line.text}</span>
                      </>
                    )}
                    {line.role === 'jarvis' && (
                      <>
                        <span className="text-cyan-400/80">jarvis ❯ </span>
                        <span className="text-cyan-200/80">{line.text}</span>
                      </>
                    )}
                    {line.role === 'note' && <span className="text-neutral-500">{line.text}</span>}
                  </p>
                );
              })}
              <div ref={transcriptEndRef} />
            </div>
          )}

          {/* Command bar */}
          <div className="border-t border-neutral-800 bg-neutral-950/80 px-4 py-3 backdrop-blur">
            {!workflowMode && !single && !loading && !listening && !clarifying && (
              <div className="mb-2 flex flex-wrap items-center gap-2">
                <span className="font-mono text-[11px] uppercase tracking-widest text-neutral-400">Try</span>
                <StackExample fill={request => { setText(request); focusCommand(); }}/>
              </div>
            )}
            <form id="command-bar" onSubmit={handleSubmit} className="flex flex-wrap items-center gap-2 xl:gap-3">
              <span
                aria-hidden="true"
                className="hidden shrink-0 font-mono text-sm text-cyan-500/80 md:block lg:hidden xl:block"
              >
                jarvis&nbsp;❯
              </span>
              <input
                ref={inputRef}
                type="text"
                value={readOnly ? wf.run?.text ?? '' : listening ? interim || text : text}
                onChange={(e) => (workflowMode ? setWorkflowText : setText)(e.target.value)}
                readOnly={listening || readOnly}
                placeholder={
                  readOnly ? 'Run unavailable' : listening
                    ? 'Listening…'
                    : workflowMode
                      ? wf.inputs.length ? 'Run uploads or describe changes…'
                      : canRepeat ? 'Describe changes or rerun the same plan…'
                      : wf.run ? 'Refine the batch or answer a question…'
                      : 'Describe a batch of materials…'
                    : currentIntent?.schema_version === 2
                      ? 'Refine the stack, e.g. “increase the vacuum to 25 Å”'
                    : currentIntent
                      ? 'refine it — e.g. "make it 4x4x1" or "add a sulfur vacancy"'
                      : 'e.g. a 3×3×1 supercell of anatase TiO2 with one oxygen vacancy'
                }
                aria-label={workflowMode ? 'Workflow request' : 'Structure request'}
                autoFocus
                className={`min-w-0 basis-full rounded-full border bg-neutral-900/60 sm:flex-1 lg:basis-full xl:basis-auto px-4 py-2.5 font-mono text-sm outline-none transition-colors placeholder:text-neutral-600 ${
                  listening
                    ? 'border-cyan-400/70 text-cyan-200 shadow-[0_0_14px_rgba(34,211,238,0.25)]'
                    : 'border-neutral-700 text-neutral-100 focus:border-cyan-400/70 focus:shadow-[0_0_14px_rgba(34,211,238,0.15)]'
                }`}
              />
              {readOnly ? (
                wf.archived && !wf.missing && (
                  <button key="restore-request" type="button" onClick={e => { e.preventDefault(); restoreSavedRequest(); }}
                    className="shrink-0 rounded-full border border-cyan-400/60 bg-cyan-400/10 px-4 py-2.5 font-mono text-xs font-semibold uppercase tracking-widest text-cyan-200 hover:bg-cyan-400/20">
                    Use request
                  </button>
                )
              ) : workflowMode && wf.running ? (
                <button type="button" disabled={wf.pending} onClick={() => void wf.cancel()}
                  className="rounded-full border border-amber-400/60 bg-amber-400/10 px-4 py-2.5 font-mono text-xs uppercase text-amber-200">
                  Cancel
                </button>
              ) : loading ? (
                <button
                  type="button"
                  onClick={cancelBuild}
                  aria-label="Cancel the in-flight build"
                  title="Abort the current request"
                  className="shrink-0 rounded-full border border-amber-400/60 bg-amber-400/10 px-4 py-2.5 font-mono text-xs font-semibold uppercase tracking-widest text-amber-300 transition-colors hover:bg-amber-400/20"
                >
                  Cancel
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={workflowMode ? !wf.config || wf.locked || !!wf.connection ||
                    (!text.trim() && !wf.inputs.length && !canRepeat) : !text.trim()}
                  className="shrink-0 rounded-full border border-cyan-400/60 bg-cyan-400/10 px-4 py-2.5 font-mono text-xs font-semibold uppercase tracking-widest text-cyan-200 transition-colors hover:bg-cyan-400/20 disabled:cursor-not-allowed disabled:border-neutral-700 disabled:bg-neutral-900/60 disabled:text-neutral-500"
                >
                  {!workflowMode ? 'Build' : wf.pending ? 'Wait' :
                    canRepeat && !text.trim() ? 'Rerun' : wf.run ? 'Revise' : 'Run'}
                </button>
              )}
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
              <VoiceSettings
                supported={speechSupported}
                voices={speechVoices}
                voiceURI={voiceURI}
                onVoiceChange={selectVoice}
                rate={speechRate}
                onRateChange={setSpeechRate}
                pitch={speechPitch}
                onPitchChange={setSpeechPitch}
                onTest={() => speak('Voice check. Structure ready.')}
              />
              {supported && !readOnly && (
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
              {readOnly ? (
                wf.missing ? 'Choose another run or start a new one.' :
                  'Use request opens a draft with the same prompt and seed. Gaudi stays off. Reattach any input files.'
              ) : supported ? (
                <>
                  hold <span className="text-neutral-400">SPACE</span> or click the mic — it
                  submits after 1.2 s of silence · press{' '}
                  <span className="text-neutral-400">ENTER</span> to {workflowMode ? 'run' : 'build'}
                </>
              ) : (
                <>voice input unavailable in this browser — type commands and press ENTER</>
              )}
            </p>
          </div>
        </main>

        {/* Right: analysis readout (stacks at the bottom on narrow screens) */}
        {workflowMode ? <div className="order-3 lg:flex lg:min-h-0 lg:shrink-0">
          <WorkflowInspector key={wf.id} w={wf} />
        </div> : (
        <div className="order-3 h-80 shrink-0 border-t border-neutral-800 lg:h-auto lg:w-80 lg:min-h-0 lg:border-t-0 lg:border-l">
          <AnalysisPanel
            result={result ? { ...result, assumptions } : null}
            loading={loading}
            onAssumptionsChange={setAssumptions}
          />
        </div>
        )}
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
