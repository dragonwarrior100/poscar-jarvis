import { useCallback, useEffect, useRef, useState } from 'react';

/**
 * useVoice — Web Speech API input hook (AGENTS.md §9).
 *
 * Push-to-talk speech recognition with a live audio-level meter.
 * - Feature-detects SpeechRecognition / webkitSpeechRecognition.
 * - Hold Space (window keydown/keyup) or use start/stop/toggle.
 * - While listening, getUserMedia + AnalyserNode feed `level` (0..1) at ~60fps.
 * - Interim transcript streams into `interim`; final chunks accumulate internally.
 * - 1.2s of silence auto-submits the accumulated transcript via `onFinal`.
 * - Recognition end also submits whatever accumulated (guarded against doubles).
 *
 * speechSynthesis (output) is intentionally NOT handled here.
 */

// ---------------------------------------------------------------------------
// Global Web Speech API declarations (not yet in TypeScript's DOM lib).
// ---------------------------------------------------------------------------

interface SpeechRecognitionAlternative {
  readonly transcript: string;
  readonly confidence: number;
}

interface SpeechRecognitionResult {
  readonly isFinal: boolean;
  readonly length: number;
  item(index: number): SpeechRecognitionAlternative;
  [index: number]: SpeechRecognitionAlternative;
}

interface SpeechRecognitionResultList {
  readonly length: number;
  item(index: number): SpeechRecognitionResult;
  [index: number]: SpeechRecognitionResult;
}

interface SpeechRecognitionEvent extends Event {
  readonly resultIndex: number;
  readonly results: SpeechRecognitionResultList;
}

interface SpeechRecognitionErrorEvent extends Event {
  readonly error: string;
  readonly message: string;
}

type SpeechRecognitionHandler<K extends keyof SpeechRecognitionEventMap> =
  (this: SpeechRecognition, ev: SpeechRecognitionEventMap[K]) => void;

interface SpeechRecognitionEventMap {
  audiostart: Event;
  audioend: Event;
  start: Event;
  end: Event;
  error: SpeechRecognitionErrorEvent;
  result: SpeechRecognitionEvent;
  nomatch: SpeechRecognitionEvent;
  soundstart: Event;
  soundend: Event;
  speechstart: Event;
  speechend: Event;
}

interface SpeechRecognition extends EventTarget {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  onaudiostart: SpeechRecognitionHandler<'audiostart'> | null;
  onaudioend: SpeechRecognitionHandler<'audioend'> | null;
  onstart: SpeechRecognitionHandler<'start'> | null;
  onend: SpeechRecognitionHandler<'end'> | null;
  onerror: SpeechRecognitionHandler<'error'> | null;
  onresult: SpeechRecognitionHandler<'result'> | null;
  onnomatch: SpeechRecognitionHandler<'nomatch'> | null;
  onsoundstart: SpeechRecognitionHandler<'soundstart'> | null;
  onsoundend: SpeechRecognitionHandler<'soundend'> | null;
  onspeechstart: SpeechRecognitionHandler<'speechstart'> | null;
  onspeechend: SpeechRecognitionHandler<'speechend'> | null;
  start(): void;
  stop(): void;
  abort(): void;
}

type SpeechRecognitionConstructor = new () => SpeechRecognition;

declare global {
  interface Window {
    SpeechRecognition?: SpeechRecognitionConstructor;
    webkitSpeechRecognition?: SpeechRecognitionConstructor;
  }
}

// ---------------------------------------------------------------------------
// Hook
// ---------------------------------------------------------------------------

/** Auto-submit after this much silence (ms), reset on every result event. */
const SILENCE_MS = 1200;

export interface UseVoiceOptions {
  /** Called once per utterance with the accumulated final transcript. */
  onFinal: (text: string) => void;
}

export interface UseVoiceResult {
  /** False when SpeechRecognition is unavailable (e.g. Firefox); hide the mic then. */
  supported: boolean;
  /** True while recognition is running. */
  listening: boolean;
  /** Live partial transcript of the phrase currently being spoken. */
  interim: string;
  /** Microphone audio level 0..1, updated ~60fps while listening. */
  level: number;
  /** Begin listening (no-op when unsupported or already listening). */
  start: () => void;
  /** Stop listening; accumulated transcript is submitted via onFinal. */
  stop: () => void;
  /** Toggle start/stop. */
  toggle: () => void;
}

function getRecognitionCtor(): SpeechRecognitionConstructor | undefined {
  if (typeof window === 'undefined') return undefined;
  return window.SpeechRecognition ?? window.webkitSpeechRecognition;
}

function isEditableTarget(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLElement &&
    (target.tagName === 'INPUT' ||
      target.tagName === 'TEXTAREA' ||
      target.isContentEditable)
  );
}

export function useVoice({ onFinal }: UseVoiceOptions): UseVoiceResult {
  const [supported] = useState<boolean>(() => getRecognitionCtor() !== undefined);
  const [listening, setListening] = useState(false);
  const [interim, setInterim] = useState('');
  const [level, setLevel] = useState(0);

  // Latest onFinal without re-wiring the recognition handlers on every render.
  const onFinalRef = useRef(onFinal);
  useEffect(() => {
    onFinalRef.current = onFinal;
  }, [onFinal]);

  const recognitionRef = useRef<SpeechRecognition | null>(null);
  const listeningRef = useRef(false);
  const accumulatedRef = useRef('');
  const finalizedRef = useRef(true); // nothing in flight until start()

  // Audio metering state.
  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const bufRef = useRef<Uint8Array | null>(null);
  const rafRef = useRef<number | null>(null);

  // Silence auto-submit timer.
  const timerRef = useRef<number | null>(null);

  const clearSilenceTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  /** Stop the mic meter (tracks, AudioContext, rAF loop). Idempotent. */
  const closeMic = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    analyserRef.current = null;
    bufRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    const ctx = audioCtxRef.current;
    audioCtxRef.current = null;
    if (ctx && ctx.state !== 'closed') {
      void ctx.close().catch(() => {
        /* already closed */
      });
    }
    setLevel(0);
  }, []);

  /**
   * End the listening session: stop recognition (handlers kept so onend can
   * finalize any accumulated transcript) and close the mic. Idempotent.
   */
  const stopSession = useCallback(() => {
    clearSilenceTimer();
    const rec = recognitionRef.current;
    if (rec) {
      try {
        rec.stop();
      } catch {
        // Already stopped — onend (or our own cleanup) has handled it.
      }
    }
    listeningRef.current = false;
    setListening(false);
    closeMic();
  }, [clearSilenceTimer, closeMic]);

  /** Emit the accumulated transcript exactly once, then end the session. */
  const finalize = useCallback(() => {
    clearSilenceTimer();
    if (finalizedRef.current) return;
    finalizedRef.current = true;
    setInterim('');
    const text = accumulatedRef.current.trim();
    if (text) onFinalRef.current(text);
    if (listeningRef.current) stopSession(); // silence-timer path; onend path is already down
  }, [clearSilenceTimer, stopSession]);

  const resetSilenceTimer = useCallback(() => {
    clearSilenceTimer();
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      finalize(); // 1.2s of silence: submit and stop
    }, SILENCE_MS);
  }, [clearSilenceTimer, finalize]);

  const handleResult = useCallback(
    (event: SpeechRecognitionEvent) => {
      let interimText = '';
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const result = event.results[i];
        const text = result[0]?.transcript ?? '';
        if (result.isFinal) {
          accumulatedRef.current = (accumulatedRef.current + ' ' + text).trim();
        } else {
          interimText += text;
        }
      }
      setInterim(interimText);
      resetSilenceTimer(); // every result pushes the silence deadline out
    },
    [resetSilenceTimer],
  );

  const handleEnd = useCallback(() => {
    listeningRef.current = false;
    setListening(false);
    closeMic();
    finalize(); // no-op when the silence timer already finalized
  }, [closeMic, finalize]);

  const handleError = useCallback((event: SpeechRecognitionErrorEvent) => {
    // 'no-speech', 'aborted' etc. are routine; onend still fires and finalizes.
    if (event.error !== 'no-speech' && event.error !== 'aborted') {
      console.warn(`useVoice: recognition error "${event.error}"`, event.message);
    }
  }, []);

  /** Open the mic for level metering. Best-effort: recognition works without it. */
  const openMic = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      // Stopped between the await and here (fast click/Space tap).
      if (!listeningRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      streamRef.current = stream;
      const ctx = new AudioContext();
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      source.connect(analyser);
      analyserRef.current = analyser;
      bufRef.current = new Uint8Array(analyser.fftSize);

      const tick = () => {
        rafRef.current = requestAnimationFrame(tick);
        const a = analyserRef.current;
        const buf = bufRef.current;
        if (!a || !buf) return;
        a.getByteTimeDomainData(buf);
        let sum = 0;
        for (let i = 0; i < buf.length; i++) {
          const v = (buf[i] - 128) / 128;
          sum += v * v;
        }
        const rms = Math.sqrt(sum / buf.length);
        setLevel(Math.min(1, rms * 3));
      };
      rafRef.current = requestAnimationFrame(tick);
    } catch (err) {
      console.warn('useVoice: audio level meter unavailable', err);
    }
  }, []);

  const start = useCallback(() => {
    const Ctor = getRecognitionCtor();
    if (!Ctor || listeningRef.current) return;
    const rec = new Ctor();
    rec.lang = 'en-US';
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 1;
    rec.onresult = handleResult;
    rec.onerror = handleError;
    rec.onend = handleEnd;
    recognitionRef.current = rec;
    accumulatedRef.current = '';
    finalizedRef.current = false;
    setInterim('');
    setLevel(0);
    try {
      rec.start();
    } catch (err) {
      // e.g. start() racing a previous instance; fail loudly but stay usable.
      console.warn('useVoice: SpeechRecognition.start() failed', err);
      recognitionRef.current = null;
      finalizedRef.current = true;
      return;
    }
    listeningRef.current = true;
    setListening(true);
    void openMic();
  }, [handleEnd, handleError, handleResult, openMic]);

  const stop = useCallback(() => {
    // Handlers stay attached: onend fires handleEnd -> finalize -> onFinal.
    stopSession();
  }, [stopSession]);

  const toggle = useCallback(() => {
    if (listeningRef.current) stop();
    else start();
  }, [start, stop]);

  // Push-to-talk: hold Space to listen, release to stop.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== 'Space' || e.repeat) return;
      if (isEditableTarget(e.target)) return; // let the text input keep spaces
      e.preventDefault();
      start();
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code !== 'Space') return;
      if (isEditableTarget(e.target)) return;
      stop();
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [start, stop]);

  // Full teardown on unmount.
  useEffect(
    () => () => {
      clearSilenceTimer();
      const rec = recognitionRef.current;
      recognitionRef.current = null;
      if (rec) {
        rec.onresult = null;
        rec.onerror = null;
        rec.onend = null;
        try {
          rec.abort();
        } catch {
          // already dead
        }
      }
      closeMic();
      listeningRef.current = false;
    },
    [clearSilenceTimer, closeMic],
  );

  return { supported, listening, interim, level, start, stop, toggle };
}

export default useVoice;
