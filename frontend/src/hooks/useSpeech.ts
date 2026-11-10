import { useCallback, useEffect, useRef, useState } from 'react';

/**
 * useSpeech — speechSynthesis output hook (AGENTS.md §9, Task 9).
 *
 * Owns everything about spoken replies:
 * - Loads the voice list, handling the async `voiceschanged` event plus a
 *   fallback poll (some engines never fire the event).
 * - Picks a default voice by priority: "Microsoft Ryan Online (Natural)" en-GB,
 *   "Microsoft Thomas Online (Natural)", "Google UK English Male", "Daniel"
 *   en-GB, any en-GB male, any en voice.
 * - Persists the selected voice, rate and pitch in localStorage under
 *   `poscar-jarvis:voice`, `poscar-jarvis:rate`, `poscar-jarvis:pitch`.
 * - `speak()` applies the selected voice, rate and pitch to every utterance.
 *
 * The mute toggle stays in App (key `poscar-jarvis:mute`); pass the current
 * flag in as `muted` and `speak()` becomes a no-op while muted.
 */

const VOICE_KEY = 'poscar-jarvis:voice';
const RATE_KEY = 'poscar-jarvis:rate';
const PITCH_KEY = 'poscar-jarvis:pitch';

export const DEFAULT_RATE = 0.97;
export const DEFAULT_PITCH = 0.9;
export const RATE_MIN = 0.5;
export const RATE_MAX = 2;
export const PITCH_MIN = 0;
export const PITCH_MAX = 2;

/** Names commonly used for male English voices (best-effort heuristic). */
const MALE_NAME_HINTS = [
  'ryan',
  'thomas',
  'daniel',
  'george',
  'oliver',
  'rupert',
  'guy',
  'arthur',
  'brian',
  'matthew',
  'william',
  'james',
  'david',
  'mark',
  'paul',
  'richard',
  'fred',
  'alex',
  'liam',
  'noah',
  'male',
];

/** Names commonly used for female English voices — vetoed before male hints. */
const FEMALE_NAME_HINTS = [
  'hazel',
  'susan',
  'sarah',
  'kate',
  'amy',
  'emma',
  'libby',
  'sonia',
  'maisie',
  'olivia',
  'female',
  'zira',
  'samantha',
  'victoria',
  'karen',
  'moira',
  'tessa',
  'fiona',
  'serena',
  'allison',
  'ava',
  'joanna',
  'kendra',
  'kimberly',
  'salli',
  'nicole',
  'aria',
  'michelle',
  'jenny',
  'nancy',
  'eva',
  'linda',
  'heather',
];

function isMaleVoiceName(name: string): boolean {
  const n = name.toLowerCase();
  if (FEMALE_NAME_HINTS.some((h) => n.includes(h))) return false;
  return MALE_NAME_HINTS.some((h) => n.includes(h));
}

function langOf(voice: SpeechSynthesisVoice): string {
  return (voice.lang ?? '').toLowerCase().replace('_', '-');
}

/**
 * Default voice priority (Task 9):
 * Microsoft Ryan Online (Natural) en-GB → Microsoft Thomas Online (Natural) →
 * Google UK English Male → Daniel en-GB → any en-GB male → any en voice.
 */
export function pickDefaultVoice(voices: SpeechSynthesisVoice[]): SpeechSynthesisVoice | null {
  if (voices.length === 0) return null;
  const enGB = voices.filter((v) => langOf(v).startsWith('en-gb'));
  const byName = (pool: SpeechSynthesisVoice[], needle: string) =>
    pool.find((v) => v.name.toLowerCase().includes(needle));
  return (
    byName(enGB, 'microsoft ryan online (natural)') ??
    byName(voices, 'microsoft ryan online (natural)') ??
    byName(enGB, 'microsoft thomas online (natural)') ??
    byName(voices, 'microsoft thomas online (natural)') ??
    byName(voices, 'google uk english male') ??
    byName(enGB, 'daniel') ??
    enGB.find((v) => isMaleVoiceName(v.name)) ??
    voices.find((v) => langOf(v).startsWith('en')) ??
    voices[0] ??
    null
  );
}

// --- localStorage helpers (private mode etc. just won't persist) ------------

function readStoredString(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function readStoredNumber(key: string, fallback: number, min: number, max: number): number {
  try {
    const raw = window.localStorage.getItem(key);
    if (raw === null) return fallback;
    const n = Number(raw);
    if (!Number.isFinite(n)) return fallback;
    return Math.min(max, Math.max(min, n));
  } catch {
    return fallback;
  }
}

function storeString(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    /* ignore */
  }
}

function removeStored(key: string): void {
  try {
    window.localStorage.removeItem(key);
  } catch {
    /* ignore */
  }
}

// --- Hook -------------------------------------------------------------------

export interface UseSpeechOptions {
  /** True while voice replies are muted; `speak` becomes a no-op. */
  muted: boolean;
}

export interface UseSpeechResult {
  /** False when speechSynthesis is unavailable; hide the voice picker then. */
  supported: boolean;
  /** Currently known voices (populated asynchronously). */
  voices: SpeechSynthesisVoice[];
  /** voiceURI of the selected voice; null until a default could be picked. */
  voiceURI: string | null;
  /** Select a voice explicitly (persisted). null clears back to the default. */
  selectVoice: (uri: string | null) => void;
  /** Speech rate (persisted, clamped to RATE_MIN..RATE_MAX). */
  rate: number;
  setRate: (rate: number) => void;
  /** Speech pitch (persisted, clamped to PITCH_MIN..PITCH_MAX). */
  pitch: number;
  setPitch: (pitch: number) => void;
  /** Speak a message with the selected voice, rate and pitch. */
  speak: (message: string) => void;
  /** Stop and clear any speech in flight. */
  cancel: () => void;
}

export function useSpeech({ muted }: UseSpeechOptions): UseSpeechResult {
  const supported =
    typeof window !== 'undefined' && 'speechSynthesis' in window;

  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>(() =>
    supported ? window.speechSynthesis.getVoices() : [],
  );
  // Start from the stored preference (may not resolve until voices load).
  const [voiceURI, setVoiceURI] = useState<string | null>(() => readStoredString(VOICE_KEY));
  const [rate, setRateState] = useState(() =>
    readStoredNumber(RATE_KEY, DEFAULT_RATE, RATE_MIN, RATE_MAX),
  );
  const [pitch, setPitchState] = useState(() =>
    readStoredNumber(PITCH_KEY, DEFAULT_PITCH, PITCH_MIN, PITCH_MAX),
  );

  // Latest settings in refs so `speak` stays stable — it sits in the dep array
  // of App's submit pipeline.
  const voicesRef = useRef(voices);
  const voiceURIRef = useRef(voiceURI);
  const rateRef = useRef(rate);
  const pitchRef = useRef(pitch);
  const mutedRef = useRef(muted);
  useEffect(() => {
    voicesRef.current = voices;
  }, [voices]);
  useEffect(() => {
    voiceURIRef.current = voiceURI;
  }, [voiceURI]);
  useEffect(() => {
    rateRef.current = rate;
  }, [rate]);
  useEffect(() => {
    pitchRef.current = pitch;
  }, [pitch]);
  useEffect(() => {
    mutedRef.current = muted;
  }, [muted]);

  // --- Voice list: voiceschanged + fallback poll -----------------------------
  useEffect(() => {
    if (!supported) return;
    const synth = window.speechSynthesis;
    let poll: number | null = null;
    let pollStop: number | null = null;

    /** Returns true once the engine reports at least one voice. */
    const update = (): boolean => {
      const list = synth.getVoices();
      if (list.length > 0) {
        // Avoid re-render churn: keep the previous array when unchanged.
        setVoices((prev) => (prev.length === list.length ? prev : list));
        return true;
      }
      return false;
    };

    if (typeof synth.addEventListener === 'function') {
      synth.addEventListener('voiceschanged', update);
    }
    if (!update()) {
      // Some engines never fire voiceschanged (older Android); poll briefly.
      poll = window.setInterval(() => {
        if (update() && poll !== null) {
          window.clearInterval(poll);
          poll = null;
          if (pollStop !== null) {
            window.clearTimeout(pollStop);
            pollStop = null;
          }
        }
      }, 250);
      pollStop = window.setTimeout(() => {
        if (poll !== null) window.clearInterval(poll);
        poll = null;
      }, 20000);
    }

    return () => {
      if (typeof synth.removeEventListener === 'function') {
        synth.removeEventListener('voiceschanged', update);
      }
      if (poll !== null) window.clearInterval(poll);
      if (pollStop !== null) window.clearTimeout(pollStop);
    };
  }, [supported]);

  // --- Default voice resolution -----------------------------------------------
  // Once voices arrive: keep the (stored) selection if it resolves, otherwise
  // fall back to the priority default. Auto-picked defaults are NOT persisted,
  // so a better voice appearing later still wins until the user chooses.
  useEffect(() => {
    if (voices.length === 0) return;
    if (voiceURI && voices.some((v) => v.voiceURI === voiceURI)) return;
    const fallback = pickDefaultVoice(voices);
    setVoiceURI(fallback ? fallback.voiceURI : null);
  }, [voices, voiceURI]);

  // --- Persisted setters --------------------------------------------------------

  const selectVoice = useCallback((uri: string | null) => {
    setVoiceURI(uri);
    if (uri === null) removeStored(VOICE_KEY);
    else storeString(VOICE_KEY, uri);
  }, []);

  const setRate = useCallback((value: number) => {
    const clamped = Math.min(RATE_MAX, Math.max(RATE_MIN, value));
    setRateState(clamped);
    storeString(RATE_KEY, String(clamped));
  }, []);

  const setPitch = useCallback((value: number) => {
    const clamped = Math.min(PITCH_MAX, Math.max(PITCH_MIN, value));
    setPitchState(clamped);
    storeString(PITCH_KEY, String(clamped));
  }, []);

  // --- Speak ---------------------------------------------------------------------

  const speak = useCallback((message: string) => {
    if (!message || mutedRef.current) return;
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    const synth = window.speechSynthesis;
    synth.cancel();
    const utterance = new SpeechSynthesisUtterance(message);
    const voice =
      voicesRef.current.find((v) => v.voiceURI === voiceURIRef.current) ??
      pickDefaultVoice(voicesRef.current);
    if (voice) {
      utterance.voice = voice;
      utterance.lang = voice.lang;
    } else {
      utterance.lang = 'en-GB';
    }
    utterance.rate = rateRef.current;
    utterance.pitch = pitchRef.current;
    synth.speak(utterance);
  }, []);

  const cancel = useCallback(() => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
  }, []);

  // Stop any speech in flight when the app unmounts.
  useEffect(() => {
    if (!supported) return;
    return () => {
      window.speechSynthesis.cancel();
    };
  }, [supported]);

  return {
    supported,
    voices,
    voiceURI,
    selectVoice,
    rate,
    setRate,
    pitch,
    setPitch,
    speak,
    cancel,
  };
}

export default useSpeech;
