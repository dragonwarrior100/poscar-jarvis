import { useEffect, useMemo, useRef, useState } from 'react';
import {
  DEFAULT_PITCH,
  DEFAULT_RATE,
  PITCH_MAX,
  PITCH_MIN,
  RATE_MAX,
  RATE_MIN,
} from '../hooks/useSpeech';

/**
 * VoiceSettings — small settings popover for spoken replies (Task 9).
 *
 * A sliders-icon button next to the mute toggle opens a compact panel with:
 * - a voice picker (grouped by language, English first) fed by the async
 *   speechSynthesis voice list,
 * - rate and pitch sliders with live numeric readouts,
 * - a "Test" button to preview the current settings,
 * - a reset back to the defaults (rate 0.97, pitch 0.9, default voice).
 *
 * Closes on Escape, an outside click, or its "Done" button. Renders nothing
 * when speechSynthesis is unavailable.
 */

export interface VoiceSettingsProps {
  /** False when speechSynthesis is missing; the control hides itself. */
  supported: boolean;
  /** Known voices (may still be loading). */
  voices: SpeechSynthesisVoice[];
  /** voiceURI of the current selection; null while unresolved. */
  voiceURI: string | null;
  /** Explicit voice selection (persisted); null clears back to the default. */
  onVoiceChange: (uri: string | null) => void;
  rate: number;
  onRateChange: (rate: number) => void;
  pitch: number;
  onPitchChange: (pitch: number) => void;
  /** Speak a short sample with the current settings. */
  onTest: () => void;
}

function SlidersIcon({ className = '' }: { className?: string }) {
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
      <line x1="4" y1="21" x2="4" y2="14" />
      <line x1="4" y1="10" x2="4" y2="3" />
      <line x1="12" y1="21" x2="12" y2="12" />
      <line x1="12" y1="8" x2="12" y2="3" />
      <line x1="20" y1="21" x2="20" y2="16" />
      <line x1="20" y1="12" x2="20" y2="3" />
      <line x1="1" y1="14" x2="7" y2="14" />
      <line x1="9" y1="8" x2="15" y2="8" />
      <line x1="17" y1="16" x2="23" y2="16" />
    </svg>
  );
}

export default function VoiceSettings({
  supported,
  voices,
  voiceURI,
  onVoiceChange,
  rate,
  onRateChange,
  pitch,
  onPitchChange,
  onTest,
}: VoiceSettingsProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);

  // Escape closes; an outside pointer press closes too.
  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    const handlePointerDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    document.addEventListener('pointerdown', handlePointerDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      document.removeEventListener('pointerdown', handlePointerDown);
    };
  }, [open]);

  // Voice list grouped by language, English first, names sorted within groups.
  const groups = useMemo(() => {
    const byLang = new Map<string, SpeechSynthesisVoice[]>();
    for (const voice of voices) {
      const key = voice.lang || 'unknown';
      const list = byLang.get(key);
      if (list) list.push(voice);
      else byLang.set(key, [voice]);
    }
    return [...byLang.entries()]
      .sort(([a], [b]) => {
        const aEn = a.toLowerCase().startsWith('en') ? 0 : 1;
        const bEn = b.toLowerCase().startsWith('en') ? 0 : 1;
        return aEn - bEn || a.localeCompare(b);
      })
      .map(([lang, list]) => {
        list.sort((x, y) => x.name.localeCompare(y.name));
        return [lang, list] as const;
      });
  }, [voices]);

  const selected = voices.find((v) => v.voiceURI === voiceURI) ?? null;

  if (!supported) return null;

  const resetDefaults = () => {
    onRateChange(DEFAULT_RATE);
    onPitchChange(DEFAULT_PITCH);
    onVoiceChange(null);
  };

  return (
    <div ref={rootRef} className="relative shrink-0">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-label="Voice output settings"
        title={
          selected
            ? `Voice output — ${selected.name}`
            : 'Voice output settings'
        }
        className={`rounded-full border p-2 transition-colors ${
          open
            ? 'border-cyan-400/50 bg-cyan-400/10 text-cyan-300 hover:bg-cyan-400/20'
            : 'border-neutral-700 text-neutral-400 hover:border-cyan-400/60 hover:text-cyan-300'
        }`}
      >
        <SlidersIcon className="h-4 w-4" />
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Voice output settings"
          className="absolute bottom-full right-0 z-30 mb-2 w-72 space-y-3 rounded border border-cyan-500/30 bg-neutral-950/95 p-3 shadow-[0_0_24px_rgba(34,211,238,0.12)] backdrop-blur"
        >
          <div className="flex items-center justify-between">
            <h2 className="font-mono text-[10px] font-semibold uppercase tracking-[0.3em] text-cyan-400">
              Voice output
            </h2>
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label="Close voice settings"
              className="rounded border border-neutral-700 px-1.5 font-mono text-[11px] text-neutral-400 transition-colors hover:border-neutral-500 hover:text-neutral-200"
            >
              ✕
            </button>
          </div>

          {/* Voice picker */}
          <label className="block">
            <span className="mb-1 block font-mono text-[10px] uppercase tracking-[0.25em] text-neutral-500">
              Voice
            </span>
            <select
              value={voiceURI ?? ''}
              onChange={(e) => onVoiceChange(e.target.value || null)}
              disabled={voices.length === 0}
              className="w-full rounded border border-neutral-700 bg-neutral-900 px-2 py-1.5 font-mono text-xs text-neutral-200 outline-none transition-colors focus:border-cyan-400/70 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {voices.length === 0 && <option value="">Loading voices…</option>}
              {/* Keep an entry visible while the stored voice hasn't loaded. */}
              {voiceURI && !selected && (
                <option value={voiceURI}>Preferred voice (loading…)</option>
              )}
              {groups.map(([lang, list]) => (
                <optgroup key={lang} label={lang}>
                  {list.map((voice) => (
                    <option key={`${voice.voiceURI}|${voice.name}`} value={voice.voiceURI}>
                      {voice.name}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>

          {/* Rate slider */}
          <label className="block">
            <span className="mb-1 flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.25em] text-neutral-500">
              <span>Rate</span>
              <span className="text-cyan-300">{rate.toFixed(2)}</span>
            </span>
            <input
              type="range"
              min={RATE_MIN}
              max={RATE_MAX}
              step={0.01}
              value={rate}
              onChange={(e) => onRateChange(Number(e.target.value))}
              aria-label="Speech rate"
              className="w-full accent-cyan-400"
            />
          </label>

          {/* Pitch slider */}
          <label className="block">
            <span className="mb-1 flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.25em] text-neutral-500">
              <span>Pitch</span>
              <span className="text-cyan-300">{pitch.toFixed(2)}</span>
            </span>
            <input
              type="range"
              min={PITCH_MIN}
              max={PITCH_MAX}
              step={0.05}
              value={pitch}
              onChange={(e) => onPitchChange(Number(e.target.value))}
              aria-label="Speech pitch"
              className="w-full accent-cyan-400"
            />
          </label>

          <div className="flex items-center justify-between gap-2 pt-0.5">
            <button
              type="button"
              onClick={resetDefaults}
              className="rounded border border-neutral-700 bg-neutral-900/70 px-2.5 py-1 font-mono text-[10px] uppercase tracking-widest text-neutral-400 transition-colors hover:border-neutral-500 hover:text-neutral-200"
            >
              Reset
            </button>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={onTest}
                className="rounded border border-cyan-400/60 bg-cyan-400/10 px-2.5 py-1 font-mono text-[10px] font-semibold uppercase tracking-widest text-cyan-200 transition-colors hover:bg-cyan-400/20"
              >
                Test
              </button>
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="rounded border border-cyan-400/60 bg-cyan-400/10 px-2.5 py-1 font-mono text-[10px] font-semibold uppercase tracking-widest text-cyan-200 transition-colors hover:bg-cyan-400/20"
              >
                Done
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
