// Types mirroring backend contract

export interface LatticeParams {
  a: number;
  b: number;
  c: number;
  alpha: number;
  beta: number;
  gamma: number;
}

export interface BuildResult {
  job_id: string;
  poscar: string;
  formula: string;
  nsites: number;
  /** Null when not meaningful (molecules, heavily perturbed cells). */
  spacegroup: string | null;
  lattice: LatticeParams;
  /** Source Materials Project id, or null for prototypes and molecules. */
  mp_id: string | null;
  assumptions: string[];
  warnings: string[];
  narration: string;
  /** CIF for 3Dmol rendering only; the POSCAR is the download artifact. */
  cif: string;
  /** Seed actually used for random choices; send it back to reproduce the build. */
  seed: number;
}

interface MaterialSource {
  kind: 'mp_id' | 'formula' | 'chemsys' | 'prototype' | 'molecule' | 'registry' | 'xyz' | 'upload';
  value: string;
  polymorph_hint?: string | null;
  spacegroup?: string | number | null;
  phase?: string | null;
  elements_for_prototype?: Record<string, string> | null;
  lattice_constant_ang?: number | null;
  selection?: 'ground_state' | 'lowest_ehull_matching_hint' | 'exact_id';
}

interface IntentFields {
  operations: Array<{
    op: 'supercell' | 'slab' | 'substitute' | 'vacancy' | 'interstitial' | 'strain' | 'perturb' | 'box_molecule';
    [key: string]: unknown;
  }>;
  output: {
    selective_dynamics?: 'none' | 'fix_bottom_fraction';
    fix_fraction?: number | null;
    coords: 'direct' | 'cartesian';
    comment?: string | null;
  };
  assumptions: string[];
  clarifying_question: string | null;
  confidence: number;
}

// Legacy intents have no version key. Keep the wire representation unchanged
// through Builder history, streaming refinements and the Workflow base intent.
export interface IntentV1 extends IntentFields {
  schema_version?: never;
  source: MaterialSource;
  cell: 'conventional' | 'primitive' | 'as_is';
}

export interface IntentV2 extends IntentFields {
  schema_version: 2;
  components: Array<{
    id: string;
    kind: string;
    source: MaterialSource;
    miller?: [number, number, number] | null;
    n_layers?: number | null;
    repeat?: [number, number] | null;
    termination?: string | null;
    passivation?: string | null;
    fixed_bottom_layers?: number | null;
    periodic?: [boolean, boolean, boolean] | null;
    orientation?: string | null;
    site?: string | null;
  }>;
  stack?: {
    order: string[];
    interfaces: Array<{
      between: [string, string];
      gap_A: number | 'auto';
      shift_frac: [number, number] | 'search';
      twist_deg: number;
    }>;
    match: { max_strain_pct: number; max_atoms: number; exact_atoms?: number | null; strain_on: string[] };
    vacuum_A: number;
  } | null;
  placements: Array<{
    component: string;
    into: { interface: [string, string] };
    coverage: { per_cell: number };
    candidates?: number | null;
  }>;
  alloys: Array<{
    component: string;
    sublattice: { element: string };
    species: Record<string, number>;
    mode: 'sqs' | 'random';
    n_structures?: number | null;
    seed_base?: number | null;
    shells?: number | null;
  }>;
  checks: Record<string, unknown>;
}

export type Intent = IntentV1 | IntentV2;

export interface Candidate {
  mp_id: string;
  formula: string;
  /** Null when MP has no symmetry analysis for the entry. */
  spacegroup: string | null;
  spacegroup_number: number | null;
  /** eV/atom; null when MP has no hull entry. */
  e_above_hull: number | null;
  /** Atoms in the MP conventional cell. */
  nsites: number;
}

// API helpers

const BASE_URL = '/api';

async function checkResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text().catch(() => 'Unknown error');
    if (/^\s*<(?:!doctype|html)\b/i.test(text)) {
      throw new Error(`The web endpoint returned HTTP ${res.status} (${new URL(res.url, window.location.origin).pathname}). Check the Voyager app route.`);
    }
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export async function interpret(
  text: string,
  signal?: AbortSignal,
): Promise<{ intent: Intent; assumptions: string[]; clarifying_question: string | null }> {
  const res = await fetch(`${BASE_URL}/interpret`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
    signal,
  });
  return checkResponse(res);
}

/** POST /api/refine response (Task 5/6): the updated intent, never a build. */
export interface RefineResponse {
  /** The updated intent; the source material is never switched by a refinement. */
  intent: Intent;
  /** Mirrors intent.assumptions. */
  assumptions: string[];
  /**
   * Set (HTTP 200) when the refinement could not be applied — e.g. the user named
   * a different material ("start a new chat") or the request was unparseable.
   * The client must ask this instead of calling /api/build.
   */
  clarifying_question: string | null;
  /** One short string per applied modification, e.g. "supercell 4x4x1 replaces 3x3x1". */
  changes: string[];
}

/**
 * Apply a follow-up request to the current chat session's intent.
 * The endpoint never builds; call /api/build with the returned intent afterwards.
 * `seed` is carried for session continuity (reused by /api/build for reproducibility).
 */
export async function refine(
  text: string,
  previousIntent: Intent,
  seed?: number,
  signal?: AbortSignal,
): Promise<RefineResponse> {
  const res = await fetch(`${BASE_URL}/refine`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text,
      previous_intent: previousIntent,
      ...(seed === undefined ? {} : { seed }),
    }),
    signal,
  });
  return checkResponse(res);
}

export async function build(intent: Intent, seed?: number, signal?: AbortSignal): Promise<BuildResult> {
  const res = await fetch(`${BASE_URL}/build`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(seed === undefined ? { intent } : { intent, seed }),
    signal,
  });
  return checkResponse(res);
}

export async function generate(text: string, seed?: number, signal?: AbortSignal): Promise<BuildResult> {
  const res = await fetch(`${BASE_URL}/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(seed === undefined ? { text } : { text, seed }),
    signal,
  });
  return checkResponse(res);
}

// --- Streaming endpoints (Task 8) ------------------------------------------
// POST /api/generate/stream and /api/refine/stream (backend Task 7) respond
// with Server-Sent Events: one `data: {json}\n\n` frame per pipeline stage,
// each carrying `stage` and `elapsed_ms` (the time spent in the *previous*
// stage, 0 for the first event). Terminal frames: `done` (the full
// BuildResult under `result`) or `error` (a message under `error`); the
// stream always closes after either. A clarifying question arrives as an
// `error` frame whose message starts with "clarifying_question: ".

/** Common stages only. The HUD adds optional steps as their SSE events arrive. */
export const BUILD_STAGES = [
  'interpreting',
  'querying_materials_project',
  'building_lattice',
  'applying_operations',
  'validating',
  'writing_poscar',
] as const;

/** One pipeline stage with its duration in milliseconds (0 while in flight). */
export interface StageTiming {
  stage: string;
  elapsed_ms: number;
}

/** One parsed SSE frame from the streaming endpoints. */
export interface StreamEvent {
  stage: string;
  /** Milliseconds spent in the *previous* stage (0 on the first frame). */
  elapsed_ms: number;
  /** Present on the terminal `done` frame. */
  result?: BuildResult;
  /** Use the exact intent that produced the displayed structure. */
  intent?: Intent;
  changes?: string[];
  /** Present on the terminal `error` frame. */
  error?: string;
}

/** Human-readable label for a pipeline stage id (HUD checklist, header). */
export function stageLabel(stage: string): string {
  const labels: Record<string, string> = {
    interpreting: 'interpreting request',
    querying_materials_project: 'querying materials project',
    building_lattice: 'building lattice',
    matching: 'matching cells · up to 20 s',
    applying_operations: 'applying operations',
    validating: 'validating',
    writing_poscar: 'writing POSCAR',
  };
  return labels[stage] ?? stage.replace(/_/g, ' ');
}

/**
 * POST an SSE endpoint, parse every `data:` frame, forward each parsed event
 * to `onEvent`, and resolve with the final BuildResult from the `done` frame.
 * Rejects on: HTTP error, an `error` frame, a stream that closes without
 * `done`, or an aborted `signal` (DOMException named 'AbortError', so the
 * caller can tell cancellation apart from failure).
 */
async function consumeStream(
  url: string,
  body: unknown,
  onEvent?: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<BuildResult> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => 'Unknown error');
    if (/^\s*<(?:!doctype|html)\b/i.test(text)) {
      throw new Error(`The web endpoint returned HTTP ${res.status} (${new URL(res.url, window.location.origin).pathname}). Check the Voyager app route.`);
    }
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  if (!res.body) {
    // No ReadableStream: ancient browsers / odd proxies. The caller falls
    // back to the non-streaming endpoints.
    throw new Error('Streaming responses are not supported by this browser.');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let result: BuildResult | undefined;
  let failure: string | undefined;

  // Frames are separated by a blank line; the payload is the `data:` line.
  // The backend never sends multi-line data, event ids or comments, but be
  // tolerant anyway: unknown or unparsable frames are ignored.
  const handleFrame = (frame: string): void => {
    const dataLine = frame.split(/\r?\n/).find((line) => line.startsWith('data:'));
    if (!dataLine) return;
    const payload = dataLine.slice('data:'.length).trim();
    if (!payload) return;
    let event: StreamEvent;
    try {
      event = JSON.parse(payload) as StreamEvent;
    } catch {
      return;
    }
    onEvent?.(event);
    if (event.stage === 'error') failure = event.error || 'The build failed.';
    if (event.stage === 'done' && event.result) result = event.result;
  };

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    for (;;) {
      const sep = buffer.indexOf('\n\n');
      if (sep < 0) break;
      handleFrame(buffer.slice(0, sep));
      buffer = buffer.slice(sep + 2);
    }
  }
  // Flush the decoder; tolerate a final frame without a trailing blank line.
  buffer += decoder.decode();
  if (buffer.trim()) handleFrame(buffer);

  if (failure !== undefined) throw new Error(failure);
  if (!result) throw new Error('The stream ended before the build completed.');
  return result;
}

/** POST /api/generate/stream — interpret + build with live stage events. */
export function generateStream(
  text: string,
  seed?: number,
  onEvent?: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<BuildResult> {
  return consumeStream(
    `${BASE_URL}/generate/stream`,
    seed === undefined ? { text } : { text, seed },
    onEvent,
    signal,
  );
}

/** POST /api/refine/stream — refine the session intent, then build it, streamed. */
export function refineStream(
  text: string,
  previousIntent: Intent,
  seed?: number,
  onEvent?: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<BuildResult> {
  return consumeStream(
    `${BASE_URL}/refine/stream`,
    {
      text,
      previous_intent: previousIntent,
      ...(seed === undefined ? {} : { seed }),
    },
    onEvent,
    signal,
  );
}

export async function candidates(formula: string): Promise<Candidate[]> {
  const res = await fetch(`${BASE_URL}/candidates?formula=${encodeURIComponent(formula)}`);
  return checkResponse(res);
}

export async function download(jobId: string): Promise<Blob> {
  const res = await fetch(`${BASE_URL}/download/${encodeURIComponent(jobId)}`);
  if (!res.ok) {
    const text = await res.text().catch(() => 'Unknown error');
    if (/^\s*<(?:!doctype|html)\b/i.test(text)) {
      throw new Error(`The web endpoint returned HTTP ${res.status} (${new URL(res.url, window.location.origin).pathname}). Check the Voyager app route.`);
    }
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.blob();
}

export interface DiagnosticCheck {
  ok: boolean;
  /** Failure text; present when ok is false (never contains key values). */
  error?: string;
  /** Voyager-specific: HTTP status of the probe call. */
  status?: number;
  /** Voyager-specific: top-level keys seen in the response body. */
  shape?: string[];
  /** Storage-specific: "s3" or "memory" (degraded mode). */
  mode?: string;
  elapsed_ms?: number;
}

export interface DiagnosticsReport {
  ok: boolean;
  checks: Record<string, DiagnosticCheck>;
}

export async function diagnostics(): Promise<DiagnosticsReport> {
  const res = await fetch(`${BASE_URL}/diagnostics`);
  return checkResponse(res);
}
