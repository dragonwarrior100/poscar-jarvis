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

export interface Intent {
  source: {
    kind: 'mp_id' | 'formula' | 'chemsys' | 'prototype' | 'molecule';
    value: string;
    polymorph_hint?: string | null;
    spacegroup?: string | number | null;
    elements_for_prototype?: Record<string, string> | null;
    lattice_constant_ang?: number | null;
    selection?: 'ground_state' | 'lowest_ehull_matching_hint' | 'exact_id';
  };
  cell: 'conventional' | 'primitive' | 'as_is';
  operations: Array<{
    op: 'supercell' | 'slab' | 'substitute' | 'vacancy' | 'interstitial' | 'strain' | 'perturb' | 'box_molecule';
    [key: string]: unknown;
  }>;
  output: {
    selective_dynamics?: 'none' | 'fix_bottom_fraction';
    fix_fraction?: number;
    coords: 'direct' | 'cartesian';
    comment: string;
  };
  assumptions: string[];
  clarifying_question: string | null;
  confidence: number;
}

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
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export async function interpret(text: string): Promise<{ intent: Intent; assumptions: string[]; clarifying_question: string | null }> {
  const res = await fetch(`${BASE_URL}/interpret`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  });
  return checkResponse(res);
}

export async function build(intent: Intent, seed?: number): Promise<BuildResult> {
  const res = await fetch(`${BASE_URL}/build`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(seed === undefined ? { intent } : { intent, seed }),
  });
  return checkResponse(res);
}

export async function generate(text: string, seed?: number): Promise<BuildResult> {
  const res = await fetch(`${BASE_URL}/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(seed === undefined ? { text } : { text, seed }),
  });
  return checkResponse(res);
}

export async function candidates(formula: string): Promise<Candidate[]> {
  const res = await fetch(`${BASE_URL}/candidates?formula=${encodeURIComponent(formula)}`);
  return checkResponse(res);
}

export async function download(jobId: string): Promise<Blob> {
  const res = await fetch(`${BASE_URL}/download/${encodeURIComponent(jobId)}`);
  if (!res.ok) {
    const text = await res.text().catch(() => 'Unknown error');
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
