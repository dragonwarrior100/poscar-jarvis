import { useEffect, useRef, useState } from 'react';
import * as $3Dmol from '3dmol';
import type { AtomSpec, ColorSpec } from '3dmol';
import { BUILD_STAGES, stageLabel } from '../api';
import type { StageTiming } from '../api';

/**
 * Viewer3D — central 3D crystal/molecule viewer (AGENTS.md §9).
 *
 * Ball-and-stick rendering of the CIF from BuildResult via 3Dmol.js, with the
 * unit-cell box drawn in cyan, slow auto-rotation, a toggle for supercell
 * repeats (2×2×2), and an element-count legend overlay.
 *
 * While a build runs (Task 8) a HUD overlay replaces the spinner: a rotating
 * wireframe lattice and scanning line drawn on a 2D canvas (disabled under
 * prefers-reduced-motion), a stage checklist that lights up as stream events
 * arrive with per-stage timings, and a CANCEL button that aborts the request.
 *
 * The component fills its parent (root is `h-full w-full`); the parent decides
 * the actual footprint. Handles four states: empty (no CIF yet), building
 * (loading), parse error, and WebGL unavailable.
 */

export interface Viewer3DProps {
  /** CIF text from BuildResult.cif — render source only, never the POSCAR. */
  cif: string | null;
  /** Formula hint for the empty state (optional). */
  formula?: string | null;
  /** True while the backend is interpreting/building — shows the build HUD. */
  loading?: boolean;
  /** Streamed/simulated build stages with timings (Task 8 HUD checklist). */
  loadingStages?: StageTiming[];
  /** Aborts the in-flight build (Task 8 CANCEL button in the HUD). */
  onCancel?: () => void;
  /** Extra Tailwind classes for the root element. */
  className?: string;
}

// ---------------------------------------------------------------------------
// Element legend helpers
// ---------------------------------------------------------------------------

interface LegendEntry {
  elem: string;
  count: number;
  color: string;
}

/** Convert a 3Dmol ColorSpec (number 0xRRGGBB, CSS string, or Color) to CSS. */
function cssColor(spec: ColorSpec | undefined): string {
  if (spec == null) return '#94a3b8'; // slate-400 fallback for unknown elements
  if (typeof spec === 'string') return spec;
  if (typeof spec === 'number') return `#${(spec & 0xffffff).toString(16).padStart(6, '0')}`;
  const color = spec as { hex?: () => string };
  return typeof color.hex === 'function' ? color.hex() : '#94a3b8';
}

function legendFromAtoms(atoms: AtomSpec[]): LegendEntry[] {
  const counts = new Map<string, number>();
  for (const atom of atoms) {
    const elem = (atom.elem ?? '')
      .trim()
      .replace(/[^A-Za-z]/g, '');
    if (!elem) continue;
    counts.set(elem, (counts.get(elem) ?? 0) + 1);
  }
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([elem, count]) => ({
      elem,
      count,
      // Match the viewer's default atom palette (defaultColors = rasmol set).
      color: cssColor(
        $3Dmol.elementColors.defaultColors[elem] ?? $3Dmol.elementColors.Jmol[elem],
      ),
    }));
}

// ---------------------------------------------------------------------------
// Reduced-motion preference
// ---------------------------------------------------------------------------

/**
 * True when the user asked for reduced motion. Guarded: `matchMedia` is not
 * guaranteed to exist (some embedded webviews / test environments), so every
 * use goes through this feature-detected constant instead of calling it raw.
 * Used to gate animated effects (lattice auto-rotation, scan-line overlays).
 */
const reducedMotion =
  typeof window !== 'undefined' &&
  typeof window.matchMedia === 'function' &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---------------------------------------------------------------------------
// Build HUD (Task 8)
// ---------------------------------------------------------------------------

/** Format a stage duration for the checklist's right-hand readout. */
function formatMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(1)} s`;
  if (ms >= 1) return `${Math.round(ms)} ms`;
  return '<1 ms';
}

interface ProjectedPoint {
  x: number;
  y: number;
  z: number;
}

/**
 * Draw the HUD's rotating wireframe cubic lattice and scanning line onto a 2D
 * canvas. `revolutions` is the Y-axis rotation in full turns (one turn = 1);
 * `scan` is the scan-line position as a fraction of the canvas height (0..1).
 * The backing store is kept at CSS size × devicePixelRatio so the lines stay
 * crisp on high-DPI screens.
 */
function drawLattice(
  ctx: CanvasRenderingContext2D,
  canvas: HTMLCanvasElement,
  revolutions: number,
  scan: number,
): void {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (w === 0 || h === 0) return;
  const bw = Math.round(w * dpr);
  const bh = Math.round(h * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  // 4×4×4 node grid (3 divisions per axis) — a wireframe unit-cell lattice.
  const n = 3;
  const size = Math.min(w, h) * 0.66;
  const cx = w / 2;
  const cy = h / 2;
  const angle = revolutions * Math.PI * 2;
  const cosY = Math.cos(angle);
  const sinY = Math.sin(angle);
  const tilt = Math.PI / 5;
  const cosX = Math.cos(tilt);
  const sinX = Math.sin(tilt);

  const project = (i: number, j: number, k: number): ProjectedPoint => {
    const x0 = i / n - 0.5;
    const y0 = j / n - 0.5;
    const z0 = k / n - 0.5;
    const x1 = x0 * cosY - z0 * sinY;
    const z1 = x0 * sinY + z0 * cosY;
    const y1 = y0 * cosX - z1 * sinX;
    const z2 = y0 * sinX + z1 * cosX;
    const scale = size / (2.4 + z2); // mild perspective
    return { x: cx + x1 * scale, y: cy + y1 * scale, z: z2 };
  };

  ctx.lineWidth = 1;
  const edge = (a: ProjectedPoint, b: ProjectedPoint) => {
    // Depth −0.87…0.87 → brighter lines toward the viewer.
    const depth = (a.z + b.z) / 2;
    const alpha = Math.max(0.12, Math.min(0.95, 0.3 + (depth + 0.9) * 0.35));
    ctx.strokeStyle = `rgba(34, 211, 238, ${alpha.toFixed(3)})`;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  };

  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= n; j++) {
      for (let k = 0; k <= n; k++) {
        const p = project(i, j, k);
        if (i < n) edge(p, project(i + 1, j, k));
        if (j < n) edge(p, project(i, j + 1, k));
        if (k < n) edge(p, project(i, j, k + 1));
      }
    }
  }

  // Nodes: small glowing dots, brighter toward the viewer.
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= n; j++) {
      for (let k = 0; k <= n; k++) {
        const p = project(i, j, k);
        const alpha = Math.max(0.15, Math.min(1, 0.45 + p.z * 0.6));
        ctx.fillStyle = `rgba(103, 232, 249, ${alpha.toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 1.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // Scanning line: a horizontal glow sweeping down the frame.
  const y = Math.round(h * scan);
  const grad = ctx.createLinearGradient(0, 0, w, 0);
  grad.addColorStop(0, 'rgba(34, 211, 238, 0)');
  grad.addColorStop(0.5, 'rgba(103, 232, 249, 0.85)');
  grad.addColorStop(1, 'rgba(34, 211, 238, 0)');
  ctx.strokeStyle = grad;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(0, y);
  ctx.lineTo(w, y);
  ctx.stroke();
}

/**
 * The themed build overlay (Task 8): decorative canvas lattice + scan line
 * (pointer-events-none), a stage checklist that lights up as events arrive
 * with per-stage timings, and a CANCEL button. All animation is disabled
 * under prefers-reduced-motion (static lattice, parked scan line, no pulse).
 */
function BuildHud({ stages, onCancel }: { stages: StageTiming[]; onCancel?: () => void }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // --- Canvas animation (one rAF loop; cancelled on unmount) ---------------
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (reducedMotion) {
      // Reduced motion: draw one static frame after layout, redraw on resize.
      const drawStatic = () => drawLattice(ctx, canvas, 0.08, 0.62);
      const raf = requestAnimationFrame(drawStatic);
      window.addEventListener('resize', drawStatic);
      return () => {
        cancelAnimationFrame(raf);
        window.removeEventListener('resize', drawStatic);
      };
    }

    let raf = 0;
    const start = performance.now();
    const frame = (now: number) => {
      const t = now - start;
      drawLattice(ctx, canvas, t / 6000, (t % 2600) / 2600);
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, []);

  // Checklist rows: the known pipeline stages in contract order, plus any
  // unexpected streamed stage appended at the end (future-proof).
  const rows: string[] = [...BUILD_STAGES];
  for (const { stage } of stages) {
    if (!rows.includes(stage)) rows.push(stage);
  }

  return (
    <div
      role="status"
      aria-live="polite"
      className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-4 bg-neutral-950/75 backdrop-blur-[2px]"
    >
      <span className="sr-only">Building structure…</span>
      {/* Decorative layers: never intercept pointer events */}
      <canvas
        ref={canvasRef}
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 h-full w-full opacity-80"
      />
      <div className="pointer-events-none relative flex w-72 max-w-[85%] flex-col items-center gap-3">
        <p className="font-mono text-xs uppercase tracking-[0.35em] text-cyan-300 drop-shadow-[0_0_10px_rgba(34,211,238,0.5)]">
          synthesizing structure
        </p>
        <ul className="w-full space-y-1 rounded border border-cyan-400/30 bg-neutral-950/85 px-4 py-3 font-mono text-xs shadow-[0_0_24px_rgba(34,211,238,0.12)]">
          {rows.map((name) => {
            const idx = stages.findIndex((s) => s.stage === name);
            const row = idx >= 0 ? stages[idx] : null;
            const isLast = idx === stages.length - 1;
            // A row is complete once the next stage started or its duration
            // arrived (both the stream and the simulated sequence set
            // elapsed_ms > 0 when a stage finishes).
            const completed = row !== null && (!isLast || row.elapsed_ms > 0);
            const current = row !== null && !completed;
            return (
              <li
                key={name}
                className={`flex items-center gap-2 ${
                  completed
                    ? 'text-cyan-200'
                    : current
                      ? 'motion-safe:animate-pulse text-cyan-300'
                      : 'text-neutral-600'
                }`}
              >
                <span aria-hidden="true" className="w-3 shrink-0 text-center">
                  {completed ? '✓' : current ? '▸' : '·'}
                </span>
                <span className="truncate">{stageLabel(name)}</span>
                <span
                  aria-hidden="true"
                  className="ml-auto shrink-0 tabular-nums text-neutral-500"
                >
                  {completed ? formatMs(row?.elapsed_ms ?? 0) : current ? '···' : '—'}
                </span>
              </li>
            );
          })}
        </ul>
        {onCancel && (
          <button
            type="button"
            onClick={onCancel}
            aria-label="Cancel the in-flight build"
            title="Abort the current request"
            className="pointer-events-auto rounded border border-neutral-600 bg-neutral-900/70 px-4 py-1.5 font-mono text-[11px] font-semibold uppercase tracking-[0.25em] text-neutral-300 transition-colors hover:border-rose-400/60 hover:text-rose-300"
          >
            Cancel
          </button>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

function Viewer3D({
  cif,
  formula,
  loading = false,
  loadingStages,
  onCancel,
  className = '',
}: Viewer3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<$3Dmol.GLViewer | null>(null);

  const [viewerReady, setViewerReady] = useState(false);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [parseError, setParseError] = useState<string | null>(null);
  // Auto-rotate defaults off for users who prefer reduced motion; the
  // toggle still lets them opt in manually.
  const [spinOn, setSpinOn] = useState(() => !reducedMotion);
  const [showReplicas, setShowReplicas] = useState(false);
  const [legend, setLegend] = useState<LegendEntry[]>([]);

  // --- Create the viewer once; keep the canvas sized to its container. -----
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    // Feature-detect WebGL before handing the element to 3Dmol.
    const probe = document.createElement('canvas');
    const gl =
      probe.getContext('webgl2') ??
      probe.getContext('webgl') ??
      probe.getContext('experimental-webgl');
    if (!gl) {
      setWebglError('WebGL is not available in this browser — 3D preview disabled.');
      return;
    }

    let viewer: $3Dmol.GLViewer;
    try {
      viewer = $3Dmol.createViewer(el, {
        backgroundColor: '#0a0a0a',
        antialias: true,
      });
    } catch (err) {
      setWebglError(
        err instanceof Error ? err.message : 'Failed to initialise the 3D viewer.',
      );
      return;
    }

    viewerRef.current = viewer;
    setViewerReady(true);
    viewer.resize();

    const observer = new ResizeObserver(() => {
      viewer.resize();
      viewer.render();
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      viewer.spin(false);
      viewer.clear();
      viewerRef.current = null;
      setViewerReady(false);
      // 3Dmol appends its own canvas inside the container; remove it so
      // React StrictMode's double-mount (and hot reload) doesn't stack canvases.
      el.replaceChildren();
    };
  }, []);

  // --- (Re)build the scene whenever the CIF or the repeat toggle changes. --
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || !cif) {
      viewer?.clear();
      setParseError(null);
      setLegend([]);
      return;
    }

    viewer.clear();
    let model: $3Dmol.GLModel;
    try {
      model = viewer.addModel(cif, 'cif');
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Could not parse the structure data.');
      setLegend([]);
      viewer.render();
      return;
    }

    const atoms = viewer.selectedAtoms({});
    if (atoms.length === 0) {
      setParseError('The structure data parsed to zero atoms — nothing to display.');
      setLegend([]);
      viewer.render();
      return;
    }
    setParseError(null);

    // Ball-and-stick; default element colors (Jmol scheme).
    viewer.setStyle({}, { sphere: { scale: 0.3 }, stick: { radius: 0.12 } });
    viewer.addUnitCell(model, { box: { color: '#67e8f9' } });
    viewer.zoomTo();
    if (showReplicas) {
      viewer.replicateUnitCell(2, 2, 2, model);
    }
    viewer.render();

    // Legend reflects the base cell, not the replicas.
    setLegend(legendFromAtoms(atoms));
  }, [cif, showReplicas, viewerReady]);

  // --- Auto-rotate (gated by prefers-reduced-motion via the spinOn default).
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    if (spinOn && cif) {
      viewer.spin('y', 0.3);
    } else {
      viewer.spin(false);
    }
  }, [spinOn, viewerReady, cif]);

  const hasStructure = Boolean(cif) && viewerReady && !webglError && !parseError;
  const showEmpty = viewerReady && !webglError && !cif && !loading;

  return (
    <div
      className={`relative h-full w-full overflow-hidden bg-neutral-950 ${className}`}
    >
      {/* 3Dmol mounts its canvas here */}
      <div
        ref={containerRef}
        className="absolute inset-0"
        role="img"
        aria-label={
          hasStructure
            ? `3D preview of ${formula ?? 'structure'}, ball-and-stick with unit cell box`
            : '3D structure viewer, empty'
        }
      />

      {/* Viewer controls (top-left) */}
      {viewerReady && !webglError && (
        <div className="pointer-events-none absolute left-3 top-3 flex gap-2">
          <button
            type="button"
            onClick={() => setSpinOn((v) => !v)}
            aria-pressed={spinOn}
            className={`pointer-events-auto rounded border px-2.5 py-1 font-mono text-[11px] uppercase tracking-widest transition-colors ${
              spinOn
                ? 'border-cyan-400/60 bg-cyan-400/10 text-cyan-300'
                : 'border-neutral-700 bg-neutral-900/70 text-neutral-400 hover:border-neutral-500 hover:text-neutral-200'
            }`}
          >
            Auto-rotate
          </button>
          <button
            type="button"
            onClick={() => setShowReplicas((v) => !v)}
            aria-pressed={showReplicas}
            disabled={!cif}
            className={`pointer-events-auto rounded border px-2.5 py-1 font-mono text-[11px] uppercase tracking-widest transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
              showReplicas
                ? 'border-cyan-400/60 bg-cyan-400/10 text-cyan-300'
                : 'border-neutral-700 bg-neutral-900/70 text-neutral-400 hover:border-neutral-500 hover:text-neutral-200'
            }`}
          >
            2×2×2 repeats
          </button>
        </div>
      )}

      {/* Element legend overlay (bottom-left) */}
      {hasStructure && legend.length > 0 && (
        <ul className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap gap-x-3 gap-y-1 rounded border border-neutral-800 bg-neutral-950/80 px-3 py-2 font-mono text-xs text-neutral-300">
          {legend.map(({ elem, count, color }) => (
            <li key={elem} className="flex items-center gap-1.5">
              <span
                aria-hidden="true"
                className="inline-block h-2.5 w-2.5 rounded-full"
                style={{ backgroundColor: color, boxShadow: `0 0 6px ${color}` }}
              />
              <span className="text-neutral-100">{elem}</span>
              <span className="text-neutral-500">{count}</span>
            </li>
          ))}
        </ul>
      )}

      {/* Build HUD overlay (Task 8): lattice + scan line + stage checklist + CANCEL */}
      {loading && <BuildHud stages={loadingStages ?? []} onCancel={onCancel} />}

      {/* Empty state */}
      {showEmpty && (
        <div className="absolute inset-0 flex items-center justify-center p-6">
          <div className="max-w-sm rounded-lg border border-dashed border-neutral-800 bg-neutral-950/60 px-8 py-10 text-center">
            <p className="font-mono text-xs uppercase tracking-[0.35em] text-neutral-500">
              Awaiting structure
            </p>
            <p className="mt-3 text-sm text-neutral-400">
              {formula ? (
                <>
                  No preview for <span className="text-cyan-300">{formula}</span> yet.
                </>
              ) : (
                'Type or speak a request below — the built crystal appears here.'
              )}
            </p>
          </div>
        </div>
      )}

      {/* Error states */}
      {webglError && (
        <div className="absolute inset-0 flex items-center justify-center p-6">
          <p className="max-w-sm rounded border border-amber-500/40 bg-amber-500/10 px-4 py-3 font-mono text-xs leading-relaxed text-amber-300">
            {webglError}
          </p>
        </div>
      )}
      {!webglError && parseError && (
        <div className="absolute inset-0 flex items-center justify-center p-6">
          <p className="max-w-sm rounded border border-amber-500/40 bg-amber-500/10 px-4 py-3 font-mono text-xs leading-relaxed text-amber-300">
            {parseError} Download of the POSCAR is unaffected.
          </p>
        </div>
      )}
    </div>
  );
}

export default Viewer3D;
