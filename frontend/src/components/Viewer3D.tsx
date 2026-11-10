import { useEffect, useRef, useState } from 'react';
import * as $3Dmol from '3dmol';
import type { AtomSpec, ColorSpec } from '3dmol';

/**
 * Viewer3D — central 3D crystal/molecule viewer (AGENTS.md §9).
 *
 * Ball-and-stick rendering of the CIF from BuildResult via 3Dmol.js, with the
 * unit-cell box drawn in cyan, slow auto-rotation, a toggle for supercell
 * repeats (2×2×2), and an element-count legend overlay.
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
  /** True while the backend is interpreting/building — shows the building overlay. */
  loading?: boolean;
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
// Component
// ---------------------------------------------------------------------------

function Viewer3D({ cif, formula, loading = false, className = '' }: Viewer3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<$3Dmol.GLViewer | null>(null);

  const [viewerReady, setViewerReady] = useState(false);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [parseError, setParseError] = useState<string | null>(null);
  const [spinOn, setSpinOn] = useState(true);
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

  // --- Auto-rotate. --------------------------------------------------------
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    if (spinOn) {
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

      {/* Building overlay */}
      {loading && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-neutral-950/70">
          <span
            aria-hidden="true"
            className="h-8 w-8 animate-spin rounded-full border-2 border-cyan-400/30 border-t-cyan-400"
          />
          <p className="font-mono text-xs uppercase tracking-[0.3em] text-cyan-300">
            Building structure…
          </p>
        </div>
      )}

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
