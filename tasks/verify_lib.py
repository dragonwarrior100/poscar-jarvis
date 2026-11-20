"""Shared helpers for tasks/*.verify.py acceptance checks.
Run from backend/ with PYTHONPATH=. (the overnight runner does this)."""
import sys
from pymatgen.core import Structure, Lattice

FIX = "tests/fixtures"


def need(cond, msg):
    if not cond:
        print("ACCEPTANCE FAIL: " + msg)
        sys.exit(1)


def load(name):
    return Structure.from_file(f"{FIX}/geom_{name}.json")


def codes(checks):
    return [c.code for c in checks]


def messages(checks, code):
    return [c.message for c in checks if c.code == code]


def with_vacuum(s, vac):
    """Rebuild a 2D structure (normal along z) with the given vacuum, atoms centered."""
    m = s.lattice.matrix.copy()
    zs = [site.coords[2] for site in s]
    zmin, zmax = min(zs), max(zs)
    h = (zmax - zmin) + vac
    m[2] = [0.0, 0.0, h]
    frac = s.frac_coords.copy()
    for i, site in enumerate(s):
        frac[i][2] = (site.coords[2] - zmin + vac / 2.0) / h
    return Structure(Lattice(m), s.species, frac)


def janus(s):
    """Replace the lower S atoms of a MoS2 monolayer by Se."""
    s = s.copy()
    sidx = [i for i, x in enumerate(s) if x.specie.symbol == "S"]
    low = min(sidx, key=lambda i: s[i].coords[2])
    s.replace(low, "Se")
    return s


def h_on_top(s, height=1.4):
    s = s.copy()
    top = max(range(len(s)), key=lambda i: s[i].coords[2])
    s.append("H", s[top].coords + [0.0, 0.0, height], coords_are_cartesian=True)
    return s


def o2_box(bond=1.21, box=15.0):
    return Structure(Lattice.cubic(box), ["O", "O"],
                     [[0.5, 0.5, 0.5 - bond / 2 / box], [0.5, 0.5, 0.5 + bond / 2 / box]])


def bilayer_with_gap(plane_gap):
    """Two MoS2 layers (from the bulk fixture) with the given plane-to-plane gap."""
    from app import geom
    r = geom.extract_layers(load("mos2_bulk"), n=2, vacuum=20.0)
    t = r[0] if isinstance(r, tuple) else getattr(r, "structure", r)
    t = t.copy()
    order = sorted(range(len(t)), key=lambda i: t[i].coords[2])
    half = len(order) // 2
    lower, upper = order[:half], order[half:]
    cur = t[upper[0]].coords[2] - t[lower[-1]].coords[2]
    t.translate_sites(upper, [0.0, 0.0, plane_gap - cur], frac_coords=False, to_unit_cell=False)
    return t


def count_tests(path):
    import re, pathlib
    p = pathlib.Path(path)
    need(p.exists(), f"{path} must exist")
    return len(re.findall(r"^def test_", p.read_text(), re.M)), p.read_text()
