#!/usr/bin/env python3
"""
print_orient: suggest how to place a model on the build plate with little support.

Reads STL and 3MF, tries about 150 orientations, and prefers those that need the
least support and rest on a flat face. Needs only numpy. Units are millimetres.

Copyright (c) 2026 Rare Kolesar. MIT License.
"""

import argparse
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import quoteattr

import numpy as np

_STL = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
_CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
_UNITS = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}


# ------------------------------------------------------------------ files

def read_stl(path):
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if 84 + n * 50 == len(data):
            return np.frombuffer(data, _STL, count=n, offset=84)["v"].astype(float)
    tok = data.decode("latin-1").split()
    vals = [[float(x) for x in tok[i + 1:i + 4]] for i, t in enumerate(tok) if t == "vertex"]
    if not vals or len(vals) % 3:
        raise ValueError("Not a valid STL file")
    return np.array(vals).reshape(-1, 3, 3)


def write_stl(path, tri):
    rec = np.zeros(len(tri), _STL)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    rec["n"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec["v"] = tri
    Path(path).write_bytes(b"print_orient".ljust(80) + struct.pack("<I", len(tri)) + rec.tobytes())


def _transform(text):
    T = np.eye(4)
    if text:
        M = np.array(text.split(), float).reshape(4, 3)
        T[:3, :3], T[:3, 3] = M[:3].T, M[3]
    return T


def read_3mf(path):
    """Merge every object placed on the plate, with components and transforms."""
    ns = {"m": _CORE}
    meshes, parts, items = {}, {}, []
    with zipfile.ZipFile(path) as z:
        for name in (n for n in z.namelist() if n.lower().endswith(".model")):
            root = ET.fromstring(z.read(name))
            scale = _UNITS[root.get("unit", "millimeter")]
            for obj in root.iterfind(".//m:object", ns):
                key = (name, obj.get("id"))
                v = [[float(p.get(a)) for a in "xyz"] for p in obj.iterfind("m:mesh/m:vertices/m:vertex", ns)]
                f = [[int(t.get(a)) for a in ("v1", "v2", "v3")]
                     for t in obj.iterfind("m:mesh/m:triangles/m:triangle", ns)]
                if f:
                    meshes[key] = np.array(v)[np.array(f)]
                parts[key] = [(((c.get(f"{{{_PROD}}}path") or name).lstrip("/"), c.get("objectid")),
                               _transform(c.get("transform"))) for c in obj.iterfind("m:components/m:component", ns)]
            items += [(((i.get(f"{{{_PROD}}}path") or name).lstrip("/"), i.get("objectid")),
                       _transform(i.get("transform")), scale) for i in root.iterfind("m:build/m:item", ns)]

    def collect(key, T, depth=0):
        if key in meshes:
            yield meshes[key] @ T[:3, :3].T + T[:3, 3]
        if depth < 8:
            for child, T2 in parts.get(key, []):
                yield from collect(child, T @ T2, depth + 1)

    tris = [t * scale for key, T, scale in items for t in collect(key, T)]
    if not tris:
        raise ValueError("No model on the build plate in this 3MF file")
    return np.concatenate(tris)


def write_3mf(path, tri, name="model"):
    V, inv = np.unique(tri.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    vx = "".join(f'<vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>' for x, y, z in V)
    fx = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in inv.reshape(-1, 3)
                 if a != b and b != c and a != c)
    pkg = "http://schemas.openxmlformats.org/package/2006"
    head = '<?xml version="1.0" encoding="UTF-8"?>\n'
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", head + f'<Types xmlns="{pkg}/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                   '</Types>')
        z.writestr("_rels/.rels", head + f'<Relationships xmlns="{pkg}/relationships"><Relationship Id="rel0" '
                   'Target="/3D/3dmodel.model" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
                   '</Relationships>')
        z.writestr("3D/3dmodel.model", head + f'<model unit="millimeter" xml:lang="en-US" xmlns="{_CORE}"><resources>'
                   f'<object id="1" name={quoteattr(name)} type="model"><mesh><vertices>{vx}</vertices>'
                   f'<triangles>{fx}</triangles></mesh></object></resources>'
                   '<build><item objectid="1"/></build></model>')


def is_3mf(path):
    return str(path).lower().endswith(".3mf")


# ------------------------------------------------------------------ analysis

@dataclass
class Orientation:
    up: np.ndarray            # direction in the model that becomes +Z
    support_area: float       # mm2 of surface that needs support
    support_volume: float     # mm3, rough: overhangs projected down to the plate
    height: float             # mm
    contact_area: float       # mm2 resting flat on the plate


def faces_of(tri):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1)
    return tri, n / np.maximum(ln, 1e-30)[:, None], ln / 2


def evaluate(faces, up, angle=45.0):
    """angle: steepest overhang, measured from vertical, that prints without support."""
    tri, n, area = faces
    up = np.asarray(up, float) / np.linalg.norm(up)
    nz, z = n @ up, tri @ up
    low, high = z.min(), z.max()
    on_plate = z.max(1) - low < max(1e-3, 1e-5 * (high - low))
    over = (nz < -np.sin(np.radians(angle)) - 1e-6) & ~on_plate
    return Orientation(up, float(area[over].sum()),
                       float((area * -nz * (z.mean(1) - low))[over].sum()),
                       float(high - low), float(area[on_plate & (nz < -0.99)].sum()))


def candidates(faces, sphere=120, flats=24):
    """Six axes, the largest flat faces placed on the plate, and an even spread."""
    _, n, area = faces
    dirs = [*np.eye(3), *-np.eye(3)]
    _, inv = np.unique(np.round(n * 50).astype(int), axis=0, return_inverse=True)
    inv = inv.ravel()
    total = np.bincount(inv, area)
    mean = np.stack([np.bincount(inv, area * n[:, a]) for a in range(3)], 1)
    dirs += [-mean[i] for i in np.argsort(total)[::-1][:flats]]
    i = np.arange(sphere) + 0.5
    phi, theta = np.arccos(1 - 2 * i / sphere), np.pi * (1 + 5 ** 0.5) * i
    dirs += list(np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1))
    kept = []
    for d in dirs:
        ln = np.linalg.norm(d)
        if ln > 1e-12 and all(d @ k / ln < 0.9995 for k in kept):
            kept.append(d / ln)
    return kept


def suggest(tri, angle=45.0, count=3):
    """Best orientations, clearly different from each other, best first."""
    faces = faces_of(tri)
    flat_enough = min(25.0, 0.01 * faces[2].sum())
    found = [evaluate(faces, d, angle) for d in candidates(faces)]
    found.sort(key=lambda o: (o.contact_area < flat_enough, round(o.support_volume), o.height))
    best = []
    for o in found:
        if len(best) < count and all(o.up @ b.up < 0.97 for b in best):
            best.append(o)
    return best


def rotation_to_z(up):
    """Rotation matrix R with R @ up = (0, 0, 1)."""
    x, y, c = np.asarray(up, float) / np.linalg.norm(up)
    if c < -1 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, 0, -x], [0, 0, -y], [x, y, 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def place(tri, up):
    """Rotate so that up is +Z, centre in XY and set on the plate at Z = 0."""
    t = tri @ rotation_to_z(up).T
    lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
    return t - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]


# ------------------------------------------------------------------ command line

def main(argv=None):
    ap = argparse.ArgumentParser(prog="print-orient", description="Suggest print orientations with little support.")
    ap.add_argument("input", help="STL or 3MF model")
    ap.add_argument("-o", "--output", help="save the chosen orientation as .stl or .3mf")
    ap.add_argument("--angle", type=float, default=45.0, help="overhang from vertical that needs no support (45)")
    ap.add_argument("--count", type=int, default=3, help="number of suggestions (3)")
    ap.add_argument("--pick", type=int, default=1, help="which suggestion to save (1)")
    a = ap.parse_args(argv)
    try:
        tri = read_3mf(a.input) if is_3mf(a.input) else read_stl(a.input)
        if not len(tri):
            raise ValueError("The model has no triangles")
        now = evaluate(faces_of(tri), (0, 0, 1), a.angle)
        best = suggest(tri, a.angle, a.count)
        if a.output and not 1 <= a.pick <= len(best):
            raise ValueError(f"--pick must be between 1 and {len(best)}")
    except (OSError, KeyError, ValueError, ET.ParseError, zipfile.BadZipFile) as e:
        sys.exit(f"ERROR: {e}")

    def show(label, o):
        print(f"{label:8s} up ({o.up[0]:+.2f}, {o.up[1]:+.2f}, {o.up[2]:+.2f})  support {o.support_volume / 1000:8.2f} cm3  "
              f"overhang {o.support_area / 100:7.2f} cm2  height {o.height:6.1f} mm  contact {o.contact_area / 100:6.2f} cm2")

    show("now", now)
    for i, o in enumerate(best, 1):
        show(str(i), o)
    if a.output:
        out = place(tri, best[a.pick - 1].up)
        write_3mf(a.output, out, Path(a.input).stem) if is_3mf(a.output) else write_stl(a.output, out)
        print("saved:", a.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
