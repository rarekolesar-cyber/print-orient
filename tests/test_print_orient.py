import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import print_orient as P  # noqa: E402


def box(size, at=(0, 0, 0)):
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * size + at
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return v[np.array(f)]


def mushroom():
    """Wide cap above a thin stem: prints best upside down."""
    return np.concatenate([box((60, 60, 10), (0, 0, 40)), box((10, 10, 40), (25, 25, 0))])


def test_support_of_a_known_overhang():
    o = P.evaluate(P.faces_of(box((60, 60, 10), (0, 0, 40))), (0, 0, 1))
    assert o.support_volume == 0 and o.contact_area == pytest.approx(3600)
    o = P.evaluate(P.faces_of(mushroom()), (0, 0, 1))
    assert o.support_area == pytest.approx(3600) and o.support_volume == pytest.approx(3600 * 40)


def test_best_orientation_turns_the_mushroom_over():
    tri = mushroom()
    best = P.suggest(tri)[0]
    assert np.allclose(best.up, [0, 0, -1])
    placed = P.place(tri, best.up)
    assert placed[:, :, 2].min() == pytest.approx(0)
    assert P.evaluate(P.faces_of(placed), (0, 0, 1)).contact_area == pytest.approx(3600)


def test_angle_limit():
    t = np.radians(44), np.radians(46)
    for a, needs in zip(t, (False, True)):
        n = np.array([np.cos(a), 0, -np.sin(a)])
        tri = box((10, 10, 1)) + [0, 0, 50]
        R = P.rotation_to_z(-n).T
        tri = np.concatenate([tri @ np.linalg.inv(R).T, box((1, 1, 1), (0, 0, -200))])
        o = P.evaluate(P.faces_of(tri), (0, 0, 1))
        assert (o.support_area > 90) == needs


@pytest.mark.parametrize("up", [(0, 0, 1), (0, 0, -1), (1, 2, 3), (-1, 0.1, -0.99)])
def test_rotation(up):
    R = P.rotation_to_z(up)
    assert np.allclose(R @ np.array(up) / np.linalg.norm(up), [0, 0, 1])
    assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)


@pytest.mark.parametrize("ext", ["stl", "3mf"])
def test_files_round_trip(tmp_path, ext):
    src, dst = tmp_path / "in.stl", tmp_path / f"out.{ext}"
    P.write_stl(src, mushroom())
    assert P.main([str(src), "-o", str(dst)]) == 0
    tri = P.read_3mf(dst) if ext == "3mf" else P.read_stl(dst)
    assert len(tri) == 24
    assert np.allclose(np.ptp(tri.reshape(-1, 3), axis=0), [60, 60, 50])


def test_3mf_units_and_transforms(tmp_path):
    f = tmp_path / "a.3mf"
    P.write_3mf(f, box((1, 1, 1)))
    with zipfile.ZipFile(f) as z:
        files = {n: z.read(n).decode() for n in z.namelist()}
    files["3D/3dmodel.model"] = files["3D/3dmodel.model"].replace('"millimeter"', '"inch"').replace(
        'objectid="1"', 'objectid="1" transform="2 0 0 0 1 0 0 0 1 5 0 0"')
    with zipfile.ZipFile(f, "w") as z:
        for n, s in files.items():
            z.writestr(n, s)
    p = P.read_3mf(f).reshape(-1, 3)
    assert np.allclose(p.min(0), [127, 0, 0]) and np.allclose(p.max(0), [177.8, 25.4, 25.4])
