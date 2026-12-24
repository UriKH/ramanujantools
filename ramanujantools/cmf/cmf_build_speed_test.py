"""
Tests of the trajectory-matrix build cost in `CMF.trajectory_matrix` (R103).

The symbolic build converts every axis matrix to FLINT once per CMF (not at every unit step), computes the CMF's free
symbols once (not at every `ctx()` call), and multiplies the step matrices in a FLINT context that holds only the
symbols left after the substitution (the trajectory symbol, the walk symbol, parameters and unsubstituted axes), not
every axis of the CMF.  The resulting matrix must stay exactly the same.
"""

from unittest import mock

import pytest
import sympy as sp
from sympy.abc import n, x, y

from ramanujantools import Matrix, Position
from ramanujantools.cmf import CMF, pFq, known_cmfs
from ramanujantools.flint_core import SymbolicMatrix


def _ray(cmf, values):
    return Position(dict(zip(sorted(cmf.axes(), key=str), values)))


def _fresh(cmf):
    CMF._calculate_diagonal_matrix.cache_clear()
    return cmf


def _unit_path_matrix(cmf, trajectory, start):
    """The sympy product of the axis matrices along the unit path of `trajectory` taken axis by axis (sorted order),
    substituted at `start + n * trajectory`, factored entry by entry.  Independent of the FLINT build."""
    symbolic_start = cmf.trajectory_substitution(trajectory, start, n)
    position = Position(symbolic_start)
    result = Matrix.eye(cmf.rank())
    for axis in sorted(cmf.axes(), key=str):
        step = 1 if trajectory[axis] > 0 else -1
        for _ in range(abs(trajectory[axis])):
            result *= cmf.M(axis, step > 0).subs(position)
            position[axis] += step
    return result.factor()


CASES = [
    # (cmf factory, trajectory, start): integer start, rational start (fmpq context), negative steps, parameters
    (lambda: pFq(3, 2, 1), (2, 1, -1, 1, 2), (1, 2, 3, 4, 5)),
    (lambda: pFq(2, 1, sp.Rational(1, 2)), (2, 1, 3), (sp.Rational(1, 2), 1, sp.Rational(3, 2))),
    (lambda: known_cmfs.e(), (3, -2), (1, 4)),
    (lambda: known_cmfs.cmf1(), (2, 1), (1, 2)),
]


@pytest.mark.parametrize("factory, trajectory, start", CASES)
def test_trajectory_matrix_matches_unit_path_product(factory, trajectory, start):
    cmf = _fresh(factory())
    matrix = cmf.trajectory_matrix(_ray(cmf, trajectory), _ray(cmf, start))
    assert matrix == _unit_path_matrix(cmf, _ray(cmf, trajectory), _ray(cmf, start))


@pytest.mark.parametrize(
    "factory, trajectory, start",
    CASES
    + [
        (lambda: pFq(3, 2, 1), (4, -3, 5, 2, -4), (1, 2, 1, 3, 2)),
        (lambda: pFq(3, 2, 1), (-1, 1, 2, 3, -1), (1, 2, 1, 3, 2)),  # pole on the first path: planned
    ],
)
def test_reduced_context_gives_identical_matrix(monkeypatch, factory, trajectory, start):
    # the same build with every product in the CMF's full context (the old arithmetic) gives the same srepr
    cmf = _fresh(factory())
    reduced = cmf.trajectory_matrix(_ray(cmf, trajectory), _ray(cmf, start))
    _fresh(cmf)
    monkeypatch.setattr(CMF, "_work_ctx", lambda self, position: self.ctx(position), raising=False)
    full = cmf.trajectory_matrix(_ray(cmf, trajectory), _ray(cmf, start))
    assert [sp.srepr(cell) for cell in reduced] == [sp.srepr(cell) for cell in full]


def test_axis_matrices_converted_once_per_cmf(monkeypatch):
    cmf = _fresh(pFq(3, 2, 1))
    calls = []
    original = SymbolicMatrix.from_sympy

    def counting(matrix, ctx):
        calls.append(ctx)
        return original(matrix, ctx)

    monkeypatch.setattr(SymbolicMatrix, "from_sympy", staticmethod(counting))
    # 5 axes, each walked in one direction only: at most one conversion per (axis, sign)
    cmf.trajectory_matrix(_ray(cmf, (4, -3, 5, 2, -4)), _ray(cmf, (1, 2, 1, 3, 2)))
    first = len(calls)
    assert first <= 5
    # a second ray reuses them
    _fresh(cmf)
    cmf.trajectory_matrix(_ray(cmf, (2, -1, 3, 1, -2)), _ray(cmf, (2, 2, 1, 4, 3)))
    assert len(calls) == first


def test_free_symbols_computed_once_per_cmf():
    cmf = _fresh(pFq(3, 2, 1))
    cmf.free_symbols()
    with mock.patch.object(
        Matrix, "free_symbols", new_callable=mock.PropertyMock
    ) as free_symbols:
        cmf.trajectory_matrix(_ray(cmf, (4, -3, 5, 2, -4)), _ray(cmf, (1, 2, 1, 3, 2)))
        assert free_symbols.call_count == 0


def test_free_symbols_cache_not_pickled():
    import pickle

    cmf = pFq(2, 1, sp.Rational(1, 2))
    symbols = cmf.free_symbols()
    loaded = pickle.loads(pickle.dumps(cmf))
    assert loaded.free_symbols() == symbols
    assert "_free_symbols_cache" not in loaded.__getstate__()


@pytest.mark.parametrize(
    "factory, trajectory, start, allowed",
    [
        (lambda: pFq(3, 2, 1), (4, -3, 5, 2, -4), (1, 2, 1, 3, 2), {"n", "walk"}),
        (lambda: known_cmfs.cmf1(), (3, 2), (1, 2), {"n", "walk", "c0", "c1", "c2", "c3"}),
    ],
)
def test_products_use_only_the_remaining_symbols(monkeypatch, factory, trajectory, start, allowed):
    cmf = _fresh(factory())
    contexts = set()
    original = SymbolicMatrix.__mul__

    def recording(self, other):
        contexts.add(tuple(self.ctx.names()))
        return original(self, other)

    monkeypatch.setattr(SymbolicMatrix, "__mul__", recording)
    cmf.trajectory_matrix(_ray(cmf, trajectory), _ray(cmf, start))
    assert contexts
    assert all(set(names) <= allowed for names in contexts), contexts


def test_partial_start_keeps_free_axes():
    # a start that fixes only some axes leaves the others symbolic: they stay in the product's context
    cmf = _fresh(known_cmfs.e())
    trajectory = Position({x: 2, y: 1})
    start = Position({x: 1})
    matrix = cmf.trajectory_matrix(trajectory, start)
    expected = _unit_path_matrix(cmf, trajectory, start)
    assert matrix == expected
    assert y in matrix.free_symbols


def test_symbolic_matrix_compose_into_smaller_context():
    cmf = pFq(2, 1, sp.Rational(1, 2))
    axes = sorted(cmf.axes(), key=str)
    position = Position({axes[0]: 1 + 2 * n, axes[1]: 3 - n, axes[2]: sp.Rational(1, 2) + n})
    ctx = cmf.ctx(position)
    matrix = SymbolicMatrix.from_sympy(cmf.M(axes[0]), ctx)
    small = cmf._work_ctx(position)
    assert set(small.names()) == {"n", "walk"}
    composed = matrix.compose_into(position, small)
    assert composed.ctx is small
    assert composed.to_rt() == matrix.subs(position).to_rt()


def test_single_repetition_blocks_built_without_walk_symbol(monkeypatch):
    # every diagonal block of this ray is walked once: no product needs the walk symbol
    cmf = _fresh(pFq(3, 2, 1))
    walk = str(CMF.walk_symbol())
    with_walk = []
    original = SymbolicMatrix.__mul__

    def recording(self, other):
        if isinstance(other, SymbolicMatrix) and walk in self.ctx.names():
            index = self.ctx.names().index(walk)
            for matrix in (self, other):
                if any(p.degrees()[index] > 0 for p in matrix.polynomials if p != 0):
                    with_walk.append(matrix)
        return original(self, other)

    monkeypatch.setattr(SymbolicMatrix, "__mul__", recording)
    cmf.trajectory_matrix(_ray(cmf, (1, 2, 3, 4, 5)), _ray(cmf, (1, 2, 1, 3, 2)))
    assert with_walk == []


def test_single_block_with_pole_falls_back_to_walk_symbol(monkeypatch):
    # start on the poles x = y: a once-walked block meets a pole at walk = 0 and is built with the walk symbol
    cmf = _fresh(pFq(3, 2, 1))
    trajectory, start = _ray(cmf, (4, 2, 8, 1, 13)), _ray(cmf, (1, 1, 1, 1, 1))
    results = []
    original = getattr(CMF, "_single_block", None)
    assert original is not None

    def spy(self, *args):
        results.append(original(self, *args))
        return results[-1]

    monkeypatch.setattr(CMF, "_single_block", spy)
    matrix = cmf.trajectory_matrix(trajectory, start)
    assert None in results
    monkeypatch.setattr(CMF, "_single_block", lambda self, *args: None)
    _fresh(cmf)
    assert matrix == cmf.trajectory_matrix(trajectory, start)
