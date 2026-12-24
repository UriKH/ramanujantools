"""
Tests of the pole-aware path planning in `CMF.trajectory_matrix` (`CMF._plan_trajectory`).

When a unit step of the first path hits a pole (an axis-matrix denominator that vanishes identically along the
trajectory), the trajectory matrix used to be searched by trying block and axis permutations one by one, which
blows up on large CMFs (Meijer-G G^{5,2}_{5,5}(1): more than 10 minutes for one ray).  The plan picks a pole-free
path at once; the result must be exactly the matrix the old search gives.
"""

import signal

import pytest
import sympy as sp
from flint import fmpq
from sympy.abc import n

from ramanujantools import Position
from ramanujantools.cmf import CMF, MeijerG, pFq
from ramanujantools.flint_core import NumericMatrix, SymbolicMatrix


def _old_search(monkeypatch):
    """Disable the plan, which leaves exactly the old exhaustive permutation search."""
    monkeypatch.setattr(CMF, "_plan_trajectory", lambda *args: None, raising=False)
    monkeypatch.setattr(
        CMF, "_plan_diagonal_ordering", lambda *args: None, raising=False
    )


def _ray(cmf, values):
    return Position(dict(zip(sorted(cmf.axes(), key=str), values)))


def _count_products(monkeypatch):
    counter = {"products": 0}
    original = SymbolicMatrix.__mul__

    def counting(self, other):
        counter["products"] += 1
        return original(self, other)

    monkeypatch.setattr(SymbolicMatrix, "__mul__", counting)
    return counter


def _unit_path_product(cmf, start, trajectory):
    """
    Exact product of the axis matrices along some unit-step path from `start` by `trajectory` (numeric points),
    found by a depth-first search that skips steps whose matrix has a pole.  Independent of `trajectory_matrix`.
    """
    axes = sorted(cmf.axes(), key=str)
    lambdas = {}

    def step(axis, sign, point):
        if (axis, sign) not in lambdas:
            lambdas[(axis, sign)] = NumericMatrix.lambda_from_rt(cmf.M(axis, sign))
        try:
            return lambdas[(axis, sign)](point)
        except ZeroDivisionError:
            return None

    dead_ends = set()
    total = {axis: trajectory[axis] for axis in axes}

    def search(point, remaining):
        if not any(remaining.values()):
            return NumericMatrix.eye(cmf.rank())
        key = tuple(remaining[axis] for axis in axes)
        if key in dead_ends:
            return None
        order = sorted(
            axes, key=lambda axis: -abs(remaining[axis]) / max(abs(total[axis]), 1)
        )
        for axis in order:
            if remaining[axis] == 0:
                continue
            sign = remaining[axis] > 0
            matrix = step(axis, sign, point)
            if matrix is None:
                continue
            delta = 1 if sign else -1
            rest = search(
                {**point, axis: point[axis] + delta},
                {**remaining, axis: remaining[axis] - delta},
            )
            if rest is not None:
                return matrix * rest
        dead_ends.add(key)
        return None

    result = search(dict(start), total)
    assert result is not None, "no pole-free unit path"
    return result


def test_pfq_pole_ray_identical_to_old_search(monkeypatch):
    # 3F2(1): x0+x1+x2-y0-y1 is constant along this ray; the old search needs 104 retries
    cmf = pFq(3, 2, 1)
    trajectory = _ray(cmf, (-1, 1, 2, 3, -1))
    start = _ray(cmf, (1, 2, 1, 3, 2))
    planned = cmf.trajectory_matrix(trajectory, start)
    cmf._calculate_diagonal_matrix.cache_clear()
    _old_search(monkeypatch)
    old = cmf.trajectory_matrix(trajectory, start)
    assert planned == old
    assert [sp.srepr(cell) for cell in planned] == [sp.srepr(cell) for cell in old]


def test_pfq_pole_ray_needs_few_products(monkeypatch):
    cmf = pFq(3, 2, 1)
    cmf._calculate_diagonal_matrix.cache_clear()
    counter = _count_products(monkeypatch)
    cmf.trajectory_matrix(_ray(cmf, (-1, 1, 2, 3, -1)), _ray(cmf, (1, 2, 1, 3, 2)))
    # L1 = 8 unit steps; the old search needed 104 retries and several hundred products
    assert counter["products"] <= 60


def test_pfq_pole_free_ray_does_not_plan(monkeypatch):
    cmf = pFq(3, 2, 1)

    def fail(*args):
        raise AssertionError("planned a pole-free ray")

    monkeypatch.setattr(CMF, "_plan_trajectory", fail, raising=False)
    monkeypatch.setattr(CMF, "_plan_diagonal_ordering", fail, raising=False)
    cmf.trajectory_matrix(_ray(cmf, (1, 2, 1, 3, 2)), _ray(cmf, (1, 1, 1, 2, 2)))


@pytest.mark.parametrize(
    "trajectory",
    [
        (11, 12, -16, -17, 10, 0, 1, 2, -1, -2),  # the zeta(3) record ray, pole-free first path
        (4, 5, -4, -6, 3, 1, 1, 0, 1, -1),  # old search: 24 block-order retries
    ],
)
def test_meijer_g_rays_identical_to_old_search(monkeypatch, trajectory):
    cmf = MeijerG(5, 2, 5, 5, 1)
    ray = _ray(cmf, trajectory)
    start = _ray(cmf, (1, 1, 0, 0, 2, 0, 0, 0, 0, 0))
    planned = cmf.trajectory_matrix(ray, start)
    cmf._calculate_diagonal_matrix.cache_clear()
    _old_search(monkeypatch)
    old = cmf.trajectory_matrix(ray, start)
    assert [sp.srepr(cell) for cell in planned] == [sp.srepr(cell) for cell in old]


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="needs SIGALRM")
def test_meijer_g_pole_ray_builds_quickly_and_exactly():
    # G^{5,2}_{5,5}(1), Sigma a = Sigma b: the old search ran for more than 10 minutes on this ray
    cmf = MeijerG(5, 2, 5, 5, 1)
    trajectory = _ray(cmf, (5, 8, -7, -10, 5, -1, 5, 1, 0, -2))
    start = _ray(cmf, (1, 1, 0, 0, 2, 0, 0, 0, 0, 0))

    def timeout(*args):
        raise TimeoutError("trajectory_matrix took more than 60 s")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(60)
    try:
        matrix = cmf.trajectory_matrix(trajectory, start)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)

    at = NumericMatrix.lambda_from_rt(matrix)
    for value in (sp.Rational(1, 3), sp.Rational(-7, 5)):
        point = {
            axis: fmpq(int(v.p), int(v.q))
            for axis, v in (
                (axis, sp.Rational(start[axis] + value * trajectory[axis]))
                for axis in cmf.axes()
            )
        }
        assert at({n: fmpq(value.p, value.q)}) == _unit_path_product(
            cmf, point, trajectory
        )


def test_plan_budget_exhausted_falls_back_to_old_search(monkeypatch):
    # a plan that needs more than PLAN_MAX_POLE_TESTS pole tests gives up; the old search then gives the same matrix
    cmf = pFq(3, 2, 1)
    trajectory = _ray(cmf, (-1, 1, 2, 3, -1))
    start = _ray(cmf, (1, 2, 1, 3, 2))
    _old_search(monkeypatch)
    old = cmf.trajectory_matrix(trajectory, start)
    monkeypatch.undo()
    cmf._calculate_diagonal_matrix.cache_clear()

    monkeypatch.setattr(CMF, "PLAN_MAX_POLE_TESTS", 1, raising=False)
    plans = []
    original = CMF._plan_trajectory

    def spy(self, *args):
        plans.append(original(self, *args))
        return plans[-1]

    monkeypatch.setattr(CMF, "_plan_trajectory", spy)
    capped = cmf.trajectory_matrix(trajectory, start)
    assert plans == [None]
    assert [sp.srepr(cell) for cell in capped] == [sp.srepr(cell) for cell in old]


def test_no_pole_free_path_raises_like_old_search(monkeypatch):
    # every path of the old search hits a pole here; the plan finds none either and the old error is raised
    cmf = pFq(3, 2, 1)
    trajectory = _ray(cmf, (1, -2, 0, -2, 1))
    start = _ray(cmf, (1, 2, 1, 3, 2))
    with pytest.raises(ZeroDivisionError):
        cmf.trajectory_matrix(trajectory, start)
    cmf._calculate_diagonal_matrix.cache_clear()
    _old_search(monkeypatch)
    with pytest.raises(ZeroDivisionError):
        cmf.trajectory_matrix(trajectory, start)


def test_planned_matrix_at_integer_points():
    # the plan tests poles at a generic n, but the walk uses integer n: M(k) must equal an exact unit-step product
    # from start + k*T to start + (k+1)*T wherever both are defined (same rational function, path independence).
    # At some integer k every unit path hits a pole that cancels in M(k); those k are skipped.
    cmf = pFq(3, 2, 1)
    trajectory = _ray(cmf, (-1, 1, 2, 3, -1))
    start = _ray(cmf, (1, 2, 1, 3, 2))
    matrix = cmf.trajectory_matrix(trajectory, start)
    at = NumericMatrix.lambda_from_rt(matrix)
    checked = 0
    for k in range(6):
        try:
            value = at({n: fmpq(k)})
        except ZeroDivisionError:  # M(n) itself has a pole at n = k (the same for every path)
            continue
        point = {axis: fmpq(int(start[axis] + k * trajectory[axis])) for axis in cmf.axes()}
        try:
            expected = _unit_path_product(cmf, point, trajectory)
        except AssertionError:  # every unit path hits an integer pole that M(k) itself does not have
            continue
        assert value == expected
        checked += 1
    assert checked >= 2


def test_pole_ray_with_sympy_integer_steps(monkeypatch):
    # RD passes sympy Integers; fmpq + sympy.Integer is a sympy Rational, which FLINT cannot evaluate
    cmf = pFq(3, 2, 1)
    axes = sorted(cmf.axes(), key=str)
    trajectory = Position(dict(zip(axes, map(sp.Integer, (-1, 1, 2, 3, -1)))))
    start = Position(dict(zip(axes, map(sp.Integer, (1, 2, 1, 3, 2)))))
    planned = cmf.trajectory_matrix(trajectory, start)
    cmf._calculate_diagonal_matrix.cache_clear()
    _old_search(monkeypatch)
    old = cmf.trajectory_matrix(trajectory, start)
    assert [sp.srepr(cell) for cell in planned] == [sp.srepr(cell) for cell in old]


def test_diagonal_pole_with_sympy_integer_steps(monkeypatch):
    # a simple diagonal (all |steps| <= 1) whose first ordering meets a pole: the axis-ordering plan runs
    cmf = pFq(4, 3, 1)
    axes = sorted(cmf.axes(), key=str)
    trajectory = Position(dict(zip(axes, map(sp.Integer, (1, 0, 1, -1, -1, 1, 0)))))
    start = Position(dict(zip(axes, map(sp.Integer, (2, 1, 1, 1, 2, 2, 2)))))
    plans = []
    original = CMF._plan_diagonal_ordering

    def spy(self, *args):
        plans.append(original(self, *args))
        return plans[-1]

    monkeypatch.setattr(CMF, "_plan_diagonal_ordering", spy)
    planned = cmf.trajectory_matrix(trajectory, start)
    monkeypatch.undo()
    cmf._calculate_diagonal_matrix.cache_clear()
    _old_search(monkeypatch)
    old = cmf.trajectory_matrix(trajectory, start)
    assert [sp.srepr(cell) for cell in planned] == [sp.srepr(cell) for cell in old]


@pytest.mark.parametrize("failing", ["_is_pole_free", "_generic_point"])
def test_any_planning_error_falls_back_to_old_search(monkeypatch, failing):
    # planning must never fail where the old search succeeds: any exception in it means "no plan"
    cmf = pFq(3, 2, 1)
    trajectory = _ray(cmf, (-1, 1, 2, 3, -1))
    start = _ray(cmf, (1, 2, 1, 3, 2))
    _old_search(monkeypatch)
    old = cmf.trajectory_matrix(trajectory, start)
    monkeypatch.undo()
    cmf._calculate_diagonal_matrix.cache_clear()

    def broken(*args, **kwargs):
        raise RuntimeError("planning failure")

    monkeypatch.setattr(CMF, failing, broken)
    planned = cmf.trajectory_matrix(trajectory, start)
    assert [sp.srepr(cell) for cell in planned] == [sp.srepr(cell) for cell in old]


@pytest.mark.parametrize("error", [TimeoutError, MemoryError])
def test_planning_timeouts_are_not_swallowed(monkeypatch, error):
    # a caller's time limit (e.g. SIGALRM raising TimeoutError) or a MemoryError must stop the build, not start the
    # unbounded old search
    cmf = pFq(3, 2, 1)

    def raising(*args, **kwargs):
        raise error("limit")

    monkeypatch.setattr(CMF, "_is_pole_free", raising)
    with pytest.raises(error):
        cmf.trajectory_matrix(_ray(cmf, (-1, 1, 2, 3, -1)), _ray(cmf, (1, 2, 1, 3, 2)))
