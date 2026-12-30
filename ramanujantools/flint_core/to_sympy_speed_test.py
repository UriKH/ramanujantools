"""R110: the last step of a trajectory-matrix build (FLINT -> SymPy) builds each factored entry with one SymPy
multiplication and converts polynomials without constructing a sympy.Poly; values stay the same."""
import flint
import pytest
import sympy as sp
from sympy.abc import n, x, y

from ramanujantools import Matrix
from ramanujantools.flint_core import SymbolicMatrix, flint_ctx
from ramanujantools.flint_core.context import flint_to_sympy


def _count_expr_mul(monkeypatch):
    calls = []
    original = sp.Expr.__mul__

    def counting(self, other):
        # Products of two non-number expressions; one Mul multiplies numbers into terms internally.
        if not (self.is_Number or getattr(other, "is_Number", True)):
            calls.append(1)
        return original(self, other)

    monkeypatch.setattr(sp.Expr, "__mul__", counting)
    return calls


@pytest.mark.parametrize("fmpz", [True, False])
def test_flint_to_sympy_multiplies_factors_once(monkeypatch, fmpz):
    ctx = flint_ctx({x, y}, fmpz)
    a, b = ctx.gens()
    poly = 6 * (a + 1) ** 2 * (a + b + 2) * (a - b)
    expected = sp.factor(6 * (x + 1) ** 2 * (x + y + 2) * (x - y))
    calls = _count_expr_mul(monkeypatch)
    result = flint_to_sympy(poly)
    assert calls == []
    assert sp.expand(result - expected) == 0


def test_polynomial_conversion_does_not_build_sympy_poly(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("sympy.Poly built")

    monkeypatch.setattr(sp.Poly, "from_dict", refuse)
    for fmpz in (True, False):
        ctx = flint_ctx({x, y}, fmpz)
        a, b = ctx.gens()
        poly = 3 * a**2 * b - 7 * b + 5 if fmpz else a**2 * b / 3 - 7 * b + flint.fmpq(5, 2)
        expected = 3 * x**2 * y - 7 * y + 5 if fmpz else x**2 * y / 3 - 7 * y + sp.Rational(5, 2)
        assert flint_to_sympy(poly, factor=False) == expected
        assert flint_to_sympy(ctx.constant(0), factor=False) == 0


def _matrix():
    return Matrix(
        [
            [-(n + 1) * (2 * n + 3), n**2 - 4, (n - 1) / (3 * n + 2)],
            [5 * (n + 2) ** 2 / (n - 7), -6, n**3 + n + 1],
            [n / 2, (n + 5) * (n - 5), 1 / ((n + 1) * (n + 2))],
        ]
    )


@pytest.mark.parametrize("fmpz", [True, False])
def test_factored_entries_keep_their_values(fmpz):
    matrix = _matrix()
    symbolic = SymbolicMatrix.from_sympy(matrix, flint_ctx(matrix.free_symbols, fmpz))
    walked = symbolic.walk({n: 1}, 3, {n: n})
    expected = matrix * matrix.subs({n: n + 1}) * matrix.subs({n: n + 2})
    for got, want in zip(walked.factor(), expected):
        assert sp.cancel(got - want) == 0


def test_to_rt_builds_each_factored_entry_with_one_multiplication(monkeypatch):
    matrix = _matrix()
    symbolic = SymbolicMatrix.from_sympy(matrix, flint_ctx(matrix.free_symbols, True)) * 6
    calls = _count_expr_mul(monkeypatch)
    symbolic.factor()
    assert calls == []
