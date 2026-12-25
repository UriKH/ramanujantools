from __future__ import annotations

import itertools
from functools import lru_cache

import sympy as sp
from flint import fmpq, fmpz_mpoly_ctx
from sympy.abc import n
from sympy.printing.defaults import Printable

from ramanujantools import Position, Matrix, Limit
from ramanujantools.flint_core import (
    NumericMatrix,
    SymbolicMatrix,
    FlintContext,
    flint_ctx,
)

from ramanujantools.utils import batched, Batchable


def _is_integer_polynomial(value) -> bool:
    """
    Whether `value` is a polynomial with integer coefficients in its free symbols (exact, no `sp.simplify`;
    a cheaper `Position.is_polynomial` for the linear positions of a walk).
    """
    value = sp.sympify(value)
    if value.is_Number:
        return bool(value.is_Integer)
    try:
        polynomial = sp.Poly(value, *sorted(value.free_symbols, key=str))
    except sp.PolynomialError:
        return False
    return all(coefficient.is_Integer for coefficient in polynomial.coeffs())


def _as_fmpq(value) -> fmpq:
    """A rational number (fmpq, int, sympy Rational/Integer, ...) as `flint.fmpq`."""
    if isinstance(value, fmpq):
        return value
    value = sp.Rational(value)
    return fmpq(int(value.p), int(value.q))


class _PlanBudgetExceeded(Exception):
    """The pole-aware path plan used up `CMF.PLAN_MAX_POLE_TESTS`; the caller falls back to the old search."""


class CMF(Printable):
    r"""
    Represents a Conservative Matrix Field (CMF).

    A CMF is defined by a set of axes and their relevant matrices that satisfy the perservation quality:
    for every two axes x and y, $Mx(x, y) \cdot My(x+1, y) = My(x, y) \cdot Mx(x, y+1)$.
    """

    #: Upper bound on the pole tests (one denominator evaluation each, ~10 µs) of one path plan.  A plan that needs
    #: more gives up and the old exhaustive search runs, so planning never costs more than this bound on top of the
    #: old behaviour.  Measured need: at most ~2e5 tests (G^{5,2}_{5,5}(1), L1 up to 486, starts on many poles).
    PLAN_MAX_POLE_TESTS = 2_000_000

    def __init__(
        self,
        matrices: dict[sp.Symbol, Matrix],
        _negative_matrices_cache: dict[sp.Symbol, Matrix] | None = None,
        validate: bool = True,
    ):
        """
        Initializes a CMF with `Mx` and `My` matrices.

        Args:
            matrices: The CMF matrices as a dict,
                where the keys are the axes of the CMF and their values are the corresponding matrices.

        Raises:
            ValueError: if one of the matrices contain the symbol n, which is recserved for PCF conversions.
        """
        self.matrices = matrices
        self._negative_matrices_cache = _negative_matrices_cache or {}
        if n in self.matrices.keys():
            raise ValueError(
                "Do not use symbol n as an axis, it's reserved for companion conversions"
            )
        self.validate_matrices_same_dimension()
        if validate:
            self.validate_conserving()
            self.validate_negative_cache()

    def __hash__(self) -> int:
        return hash(frozenset(self.matrices.items()))

    def __eq__(self, other) -> bool:
        return self.matrices == other.matrices

    def __repr__(self) -> str:
        return f"CMF({self.matrices})"

    def _latex(self, printer) -> str:
        lines = []
        for axis in sorted(self.axes(), key=str):
            lines.append(
                f"{printer.doprint(axis)} \\mapsto {printer.doprint(self.M(axis))}"
            )
        return r"\begin{array}{l}" + r"\\ ".join(lines) + r"\end{array}"

    def __getstate__(self):
        return self.matrices

    def __setstate__(self, state):
        self.matrices = state
        self._negative_matrices_cache = {}

    def _are_conserving(
        self,
        x: sp.Symbol,
        y: sp.Symbol,
    ) -> bool:
        ctx = self.ctx(Position({x: 0, y: 0}))
        Mx = SymbolicMatrix.from_sympy(self.M(x, True), ctx)
        My = SymbolicMatrix.from_sympy(self.M(y, True), ctx)
        Mxy = Mx * My.subs({x: x + 1})
        Myx = My * Mx.subs({y: y + 1})
        return Mxy == Myx

    def validate_conserving(self) -> None:
        """
        Validates that all of the matrices of the CMF are conserving.
        Raises:
            ValueError: if two matrices or more are not conserving.
        """
        for x, y in itertools.combinations(self.matrices.keys(), 2):
            if not self._are_conserving(x, y):
                raise ValueError(f"M({x}) and M({y}) matrices are not conserving!")

    def validate_matrices_same_dimension(self) -> None:
        """
        Validates that all of the matrices of the CMF have the same dimensions.
        Raises:
            ValueError: in case the matrices are not conserving.
        """
        expected_N = self.rank()
        for symbol, matrix in self.matrices.items():
            if not expected_N == matrix.rows and expected_N == matrix.cols:
                raise ValueError(
                    f"M({symbol}) is of dimension {matrix.rows}x{matrix.cols}, expected {expected_N}x{expected_N}"
                )

    def validate_negative_cache(self) -> None:
        """
        Validates all the matrices in the negative matrices cache.
        """
        ctx = self.ctx()
        for key, inverse_matrix in self._negative_matrices_cache.items():
            M = SymbolicMatrix.from_sympy(self.M(key, True), ctx)
            m_inv = SymbolicMatrix.from_sympy(inverse_matrix, ctx)
            if not (
                SymbolicMatrix.eye(self.rank(), ctx) == (M.subs({key: key - 1}) * m_inv)
            ):
                raise ValueError(
                    f"The negative matrix cache is corrupted for axis {key}"
                )

    def M(self, axis: sp.Symbol, sign: bool = True) -> Matrix:
        """
        Returns the axis matrix for a given axis.

        If sign is negative, returns the matrix corresponding a step back.
        Note that we do not reduce M because it might impair the conservative property.
        """
        if sign:
            return self.matrices[axis]
        else:
            if axis not in self._negative_matrices_cache:
                self._negative_matrices_cache[axis] = self.matrices[axis].inverse()(
                    {axis: axis - 1}
                )
            return self._negative_matrices_cache[axis]

    def axes(self) -> set[sp.Symbol]:
        """
        Returns the symbols of all axes of the CMF.
        """
        return set(self.matrices.keys())

    def parameters(self) -> set[sp.Symbol]:
        """
        Returns all (non-axis) symbolic parameters of the CMF.
        """
        return self.free_symbols() - self.axes()

    def free_symbols(self) -> set[sp.Symbol]:
        """
        Returns all symbolic variables of the CMF, both axes and parameters.
        Computed once per CMF instance (the matrices are fixed at construction; the cache is not pickled).
        """
        cached = self.__dict__.get("_free_symbols_cache")
        if cached is None:
            cached = frozenset(
                set.union(
                    *list(
                        map(lambda matrix: matrix.free_symbols, self.matrices.values())
                    )
                )
            )
            self.__dict__["_free_symbols_cache"] = cached
        return set(cached)

    def dim(self) -> int:
        """
        Returns the dimension of the CMF,
        which is defined as the amount of axes of the CMF.
        """
        return len(self.axes())

    def rank(self) -> int:
        """
        Returns the rank of the CMF.
        """
        random_matrix = list(self.matrices.values())[0]
        return random_matrix.rows

    def _validate_axes_substitutions(self, substitutions: Position) -> None:
        if (
            axes_substitutions := self.axes().intersection(substitutions.keys())
            != set()
        ):
            raise ValueError(
                f"Cannot substitute axis parameters! got: {axes_substitutions}"
            )

    def subs(self, substitutions: Position) -> CMF:
        """
        Returns a new CMF with substituted matrices.
        """
        self._validate_axes_substitutions(substitutions)
        return CMF(
            matrices={
                symbol: matrix.subs(substitutions)
                for symbol, matrix in self.matrices.items()
            },
            _negative_matrices_cache={
                symbol: matrix.subs(substitutions)
                for symbol, matrix in self._negative_matrices_cache.items()
            },
            validate=False,
        )

    def simplify(self):
        """
        Returns a new CMF with simplified Mx and My
        """
        return CMF(
            matrices={
                symbol: matrix.simplify() for symbol, matrix in self.matrices.items()
            },
            _negative_matrices_cache={
                symbol: matrix.simplify()
                for symbol, matrix in self._negative_matrices_cache.items()
            },
            validate=False,
        )

    def dual(self) -> CMF:
        """
        Returns the dual CMF which is defined with inverse-transpose matrices.
        """
        return CMF(
            {axis: self.M(axis).inverse().transpose() for axis in self.axes()},
            validate=False,
        )

    def coboundary(self, coboundary: Matrix) -> CMF:
        """
        Returns the CMF up to a coboundary matrix U.
        """

        matrices = {
            axis: matrix.coboundary(coboundary, axis, sign=True)
            for axis, matrix in self.matrices.items()
        }
        negative_matrices = {
            axis: matrix.coboundary(coboundary, axis, sign=False)
            for axis, matrix in self._negative_matrices_cache.items()
        }
        return CMF(matrices, negative_matrices, validate=False)

    def sub_cmf(self, basis: dict[sp.Symbol, Position]) -> CMF:
        """
        Returns a sub-CMF defined by a basis of trajectories.
        Each axis in the new CMF corresponds to a trajectory in the basis.
        Validates that the basis is linearly independent.
        Args:
            basis: dict mapping new axis symbols to Position objects (trajectories).
        Returns:
            A new CMF with axes as basis keys and matrices as trajectory matrices.
        Raises:
            ValueError: if the basis is not linearly independent.
        """
        for axis, trajectory in basis.items():
            if set(trajectory.keys()) != self.axes():
                raise ValueError(
                    f"Trajectory for axis {axis} is missing axes {set(self.axes()) - set(trajectory.keys())}"
                )

        basis_matrix = Matrix(
            [
                [basis[new_axis][axis] for new_axis in basis.keys()]
                for axis in self.axes()
            ]
        ).transpose()
        if basis_matrix.rank() < len(basis):
            raise ValueError("Given basis is not linearly independent!")
        start = sum(
            [axis * Position(trajectory) for axis, trajectory in basis.items()],
            start=Position(),
        )
        matrices = {
            axis: self.trajectory_matrix(trajectory, start).subs({n: 0})
            for axis, trajectory in basis.items()
        }
        return CMF(matrices, validate=False)

    @staticmethod
    def walk_symbol() -> sp.Symbol:
        return sp.Symbol("walk")

    def ctx(self, start: Position | None = None) -> FlintContext:
        start = Position(start) if start else Position()
        free_symbols = (
            self.free_symbols().union({CMF.walk_symbol()}).union(start.free_symbols())
        )
        return flint_ctx(free_symbols, fmpz=start.is_polynomial())

    #: Bound on the per-CMF cache of `_work_ctx` (one entry per distinct start position; cleared when full).
    WORK_CTX_CACHE_SIZE = 1024

    def _work_ctx(self, position: Position) -> FlintContext:
        """
        The FLINT context of the symbolic products of a walk from `position`: only the symbols left after the axis
        matrices are substituted at `position` — the free symbols of the position (e.g. the trajectory symbol), the
        CMF's parameters, axes the position leaves free, and the walk symbol.  Smaller than `ctx(position)`, which
        holds every axis of the CMF, so products and gcds are cheaper; the matrices are the same.
        The coefficient kind is chosen as in `ctx`: fmpz iff the position is polynomial over the integers.
        """
        position = Position(position) if position else Position()
        cache = self.__dict__.setdefault("_work_ctx_cache", {})
        key = tuple(sorted(position.items(), key=lambda item: str(item[0])))
        if key not in cache:
            if len(cache) >= self.WORK_CTX_CACHE_SIZE:
                cache.clear()
            symbols = (
                (self.free_symbols() - set(position.keys()))
                | position.free_symbols()
                | {CMF.walk_symbol()}
            )
            cache[key] = flint_ctx(
                symbols, fmpz=all(_is_integer_polynomial(v) for v in position.values())
            )
        return cache[key]

    def _axis_symbolic(self, axis: sp.Symbol, sign: bool, fmpz: bool) -> SymbolicMatrix:
        """
        `M(axis, sign)` as a SymbolicMatrix over the CMF's own free symbols, converted once per CMF instance
        (fmpz or fmpq coefficients; the cache is not pickled).  Substitute it with `compose_into`.
        """
        cache = self.__dict__.setdefault("_axis_symbolic_cache", {})
        key = (axis, sign, fmpz)
        if key not in cache:
            cache[key] = SymbolicMatrix.from_sympy(
                self.M(axis, sign), flint_ctx(self.free_symbols(), fmpz=fmpz)
            )
        return cache[key]

    @lru_cache
    def _calculate_diagonal_matrix(
        self, trajectory: Position, start: Position, ctx: FlintContext
    ) -> SymbolicMatrix:
        """
        The manual calculation of trajectory matrix in the stopping condition.
        You should probably use `trajectory_matrix` instead.

        Assumes trajectory is a simple diagonal - all abs values are at most 1
        Args:
            trajectory: a dict containing the amount of steps in each direction.
            start: a dict representing the starting point of the multiplication.
        Returns:
            A matrix that represents a single step in the desired trajectory
        """
        if trajectory.longest() > 1:
            raise ValueError(
                f"Called _calculate_diagonal_matrix with a trajectory that is not a simple diagonal: {trajectory}"
            )
        trajectory = Position(
            {axis: value for axis, value in trajectory.items() if value != 0}
        )

        if trajectory.longest() == 0:
            return SymbolicMatrix.eye(self.rank(), ctx)

        axes = list(trajectory.keys())
        all_paths = itertools.permutations(axes)

        # The first ordering is tried as before, so a pole-free diagonal pays nothing extra.
        try:
            return self._diagonal_product(trajectory, start, ctx, next(all_paths))
        except ZeroDivisionError:
            pass

        # A pole on the path: plan a pole-free axis ordering instead of trying up to dim! orderings blindly.
        ordering = self._safe_plan(
            lambda: self._plan_diagonal_ordering(
                trajectory, [self._generic_point(start)]
            )
        )
        if ordering is not None:
            try:
                return self._diagonal_product(trajectory, start, ctx, ordering)
            except ZeroDivisionError:
                pass

        for axis_ordering in all_paths:  # fallback: the old exhaustive search
            try:
                return self._diagonal_product(trajectory, start, ctx, axis_ordering)
            except ZeroDivisionError:
                continue

        raise ZeroDivisionError(
            "A singularity has occurred in every possible trajectory combination"
        )

    def _diagonal_product(
        self,
        trajectory: Position,
        start: Position,
        ctx: FlintContext,
        axis_ordering: tuple[sp.Symbol, ...],
    ) -> SymbolicMatrix:
        """
        The product of the axis matrices of one simple diagonal step along one axis ordering.
        The axes are applied in `reversed(axis_ordering)`.

        Args:
            trajectory: a simple diagonal (all values in {-1, 1}; zero entries removed).
            start: the point the step starts from.
            ctx: the FLINT context of the product.
            axis_ordering: the order of the axes (applied reversed).
        Returns:
            The step matrix.
        Raises:
            ZeroDivisionError: if an axis matrix has a pole at the point it is applied at.
        """
        position = start.copy()
        result = SymbolicMatrix.eye(self.rank(), ctx)
        fmpz = isinstance(ctx, fmpz_mpoly_ctx)
        for axis in reversed(axis_ordering):
            sign = trajectory[axis] >= 0
            current = self._axis_symbolic(axis, sign, fmpz).compose_into(position, ctx)
            position[axis] += trajectory[axis]
            result *= current
        return result

    # ------------------------------------------------------------------
    #  Pole-aware path planning
    # ------------------------------------------------------------------
    #
    # A symbolic step raises ZeroDivisionError when the denominator of an axis matrix vanishes identically at
    # the (symbolic) point it is applied at.  That depends only on the order of the unit steps, so instead of
    # trying the permutations of the diagonal blocks (up to k!) and of the axes (up to dim!) one by one, each
    # rebuilding the symbolic products, the order is planned with exact rational arithmetic: every free symbol
    # (the trajectory symbol, symbolic start coordinates, parameters) is replaced by a generic rational, and a
    # unit step is allowed iff the denominator of its axis matrix is non-zero there.  A denominator that vanishes
    # identically also vanishes at the generic point, so every path the symbolic product would reject is
    # rejected by the plan.  (A plan may reject a few more paths; any valid path gives the same matrix, as the
    # field is conservative.)  The plan is used only after the first ordering failed, and the old exhaustive
    # search remains as a fallback.
    #
    # Bounds: both searches memoise dead ends by the set of blocks / axes already applied, so a plan visits at most
    # 2^k block sets (k blocks) and, per block, 2^d axis sets (d axes), testing each step at the block's
    # repetitions; `PLAN_MAX_POLE_TESTS` caps the total.  When no pole-free block path exists (or the cap is hit)
    # the plan returns None and the old search runs unchanged, with the old result or the old ZeroDivisionError.
    # The plan never changes the matrix: it only chooses which valid path computes the same rational function
    # M(n); poles of M(n) at integer n (met by the walk) belong to M(n) itself and are the same for every path.

    @staticmethod
    def _safe_plan(plan):
        """
        Runs a path plan; any exception in it means "no plan", so the caller falls back to the old search.
        Planning is only an optimisation and must never fail where the old search succeeds.  A caller's time limit
        (`TimeoutError`) and `MemoryError` still propagate: they must stop the build, not start the old search.
        """
        try:
            return plan()
        except (TimeoutError, MemoryError):
            raise
        except Exception:  # noqa: BLE001 — see docstring
            return None

    def _pole_denominator(self, axis: sp.Symbol, sign: bool):
        """
        The common denominator of `M(axis, sign)` as a FLINT polynomial over the free symbols of the CMF.
        Cached per CMF instance (not pickled).

        Returns:
            (denominator, symbols): the polynomial and the symbols in its variable order.
        """
        cache = self.__dict__.setdefault("_pole_denominators_cache", {})
        key = (axis, sign)
        if key not in cache:
            ctx = flint_ctx(self.free_symbols(), fmpz=False)
            matrix = SymbolicMatrix.from_sympy(self.M(axis, sign), ctx)
            cache[key] = (
                matrix.scalar.denominator,
                [sp.Symbol(name) for name in ctx.names()],
            )
        return cache[key]

    def _is_pole_free(self, axis: sp.Symbol, sign: bool, point: dict) -> bool:
        """
        Whether `M(axis, sign)` has no pole at a numeric point.

        Args:
            axis: the axis.
            sign: True for a forward step, False for a backward step.
            point: a value (`flint.fmpq`) for every free symbol of the CMF.
        """
        denominator, symbols = self._pole_denominator(axis, sign)
        return denominator(*[_as_fmpq(point[symbol]) for symbol in symbols]) != 0

    def _generic_point(self, position: Position) -> dict:
        """
        Maps a (symbolic) position to a numeric point: every free symbol of the position and of the CMF is
        replaced by a fixed generic rational (distinct per symbol, not an integer).

        Returns:
            A dict from every free symbol of the CMF to a `flint.fmpq`.
        """
        symbols = sorted(
            self.free_symbols().union(position.free_symbols()), key=str
        )
        generic = {
            symbol: sp.Rational(1_000_003 + 7_919 * index, 104_729)
            for index, symbol in enumerate(symbols)
        }
        point = {}
        for symbol in self.free_symbols():
            value = sp.Rational(
                sp.sympify(position.get(symbol, symbol)).xreplace(generic)
            )
            point[symbol] = fmpq(int(value.p), int(value.q))
        return point

    def _plan_diagonal_ordering(
        self, trajectory: Position, points: list[dict], budget: list[int] | None = None
    ) -> tuple[sp.Symbol, ...] | None:
        """
        An axis ordering (in the convention of `_calculate_diagonal_matrix`) whose unit steps are pole-free when
        the diagonal step starts at each of `points`.  Depth-first search, memoising dead ends by the set of
        axes already applied.

        Args:
            trajectory: a simple diagonal (all values in {-1, 1}; zero entries removed).
            points: numeric start points (see `_generic_point`).
            budget: a one-element list with the pole tests left, shared with the caller; None = a fresh
                `PLAN_MAX_POLE_TESTS` budget.
        Returns:
            The ordering, or None if there is none (or the fresh budget ran out).
        Raises:
            _PlanBudgetExceeded: if a shared budget ran out.
        """
        if budget is None:
            try:
                return self._plan_diagonal_ordering(
                    trajectory, points, [self.PLAN_MAX_POLE_TESTS]
                )
            except _PlanBudgetExceeded:
                return None
        axes = [axis for axis, value in trajectory.items() if value != 0]
        applied: list[sp.Symbol] = []
        dead_ends: set[frozenset] = set()

        def search(done: frozenset, current: list[dict]) -> bool:
            if len(done) == len(axes):
                return True
            if done in dead_ends:
                return False
            for axis in reversed(axes):  # the old first ordering, if it is pole-free
                if axis in done:
                    continue
                sign = trajectory[axis] >= 0
                budget[0] -= len(current)
                if budget[0] < 0:
                    raise _PlanBudgetExceeded()
                if all(self._is_pole_free(axis, sign, point) for point in current):
                    applied.append(axis)
                    moved = [
                        {**point, axis: point[axis] + int(trajectory[axis])}
                        for point in current
                    ]
                    if search(done | {axis}, moved):
                        return True
                    applied.pop()
            dead_ends.add(done)
            return False

        if not search(frozenset(), points):
            return None
        return tuple(reversed(applied))

    def _plan_trajectory(
        self, diagonals: list[tuple[int, Position]], start: Position
    ) -> list[tuple[int, Position, tuple[sp.Symbol, ...]]] | None:
        """
        A pole-free order of the diagonal blocks of a trajectory and an axis ordering per block, valid at every
        repetition of the block.  Depth-first search, memoising dead ends by the set of blocks already applied.

        Args:
            diagonals: the diagonal decomposition `[(multiplicity, diagonal), ...]`.
            start: the (symbolic) start point.
        Returns:
            `[(multiplicity, diagonal, axis_ordering), ...]` in application order, or None if there is none or the
            search needs more than `PLAN_MAX_POLE_TESTS` pole tests.
        """
        plan = []
        budget = [self.PLAN_MAX_POLE_TESTS]
        dead_ends: set[frozenset] = set()

        def search(done: frozenset, point: dict) -> bool:
            if len(done) == len(diagonals):
                return True
            if done in dead_ends:
                return False
            for index in reversed(range(len(diagonals))):  # the old first order first
                if index in done:
                    continue
                multiplicity, diagonal = diagonals[index]
                steps = Position(
                    {axis: int(value) for axis, value in diagonal.items() if value != 0}
                )
                repetitions = [
                    {
                        **point,
                        **{axis: point[axis] + j * value for axis, value in steps.items()},
                    }
                    for j in range(multiplicity)
                ]
                ordering = self._plan_diagonal_ordering(steps, repetitions, budget)
                if ordering is None:
                    continue
                plan.append((multiplicity, diagonal, ordering))
                after = {
                    **point,
                    **{
                        axis: point[axis] + multiplicity * value
                        for axis, value in steps.items()
                    },
                }
                if search(done | {index}, after):
                    return True
                plan.pop()
            dead_ends.add(done)
            return False

        try:
            if not search(frozenset(), self._generic_point(start)):
                return None
        except _PlanBudgetExceeded:
            return None
        return plan

    def _walk_diagonals(
        self,
        blocks: list[tuple[int, Position, tuple[sp.Symbol, ...] | None]],
        start: Position,
        ctx: FlintContext,
    ) -> SymbolicMatrix:
        """
        The product of the diagonal blocks in application order.  A block with an axis ordering uses it;
        a block without one (None) lets `_calculate_diagonal_matrix` choose.

        Raises:
            ZeroDivisionError: if a step hits a pole.
        """
        symbol = CMF.walk_symbol()
        result = SymbolicMatrix.eye(self.rank(), ctx)
        position = start.copy()
        for multiplicity, diagonal, ordering in blocks:
            if multiplicity == 1:
                block = self._single_block(diagonal, position, ordering)
                if block is not None:
                    result *= block
                    position += diagonal
                    continue
            if ordering is None:
                block = self._trajectory_matrix_inner(diagonal, position, symbol)
            else:
                inner_start = self.trajectory_substitution(diagonal, position, symbol)
                steps = Position(
                    {axis: value for axis, value in diagonal.items() if value != 0}
                )
                block = self._diagonal_product(
                    steps, inner_start, self._work_ctx(inner_start), ordering
                )
            result *= block.walk({symbol: 1}, multiplicity, {symbol: 0})
            position += multiplicity * diagonal
        return result

    def _single_block(
        self,
        diagonal: Position,
        position: Position,
        ordering: tuple[sp.Symbol, ...] | None,
    ) -> SymbolicMatrix | None:
        """
        A diagonal block walked once, built directly at `position`: the product of its unit steps along `ordering`
        (None = the first ordering, as `_calculate_diagonal_matrix` tries it).  Equal to the block built with the
        walk symbol and substituted at walk = 0, but without the walk symbol the polynomials have one variable
        fewer, so the products are cheaper.

        Returns:
            The block, or None if a step of this ordering has a pole at `position` (the caller then builds the
            block with the walk symbol as before, where such a pole may cancel).  No other ordering is tried here,
            so this never starts the exhaustive ordering search.
        """
        steps = Position({axis: value for axis, value in diagonal.items() if value != 0})
        if ordering is None:
            ordering = tuple(steps.keys())
        try:
            return self._diagonal_product(
                steps, position, self._work_ctx(position), ordering
            )
        except ZeroDivisionError:
            return None

    def _work_symbolic(
        self,
        trajectory: Position,
        start: Position,
    ) -> SymbolicMatrix:
        """
        Internal work logic. Do not use directly.
        """
        ctx = self._work_ctx(start)
        if trajectory.longest() <= 1:
            return self._calculate_diagonal_matrix(trajectory, start, ctx)

        diagonals = trajectory.diagonal_decomposition()
        all_diagonals = itertools.permutations(diagonals)

        # The first block order is tried as before, so a pole-free trajectory pays nothing extra.
        try:
            first = next(all_diagonals)
            return self._walk_diagonals(
                [(m, d, None) for m, d in reversed(first)], start, ctx
            )
        except ZeroDivisionError:
            pass

        # A pole on the path: plan a pole-free block order and axis orderings (see "Pole-aware path planning")
        # instead of trying up to k! block orders blindly.
        plan = self._safe_plan(lambda: self._plan_trajectory(diagonals, start))
        if plan is not None:
            try:
                return self._walk_diagonals(plan, start, ctx)
            except ZeroDivisionError:
                pass

        for diagonal_combination in all_diagonals:  # fallback: the old exhaustive search
            try:
                return self._walk_diagonals(
                    [(m, d, None) for m, d in reversed(diagonal_combination)],
                    start,
                    ctx,
                )
            except ZeroDivisionError:
                continue

        raise ZeroDivisionError(
            "A singularity has occurred in every possible trajectory combination"
        )

    def _work_numeric(
        self,
        trajectory: Position,
        start: Position,
    ) -> NumericMatrix:
        """
        Internal work logic. Do not use directly.
        """
        ctx = self._work_ctx(start)
        if trajectory.longest() <= 1:
            matrix = self._calculate_diagonal_matrix(trajectory, start, ctx).factor()
            return NumericMatrix.lambda_from_rt(matrix)(start)

        result = NumericMatrix.eye(self.rank())
        symbol = CMF.walk_symbol()
        depth = trajectory.shortest()
        position = start.copy()
        while depth > 0:
            diagonal = trajectory.signs()
            result *= NumericMatrix.walk(
                self.trajectory_matrix(diagonal, position, symbol),
                Position({symbol: 1}),
                int(depth),
                Position({symbol: 0}),
            )
            position += depth * diagonal
            trajectory -= depth * diagonal
            depth = trajectory.shortest()
        return result

    def work(self, start: Position, end: Position) -> Matrix:
        """
        Returns the transformation matrix corresponding to walking from start to end
        """
        start = Position(start)
        end = Position(end)
        trajectory = end - start
        if not trajectory.is_integer():
            raise ValueError(
                f"Can only calculate work for two points with integer trajectory between them! "
                f"start={start}, end={end}, trajectory={trajectory}"
            )
        if start.free_symbols() == set():
            return self._work_numeric(trajectory, start).to_rt()
        else:
            return self._work_symbolic(trajectory, start).factor()

    def _trajectory_matrix_inner(
        self, trajectory: Position, start: Position, symbol: sp.Symbol
    ) -> SymbolicMatrix:
        start = self.trajectory_substitution(trajectory, start, symbol)
        return self._work_symbolic(trajectory, start)

    def trajectory_matrix(
        self, trajectory: dict, start: dict, symbol: sp.Symbol = n
    ) -> Matrix:
        """
        Returns a corresponding matrix for walking in a trajectory, up to a constant.
        If `start` is given, the new matrix will be reduced to a single variable `n`.
        Args:
            trajectory: a dict containing the amount of steps in each direction.
            start: a dict representing the starting point of the multiplication.
        Returns:
            A matrix that represents a single step in the desired trajectory
        Raises:
            ValueError: if trajectory, start and matrix keys do not match.
        """

        trajectory = Position(trajectory)
        start = Position(start)

        if self.axes() != trajectory.keys():
            raise ValueError(
                f"Trajectory axes {trajectory.keys()} do not match CMF axes {self.axes()}"
            )

        if not set(start.keys()).issubset(self.axes()):
            raise ValueError(
                f"Start axes {start.keys()} are not a subset of CMF axes {self.axes()}!"
            )

        return self._trajectory_matrix_inner(trajectory, start, symbol).factor()

    def trajectory_substitution(
        self, trajectory: Position, start: Position, symbol: sp.Symbol
    ) -> Position:
        """
        Returns the substitution of the start position to a function of the new trajectory symbol.

        This transformation is possible only when the starting point is known.
        Each incrementation of the variable `symbol` represents a full step in `trajectory`.

        Args:
            trajectory: The trajectory that was used to create the trajectory matrix.
            start: The starting point from which the walk operation is to be calculated.
            symbol: The new symbol of the reduced trajectory matrix.
        Returns:
            A dict representing the above variable reduction substitution
        Raises:
            ValueError: if trajectory keys and start keys do not match
        """
        trajectory = Position(trajectory)
        start = Position(start)

        if symbol in start or symbol in trajectory or symbol in start.free_symbols():
            raise ValueError(
                f"Attempted to run a trajectory_matrix where desired symbol is in start or trajectory! "
                f"symbol={symbol}, start={start}, trajectory={trajectory}"
            )
        effective_start = Position({axis: axis for axis in self.axes()})
        for axis in start:
            effective_start[axis] = start[axis]

        return effective_start + symbol * trajectory

    @batched("iterations")
    def walk(
        self,
        trajectory: dict,
        iterations: Batchable[int],
        start: dict,
    ) -> Batchable[Matrix]:
        r"""
        Returns a list of trajectorial walk multiplication matrices in the desired depths.

        The walk operation is defined as $\prod_{i=0}^{n-1}M_{s, t}(n)$,
        where M is `trajectory_matrix(trajectory, start)`, s is `start` and t is `trajectory`.

        Args:
            trajectory: A dict containing the amount of steps in each direction.
            iterations: The amount of trajectory matrix multiplications to perform, either an integer or a list.
            start: A dict representing the starting point of the multiplication.
        Returns:
            The limit of the walk multiplication as defined above.
            If `iterations` is a list, returns a list of limits.
        """
        if self.axes() != trajectory.keys():
            raise ValueError(
                f"Trajectory axes {trajectory.keys()} do not match CMF axes {self.axes()}"
            )

        if start and self.axes() != start.keys():
            raise ValueError(
                f"Start axes {start.keys()} do not match CMF axes {self.axes()}"
            )

        iterations_set = set(iterations)
        if len(iterations_set) != len(iterations):
            raise ValueError(f"`iterations` values must be unique, got {iterations}")

        if not iterations == sorted(iterations):
            raise ValueError(f"Iterations must be sorted, got {iterations}")

        if not all(depth >= 0 for depth in iterations):
            raise ValueError(
                f"iterations must contain only non-negative values, got {iterations}"
            )

        trajectory = Position(trajectory)
        start = Position(start)
        return self.trajectory_matrix(trajectory, start).walk(
            {n: 1}, iterations, {n: 0}
        )

    @batched("iterations")
    def limit(
        self,
        trajectory: dict,
        iterations: Batchable[int],
        start: dict,
        initial_values: Matrix | None = None,
        final_projection: Matrix | None = None,
    ) -> Batchable[Limit]:
        r"""
        Returns a list of limits of trajectorial walk multiplication matrices in the desired depths.

        The walk operation is defined as $\prod_{i=0}^{n-1}M(s_0 + i \cdot t_0, ..., s_k + i \cdot t_k)$,
        where `M=trajectory_matrix(trajectory, start)`, and `n / size(trajectory)` (L1 size - total amount of steps)

        Args:
            trajectory: A dict containing the amount of steps in each direction.
            iterations: The amount of trajectory matrix multiplications to perform, either an integer or a list.
            start: A dict representing the starting point of the multiplication.
            initial_values: the initial values matrix for the limit calculation
            final_projection: the final projection matrix for the limit calculation
        Returns:
            The limit of the walk multiplication as defined above.
            If `iterations` is a list, returns a list of limits.
        """

        def walk_function(iterations):
            return self.walk(trajectory, iterations, start)

        return Limit.walk_to_limit(
            iterations, walk_function, initial_values, final_projection
        )

    def delta(
        self,
        trajectory: dict,
        depth: int,
        start: dict,
        limit: float = None,
        initial_values: Matrix | None = None,
        final_projection: Matrix | None = None,
    ):
        r"""
        Calculates the irrationality measure $\delta$ defined, as:
        $|\frac{p_n}{q_n} - L| = \frac{1}{q_n}^{1+\delta}$
        for the walk specified by the trajectory.
        $p_n$ and $q_n$ are respectively defined as the [0,-1] and [1,-1] elements in walk's matrix (see `Limit` class).

        If limit is not specified (i.e, limit is None),
        then limit is approximated as limit = self.limit(2 * depth)

        Args:
            trajectory: the trajectory of the walk.
            depth: $n$, is the number of trajectory matrices multiplied.
                The $\ell_1$ distance walked from the start point is `depth * sum(trajectory.values())`.
            start: the starting point of the walk operation.
            limit: $L$
            initial_values: the initial values matrix for the limit calculation
            final_projection: the final projection matrix for the limit calculation
        Returns:
            the delta value as defined above.
        """
        if limit is None:
            m, mlim = self.limit(
                trajectory, [depth, 2 * depth], start, initial_values, final_projection
            )
            limit = mlim.as_float()
        else:
            m = self.limit(trajectory, depth, start, initial_values, final_projection)
        return m.delta(limit)

    def delta_sequence(
        self,
        trajectory: dict,
        depth: int,
        start: dict,
        limit: float = None,
        initial_values: Matrix | None = None,
        final_projection: Matrix | None = None,
    ):
        r"""
        Calculates delta values sequentially up to `depth`.

        Args:
            trajectory: the trajectory of the walk.
            depth: $n$, is the number of trajectory matrices multiplied.
                The $\ell_1$ distance walked from the start point is `depth * sum(trajectory.values())`.
            start: the starting point of the walk operation.
            limit: $L$
            initial_values: the initial values matrix for the limit calculation
            final_projection: the final projection matrix for the limit calculation
        Returns:
            the delta value as defined above.
        """
        depths = list(range(1, depth + 1))
        if limit is None:
            depths += [2 * depth]
            approximants = self.limit(
                trajectory, depths, start, initial_values, final_projection
            )
            limit = approximants[-1].as_float()
            approximants = approximants[:-1]
        else:
            approximants = self.limit(
                trajectory, depths, start, initial_values, final_projection
            )
        return [approximant.delta(limit) for approximant in approximants]
