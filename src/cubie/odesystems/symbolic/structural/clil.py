"""Exact integer linear algebra for structural simplification.

In this module, cubie defines a row-dense, column-sparse integer
matrix synced with the incidence graph, along with the fraction-free
Bareiss elimination cubie uses for integer-linear singularity
removal, exact SCC matching, and dummy-derivative rank checks.

Ported from StateSelection.jl (commit 74df007e): ``SparseMatrixCLIL``
and ``bareiss_update_virtual_colswap_clil``
(``bareiss_update_virtual_colswap_mtk!``) from
``src/math/sparsematrixclil.jl``, ``exactdiv`` from
``src/math/bareiss.jl``, and ``find_first_linear_variable`` and
``find_masked_pivot`` from ``src/singularity_removal.jl``. For
``bareiss``, cubie combines the elimination loop of ``bareiss!``
(``src/math/bareiss.jl``) with the staged masked pivot search of
``do_bareiss!`` (``src/singularity_removal.jl``). Cubie uses Python's
arbitrary-precision integers so elimination cannot overflow.

Published Classes
-----------------
:class:`SparseMatrixCLIL`
    Row-dense, column-sparse integer matrix.

Published Functions
-------------------
:func:`bareiss`
    Run fraction-free row reduction pivoting through staged column
    masks.

:func:`bareiss_update_virtual_colswap_clil`
    Run one CLIL-specialised elimination step with virtual column
    swaps.

:func:`find_masked_pivot`
    Search for a pivot restricted to the columns allowed by a mask.

:func:`exactdiv`
    Return the exact integer quotient of two integers.
"""

from typing import Callable, List, Optional, Sequence, Tuple


def exactdiv(a: int, b: int) -> int:
    """Return the exact integer quotient ``a // b``."""

    return a // b


class SparseMatrixCLIL:
    """Sparse integer matrix stored as compressed lists of lists.

    Cubie uses this matrix to store the integer-linear equation
    subsystem, with one stored row per equation. Cubie stores each
    row's parent equation index in ``nzrows[i]``, its sorted variable
    indices with nonzero coefficients in ``row_cols[i]``, and the
    matching coefficients in ``row_vals[i]``.

    Parameters
    ----------
    nparentrows
        Number of rows in the parent system.
    ncols
        Number of columns (variables).
    nzrows
        Parent row index for each stored row.
    row_cols
        Sorted column indices per stored row.
    row_vals
        Coefficients per stored row, aligned with ``row_cols``.
    """

    def __init__(
        self,
        nparentrows: int,
        ncols: int,
        nzrows: List[int],
        row_cols: List[List[int]],
        row_vals: List[List[int]],
    ) -> None:
        self.nparentrows = nparentrows
        self.ncols = ncols
        self.nzrows = nzrows
        self.row_cols = row_cols
        self.row_vals = row_vals

    def size(self) -> Tuple[int, int]:
        """Return ``(stored_rows, ncols)``."""

        return (len(self.nzrows), self.ncols)

    def swaprows(self, i: int, j: int) -> None:
        """Swap stored rows ``i`` and ``j`` in place."""

        if i == j:
            return
        self.nzrows[i], self.nzrows[j] = self.nzrows[j], self.nzrows[i]
        self.row_cols[i], self.row_cols[j] = (
            self.row_cols[j],
            self.row_cols[i],
        )
        self.row_vals[i], self.row_vals[j] = (
            self.row_vals[j],
            self.row_vals[i],
        )


def bareiss_update_virtual_colswap_clil(
    matrix: SparseMatrixCLIL,
    k: int,
    pivot_col: int,
    pivot: int,
    last_pivot: int,
) -> None:
    """Run one Bareiss elimination step on a CLIL matrix.

    Cubie eliminates column ``pivot_col`` from every stored row below
    ``k`` using row ``k`` as the pivot row, keeping entries integral.
    Cubie tracks column swaps virtually without renumbering columns.

    Notes
    -----
    When ``|pivot| == |last_pivot|``, cubie leaves rows with no entry
    in ``pivot_col`` untouched (matching ModelingToolkit.jl). When
    ``pivot == -last_pivot``, skipping the ``-1`` scaling flips only
    the global sign of a homogeneous equation ``row = 0``, leaving
    the solution set, rank, and sparsity unchanged.
    """

    eadj = matrix.row_cols
    old_cadj = matrix.row_vals
    pivot_equal = abs(pivot) == abs(last_pivot)
    nrows = len(matrix.nzrows)
    kvars = eadj[k]
    kcoeffs = old_cadj[k]
    for ei in range(k + 1, nrows):
        ivars = eadj[ei]
        icoeffs = old_cadj[ei]
        coeff = 0
        for idx, col in enumerate(ivars):
            if col == pivot_col:
                coeff = icoeffs[idx]
                break
        if coeff == 0 and pivot_equal:
            continue

        tmp_cols = []
        tmp_vals = []
        ki = 0
        ii = 0
        nk = len(kvars)
        ni = len(ivars)
        while ki < nk or ii < ni:
            if ki < nk and (ii >= ni or kvars[ki] < ivars[ii]):
                v = kvars[ki]
                if v != pivot_col:
                    ci = exactdiv(-coeff * kcoeffs[ki], last_pivot)
                    if ci != 0:
                        tmp_cols.append(v)
                        tmp_vals.append(ci)
                ki += 1
            elif ii < ni and (ki >= nk or ivars[ii] < kvars[ki]):
                v = ivars[ii]
                if v != pivot_col:
                    ci = exactdiv(pivot * icoeffs[ii], last_pivot)
                    if ci != 0:
                        tmp_cols.append(v)
                        tmp_vals.append(ci)
                ii += 1
            else:
                v = kvars[ki]
                if v != pivot_col:
                    ci = exactdiv(
                        pivot * icoeffs[ii] - coeff * kcoeffs[ki],
                        last_pivot,
                    )
                    if ci != 0:
                        tmp_cols.append(v)
                        tmp_vals.append(ci)
                ki += 1
                ii += 1
        eadj[ei] = tmp_cols
        old_cadj[ei] = tmp_vals


def find_first_linear_variable(
    matrix: SparseMatrixCLIL,
    row_range: range,
    mask: Optional[List[bool]],
    constraint: Callable[[int], bool],
) -> Optional[Tuple[Tuple[int, int], int]]:
    """Find the first allowed pivot in a row passing ``constraint``.

    Parameters
    ----------
    matrix
        Matrix to search.
    row_range
        Stored row indices searched in order.
    mask
        Per-variable boolean flags marking allowed pivot columns, or
        ``None`` to allow every column.
    constraint
        Predicate on a row's number of nonzeros.

    Returns
    -------
    tuple or None
        ``((row, col), value)`` for the first row passing
        ``constraint`` with an allowed column, choosing that row's
        first allowed column, or ``None`` when no row qualifies.
    """

    eadj = matrix.row_cols
    for i in row_range:
        vertices = eadj[i]
        if constraint(len(vertices)):
            for j, v in enumerate(vertices):
                if mask is None or mask[v]:
                    return ((i, v), matrix.row_vals[i][j])
    return None


def find_masked_pivot(
    variables: Optional[List[bool]], matrix: SparseMatrixCLIL, k: int
) -> Optional[Tuple[Tuple[int, int], int]]:
    """Search rows from ``k`` onward for a masked pivot.

    Cubie searches rows with one nonzero first, then rows with two
    nonzeros, and finally any remaining row.

    Parameters
    ----------
    variables
        Per-variable boolean flags marking allowed pivot columns, or
        ``None`` to allow every column.
    matrix
        Matrix being reduced.
    k
        First stored row searched.

    Returns
    -------
    tuple or None
        ``((row, col), value)`` of the chosen pivot, or ``None`` when
        no allowed pivot exists.
    """

    rows = range(k, matrix.size()[0])
    r = find_first_linear_variable(
        matrix, rows, variables, lambda n: n == 1
    )
    if r is not None:
        return r
    r = find_first_linear_variable(
        matrix, rows, variables, lambda n: n == 2
    )
    if r is not None:
        return r
    return find_first_linear_variable(
        matrix, rows, variables, lambda n: True
    )


def bareiss(
    matrix: SparseMatrixCLIL,
    pivot_masks: Sequence[Optional[List[bool]]],
) -> List[int]:
    """Run fraction-free Bareiss row reduction on ``matrix`` in place.

    At each step, cubie searches ``pivot_masks`` in order with
    :func:`find_masked_pivot` for an allowed pivot column (when a
    mask is ``None``, cubie allows every column), skipping exhausted
    masks and stopping when cubie finds no pivot in any mask. After
    reduction, cubie leaves row ``k`` with its pivot column and none
    of the earlier pivot columns.

    Parameters
    ----------
    matrix
        Matrix reduced in place, with rows swapped into pivot order.
    pivot_masks
        Per-variable column masks tried in sequence.

    Returns
    -------
    list[int]
        Pivot column chosen at each step. Its length equals the rank.
    """

    pivots = []
    stage = 0
    last_pivot = 1
    for k in range(matrix.size()[0]):
        found = None
        while stage < len(pivot_masks):
            found = find_masked_pivot(pivot_masks[stage], matrix, k)
            if found is not None:
                break
            stage += 1
        if found is None:
            break
        (row, col), pivot = found
        matrix.swaprows(k, row)
        bareiss_update_virtual_colswap_clil(
            matrix, k, col, pivot, last_pivot
        )
        last_pivot = pivot
        pivots.append(col)
    return pivots
