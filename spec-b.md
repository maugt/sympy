# Spec B: Fix Matrix hstack/vstack for zero-row/zero-column matrices

## Background

`SparseMatrix.row_join` and `SparseMatrix.col_join` both start with:
```python
if not self:
    return type(self)(other)
```

`not self` evaluates via `__len__` which returns `rows * cols`. For any zero-row sparse matrix
(e.g. `zeros(0, 1)`, `zeros(0, 2)`), `__len__` returns 0, so `not self` is always `True`.
This causes `row_join` to discard `self` and return a copy of `other` instead of the joined
result. The column count of `self` is silently lost.

**Concrete failure** (SparseMatrix):
```python
from sympy import SparseMatrix
M1 = SparseMatrix.zeros(0, 0)
M2 = SparseMatrix.zeros(0, 1)
M3 = SparseMatrix.zeros(0, 2)
M4 = SparseMatrix.zeros(0, 3)
SparseMatrix.hstack(M1, M2, M3, M4).shape  # returns (0, 3) — should be (0, 6)
```

Trace through `reduce(SparseMatrix.row_join, [M1,M2,M3,M4])`:
- `M1.row_join(M2)`: `not M1` → True → returns `M2` = `(0,1)` (accidentally correct)
- `M2.row_join(M3)`: `not M2` → True → returns `M3` = `(0,2)` ❌ (should be `(0,3)`)
- `M2.row_join(M4)`: `not M2` → True → returns `M4` = `(0,3)` ❌ (should be `(0,6)`)

The symmetric bug exists in `col_join` (zero-column stacking).

**Dense matrices (`Matrix`) are NOT affected**: `MatrixShaping.row_join` (the dense path) has no
`if not self` guard and correctly accumulates columns. The test at
`test_commonmatrix.py:224-230` covers the dense case and already passes.

## Files to modify

- `sympy/matrices/sparse.py` — fix `SparseMatrix.row_join` (line ~1194) and
  `SparseMatrix.col_join` (line ~988): replace the broad `if not self: return type(self)(other)`
  guard with the same null-matrix handling used by `MatrixShaping.row_join/col_join`
  (the `self.cols == 0 and self.rows != other.rows` pattern)

## Context files

- `sympy/matrices/common.py:457-485` — `MatrixShaping.row_join`: the correct null-matrix
  handling pattern to replicate in `SparseMatrix`
- `sympy/matrices/common.py:220-249` — `MatrixShaping.col_join`: same, for the vertical case
- `sympy/matrices/tests/test_commonmatrix.py:212-230` — existing `test_hstack` with the dense
  regression for issue #12938 (lines 224-230)
- `sympy/matrices/tests/test_sparse.py:20-27` — existing `row_join`/`col_join` tests that the
  fix must not break

## Acceptance criteria

- [ ] `SparseMatrix.hstack(zeros(0,0), zeros(0,1), zeros(0,2), zeros(0,3)).shape == (0, 6)`
- [ ] `SparseMatrix.vstack(zeros(0,0), zeros(1,0), zeros(2,0), zeros(3,0)).shape == (6, 0)`
- [ ] `SparseMatrix.hstack(zeros(1,0), zeros(1,1), zeros(1,2), zeros(1,3)).shape == (1, 6)` (non-zero-row case unchanged)
- [ ] `SparseMatrix.vstack(zeros(0,1), zeros(1,1), zeros(2,1), zeros(3,1)).shape == (6, 1)` (non-zero-col case unchanged)
- [ ] Existing sparse test at `test_sparse.py:24-27` still passes:
  `MutableSparseMatrix([]).row_join(MutableDenseMatrix([1,2])) == [1,2]`
- [ ] Stacking sparse matrices with mismatched non-zero rows still raises `ShapeError`
- [ ] `test_commonmatrix.py::test_hstack` and `test_commonmatrix.py::test_vstack` still pass

## Build/test

```
cd /home/agent/workspace
python -m pytest sympy/matrices/tests/test_sparse.py -x -q
python -m pytest sympy/matrices/tests/test_commonmatrix.py::test_hstack sympy/matrices/tests/test_commonmatrix.py::test_vstack -x -q
```

## Tests

Add to `sympy/matrices/tests/test_sparse.py`, in a new function `test_sparse_hstack_vstack_zeros`:

```python
def test_sparse_hstack_vstack_zeros():
    # Regression for issue #13031 — zero-row hstack
    M1 = SparseMatrix.zeros(0, 0)
    M2 = SparseMatrix.zeros(0, 1)
    M3 = SparseMatrix.zeros(0, 2)
    M4 = SparseMatrix.zeros(0, 3)
    # Postcondition: cols of hstack == sum of cols of inputs
    assert SparseMatrix.hstack(M1, M2, M3, M4).shape == (0, sum(m.cols for m in [M1,M2,M3,M4]))
    # Degenerate: single matrix
    assert SparseMatrix.hstack(M2).shape == (0, 1)

    # Regression for vstack symmetric case
    V1 = SparseMatrix.zeros(0, 0)
    V2 = SparseMatrix.zeros(1, 0)
    V3 = SparseMatrix.zeros(2, 0)
    V4 = SparseMatrix.zeros(3, 0)
    assert SparseMatrix.vstack(V1, V2, V3, V4).shape == (sum(m.rows for m in [V1,V2,V3,V4]), 0)

    # Non-zero-row case must be unaffected
    A1 = SparseMatrix.zeros(1, 0)
    A2 = SparseMatrix.zeros(1, 1)
    A3 = SparseMatrix.zeros(1, 2)
    A4 = SparseMatrix.zeros(1, 3)
    assert SparseMatrix.hstack(A1, A2, A3, A4).shape == (1, sum(m.cols for m in [A1,A2,A3,A4]))
```

Use the algebraic postcondition `sum(m.cols for m in inputs)` — do NOT hard-code `6`.
This makes the test self-verifying regardless of which matrices are chosen.

## Invariants

**ShapePreservation(SparseMatrix.row_join)**: After `A.row_join(B)`, the result must have
`result.cols == A.cols + B.cols` and `result.rows == A.rows`. This must hold for all non-negative
dimensions, including when `A.rows == 0` or `A.cols == 0`.

**ShapePreservation(SparseMatrix.col_join)**: After `A.col_join(B)`, the result must have
`result.rows == A.rows + B.rows` and `result.cols == A.cols`. Must hold for all non-negative
dimensions, including when `A.cols == 0` or `A.rows == 0`.

## Patterns

**BehaviorPreservation(MatrixShaping.row_join, SparseMatrix.row_join)**: The fixed
`SparseMatrix.row_join` must produce the same shape output as `MatrixShaping.row_join` for all
valid inputs. Follow the null-matrix guard pattern from `common.py:478-480`:
```python
# A null matrix can always be stacked (see #10770)
if self.cols == 0 and self.rows != other.rows:
    return self._new(other.rows, 0, {}).row_join(other)
```
and remove the `if not self: return type(self)(other)` early-return.

Apply the symmetric pattern in `col_join` (`common.py:242-244`):
```python
if self.rows == 0 and self.cols != other.cols:
    return self._new(0, other.cols, {}).col_join(other)
```

## Enumerations

**Exit paths in `SparseMatrix.row_join`** — the agent must handle all four:
1. `self.cols == 0` and `self.rows != other.rows` → adapt dimensions, recurse
2. `self.rows != other.rows` (cols nonzero) → raise `ShapeError`
3. `self` is empty (0 elements) but non-zero-column → must NOT short-circuit; proceed to join
4. Normal case → copy `self`, append `other`'s entries, increment `A.cols`

**Exit paths in `SparseMatrix.col_join`** — symmetric four:
1. `self.rows == 0` and `self.cols != other.cols` → adapt dimensions, recurse
2. `self.cols != other.cols` (rows nonzero) → raise `ShapeError`
3. `self` is empty (0 elements) but non-zero-row → must NOT short-circuit; proceed to join
4. Normal case → copy `self`, append `other`'s entries, increment `A.rows`

**Callers of `SparseMatrix.row_join`** that must not regress:
- `SparseMatrix.hstack` (via `reduce`)
- Direct call in `test_sparse.py:24`: `MutableSparseMatrix([]).row_join(MutableDenseMatrix([1,2]))`

**Callers of `SparseMatrix.col_join`** that must not regress:
- `SparseMatrix.vstack` (via `reduce`)
- Direct call in `test_sparse.py:25`: `MutableSparseMatrix([]).col_join(MutableDenseMatrix([1,2]))`

## DO NOT change

- `sympy/matrices/common.py` — `MatrixShaping.row_join` and `MatrixShaping.col_join` are not
  broken; do not touch them
- `sympy/matrices/tests/test_commonmatrix.py:224-230` — existing regression test; must continue
  to pass unchanged
- The behavior of `SparseMatrix.row_join` for non-zero-row matrices with matching row counts

## Configuration

None — no configuration values involved.
