from itertools import product

import numpy as np
import psutil
import pytest
from scipy import sparse
from sparse_dot_topn import _has_openmp_support, api, sp_matmul, sp_matmul_topn, unchecked, zip_sp_matmul_topn
from sparse_dot_topn.lib import _sparse_dot_topn_core as _core

from ._resources import _assert_array_equal, _assert_smat_equal, _get_topn_elements


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_sp_matmul_default(rng, dtype):
    A = sparse.random(100, 100, density=0.1, format="csr", dtype=dtype, random_state=rng)
    B = sparse.random(100, 100, density=0.1, format="csr", dtype=dtype, random_state=rng)
    C = sp_matmul(A, B)
    C_ref = A.dot(B)
    _assert_smat_equal(C, C_ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_sp_matmul_nthreads(rng, dtype):
    A = sparse.random(100, 10, density=0.5, format="csr", dtype=dtype, random_state=rng)
    B = sparse.random(10, 100, density=0.5, format="csr", dtype=dtype, random_state=rng)
    C_ref = A.dot(B)
    if not _has_openmp_support:
        with pytest.warns(UserWarning, match="compiled without parallelisation"):
            C = sp_matmul(A, B, n_threads=2)
    else:
        C = sp_matmul(A, B, n_threads=2)
    _assert_smat_equal(C, C_ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("n_threads", [1, 2] if _has_openmp_support else [1])
@pytest.mark.parametrize("func", [sp_matmul, sp_matmul_topn])
def test_sp_matmul_cancelled_sums(dtype, n_threads, func):
    # Row 0 disappears and row 1 loses one entry. Row 2 moves two slots
    # to the left, so its source and destination overlap.
    cases = [
        ([[1, -1, 0], [1, -1, 1], [1, 1, 1]], [[1, 0, 0, 0], [1, 0, 0, 0], [0, 5, 6, 7]], [0, 0, 3, 7]),
        ([[1, -1]], [[1, 2], [1, 2]], [0, 0]),
    ]
    for a_vals, b_vals, expected_indptr in cases:
        A = sparse.csr_matrix(a_vals, dtype=dtype)
        B = sparse.csr_matrix(b_vals, dtype=dtype)
        # An unsorted full-width request without a threshold delegates to sp_matmul.
        kwargs = {"top_n": B.shape[1]} if func is sp_matmul_topn else {}
        C = func(A, B, n_threads=n_threads, **kwargs)
        np.testing.assert_array_equal(C.indptr, expected_indptr)
        _assert_array_equal(C.toarray(), A.dot(B).toarray())
        assert C.nnz == expected_indptr[-1]
        assert not np.any(C.data == 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_sp_matmul_topn_default(rng, dtype):
    A = sparse.random(100, 100, density=0.1, format="csr", dtype=dtype, random_state=rng)
    B = sparse.random(100, 100, density=0.1, format="csr", dtype=dtype, random_state=rng)
    C = sp_matmul_topn(A, B, top_n=B.shape[1])
    C_ref = A.dot(B)
    _assert_smat_equal(C, C_ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_sp_matmul_topn_topn(rng, dtype):
    A = sparse.random(100, 10, density=0.5, format="csr", dtype=dtype, random_state=rng)
    B = sparse.random(10, 100, density=0.5, format="csr", dtype=dtype, random_state=rng)
    C_ref = A.dot(B)
    C_10 = sp_matmul_topn(A, B, top_n=10)
    C_30 = sp_matmul_topn(A, B, top_n=30)
    for i in range(A.shape[0]):
        _assert_array_equal(C_10[i, :].data, _get_topn_elements(C_ref[i, :].data, 10))
        _assert_array_equal(C_30[i, :].data, _get_topn_elements(C_ref[i, :].data, 30))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_sp_matmul_topn_nthreads(rng, dtype):
    A = sparse.random(100, 10, density=0.5, format="csr", dtype=dtype, random_state=rng)
    B = sparse.random(10, 100, density=0.5, format="csr", dtype=dtype, random_state=rng)
    C_ref = A.dot(B)
    if not _has_openmp_support:
        with pytest.warns(UserWarning, match="compiled without parallelisation"):
            C = sp_matmul_topn(A, B, top_n=B.shape[1], n_threads=2)
    else:
        C = sp_matmul_topn(A, B, top_n=B.shape[1], n_threads=2)
    _assert_smat_equal(C, C_ref)

    C_10 = sp_matmul_topn(A, B, top_n=10, n_threads=2)
    C_30 = sp_matmul_topn(A, B, top_n=30, n_threads=2)
    for i in range(A.shape[0]):
        _assert_array_equal(C_10[i, :].data, _get_topn_elements(C_ref[i, :].data, 10))
        _assert_array_equal(C_30[i, :].data, _get_topn_elements(C_ref[i, :].data, 30))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_sp_matmul_topn_sorted(rng, dtype):
    A = sparse.random(100, 10, density=0.5, format="csr", dtype=dtype, random_state=rng)
    B = sparse.random(10, 100, density=0.5, format="csr", dtype=dtype, random_state=rng)
    C_ref = A.dot(B)

    C_10 = sp_matmul_topn(A, B, top_n=10, sort=True)
    C_30 = sp_matmul_topn(A, B, top_n=30, sort=True, n_threads=2)
    for i in range(A.shape[0]):
        sorted_row = np.sort(C_ref[i, :].data)[::-1]
        _assert_array_equal(C_10[i, :].data, sorted_row[:10])
        _assert_array_equal(C_30[i, :].data, sorted_row[:30])


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_sp_matmul_topn_density(rng, dtype):
    A = sparse.random(200, 200, density=0.9, format="csr", dtype=dtype, random_state=rng)
    B = sparse.random(200, 200, density=0.9, format="csr", dtype=dtype, random_state=rng)
    C = sp_matmul_topn(A, B, top_n=B.shape[1], density=0.01)
    C_ref = A.dot(B)
    _assert_smat_equal(C, C_ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_sp_matmul_topn_threshold(rng, dtype):
    A = sparse.random(100, 100, density=0.1, format="csr", dtype=dtype, random_state=rng)
    B = sparse.random(100, 100, density=0.1, format="csr", dtype=dtype, random_state=rng)
    threshold = 0.0 if np.issubdtype(A.data.dtype, np.integer) else 0.5
    C = sp_matmul_topn(A, B, top_n=B.shape[1], threshold=threshold)
    C_ref = A.dot(B)
    assert C.data.min() > threshold
    assert C.data.size < C_ref.data.size


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize(
    ("threshold", "expected_columns", "expected_values"), [(0.75, [3, 2], [2, 1]), (-1.25, [3, 2, 1], [2, 1, -1])]
)
def test_sp_matmul_topn_fractional_threshold_with_integer_data(dtype, threshold, expected_columns, expected_values):
    A = sparse.csr_matrix([[1]], dtype=dtype)
    B = sparse.csr_matrix([[-2, -1, 1, 2]], dtype=dtype)

    C = sp_matmul_topn(A, B, top_n=3, threshold=threshold, sort=True)

    np.testing.assert_array_equal(C.indices, expected_columns)
    np.testing.assert_array_equal(C.data, expected_values)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_sp_matmul_topn_idx_dtype(rng, dtype):
    A = sparse.random(100, 100, density=0.1, format="csr", dtype=dtype, random_state=rng)
    B = sparse.random(100, 100, density=0.1, format="csr", dtype=dtype, random_state=rng)
    C = sp_matmul_topn(A, B, top_n=B.shape[1], idx_dtype=np.int64)
    C_ref = A.dot(B)
    _assert_smat_equal(C, C_ref)


_FORMATS = ["coo", "csr", "csc"]


@pytest.mark.parametrize("formats", product(_FORMATS, _FORMATS))
def test_sp_matmul_topn_formats(rng, formats):
    A = sparse.random(200, 100, density=0.1, format=formats[0], random_state=rng)
    B = sparse.random(100, 300, density=0.1, format=formats[1], random_state=rng)

    C = sp_matmul_topn(A, B, top_n=B.shape[1])
    C_ref = A.tocsr().dot(B.tocsr())
    _assert_smat_equal(C, C_ref)


def test_sp_matmul_topn_transpose(rng):
    A = sparse.random(200, 100, density=0.1, format="csr", random_state=rng)
    B = sparse.random(100, 300, density=0.1, format="csr", random_state=rng)

    C = sp_matmul_topn(A.transpose(), B.transpose(), top_n=B.shape[1])
    C_ref = A.dot(B)
    _assert_smat_equal(C, C_ref)


_KWARGS = [
    {
        "A": {"m": 10, "n": 10, "density": 0.1, "format": "csr"},
        "B": {"m": 10, "n": 10, "density": 0.1, "format": "csr", "T": False},
    },
    {
        "A": {"m": 100, "n": 100, "density": 0.1, "format": "csr"},
        "B": {"m": 100, "n": 100, "density": 0.1, "format": "csr", "T": False},
    },
    {
        "A": {"m": 1000, "n": 1000, "density": 0.05, "format": "csr"},
        "B": {"m": 1000, "n": 1000, "density": 0.05, "format": "csr", "T": False},
    },
    {
        "A": {"m": 2000, "n": 2000, "density": 0.01, "format": "csr"},
        "B": {"m": 2000, "n": 2000, "density": 0.01, "format": "csr", "T": False},
    },
    {
        "A": {"m": 10000, "n": 10000, "density": 0.001, "format": "csr"},
        "B": {"m": 10000, "n": 10000, "density": 0.001, "format": "csr", "T": False},
    },
    {
        "A": {"m": 1000, "n": 100, "density": 0.1, "format": "csr"},
        "B": {"m": 100, "n": 100, "density": 0.1, "format": "csr", "T": False},
    },
    {
        "A": {"m": 1000, "n": 100, "density": 0.1, "format": "csr"},
        "B": {"m": 100, "n": 20, "density": 0.1, "format": "csr", "T": False},
    },
    {
        "A": {"m": 1000, "n": 100, "density": 0.1, "format": "csr"},
        "B": {"m": 200, "n": 100, "density": 0.1, "format": "csr", "T": True},
    },
    {
        "A": {"m": 1000, "n": 100, "density": 0.1, "format": "csr"},
        "B": {"m": 200, "n": 100, "density": 0.1, "format": "csc", "T": True},
    },
]


@pytest.mark.parametrize("kwargs", _KWARGS)
def test_sp_matmul_topn_broadcasting(rng, kwargs):
    A = sparse.random(**kwargs["A"], random_state=rng)
    T_b = kwargs["B"].pop("T")
    B = sparse.random(**kwargs["B"], random_state=rng)

    topn = B.shape[0] if T_b else B.shape[1]
    C_ref = A.dot(B.T) if T_b else A.dot(B)
    C = sp_matmul_topn(A, B, top_n=topn)
    _assert_smat_equal(C, C_ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_zip_sp_matmul_topn(rng, dtype):
    # matching 100 names against 600 gt-names, where gt has been split into three parts
    A = sparse.random(100, 2000, density=0.1, format="csr", dtype=dtype, random_state=rng)
    B = sparse.random(600, 2000, density=0.1, format="csr", dtype=dtype, random_state=rng)

    # reference
    C_ref = sp_matmul_topn(A, B.T, top_n=10, threshold=0.01, sort=True)

    # zipped C-matrix
    Bs = [B[:100], B[100:300], B[300:]]
    Cs = [sp_matmul_topn(A, Bi.T, top_n=10, threshold=0.01, sort=True) for Bi in Bs]
    C_zip = zip_sp_matmul_topn(top_n=10, C_mats=Cs)

    # comparison of index-pointers, data, indices
    _assert_array_equal(C_zip.indptr, C_ref.indptr)
    _assert_array_equal(C_zip.data, C_ref.data)
    # NB indices are not necessarily equal. For example in case of multiple equal scores close to the topn boundary,
    # sp_matmul_topn and the zipped approach may pick different matches. In such cases for sp_matmul_topn
    # the insertion order in the maxheap is leading, which is impossible to replicate in zip_sp_matmul_topn,
    # as the B matrices are have been split and get inserted in separate maxheap objects.
    _assert_array_equal(C_zip.indices, C_ref.indices)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_stack_zip_sp_matmul_topn(rng, dtype):
    # matching 1000 names against 600 gt-names,
    # where gt has been split into three parts, and names-to-match in five parts
    A = sparse.random(1000, 2000, density=0.1, format="csr", dtype=dtype, random_state=rng)
    B = sparse.random(600, 2000, density=0.1, format="csr", dtype=dtype, random_state=rng)

    # reference
    C_ref = sp_matmul_topn(A, B.T, top_n=10, threshold=0.01, sort=True)

    # zipped C-matrix
    As = [A[i * 200 : (i + 1) * 200] for i in range(5)]  # names-to-match split
    Bs = [B[:100], B[100:300], B[300:]]  # GT split

    Cs = [[sp_matmul_topn(Aj, Bi.T, top_n=10, threshold=0.01, sort=True) for Bi in Bs] for Aj in As]
    C_zips = [zip_sp_matmul_topn(top_n=10, C_mats=Cis) for Cis in Cs]

    # stack over names-to-match subparts
    C_stack = sparse.vstack(C_zips, dtype=dtype)

    # comparison of index-pointers, data, indices
    _assert_array_equal(C_stack.indptr, C_ref.indptr)
    _assert_array_equal(C_stack.data, C_ref.data)
    # NB indices are not necessarily equal. For example in case of multiple equal scores close to the topn boundary,
    # sp_matmul_topn and the zipped approach may pick different matches. In such cases for sp_matmul_topn
    # the insertion order in the maxheap is leading, which is impossible to replicate in zip_sp_matmul_topn,
    # as the B matrices are have been split and get inserted in separate maxheap objects.
    _assert_array_equal(C_stack.indices, C_ref.indices)


def test_zip_sp_matmul_topn_empty():
    with pytest.raises(ValueError, match="at least one"):
        zip_sp_matmul_topn(top_n=10, C_mats=[])


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize("threshold", [None, 0])
def test_sp_matmul_topn_zero(rng, dtype, sort, threshold):
    A = (10 * sparse.random(20, 50, density=0.5, format="csr", random_state=rng)).astype(dtype)
    B = (10 * sparse.random(50, 30, density=0.5, format="csr", random_state=rng)).astype(dtype)
    C = sp_matmul_topn(A, B, top_n=0, sort=sort, threshold=threshold)
    assert C.shape == (20, 30)
    assert C.dtype == dtype
    assert C.nnz == 0

    C_zip = zip_sp_matmul_topn(top_n=0, C_mats=[A, A])
    assert C_zip.shape == (20, 100)
    assert C_zip.dtype == dtype
    assert C_zip.nnz == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("sort", [True, False])
def test_extension_topn_zero(rng, dtype, sort):
    A = (10 * sparse.random(20, 50, density=0.5, format="csr", random_state=rng)).astype(dtype)
    B = (10 * sparse.random(50, 30, density=0.5, format="csr", random_state=rng)).astype(dtype)
    C = unchecked.sp_matmul_topn(A, B, top_n=0, sort=sort, threshold=0, density=1.0)
    assert C.shape == (20, 30)
    assert C.nnz == 0

    if _has_openmp_support:
        C_mt = unchecked.sp_matmul_topn_mt(A, B, top_n=0, sort=sort, threshold=0, n_threads=2)
        assert C_mt.shape == (20, 30)
        assert C_mt.nnz == 0

    data, indices, indptr = _core.zip_sp_matmul_topn(
        top_n=0,
        Z_max_nnz=0,
        nrows=20,
        B_ncols=np.array([50, 50], A.indices.dtype),
        data=[A.data, A.data],
        indptr=[A.indptr, A.indptr],
        indices=[A.indices, A.indices],
    )
    assert len(data) == len(indices) == 0
    assert np.all(indptr == 0)


def test_topn_negative_raises(rng):
    A = sparse.random(20, 20, density=0.5, format="csr", random_state=rng)
    with pytest.raises(ValueError, match="non-negative"):
        sp_matmul_topn(A, A, top_n=-1)
    with pytest.raises(ValueError, match="non-negative"):
        zip_sp_matmul_topn(top_n=-1, C_mats=[A, A])


def test_zip_sp_matmul_topn_mixed_index_dtypes(rng):
    A = sparse.random(20, 50, density=0.2, format="csr", random_state=rng)
    B = sparse.random(30, 50, density=0.2, format="csr", random_state=rng)
    C_ref = sp_matmul_topn(A, B.T, top_n=5, sort=True)

    Cs = [sp_matmul_topn(A, Bi.T, top_n=5, sort=True) for Bi in (B[:10], B[10:])]
    # scipy downcasts index arrays in the constructor, so set them directly
    Cs[1].indptr = Cs[1].indptr.astype(np.int64)
    Cs[1].indices = Cs[1].indices.astype(np.int64)

    C_zip = zip_sp_matmul_topn(top_n=5, C_mats=Cs)
    _assert_array_equal(C_zip.toarray(), C_ref.toarray())


@pytest.mark.parametrize(("physical", "logical", "expected"), [(8, 16, 7), (None, 4, 3), (None, None, 1), (1, 2, 1)])
def test_default_n_threads(monkeypatch, physical, logical, expected):
    counts = {False: physical, True: logical}
    monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: counts[logical])
    assert api._default_n_threads() == expected


def _mixed_sign_random(rng, m, n, density, dtype):
    X = sparse.random(m, n, density=density, format="csr", random_state=rng)
    if np.issubdtype(dtype, np.integer):
        X.data = rng.integers(-5, 6, size=X.nnz).astype(X.dtype)
    else:
        X.data = rng.standard_normal(X.nnz)
    return X.astype(dtype)


def _dense_topn(C, top_n):
    """Keep the `top_n` largest stored values of each row of `C`, as a dense array."""
    C = C.tocsr()
    out = np.zeros(C.shape, dtype=C.dtype)
    for i in range(C.shape[0]):
        start, end = C.indptr[i], C.indptr[i + 1]
        keep = np.argsort(C.data[start:end])[::-1][:top_n]
        out[i, C.indices[start:end][keep]] = C.data[start:end][keep]
    return out


@pytest.mark.filterwarnings("ignore:sparse_dot_topn. extension was compiled without")
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("n_threads", [None, 2])
@pytest.mark.parametrize("sort", [False, True])
def test_sp_matmul_topn_negative_values(dtype, n_threads, sort):
    A = sparse.csr_matrix(np.eye(2, dtype=dtype))
    B = sparse.csr_matrix(np.array([[-2, 3, -1], [-5, 0, 0]], dtype=dtype))

    C = sp_matmul_topn(A, B, top_n=2, sort=sort, n_threads=n_threads)
    _assert_array_equal(C.toarray(), np.array([[0, 3, -1], [-5, 0, 0]], dtype=dtype))


@pytest.mark.filterwarnings("ignore:sparse_dot_topn. extension was compiled without")
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize("n_threads", [None, 2])
def test_sp_matmul_topn_mixed_sign(rng, dtype, n_threads):
    A = _mixed_sign_random(rng, 100, 50, 0.2, dtype)
    B = _mixed_sign_random(rng, 50, 80, 0.2, dtype)
    C_ref = A.dot(B)
    C_ref.eliminate_zeros()

    # integer products have ties, so only compare when all values are kept
    top_ns = [B.shape[1]] if np.issubdtype(dtype, np.integer) else [5, B.shape[1]]
    # mixed signs cancel to small values whose float32 rounding differs from scipy's when FMA is used
    atol = 1e-5 if dtype == np.float32 else 1e-8
    for top_n in top_ns:
        C = sp_matmul_topn(A, B, top_n=top_n, sort=True, n_threads=n_threads)
        _assert_array_equal(C.toarray(), _dense_topn(C_ref, top_n), atol=atol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_zip_sp_matmul_topn_negative_values(dtype):
    Cs = [sparse.csr_matrix(np.array([[-1, -2]], dtype=dtype)), sparse.csr_matrix(np.array([[-3]], dtype=dtype))]
    C_zip = zip_sp_matmul_topn(top_n=2, C_mats=Cs)
    _assert_array_equal(C_zip.toarray(), np.array([[-1, -2, 0]], dtype=dtype))


@pytest.mark.parametrize("func", [sp_matmul, sp_matmul_topn])
def test_csc_csc_square_result(rng, func):
    # `A.shape[0] == B.shape[1]` used to trigger the transposed-inputs path even though `A * B` is defined
    A = sparse.random(30, 40, density=0.2, format="csc", random_state=rng)
    B = sparse.random(40, 30, density=0.2, format="csc", random_state=rng)
    kwargs = {"top_n": B.shape[1]} if func is sp_matmul_topn else {}

    C = func(A, B, **kwargs)
    C_ref = A.tocsr().dot(B.tocsr())
    assert C.shape == C_ref.shape
    _assert_array_equal(C.toarray(), C_ref.toarray())


@pytest.mark.parametrize("dtypes", [(np.float32, np.float64), (np.int32, np.int64)])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("func", [sp_matmul, sp_matmul_topn])
def test_mixed_precision(rng, dtypes, swap, func):
    dtype_a, dtype_b = dtypes[::-1] if swap else dtypes
    A = sparse.random(20, 10, density=0.5, format="csr", dtype=dtype_a, random_state=rng)
    B = sparse.random(10, 30, density=0.5, format="csr", dtype=dtype_b, random_state=rng)
    kwargs = {"top_n": 5, "sort": True} if func is sp_matmul_topn else {}

    C = func(A, B, **kwargs)
    C_ref = func(A.astype(dtypes[1]), B.astype(dtypes[1]), **kwargs)
    assert C.dtype == dtypes[1]
    _assert_smat_equal(C, C_ref)


@pytest.mark.parametrize("func", [sp_matmul, sp_matmul_topn])
def test_int_float_mix_raises(rng, func):
    A = sparse.random(20, 10, density=0.5, format="csr", dtype=np.int64, random_state=rng)
    B = sparse.random(10, 30, density=0.5, format="csr", dtype=np.float64, random_state=rng)
    kwargs = {"top_n": 5} if func is sp_matmul_topn else {}
    with pytest.raises(TypeError):
        func(A, B, **kwargs)


def test_zip_sp_matmul_topn_large_nrows_top_n():
    # nrows * top_n does not fit in a 32 bit integer, the number of elements does
    nrows, top_n = 2**20, 2**11
    C_i = sparse.csr_matrix(([1.0], ([nrows - 1], [top_n - 1])), shape=(nrows, top_n))
    C = zip_sp_matmul_topn(top_n=top_n, C_mats=[C_i, C_i])
    assert C.nnz == 2
    _assert_array_equal(C[nrows - 1].toarray(), sparse.hstack([C_i, C_i]).tocsr()[nrows - 1].toarray())


def test_zip_sp_matmul_topn_many_columns():
    # the last column index of the result does not fit in a 32 bit integer
    ncols = 2**31 - 1
    C_i = sparse.csr_matrix(([1.0], [ncols - 1], [0, 1]), shape=(1, ncols))
    C = zip_sp_matmul_topn(top_n=2, C_mats=[C_i, C_i])
    assert C.shape == (1, 2 * ncols)
    _assert_array_equal(np.sort(C.indices), [ncols - 1, 2 * ncols - 1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_sp_matmul_topn_sizing_early_stop(dtype):
    # The first list fills the reservation. The next cancels the leading
    # value and introduces a new maximum. Later rows touch 4, 2 and 0 columns.
    A = sparse.csr_matrix([[1, 1], [1, 0], [0, 1], [0, 0]], dtype=dtype)
    B = sparse.csr_matrix([[5, 4, 3, 2, 0], [-5, 0, 0, 0, 100]], dtype=dtype)

    C = sp_matmul_topn(A, B, top_n=3, threshold=None, sort=True, n_threads=1)

    expected = np.array([[0, 4, 3, 0, 100], [5, 4, 3, 0, 0], [-5, 0, 0, 0, 100], [0, 0, 0, 0, 0]], dtype=dtype)
    _assert_array_equal(C.toarray(), expected)
    _assert_array_equal(C.indptr, [0, 3, 6, 8, 8])


def _read_only(mat):
    # joblib passes large arrays to its workers as read-only memory maps
    mat = mat.copy()
    for arr in (mat.data, mat.indices, mat.indptr):
        arr.flags.writeable = False
    return mat


@pytest.mark.parametrize("n_threads", [1, 2] if _has_openmp_support else [1])
@pytest.mark.parametrize(("func", "kwargs"), [(sp_matmul, {}), (sp_matmul_topn, {"top_n": 5})])
def test_read_only_inputs(rng, n_threads, func, kwargs):
    A = sparse.random(20, 10, density=0.5, format="csr", random_state=rng)
    B = sparse.random(10, 30, density=0.5, format="csr", random_state=rng)
    C = func(_read_only(A), _read_only(B), n_threads=n_threads, **kwargs)
    _assert_smat_equal(C, func(A, B, n_threads=n_threads, **kwargs))


def test_zip_sp_matmul_topn_read_only_inputs(rng):
    C_mats = [sparse.random(20, 30, density=0.5, format="csr", random_state=rng) for _ in range(2)]
    C_ref = zip_sp_matmul_topn(top_n=5, C_mats=C_mats)
    C_mats = [_read_only(C) for C in C_mats]
    _assert_smat_equal(zip_sp_matmul_topn(top_n=5, C_mats=C_mats), C_ref)

    B_ncols = np.array([30, 30], C_ref.indptr.dtype)
    B_ncols.flags.writeable = False
    data, _, _ = _core.zip_sp_matmul_topn(
        top_n=5,
        Z_max_nnz=C_ref.nnz,
        nrows=20,
        B_ncols=B_ncols,
        data=[C.data for C in C_mats],
        indptr=[C.indptr for C in C_mats],
        indices=[C.indices for C in C_mats],
    )
    _assert_array_equal(data, C_ref.data)


@pytest.mark.parametrize("sort", [True, False])
def test_extension_topn_read_only_inputs(rng, sort):
    # the functions in `api` copy the index arrays of A and B, the extension gets them as they are
    A = sparse.random(20, 10, density=0.5, format="csr", random_state=rng)
    B = sparse.random(10, 30, density=0.5, format="csr", random_state=rng)
    kwargs = {"top_n": 5, "sort": sort, "threshold": 0.0}

    C = unchecked.sp_matmul_topn(_read_only(A), _read_only(B), density=1.0, **kwargs)
    _assert_smat_equal(C, unchecked.sp_matmul_topn(A, B, density=1.0, **kwargs))
    if _has_openmp_support:
        C = unchecked.sp_matmul_topn_mt(_read_only(A), _read_only(B), n_threads=2, **kwargs)
        _assert_smat_equal(C, unchecked.sp_matmul_topn_mt(A, B, n_threads=2, **kwargs))


def test_extension_sp_matmul_read_only_inputs(rng):
    A = _read_only(sparse.random(20, 10, density=0.5, format="csr", random_state=rng))
    B = _read_only(sparse.random(10, 30, density=0.5, format="csr", random_state=rng))
    args = (20, 30, A.data, A.indptr, A.indices, B.data, B.indptr, B.indices)
    results = [_core.sp_matmul(*args)]
    if _has_openmp_support:
        results.append(_core.sp_matmul_mt(20, 30, 2, *args[2:]))
    for data, indices, indptr in results:
        _assert_smat_equal(sparse.csr_matrix((data, indices, indptr), shape=(20, 30)), A.dot(B))
