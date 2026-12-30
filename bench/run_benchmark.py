# Copyright (c) 2023 ING Analytics Wholesale Banking
"""Offline, interleaved A/B performance benchmark for sparse_dot_topn.

Compares two *installed* builds of sparse_dot_topn, each given as the Python interpreter of
an isolated environment, on committed SHA-256-verified SEC EDGAR TF-IDF fixtures plus one
deterministic wide corpus resampled from them.

This script is the orchestrator. It spawns worker processes with each interpreter, interleaving
them in ABBA order so drift (thermals, frequency scaling, background load) hits both builds
equally. Both builds run the case definitions of *this* file, outputs must be bit-identical,
peak RSS is measured per case in fresh processes, and every timing delta is reported with a
bootstrap confidence interval and an A/A noise estimate (baseline vs itself).

Typical usage (see bench/README.md for creating the two environments):
    python bench/run_benchmark.py \
        --baseline /tmp/sdtn-master/bin/python \
        --candidate /tmp/sdtn-branch/bin/python \
        --json /tmp/bench_ab.json

Single-build exploration (no verdicts):
    python bench/run_benchmark.py --python /tmp/sdtn-branch/bin/python
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse

import numpy as np
import psutil

if TYPE_CHECKING:
    from collections.abc import Callable

    from scipy.sparse import csr_matrix

SCHEMA_VERSION = 3
SCRIPT_PATH = Path(__file__).resolve()
BENCH_DIR = SCRIPT_PATH.parent
DATA_DIR = BENCH_DIR / "data"
MB = 1024.0 * 1024.0

# Pinned SHA-256 hashes for committed fixtures. Do NOT modify without maintainer approval.
FIXTURE_SHA256: dict[str, str] = {
    "edgar_word_100k.npz": "05202f3e33b0611d2862c89f8c3d0713a34d0b502afc72d51aa47414c1d63e1a",
    "edgar_char3_40k.npz": "0db77ea738cd073d0fbe3d96cb2737e7812502b20685b1160c16c80fb14936e6",
}

# Wide corpus: documents resampled from the word fixture's empirical document-length and
# document-frequency distributions (Zipf skew preserved), giving millions of output columns
# whose accumulators do not fit in cache. Generated from the raw PCG64 bit stream, which is
# stable across NumPy versions; the resulting structure is pinned below.
WIDE_SEED = 20240611
WIDE_N_DOCS = 4_000_000
WIDE_QUERY_ROWS = 100
WIDE_MATMUL_ROWS = 32
# Query rows (A) are sized for ~0.2 s single-threaded calls; B keeps its full column count,
# so accumulator sizes and cache behaviour match the full fixtures.
WORD_QUERY_ROWS = 10_000
CHAR3_QUERY_ROWS = 4_000
CHAR3_MATMUL_ROWS = 5_000
WIDE_STRUCTURE_SHA256 = "7779e63c27d2e294e4dab39e1e2e0fd765581383e517b2c1bc044747bd23fdaa"

MIN_ROUNDS_FOR_PR = 6
MIN_REPEATS_FOR_PR = 5
MIN_RSS_ROUNDS_FOR_PR = 3
# fresh processes differ by a few MB depending on allocator cache reuse
RSS_ABS_TOLERANCE_MB = 4.0
# Memory workers return freed large blocks to the OS immediately, so the peak reflects live
# allocations instead of allocator caching, whose reuse depends on the exact block sizes.
RSS_WORKER_ENV = {
    "MallocLargeCache": "0",  # macOS libmalloc
    "MALLOC_MMAP_THRESHOLD_": "131072",  # glibc; a fixed threshold disables its dynamic growth
}
N_BOOTSTRAP = 4000
BOOTSTRAP_SEED = 0


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """Hash as `git hash-object` would, so a report can be matched against `git ls-tree master bench/`."""
    content = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


def _verified_fixture_path(filename: str) -> Path:
    if filename not in FIXTURE_SHA256:
        msg = f"Unknown fixture: {filename}"
        raise ValueError(msg)
    path = DATA_DIR / filename
    if not path.exists():
        msg = f"Benchmark fixture not found: {path}"
        raise FileNotFoundError(msg)
    actual = sha256_file(path)
    expected = FIXTURE_SHA256[filename]
    if actual != expected:
        msg = (
            f"SHA-256 mismatch for {path.name}!\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}\n"
            "Do not modify or replace the committed benchmark fixtures."
        )
        raise RuntimeError(msg)
    return path


def _read_fixture(filename: str) -> dict[str, np.ndarray]:
    with np.load(_verified_fixture_path(filename), allow_pickle=False) as archive:
        return {k: archive[k] for k in ("data", "indices", "indptr", "shape", "idf")}


def _tfidf_from_counts(
    counts: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    shape: tuple[int, int],
    idf: np.ndarray,
    dtype: np.dtype,
) -> csr_matrix:
    from scipy.sparse import csr_matrix  # noqa: PLC0415

    mat = csr_matrix((counts.astype(dtype), indices, indptr), shape=shape)
    mat.data *= idf.astype(dtype, copy=False)[mat.indices]
    row_norms = np.sqrt(mat.power(2).sum(axis=1)).A1
    mat.data /= np.repeat(np.maximum(row_norms, dtype.type(1e-12)), np.diff(mat.indptr))
    return mat


def load_tfidf_fixture(filename: str, dtype: np.dtype = np.dtype(np.float32)) -> csr_matrix:
    """Verify SHA-256 of a committed fixture and reconstruct its L2-normalized CSR matrix."""
    a = _read_fixture(filename)
    shape = (int(a["shape"][0]), int(a["shape"][1]))
    return _tfidf_from_counts(
        a["data"],
        a["indices"].astype(np.int32, copy=False),
        a["indptr"].astype(np.int32, copy=False),
        shape,
        a["idf"],
        dtype,
    )


def _uniform_from_raw(bitgen: np.random.PCG64, n: int) -> np.ndarray:
    return (bitgen.random_raw(n) >> np.uint64(11)).astype(np.float64) * (2.0**-53)


def generate_wide_structure() -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Deterministically generate the wide corpus as (indptr, indices, counts, n_terms)."""
    a = _read_fixture("edgar_word_100k.npz")
    n_terms = int(a["shape"][1])
    cum_df = np.cumsum(np.bincount(a["indices"], minlength=n_terms), dtype=np.int64)
    cum_len = np.cumsum(np.bincount(np.diff(a["indptr"].astype(np.int64))), dtype=np.int64)

    bitgen = np.random.PCG64(WIDE_SEED)
    u_len = np.floor(_uniform_from_raw(bitgen, WIDE_N_DOCS) * cum_len[-1])
    lens = np.searchsorted(cum_len, u_len, side="right").astype(np.int64)
    u_term = np.floor(_uniform_from_raw(bitgen, int(lens.sum())) * cum_df[-1])
    terms = np.searchsorted(cum_df, u_term, side="right").astype(np.int64)

    # merge duplicate terms within a document into counts, rows sorted by term
    key = np.repeat(np.arange(WIDE_N_DOCS, dtype=np.int64), lens) * n_terms + terms
    key.sort()
    first = np.ones(key.size, dtype=bool)
    first[1:] = key[1:] != key[:-1]
    starts = np.flatnonzero(first)
    counts = np.diff(np.append(starts, key.size)).astype(np.uint8)
    key = key[starts]
    rows = key // n_terms
    indices = (key % n_terms).astype(np.int32)
    indptr = np.zeros(WIDE_N_DOCS + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=WIDE_N_DOCS), out=indptr[1:])
    return indptr, indices, counts, n_terms


def wide_structure_sha256(indptr: np.ndarray, indices: np.ndarray, counts: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in (indptr, indices, counts):
        arr = np.ascontiguousarray(arr)
        h.update(arr.dtype.str.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def load_wide_corpus(dtype: np.dtype = np.dtype(np.float32)) -> csr_matrix:
    indptr, indices, counts, n_terms = generate_wide_structure()
    digest = wide_structure_sha256(indptr, indices, counts)
    if digest != WIDE_STRUCTURE_SHA256:
        msg = (
            "Wide corpus structure does not match its pinned SHA-256.\n"
            f"  expected: {WIDE_STRUCTURE_SHA256}\n  actual:   {digest}\n"
            "Do not modify the wide-corpus generator or its parameters."
        )
        raise RuntimeError(msg)
    idf = _read_fixture("edgar_word_100k.npz")["idf"]
    return _tfidf_from_counts(counts, indices, indptr.astype(np.int32), (WIDE_N_DOCS, n_terms), idf, dtype)


def _with_int64_indices(mat: csr_matrix) -> csr_matrix:
    mat = mat.copy()
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    return mat


def prepare_dataset(name: str) -> dict[str, Any]:
    if name == "word":
        m32 = load_tfidf_fixture("edgar_word_100k.npz", np.dtype(np.float32))
        m64 = load_tfidf_fixture("edgar_word_100k.npz", np.dtype(np.float64))
        half = m32.shape[0] // 2
        return {
            "A": m32[:WORD_QUERY_ROWS].tocsr(),
            "B": m32[half:].T.tocsr(),
            "A64": m64[:WORD_QUERY_ROWS].tocsr(),
            "B64": m64[half:].T.tocsr(),
            # fewer columns for full sp_matmul to keep the dense-ish output bounded
            "B_mm": m32[half : half + 25_000].T.tocsr(),
        }
    if name == "char3":
        m32 = load_tfidf_fixture("edgar_char3_40k.npz", np.dtype(np.float32))
        half = m32.shape[0] // 2
        d = {
            "A": m32[:CHAR3_QUERY_ROWS].tocsr(),
            "B": m32[half:].T.tocsr(),
            "A_mm": m32[:CHAR3_MATMUL_ROWS].tocsr(),
            "B_mm": m32[half : half + 10_000].T.tocsr(),
        }
        d["Ai64"] = _with_int64_indices(d["A"])
        d["Bi64"] = _with_int64_indices(d["B"])

        from sparse_dot_topn import sp_matmul_topn  # noqa: PLC0415

        chunk = half // 4
        A_zip = m32[:half].tocsr()
        d["C_zip"] = [
            sp_matmul_topn(
                A_zip,
                m32[half + i * chunk : half + (i + 1) * chunk].T.tocsr(),
                top_n=20,
                threshold=0.0,
                sort=True,
                n_threads=1,
            )
            for i in range(4)
        ]
        return d
    if name == "wide":
        queries = load_tfidf_fixture("edgar_word_100k.npz", np.dtype(np.float32))
        return {
            "A": queries[:WIDE_QUERY_ROWS].tocsr(),
            "A_mm": queries[:WIDE_MATMUL_ROWS].tocsr(),
            "B": load_wide_corpus(np.dtype(np.float32)).T.tocsr(),
        }
    msg = f"Unknown dataset: {name}"
    raise ValueError(msg)


def save_dataset(d: dict[str, Any], directory: Path) -> None:
    """Store prepared inputs once per build; workers load them without building temporaries."""
    directory.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict[str, Any]] = {}
    for name, value in d.items():
        mats = value if isinstance(value, list) else [value]
        for i, m in enumerate(mats):
            entry = f"{name}/{i}" if isinstance(value, list) else name
            for field in ("data", "indices", "indptr"):
                np.save(directory / f"{len(index)}_{field}.npy", getattr(m, field))
            index[entry] = {"file": len(index), "shape": [int(x) for x in m.shape]}
    (directory / "index.json").write_text(json.dumps(index), encoding="utf-8")


def load_dataset(directory: Path) -> dict[str, Any]:
    from scipy.sparse import csr_matrix  # noqa: PLC0415

    index = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for entry, meta in index.items():
        # .npy files are read straight into the destination array (no zipfile temporaries)
        arrays = {f: np.load(directory / f"{meta['file']}_{f}.npy") for f in ("data", "indices", "indptr")}
        # assign arrays directly: the constructor may downcast int64 indices
        m = csr_matrix(tuple(meta["shape"]), dtype=arrays["data"].dtype)
        m.data, m.indices, m.indptr = arrays["data"], arrays["indices"], arrays["indptr"]
        name, _, idx = entry.partition("/")
        if idx:
            out.setdefault(name, []).append(m)
        else:
            out[name] = m
    return out


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

DATASETS = ("word", "char3", "wide")


@dataclass(frozen=True)
class CaseDef:
    name: str
    dataset: str
    threaded: bool
    make: Callable[[dict[str, Any], int], Callable[[], Any]]


def _topn(a: str, b: str, **kwargs: Any) -> Callable[[dict[str, Any], int], Callable[[], Any]]:
    def make(d: dict[str, Any], nt: int) -> Callable[[], Any]:
        from sparse_dot_topn import sp_matmul_topn  # noqa: PLC0415

        A, B = d[a], d[b]
        return lambda: sp_matmul_topn(A, B, n_threads=nt, **kwargs)

    return make


def _matmul(a: str, b: str) -> Callable[[dict[str, Any], int], Callable[[], Any]]:
    def make(d: dict[str, Any], nt: int) -> Callable[[], Any]:
        from sparse_dot_topn import sp_matmul  # noqa: PLC0415

        A, B = d[a], d[b]
        return lambda: sp_matmul(A, B, n_threads=nt)

    return make


def _zip(d: dict[str, Any], nt: int) -> Callable[[], Any]:
    from sparse_dot_topn import zip_sp_matmul_topn  # noqa: PLC0415

    mats = d["C_zip"]
    return lambda: zip_sp_matmul_topn(top_n=20, C_mats=mats)


def case_defs() -> list[CaseDef]:
    defs: list[CaseDef] = []
    for ds in ("word", "char3"):
        defs += [
            CaseDef(f"{ds}: topn=20 thr=0.0 f32", ds, True, _topn("A", "B", top_n=20, threshold=0.0)),
            CaseDef(
                f"{ds}: topn=20 thr=0.5 d=0.1 sort f32",
                ds,
                True,
                _topn("A", "B", top_n=20, threshold=0.5, density=0.1, sort=True),
            ),
            CaseDef(f"{ds}: topn=100 thr=0.0 f32", ds, True, _topn("A", "B", top_n=100, threshold=0.0)),
        ]
    # threshold=None does the same work as 0.0 on non-negative TF-IDF data, so it is not a separate case
    defs += [
        CaseDef("word: topn=20 thr=0.0 f64", "word", True, _topn("A64", "B64", top_n=20, threshold=0.0)),
        CaseDef(
            "char3: topn=20 thr=0.0 f32 idx64",
            "char3",
            True,
            _topn("Ai64", "Bi64", top_n=20, threshold=0.0, idx_dtype=np.int64),
        ),
        CaseDef("word: sp_matmul 10k x 25k f32", "word", True, _matmul("A", "B_mm")),
        CaseDef("char3: sp_matmul 5k x 10k f32", "char3", True, _matmul("A_mm", "B_mm")),
        CaseDef("char3: zip_sp_matmul_topn 4x 20k x 5k f32", "char3", False, _zip),
        CaseDef(
            f"wide: topn=10 thr=0.0 f32 ({WIDE_QUERY_ROWS} rows)",
            "wide",
            True,
            _topn("A", "B", top_n=10, threshold=0.0),
        ),
        CaseDef(f"wide: sp_matmul f32 ({WIDE_MATMUL_ROWS} rows)", "wide", True, _matmul("A_mm", "B")),
    ]
    return defs


def case_key(name: str, nt: int) -> str:
    return f"{name} | t={nt}"


def select_cases(datasets: list[str], threads: list[int], pattern: str | None) -> list[tuple[str, CaseDef, int]]:
    regex = re.compile(pattern) if pattern else None
    selected = []
    for ds in datasets:
        for cdef in case_defs():
            if cdef.dataset != ds:
                continue
            for nt in threads if cdef.threaded else [1]:
                key = case_key(cdef.name, nt)
                if regex is None or regex.search(key):
                    selected.append((key, cdef, nt))
    return selected


def resolve_keys(keys: list[str]) -> list[tuple[str, CaseDef, int]]:
    by_name = {c.name: c for c in case_defs()}
    out = []
    for key in keys:
        name, nt = key.rsplit(" | t=", 1)
        out.append((key, by_name[name], int(nt)))
    return out


# ---------------------------------------------------------------------------
# Worker side (runs inside the environment under test)
# ---------------------------------------------------------------------------


def hash_csr(mat: csr_matrix) -> str:
    h = hashlib.sha256(repr(tuple(mat.shape)).encode())
    for arr in (mat.indptr, mat.indices, mat.data):
        arr = np.ascontiguousarray(arr)
        h.update(arr.dtype.str.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def _core_module_path() -> Path:
    from sparse_dot_topn.lib import _sparse_dot_topn_core as core  # noqa: PLC0415

    return Path(core.__file__).resolve()


def worker_fingerprint() -> dict[str, Any]:
    import importlib.metadata as md  # noqa: PLC0415

    import scipy  # noqa: PLC0415

    import sparse_dot_topn  # noqa: PLC0415
    from sparse_dot_topn.lib import _sparse_dot_topn_core as core  # noqa: PLC0415

    core_path = _core_module_path()
    direct_url = None
    try:
        txt = md.distribution("sparse_dot_topn").read_text("direct_url.json")
        direct_url = json.loads(txt) if txt else None
    except md.PackageNotFoundError:
        pass
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "executable": sys.executable,
        "prefix": sys.prefix,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sparse_dot_topn": getattr(sparse_dot_topn, "__version__", "unknown"),
        "core_file": str(core_path),
        "core_sha256": sha256_file(core_path),
        "core_files_in_lib": sorted(p.name for p in core_path.parent.glob("_sparse_dot_topn_core*")),
        "openmp": bool(getattr(core, "_has_openmp_support", False)),
        "direct_url": direct_url,
    }


def worker_timing(plan: dict[str, Any]) -> dict[str, Any]:
    cases = resolve_keys(plan["keys"])
    data = {ds: load_dataset(Path(path)) for ds, path in plan["data"].items()}
    results: dict[str, Any] = {}
    for key, cdef, nt in cases:
        fn = cdef.make(data[cdef.dataset], nt)
        for _ in range(plan["warmup"]):
            del_res = fn()
            del del_res
        samples: list[float] = []
        hashes: list[str] = []
        nnz, total = 0, 0.0
        for i in range(plan["repeats"]):
            gc.collect()
            t0 = time.perf_counter()
            res = fn()
            samples.append((time.perf_counter() - t0) * 1000.0)
            if i in (0, plan["repeats"] - 1):
                hashes.append(hash_csr(res))
            if i == 0:
                nnz = int(res.nnz)
                total = float(res.data.sum(dtype=np.float64)) if res.nnz else 0.0
            del res
        results[key] = {"samples_ms": samples, "hashes": sorted(set(hashes)), "nnz": nnz, "sum": total}
        del fn
    return {"core_sha256": sha256_file(_core_module_path()), "cases": results}


def _release_free_memory() -> None:
    gc.collect()
    try:
        if sys.platform.startswith("linux"):
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        elif sys.platform == "darwin":
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            libc.malloc_zone_pressure_relief.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            libc.malloc_zone_pressure_relief(None, 0)
    except (OSError, AttributeError):
        pass


def _ru_maxrss_bytes() -> int:
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maxrss if sys.platform == "darwin" else maxrss * 1024


def _linux_status_bytes(field: str) -> int:
    for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) * 1024
    msg = f"{field} not found in /proc/self/status"
    raise RuntimeError(msg)


def _peak_linux(fn: Callable[[], Any]) -> dict[str, Any] | None:
    try:
        # "5" resets VmHWM to the current RSS
        Path("/proc/self/clear_refs").write_text("5", encoding="ascii")
        base = _linux_status_bytes("VmRSS")
    except (OSError, RuntimeError):
        return None
    res = fn()
    peak = _linux_status_bytes("VmHWM")
    del res
    return {"extra_mb": max(peak - base, 0) / MB, "method": "Linux VmHWM after clear_refs"}


def _peak_darwin(fn: Callable[[], Any]) -> dict[str, Any] | None:
    # phys_footprint excludes pages the allocator has marked reusable, unlike RSS
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_reset_footprint_interval.argtypes = [ctypes.c_int]
    except (OSError, AttributeError):
        return None
    pid = os.getpid()
    buf = (ctypes.c_uint64 * 37)()  # rusage_info_v4: 16-byte uuid + 35 uint64 fields
    phys_footprint, interval_max = 2 + 7, 2 + 33

    def rusage() -> None:
        if lib.proc_pid_rusage(pid, 4, ctypes.byref(buf)) != 0:
            msg = "proc_pid_rusage failed"
            raise OSError(msg)

    try:
        if lib.proc_reset_footprint_interval(pid) != 0:
            return None
        rusage()
    except OSError:
        return None
    base = buf[phys_footprint]
    res = fn()
    rusage()
    del res
    return {"extra_mb": max(buf[interval_max] - base, 0) / MB, "method": "macOS interval max phys_footprint"}


def _peak_sampled(fn: Callable[[], Any]) -> dict[str, Any]:
    proc = psutil.Process()
    base = peak = proc.memory_info().rss
    stop = threading.Event()

    def sampler() -> None:
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, proc.memory_info().rss)
            stop.wait(0.0005)

    maxrss_before = _ru_maxrss_bytes()
    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    try:
        res = fn()
        peak = max(peak, proc.memory_info().rss)
        del res
    finally:
        stop.set()
        thread.join()
    method = "RSS sampling (0.5 ms)"
    if _ru_maxrss_bytes() > maxrss_before:
        peak = max(peak, _ru_maxrss_bytes())
        method += " + ru_maxrss"
    return {"extra_mb": max(peak - base, 0) / MB, "method": method}


def measure_peak_extra(fn: Callable[[], Any]) -> dict[str, Any]:
    """Peak memory growth above the current level during one cold call to `fn`."""
    _release_free_memory()
    out = None
    if sys.platform.startswith("linux"):
        out = _peak_linux(fn)
    elif sys.platform == "darwin":
        out = _peak_darwin(fn)
    return out if out is not None else _peak_sampled(fn)


def worker_rss(plan: dict[str, Any]) -> dict[str, Any]:
    """Measure one case in a fresh process on inputs loaded from disk.

    Inputs are loaded rather than built so that no freed temporaries sit in the allocator's
    caches, where the kernel's allocations would reuse them invisibly. The call is cold: no
    warmup, so the kernel's buffers are first-touch allocations for both builds.
    """
    ((_, cdef, nt),) = resolve_keys(plan["keys"])
    fn = cdef.make(load_dataset(Path(plan["data"])), nt)
    out = measure_peak_extra(fn)
    out["core_sha256"] = sha256_file(_core_module_path())
    return out


def worker_main(mode: str, plan_path: Path | None, out_path: Path) -> int:
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path else {}
    if mode == "fingerprint":
        result = worker_fingerprint()
    elif mode == "timing":
        result = worker_timing(plan)
    elif mode == "rss":
        result = worker_rss(plan)
    elif mode == "prepare":
        save_dataset(prepare_dataset(plan["dataset"]), Path(plan["data"]))
        result = {"core_sha256": sha256_file(_core_module_path())}
    elif mode == "wide-hash":
        indptr, indices, counts, _ = generate_wide_structure()
        result = {"sha256": wide_structure_sha256(indptr, indices, counts), "nnz": int(indices.size)}
    else:
        msg = f"Unknown worker mode: {mode}"
        raise ValueError(msg)
    out_path.write_text(json.dumps(result), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Orchestrator side
# ---------------------------------------------------------------------------


class BenchmarkError(RuntimeError):
    pass


def run_worker(
    python: str, mode: str, plan: dict[str, Any] | None, tmpdir: Path, env: dict[str, str] | None = None
) -> dict[str, Any]:
    token = uuid.uuid4().hex
    plan_path = tmpdir / f"plan_{token}.json"
    out_path = tmpdir / f"out_{token}.json"
    cmd = [python, str(SCRIPT_PATH), "--_worker", mode, "--_out", str(out_path)]
    if plan is not None:
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        cmd += ["--_plan", str(plan_path)]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        cwd=tempfile.gettempdir(),
        env={**os.environ, **env} if env else None,
    )
    if proc.returncode != 0:
        msg = f"Worker `{mode}` failed with {python} (exit {proc.returncode}):\n{proc.stderr[-4000:]}"
        raise BenchmarkError(msg)
    result = json.loads(out_path.read_text(encoding="utf-8"))
    out_path.unlink()
    if plan is not None:
        plan_path.unlink()
    return result


def _detect_cpu_model() -> str:
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL
            )
            if out.strip():
                return out.strip()
        elif sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def host_info() -> dict[str, Any]:
    phys = psutil.cpu_count(logical=False) or 1
    logical = psutil.cpu_count(logical=True) or phys
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": _detect_cpu_model(),
        "cores": f"{phys} physical / {logical} logical",
        "memory_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "loadavg_start": [round(x, 2) for x in os.getloadavg()],
    }


def source_info(fp: dict[str, Any]) -> dict[str, Any]:
    """Locate the source tree a build was installed from and its git state."""
    info: dict[str, Any] = {"source": None, "git_rev": None, "git_dirty": None, "editable": False}
    du = fp.get("direct_url") or {}
    url = du.get("url", "")
    info["editable"] = bool(du.get("dir_info", {}).get("editable", False))
    if url.startswith("file://"):
        src = Path(unquote(urlparse(url).path))
        info["source"] = str(src)
        try:
            info["git_rev"] = subprocess.check_output(
                ["git", "-C", str(src), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            status = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(src),
                    "status",
                    "--porcelain",
                    "--untracked-files=all",
                    "--",
                    "src",
                    "CMakeLists.txt",
                    "pyproject.toml",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            info["git_dirty"] = bool(status)
        except (OSError, subprocess.SubprocessError):
            pass
    elif url:
        info["source"] = url
        info["git_rev"] = du.get("vcs_info", {}).get("commit_id")
    return info


def check_builds(
    builds: dict[str, dict[str, Any]], threads: list[int], allow_env_mismatch: bool
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    for role, b in builds.items():
        fp, src = b["fingerprint"], b["source"]
        if len(fp["core_files_in_lib"]) > 1:
            warnings.append(
                f"{role}: multiple extension modules in {Path(fp['core_file']).parent}: {fp['core_files_in_lib']} "
                "(stale build artefacts were packaged; build from a clean worktree)"
            )
        if src["editable"]:
            warnings.append(f"{role}: editable install; build from a clean worktree with a non-editable install")
        if src["git_dirty"]:
            warnings.append(f"{role}: source tree {src['source']} has uncommitted/untracked changes under src/")
        if max(threads) > 1 and not fp["openmp"]:
            errors.append(f"{role}: built without OpenMP but multi-threaded cases requested")
    if len(builds) == 2:
        base, cand = builds["baseline"]["fingerprint"], builds["candidate"]["fingerprint"]
        if base["core_sha256"] == cand["core_sha256"]:
            errors.append("baseline and candidate load the identical extension binary; nothing to compare")
        for field in ("python_implementation", "python", "numpy", "scipy"):
            if base[field] != cand[field]:
                msg = f"environment mismatch: {field} {base[field]} (baseline) vs {cand[field]} (candidate)"
                (warnings if allow_env_mismatch else errors).append(msg)
        if base["openmp"] != cand["openmp"]:
            errors.append("baseline and candidate differ in OpenMP support")
    return errors, warnings


def _check_binary(info: dict[str, dict[str, Any]], role: str, res: dict[str, Any]) -> None:
    if res["core_sha256"] != info[role]["fingerprint"]["core_sha256"]:
        msg = f"{role}: extension binary changed during the run"
        raise BenchmarkError(msg)


def parallel_workers() -> int:
    """Concurrency for untimed workers (input preparation and memory), bounded by cores and RAM."""
    cores = psutil.cpu_count(logical=False) or 1
    avail_gb = psutil.virtual_memory().available / 2**30
    return max(1, min(4, cores // 2, int(avail_gb // 3)))


def run_benchmark(args: argparse.Namespace, builds: dict[str, str], tmpdir: Path) -> dict[str, Any]:
    started = time.time()
    host = host_info()

    info: dict[str, dict[str, Any]] = {}
    for role, python in builds.items():
        fp = run_worker(python, "fingerprint", None, tmpdir)
        info[role] = {"python_arg": python, "fingerprint": fp, "source": source_info(fp)}

    threads = parse_threads(args.threads)
    errors, warnings = check_builds(info, threads, args.allow_env_mismatch)
    if errors:
        raise BenchmarkError("Refusing to run:\n  - " + "\n  - ".join(errors))

    datasets = list(DATASETS) if args.dataset == "all" else args.dataset.split(",")
    cases = select_cases(datasets, threads, args.filter)
    if not cases:
        msg = "No cases selected"
        raise BenchmarkError(msg)
    keys = [k for k, _, _ in cases]
    roles = list(builds)
    n_parallel = parallel_workers()

    # Inputs are built once per build (C_zip depends on the build) and loaded by every worker.
    inputs = {
        (role, ds): tmpdir / f"{role}_{ds}" for role in roles for ds in dict.fromkeys(c.dataset for _, c, _ in cases)
    }
    with ThreadPoolExecutor(n_parallel) as pool:
        jobs = [
            pool.submit(run_worker, builds[role], "prepare", {"dataset": ds, "data": str(path)}, tmpdir)
            for (role, ds), path in inputs.items()
        ]
        for (role, _), job in zip(inputs, jobs):
            _check_binary(info, role, job.result())
    print(f"[prepare] {len(inputs)} input sets", file=sys.stderr, flush=True)

    timing: dict[str, dict[str, list[list[float]]]] = {k: {r: [] for r in roles} for k in keys}
    outputs: dict[str, dict[str, Any]] = {k: {r: {"hashes": set()} for r in roles} for k in keys}
    for rnd in range(args.rounds):
        order = roles if rnd % 2 == 0 else roles[::-1]
        for role in order:
            t0 = time.perf_counter()
            plan = {
                "keys": keys,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "data": {ds: str(path) for (r, ds), path in inputs.items() if r == role},
            }
            res = run_worker(builds[role], "timing", plan, tmpdir)
            _check_binary(info, role, res)
            for key, r in res["cases"].items():
                timing[key][role].append(r["samples_ms"])
                outputs[key][role]["hashes"].update(r["hashes"])
                outputs[key][role]["nnz"] = r["nnz"]
                outputs[key][role]["sum"] = r["sum"]
            print(
                f"[round {rnd + 1}/{args.rounds}] {role}: {time.perf_counter() - t0:.1f}s", file=sys.stderr, flush=True
            )

    rss: dict[str, dict[str, list[float]]] = {}
    rss_method = None
    if not args.no_rss:
        # Each process measures only its own peak, so memory workers can run concurrently.
        rss_jobs = [
            (key, role, {"keys": [key], "data": str(inputs[role, cdef.dataset])})
            for rnd in range(args.rss_rounds)
            for i, (key, cdef, _) in enumerate(cases)
            for role in (roles if (i + rnd) % 2 == 0 else roles[::-1])
        ]
        rss = {k: {r: [] for r in roles} for k in keys}
        t0 = time.perf_counter()
        with ThreadPoolExecutor(n_parallel) as pool:
            futures = [
                pool.submit(run_worker, builds[role], "rss", plan, tmpdir, RSS_WORKER_ENV) for _, role, plan in rss_jobs
            ]
            for (key, role, _), future in zip(rss_jobs, futures):
                res = future.result()
                _check_binary(info, role, res)
                rss[key][role].append(res["extra_mb"])
                rss_method = f"{res['method']}, allocator: " + " ".join(f"{k}={v}" for k, v in RSS_WORKER_ENV.items())
        print(
            f"[rss] {len(rss_jobs)} processes, {n_parallel} parallel: {time.perf_counter() - t0:.1f}s",
            file=sys.stderr,
            flush=True,
        )

    host["loadavg_end"] = [round(x, 2) for x in os.getloadavg()]
    return {
        "schema": SCHEMA_VERSION,
        "script": {
            "path": str(SCRIPT_PATH),
            "sha256": sha256_file(SCRIPT_PATH),
            "git_blob": git_blob_sha1(SCRIPT_PATH),
        },
        "fixtures": FIXTURE_SHA256,
        "wide": {
            "seed": WIDE_SEED,
            "n_docs": WIDE_N_DOCS,
            "query_rows": WIDE_QUERY_ROWS,
            "matmul_rows": WIDE_MATMUL_ROWS,
            "structure_sha256": WIDE_STRUCTURE_SHA256,
        },
        "host": host,
        "builds": info,
        "build_info": args.build_info,
        "settings": {
            "mode": "ab" if len(builds) == 2 else "single",
            "datasets": datasets,
            "threads": threads,
            "filter": args.filter,
            "rounds": args.rounds,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "rss_rounds": 0 if args.no_rss else args.rss_rounds,
            "rss_method": rss_method,
            "threshold_pct": args.threshold,
            "allow_output_change": args.allow_output_change,
            "allow_env_mismatch": args.allow_env_mismatch,
            "argv": sys.argv[1:],
        },
        "warnings": warnings,
        "wall_time_s": round(time.time() - started, 1),
        "raw": {
            "keys": keys,
            "timing": timing,
            "outputs": {
                k: {r: {**v, "hashes": sorted(v["hashes"])} for r, v in per.items()} for k, per in outputs.items()
            },
            "rss": rss,
        },
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _ratio_of_medians(b: np.ndarray, c: np.ndarray) -> float:
    return float(np.median(c) / np.median(b) - 1.0)


def bootstrap_ci(base: np.ndarray, cand: np.ndarray, seed: int) -> tuple[float, float]:
    """95% CI of median(cand)/median(base) - 1 via a paired hierarchical bootstrap.

    Rounds (adjacent baseline/candidate worker pairs) are resampled first, then repeats within
    each selected round, so both between-process and within-process variance are reflected.
    """
    rng = np.random.default_rng([BOOTSTRAP_SEED, seed])
    n_rounds, n_rep = base.shape
    ridx = rng.integers(0, n_rounds, size=(N_BOOTSTRAP, n_rounds, 1))
    b = base[ridx, rng.integers(0, n_rep, size=(N_BOOTSTRAP, n_rounds, n_rep))].reshape(N_BOOTSTRAP, -1)
    c = cand[ridx, rng.integers(0, n_rep, size=(N_BOOTSTRAP, n_rounds, n_rep))].reshape(N_BOOTSTRAP, -1)
    ratios = np.median(c, axis=1) / np.median(b, axis=1) - 1.0
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(lo), float(hi)


def analyse(payload: dict[str, Any]) -> dict[str, Any]:
    raw, settings = payload["raw"], payload["settings"]
    thr = settings["threshold_pct"] / 100.0
    ab = settings["mode"] == "ab"
    timing_rows, rss_rows, output_issues = [], [], []

    for i, key in enumerate(raw["keys"]):
        t = raw["timing"][key]
        if not ab:
            s = np.concatenate([np.asarray(x) for x in t["baseline"]])
            q1, q3 = np.percentile(s, [25, 75])
            timing_rows.append(
                {"key": key, "median_ms": float(np.median(s)), "min_ms": float(s.min()), "iqr_ms": float(q3 - q1)}
            )
        else:
            base, cand = np.asarray(t["baseline"]), np.asarray(t["candidate"])
            delta = _ratio_of_medians(base, cand)
            lo, hi = bootstrap_ci(base, cand, i)
            aa = _ratio_of_medians(base[0::2], base[1::2]) if base.shape[0] >= 2 else None
            if hi < 0 and delta < -thr:
                verdict = "IMPROVED"
            elif lo > 0 and delta > thr:
                verdict = "REGRESSED"
            elif lo >= -thr and hi <= thr:
                verdict = "NEUTRAL"
            else:
                verdict = "INCONCLUSIVE"
            timing_rows.append(
                {
                    "key": key,
                    "base_ms": float(np.median(base)),
                    "cand_ms": float(np.median(cand)),
                    "delta": delta,
                    "ci": [lo, hi],
                    "aa": aa,
                    "noisy": aa is not None and abs(aa) > thr,
                    "verdict": verdict,
                }
            )

        outs = raw["outputs"][key]
        for role, o in outs.items():
            if len(o["hashes"]) > 1:
                output_issues.append(
                    {
                        "key": key,
                        "kind": "NONDETERMINISTIC",
                        "detail": f"{role} produced {len(o['hashes'])} distinct outputs",
                    }
                )
        if ab and outs["baseline"]["hashes"] != outs["candidate"]["hashes"]:
            b, c = outs["baseline"], outs["candidate"]
            output_issues.append(
                {
                    "key": key,
                    "kind": "CHANGED",
                    "detail": f"nnz {b['nnz']:,} -> {c['nnz']:,}, sum {b['sum']:.9g} -> {c['sum']:.9g}",
                }
            )

        if key in raw["rss"]:
            r = raw["rss"][key]
            # reuse of already-resident free memory can only hide growth, so report the maximum
            b_mb = float(np.max(r["baseline"]))
            row: dict[str, Any] = {"key": key, "base_mb": b_mb, "base_min_mb": float(np.min(r["baseline"]))}
            if ab:
                c_mb = float(np.max(r["candidate"]))
                c_min = float(np.min(r["candidate"]))
                tol = max(thr * b_mb, RSS_ABS_TOLERANCE_MB)
                # Allocator region jitter is per process, a real change shifts every process:
                # require the ranges of both builds to be separated by more than the tolerance.
                if c_min - b_mb > tol:
                    verdict = "REGRESSED"
                elif row["base_min_mb"] - c_mb > tol:
                    verdict = "IMPROVED"
                else:
                    verdict = "NEUTRAL"
                row |= {"cand_mb": c_mb, "cand_min_mb": c_min, "delta_mb": c_mb - b_mb, "verdict": verdict}
            rss_rows.append(row)

    validity = []
    if settings["rounds"] < MIN_ROUNDS_FOR_PR:
        validity.append(f"rounds={settings['rounds']} < {MIN_ROUNDS_FOR_PR}")
    if settings["repeats"] < MIN_REPEATS_FOR_PR:
        validity.append(f"repeats={settings['repeats']} < {MIN_REPEATS_FOR_PR}")
    if settings["filter"] or sorted(settings["datasets"]) != sorted(DATASETS):
        validity.append("not all cases were run")
    if 1 not in settings["threads"] or max(settings["threads"]) < 2:
        validity.append("single- and multi-threaded runs are both required")
    if settings["rss_rounds"] < MIN_RSS_ROUNDS_FOR_PR:
        validity.append(f"rss_rounds={settings['rss_rounds']} < {MIN_RSS_ROUNDS_FOR_PR}")
    if settings["allow_output_change"] or settings["allow_env_mismatch"]:
        validity.append("safety overrides used")
    if payload["warnings"]:
        validity.append("build provenance warnings")
    if not ab:
        validity.append("single-build run")

    changed = any(x["kind"] == "CHANGED" for x in output_issues)
    failed = (
        any(r.get("verdict") == "REGRESSED" for r in timing_rows + rss_rows)
        or any(x["kind"] == "NONDETERMINISTIC" for x in output_issues)
        or (changed and not settings["allow_output_change"])
    )
    return {"timing": timing_rows, "rss": rss_rows, "outputs": output_issues, "validity": validity, "failed": failed}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def _split_key(key: str) -> tuple[str, str]:
    name, nt = key.rsplit(" | t=", 1)
    return name, nt


def render_markdown(payload: dict[str, Any], analysis: dict[str, Any]) -> str:
    s, host = payload["settings"], payload["host"]
    ab = s["mode"] == "ab"
    roles = ["baseline", "candidate"] if ab else ["baseline"]
    out: list[str] = []

    out.append("### Validity")
    if analysis["validity"]:
        out.append("**NOT VALID for PR submission:** " + "; ".join(analysis["validity"]))
    else:
        out.append("Valid configuration for PR submission.")
    out.append("")

    fp0 = payload["builds"]["baseline"]["fingerprint"]
    out += [
        "### Environment",
        f"- **OS:** {host['os']} | **CPU:** {host['cpu']} ({host['cores']}) | **RAM:** {host['memory_gb']} GB",
        f"- **Load average (1/5/15 min):** start {host['loadavg_start']}, end {host.get('loadavg_end')}",
        f"- **Python:** {fp0['python']} | **NumPy:** {fp0['numpy']} | **SciPy:** {fp0['scipy']}",
        f"- **Benchmark script:** git blob `{payload['script']['git_blob']}` "
        f"(compare with `git ls-tree master bench/run_benchmark.py`)",
        f"- **Settings:** rounds={s['rounds']} (ABBA), repeats={s['repeats']}, warmup={s['warmup']}, "
        f"threads={s['threads']}, threshold={s['threshold_pct']}%, RSS: {s['rss_method'] or 'skipped'}",
        f"- **Wall time:** {payload['wall_time_s']} s",
    ]
    if payload.get("build_info"):
        out.append(f"- **Build info:** `{payload['build_info']}`")
    out.append("")

    out.append("| Build | Git rev | Source | Extension SHA-256 | OpenMP | Version |")
    out.append("| :--- | :--- | :--- | :--- | :---: | :--- |")
    for role in roles:
        b = payload["builds"][role]
        src, fp = b["source"], b["fingerprint"]
        rev = (src["git_rev"] or "unknown")[:10] + ("-dirty" if src["git_dirty"] else "")
        out.append(
            f"| {role} | `{rev}` | `{src['source']}` | `{fp['core_sha256'][:16]}` | {fp['openmp']} | {fp['sparse_dot_topn']} |"
        )
    out.append("")

    if payload["warnings"]:
        out.append("**Warnings:**")
        out += [f"- {w}" for w in payload["warnings"]]
        out.append("")

    out.append("### Wall-clock time")
    if ab:
        out.append(
            "Medians over all rounds x repeats. Δ = candidate/baseline - 1 with a 95% paired bootstrap CI. "
            "A/A = baseline odd vs even rounds (noise floor)."
        )
        out.append("")
        out.append("| Case | Threads | Baseline (ms) | Candidate (ms) | Δ | 95% CI | A/A | Verdict |")
        out.append("| :--- | :---: | ---: | ---: | ---: | :---: | ---: | :--- |")
        for r in analysis["timing"]:
            name, nt = _split_key(r["key"])
            verdict = f"**{r['verdict']}**" if r["verdict"] in ("IMPROVED", "REGRESSED") else r["verdict"]
            aa = _pct(r["aa"]) + (" ⚠" if r["noisy"] else "")
            out.append(
                f"| {name} | {nt} | {r['base_ms']:.1f} | {r['cand_ms']:.1f} | {_pct(r['delta'])} | "
                f"[{_pct(r['ci'][0])}, {_pct(r['ci'][1])}] | {aa} | {verdict} |"
            )
        counts: dict[str, int] = {}
        for r in analysis["timing"]:
            counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
        out.append("")
        out.append("**Summary:** " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
        n_noisy = sum(r["noisy"] for r in analysis["timing"])
        if n_noisy:
            out.append(
                f"\n⚠ A/A noise exceeds the {s['threshold_pct']}% threshold on {n_noisy} case(s); "
                "the machine is too noisy for reliable verdicts on those cases."
            )
    else:
        out.append("| Case | Threads | Median (ms) | Min (ms) | IQR (ms) |")
        out.append("| :--- | :---: | ---: | ---: | ---: |")
        for r in analysis["timing"]:
            name, nt = _split_key(r["key"])
            out.append(f"| {name} | {nt} | {r['median_ms']:.1f} | {r['min_ms']:.1f} | {r['iqr_ms']:.1f} |")
    out.append("")

    if analysis["rss"]:
        out.append("### Peak memory growth during one cold call")
        out.append(
            f"Maximum (min-max range) over {s['rss_rounds']} fresh processes per build; method: {s['rss_method']}. "
            f"A verdict requires the ranges of both builds to be separated by > max({s['threshold_pct']}%, "
            f"{RSS_ABS_TOLERANCE_MB:g} MB)."
        )
        out.append("")
        if ab:
            out.append("| Case | Threads | Baseline (MB) | Candidate (MB) | Δ max (MB) | Verdict |")
            out.append("| :--- | :---: | ---: | ---: | ---: | :--- |")
            for r in analysis["rss"]:
                name, nt = _split_key(r["key"])
                verdict = f"**{r['verdict']}**" if r["verdict"] != "NEUTRAL" else r["verdict"]
                base = f"{r['base_mb']:.1f} ({r['base_min_mb']:.1f}-{r['base_mb']:.1f})"
                cand = f"{r['cand_mb']:.1f} ({r['cand_min_mb']:.1f}-{r['cand_mb']:.1f})"
                out.append(f"| {name} | {nt} | {base} | {cand} | {r['delta_mb']:+.1f} | {verdict} |")
        else:
            out.append("| Case | Threads | Peak growth (MB) |")
            out.append("| :--- | :---: | ---: |")
            for r in analysis["rss"]:
                name, nt = _split_key(r["key"])
                out.append(f"| {name} | {nt} | {r['base_mb']:.1f} |")
        out.append("")

    out.append("### Output parity")
    if not analysis["outputs"]:
        out.append(
            "All outputs bit-identical between builds and across rounds (SHA-256 of data, indices, indptr)."
            if ab
            else "All outputs deterministic across rounds."
        )
    else:
        for x in analysis["outputs"]:
            out.append(f"- **{x['kind']}** {x['key']}: {x['detail']}")
        if any(x["kind"] == "CHANGED" for x in analysis["outputs"]):
            out.append(
                "\nOutputs differ between builds. This must be explained and accepted in the linked issue"
                + (" (overridden with --allow-output-change)." if s["allow_output_change"] else ".")
            )
    out.append("")
    out.append(f"**Result:** {'FAIL' if analysis['failed'] else 'PASS'}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_threads(raw: str | None) -> list[int]:
    if raw is None:
        phys = psutil.cpu_count(logical=False) or 1
        return [1] if phys == 1 else [1, min(4, phys)]
    parsed = sorted({int(x.strip()) for x in raw.split(",") if x.strip()})
    if not parsed or any(t < 1 for t in parsed):
        msg = f"Thread counts must be >= 1, got {parsed}"
        raise ValueError(msg)
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Interleaved A/B benchmark for sparse_dot_topn builds.")
    parser.add_argument("--baseline", metavar="PYTHON", help="Interpreter of the environment with the master build.")
    parser.add_argument("--candidate", metavar="PYTHON", help="Interpreter of the environment with the branch build.")
    parser.add_argument(
        "--python", metavar="PYTHON", default=None, help="Single-build mode: interpreter to benchmark (no verdicts)."
    )
    parser.add_argument(
        "--dataset", default="all", help=f"'all' or comma-separated subset of {', '.join(DATASETS)} (default: all)."
    )
    parser.add_argument("--threads", default=None, help="Comma-separated thread counts (default: 1 and min(4, cores)).")
    parser.add_argument("--filter", default=None, help="Regex on case keys to run a subset (not valid for PRs).")
    parser.add_argument("--rounds", type=int, default=MIN_ROUNDS_FOR_PR, help="Worker rounds per build (default: 6).")
    parser.add_argument(
        "--repeats", type=int, default=MIN_REPEATS_FOR_PR, help="Timed repeats per case per round (default: 5)."
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup calls per case per round (default: 1).")
    parser.add_argument("--quick", action="store_true", help="--rounds 2 --repeats 3 (not valid for PRs).")
    parser.add_argument("--no-rss", action="store_true", help="Skip peak RSS measurement (not valid for PRs).")
    parser.add_argument(
        "--rss-rounds",
        type=int,
        default=MIN_RSS_ROUNDS_FOR_PR,
        help="Fresh-process RSS runs per case per build (default: 3).",
    )
    parser.add_argument(
        "--threshold",
        "--regression-threshold",
        type=float,
        default=3.0,
        help="Material change threshold in percent for verdicts (default: 3.0).",
    )
    parser.add_argument(
        "--allow-output-change", action="store_true", help="Do not fail when outputs differ between builds."
    )
    parser.add_argument(
        "--allow-env-mismatch", action="store_true", help="Allow differing Python/NumPy/SciPy versions."
    )
    parser.add_argument("--build-info", default=None, help="Compiler/CMake flags string to record in the report.")
    parser.add_argument("--json", type=Path, default=None, help="Write the full report (raw data included) here.")
    parser.add_argument("--report", type=Path, default=None, help="Re-render a saved --json report and exit.")
    parser.add_argument("--_worker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_plan", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_out", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker:
        return worker_main(args._worker, args._plan, args._out)

    if args.report is not None:
        payload = json.loads(args.report.read_text(encoding="utf-8"))
        analysis = analyse(payload)
        if payload.get("analysis") and payload["analysis"] != json.loads(json.dumps(analysis)):
            if payload.get("script", {}).get("git_blob") != git_blob_sha1(SCRIPT_PATH):
                reason = "the report was produced by a different version of this script"
            else:
                reason = "the stored analysis was edited or does not match the raw data"
            print(f"WARNING: verdicts below are recomputed; {reason}.\n")
        print(render_markdown(payload, analysis))
        return 1 if analysis["failed"] else 0

    if args.quick:
        args.rounds, args.repeats = 2, 3
    if (args.baseline is None) != (args.candidate is None):
        parser.error("--baseline and --candidate must be given together")
    if args.baseline is not None:
        builds = {"baseline": args.baseline, "candidate": args.candidate}
    else:
        builds = {"baseline": args.python or sys.executable}

    try:
        with tempfile.TemporaryDirectory(prefix="sdtn_bench_") as tmp:
            payload = run_benchmark(args, builds, Path(tmp))
    except BenchmarkError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    analysis = analyse(payload)
    payload["analysis"] = analysis
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(render_markdown(payload, analysis))
    return 1 if analysis["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
