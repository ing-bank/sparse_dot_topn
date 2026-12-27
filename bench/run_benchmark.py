# Copyright (c) 2023 ING Analytics Wholesale Banking
"""Offline real-world TF-IDF performance benchmark for sparse_dot_topn.

Uses committed, SHA-256-verified SEC EDGAR company-name TF-IDF fixtures under
`bench/data/` with zero network access and no dependencies beyond `sparse_dot_topn`'s
runtime requirements (`numpy`, `scipy`, `psutil`).

Typical baseline-vs-branch usage:
    # On master:
    python bench/run_benchmark.py --json /tmp/bench_master.json

    # On your branch (built with identical compiler flags):
    python bench/run_benchmark.py --json /tmp/bench_branch.json --compare /tmp/bench_master.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import psutil
import scipy
import sparse_dot_topn
from scipy.sparse import csr_matrix
from sparse_dot_topn import sp_matmul, sp_matmul_topn, zip_sp_matmul_topn
from sparse_dot_topn.lib import _sparse_dot_topn_core as _core

if TYPE_CHECKING:
    from collections.abc import Callable

BENCH_DIR = Path(__file__).parent.resolve()
DATA_DIR = BENCH_DIR / "data"

# Pinned SHA-256 hashes for committed fixtures. Do NOT modify without maintainer approval.
FIXTURE_SHA256: dict[str, str] = {
    "edgar_word_100k.npz": "05202f3e33b0611d2862c89f8c3d0713a34d0b502afc72d51aa47414c1d63e1a",
    "edgar_char3_40k.npz": "0db77ea738cd073d0fbe3d96cb2737e7812502b20685b1160c16c80fb14936e6",
}


@dataclass
class CaseResult:
    name: str
    dataset: str
    n_threads: int
    median_ms: float
    min_ms: float
    max_ms: float
    iqr_ms: float
    peak_rss_mb: float
    rss_delta_mb: float
    output_nnz: int
    output_sum: float
    samples_ms: list[float]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tfidf_fixture(filename: str, dtype: np.dtype = np.dtype(np.float32)) -> csr_matrix:
    """Verify SHA-256 of a committed fixture and reconstruct its L2-normalized CSR matrix."""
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

    with np.load(path, allow_pickle=False) as archive:
        data = archive["data"].astype(dtype)
        indices = archive["indices"].astype(np.int32, copy=False)
        indptr = archive["indptr"].astype(np.int32, copy=False)
        shape = tuple(int(x) for x in archive["shape"])
        idf = archive["idf"].astype(dtype, copy=False)

    mat = csr_matrix((data, indices, indptr), shape=shape)
    mat.data *= idf[mat.indices]
    row_norms = np.sqrt(mat.power(2).sum(axis=1)).A1
    mat.data /= np.repeat(np.maximum(row_norms, dtype.type(1e-12)), np.diff(mat.indptr))
    return mat


def _detect_cpu_model() -> str:
    system = platform.system()
    try:
        if system == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL
            )
            if out.strip():
                return out.strip()
        elif system == "Linux":
            cpuinfo = Path("/proc/cpuinfo")
            if cpuinfo.exists():
                for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _detect_git_rev() -> str:
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=BENCH_DIR.parent, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "CMakeLists.txt", "pyproject.toml"],
            cwd=BENCH_DIR.parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return f"{rev}-dirty" if status else rev
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _get_process_maxrss_mb() -> float:
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    if platform.system() == "Darwin":
        return maxrss / (1024 * 1024)
    return maxrss / 1024


def collect_environment(build_info: str | None = None) -> dict[str, Any]:
    phys_cores = psutil.cpu_count(logical=False) or 1
    log_cores = psutil.cpu_count(logical=True) or phys_cores
    env: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": _detect_cpu_model(),
        "cores": f"{phys_cores} physical / {log_cores} logical",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sparse_dot_topn": getattr(sparse_dot_topn, "__version__", "unknown"),
        "openmp": bool(getattr(_core, "_has_openmp_support", False)),
        "git_rev": _detect_git_rev(),
    }
    if build_info:
        env["build_info"] = build_info
    return env


def measure_case(
    name: str, dataset: str, n_threads: int, fn: Callable[[], csr_matrix], warmup: int, repeats: int
) -> CaseResult:
    """Run warmup + timed repeats, plus a dedicated RSS-sampled pass."""
    for _ in range(warmup):
        res = fn()
        del res

    samples_ms: list[float] = []
    output_nnz = 0
    output_sum = 0.0
    for i in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        res = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(elapsed_ms)
        if i == 0:
            output_nnz = int(res.nnz)
            output_sum = float(res.data.sum(dtype=np.float64)) if res.nnz else 0.0
        del res

    # Dedicated memory pass so the timing loop has zero sampler-thread interference
    gc.collect()
    proc = psutil.Process(os.getpid())
    baseline_rss = proc.memory_info().rss
    peak_rss = baseline_rss
    stop_event = threading.Event()

    def _sampler() -> None:
        nonlocal peak_rss
        while not stop_event.is_set():
            rss = proc.memory_info().rss
            if rss > peak_rss:
                peak_rss = rss
            stop_event.wait(0.002)

    thread = threading.Thread(target=_sampler, daemon=True)
    thread.start()
    try:
        res = fn()
        rss = proc.memory_info().rss
        if rss > peak_rss:
            peak_rss = rss
        del res
    finally:
        stop_event.set()
        thread.join()

    ordered = sorted(samples_ms)
    q1 = float(np.percentile(ordered, 25))
    q3 = float(np.percentile(ordered, 75))
    return CaseResult(
        name=name,
        dataset=dataset,
        n_threads=n_threads,
        median_ms=float(statistics.median(ordered)),
        min_ms=float(ordered[0]),
        max_ms=float(ordered[-1]),
        iqr_ms=q3 - q1,
        peak_rss_mb=peak_rss / (1024 * 1024),
        rss_delta_mb=max(peak_rss - baseline_rss, 0) / (1024 * 1024),
        output_nnz=output_nnz,
        output_sum=output_sum,
        samples_ms=samples_ms,
    )


def build_cases(datasets: set[str], threads: list[int]) -> list[tuple[str, str, int, Callable[[], csr_matrix]]]:
    cases: list[tuple[str, str, int, Callable[[], csr_matrix]]] = []

    if "word" in datasets:
        M_f32 = load_tfidf_fixture("edgar_word_100k.npz", dtype=np.dtype(np.float32))
        half = M_f32.shape[0] // 2
        A_w = M_f32[:half].tocsr()
        B_w = M_f32[half:].T.tocsr()
        # Smaller slice for full sp_matmul to keep memory bounded on modest CI/agent runners
        A_w_mm = M_f32[:25_000].tocsr()
        B_w_mm = M_f32[half : half + 25_000].T.tocsr()

        M_f64 = load_tfidf_fixture("edgar_word_100k.npz", dtype=np.dtype(np.float64))
        A_w64 = M_f64[:half].tocsr()
        B_w64 = M_f64[half:].T.tocsr()

        for nt in threads:
            cases.append(
                (
                    "word: topn=20 thr=0.0 f32",
                    "edgar_word_100k",
                    nt,
                    lambda A=A_w, B=B_w, t=nt: sp_matmul_topn(A, B, top_n=20, threshold=0.0, n_threads=t),
                )
            )
            cases.append(
                (
                    "word: topn=20 thr=None f32",
                    "edgar_word_100k",
                    nt,
                    lambda A=A_w, B=B_w, t=nt: sp_matmul_topn(A, B, top_n=20, threshold=None, n_threads=t),
                )
            )
            cases.append(
                (
                    "word: topn=20 thr=0.5 d=0.1 sort f32",
                    "edgar_word_100k",
                    nt,
                    lambda A=A_w, B=B_w, t=nt: sp_matmul_topn(
                        A, B, top_n=20, threshold=0.5, density=0.1, sort=True, n_threads=t
                    ),
                )
            )
            cases.append(
                (
                    "word: topn=100 thr=0.0 f32",
                    "edgar_word_100k",
                    nt,
                    lambda A=A_w, B=B_w, t=nt: sp_matmul_topn(A, B, top_n=100, threshold=0.0, n_threads=t),
                )
            )
            cases.append(
                (
                    "word: sp_matmul 25k f32",
                    "edgar_word_100k",
                    nt,
                    lambda A=A_w_mm, B=B_w_mm, t=nt: sp_matmul(A, B, n_threads=t),
                )
            )

        cases.append(
            (
                "word: topn=20 thr=0.0 f64",
                "edgar_word_100k",
                1,
                lambda A=A_w64, B=B_w64: sp_matmul_topn(A, B, top_n=20, threshold=0.0, n_threads=1),
            )
        )

    if "char3" in datasets:
        M_c32 = load_tfidf_fixture("edgar_char3_40k.npz", dtype=np.dtype(np.float32))
        half = M_c32.shape[0] // 2
        A_c = M_c32[:half].tocsr()
        B_c = M_c32[half:].T.tocsr()
        A_c_mm = M_c32[:10_000].tocsr()
        B_c_mm = M_c32[half : half + 10_000].T.tocsr()

        # Precompute 4 chunked products for zip_sp_matmul_topn benchmark
        chunk_size = half // 4
        B_chunks = [M_c32[half + i * chunk_size : half + (i + 1) * chunk_size].T.tocsr() for i in range(4)]
        zip_inputs = [sp_matmul_topn(A_c, Bc, top_n=20, threshold=0.0, sort=True, n_threads=1) for Bc in B_chunks]

        for nt in threads:
            cases.append(
                (
                    "char3: topn=20 thr=0.0 f32",
                    "edgar_char3_40k",
                    nt,
                    lambda A=A_c, B=B_c, t=nt: sp_matmul_topn(A, B, top_n=20, threshold=0.0, n_threads=t),
                )
            )
            cases.append(
                (
                    "char3: topn=20 thr=None f32",
                    "edgar_char3_40k",
                    nt,
                    lambda A=A_c, B=B_c, t=nt: sp_matmul_topn(A, B, top_n=20, threshold=None, n_threads=t),
                )
            )
            cases.append(
                (
                    "char3: topn=20 thr=0.5 d=0.1 sort f32",
                    "edgar_char3_40k",
                    nt,
                    lambda A=A_c, B=B_c, t=nt: sp_matmul_topn(
                        A, B, top_n=20, threshold=0.5, density=0.1, sort=True, n_threads=t
                    ),
                )
            )
            cases.append(
                (
                    "char3: topn=100 thr=0.0 f32",
                    "edgar_char3_40k",
                    nt,
                    lambda A=A_c, B=B_c, t=nt: sp_matmul_topn(A, B, top_n=100, threshold=0.0, n_threads=t),
                )
            )
            cases.append(
                (
                    "char3: sp_matmul 10k f32",
                    "edgar_char3_40k",
                    nt,
                    lambda A=A_c_mm, B=B_c_mm, t=nt: sp_matmul(A, B, n_threads=t),
                )
            )

        cases.append(
            (
                "char3: zip_sp_matmul_topn 4x5k f32",
                "edgar_char3_40k",
                1,
                lambda mats=zip_inputs: zip_sp_matmul_topn(top_n=20, C_mats=mats),
            )
        )

    return cases


def format_environment_md(env: dict[str, Any], process_maxrss_mb: float | None = None) -> str:
    lines = [
        "### Environment",
        f"- **OS:** {env['os']}",
        f"- **CPU:** {env['cpu']} ({env['cores']})",
        f"- **Python:** {env['python']} | **NumPy:** {env['numpy']} | **SciPy:** {env['scipy']}",
        f"- **sparse_dot_topn:** {env['sparse_dot_topn']} | **OpenMP:** {env['openmp']} | **Git:** `{env['git_rev']}`",
    ]
    if "build_info" in env:
        lines.append(f"- **Build flags:** `{env['build_info']}`")
    if process_maxrss_mb is not None:
        lines.append(f"- **Process Peak RSS (`ru_maxrss`):** {process_maxrss_mb:.1f} MB")
    return "\n".join(lines)


def format_single_table(results: list[dict[str, Any]]) -> str:
    header = (
        "| Case | Threads | Median (ms) | Min (ms) | IQR (ms) | Peak RSS (MB) | Output NNZ |\n"
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: |"
    )
    rows = [
        header,
        *(
            f"| {r['name']} | {r['n_threads']} | {r['median_ms']:.1f} | {r['min_ms']:.1f} | "
            f"{r['iqr_ms']:.1f} | {r['peak_rss_mb']:.1f} | {r['output_nnz']:,} |"
            for r in results
        ),
    ]
    return "\n".join(rows)


def format_comparison_table(
    baseline: dict[str, Any], branch: dict[str, Any], regression_threshold_pct: float
) -> tuple[str, list[str], list[str]]:
    base_map = {(r["name"], r["n_threads"]): r for r in baseline["results"]}
    header = (
        "| Case | Threads | Baseline (ms) | Branch (ms) | Time Delta | "
        "Baseline RSS (MB) | Branch RSS (MB) | RSS Delta |\n"
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    rows = [header]
    regressions: list[str] = []
    mismatches: list[str] = []

    for r in branch["results"]:
        key = (r["name"], r["n_threads"])
        b = base_map.get(key)
        if b is None:
            rows.append(
                f"| {r['name']} | {r['n_threads']} | n/a | {r['median_ms']:.1f} | n/a | "
                f"n/a | {r['peak_rss_mb']:.1f} | n/a |"
            )
            continue

        time_delta_pct = ((r["median_ms"] - b["median_ms"]) / b["median_ms"]) * 100.0 if b["median_ms"] > 0 else 0.0
        rss_delta_mb = r["peak_rss_mb"] - b["peak_rss_mb"]
        rss_delta_pct = (rss_delta_mb / b["peak_rss_mb"]) * 100.0 if b["peak_rss_mb"] > 0 else 0.0

        flag = ""
        if time_delta_pct > regression_threshold_pct:
            flag = " **[REGRESSION]**"
            regressions.append(f"{r['name']} (t={r['n_threads']}): {time_delta_pct:+.2f}%")

        if r["output_nnz"] != b["output_nnz"]:
            mismatches.append(f"{r['name']} (t={r['n_threads']}): nnz {b['output_nnz']:,} -> {r['output_nnz']:,}")

        rows.append(
            f"| {r['name']} | {r['n_threads']} | {b['median_ms']:.1f} | {r['median_ms']:.1f} | "
            f"{time_delta_pct:+.2f}%{flag} | {b['peak_rss_mb']:.1f} | {r['peak_rss_mb']:.1f} | "
            f"{rss_delta_mb:+.1f} ({rss_delta_pct:+.1f}%) |"
        )

    return "\n".join(rows), regressions, mismatches


def parse_threads(raw: str | None, has_openmp: bool) -> list[int]:
    if raw is None:
        if not has_openmp:
            return [1]
        phys = psutil.cpu_count(logical=False) or 1
        mt = min(4, max(phys, 1))
        return [1] if mt == 1 else [1, mt]

    parsed = sorted({int(x.strip()) for x in raw.split(",") if x.strip()})
    if any(t < 1 for t in parsed):
        msg = f"Thread counts must be >= 1, got {parsed}"
        raise ValueError(msg)
    if not has_openmp and any(t > 1 for t in parsed):
        print("WARNING: sparse_dot_topn was compiled without OpenMP; skipping n_threads > 1.", file=sys.stderr)
        parsed = [1]
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline real-world TF-IDF benchmarks for sparse_dot_topn.")
    parser.add_argument(
        "--dataset", choices=["all", "word", "char3"], default="all", help="Fixture set to benchmark (default: all)."
    )
    parser.add_argument(
        "--threads",
        type=str,
        default=None,
        help="Comma-separated thread counts (default: 1 and min(4, physical_cores) when OpenMP is enabled).",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per case (default: 1).")
    parser.add_argument("--repeats", type=int, default=5, help="Timed repeats per case (default: 5).")
    parser.add_argument("--quick", action="store_true", help="Shorthand for --warmup 1 --repeats 3.")
    parser.add_argument("--json", type=Path, default=None, help="Write JSON results to this path.")
    parser.add_argument(
        "--compare", type=Path, default=None, help="Compare this run against a baseline JSON produced by --json."
    )
    parser.add_argument(
        "--compare-only",
        nargs=2,
        metavar=("BASELINE_JSON", "BRANCH_JSON"),
        type=Path,
        default=None,
        help="Compare two existing JSON result files without running benchmarks.",
    )
    parser.add_argument(
        "--regression-threshold",
        type=float,
        default=3.0,
        help="Flag median wall-time regressions exceeding this percentage (default: 3.0).",
    )
    parser.add_argument(
        "--build-info",
        type=str,
        default=None,
        help="Optional compiler/CMake build flags string to record in the environment header.",
    )
    args = parser.parse_args()

    if args.compare_only is not None:
        base_path, branch_path = args.compare_only
        baseline = json.loads(base_path.read_text(encoding="utf-8"))
        branch = json.loads(branch_path.read_text(encoding="utf-8"))
        print(format_environment_md(branch["environment"], branch.get("process_maxrss_mb")))
        print()
        table, regressions, mismatches = format_comparison_table(baseline, branch, args.regression_threshold)
        print("### Baseline vs. Branch")
        print(table)
        if mismatches:
            print("\n**WARNING: Output NNZ mismatch detected:**")
            for item in mismatches:
                print(f"- {item}")
        if regressions:
            print(f"\n**Regressions (> {args.regression_threshold:.1f}%):**")
            for item in regressions:
                print(f"- {item}")
        return 1 if (regressions or mismatches) else 0

    warmup = 1 if args.quick else args.warmup
    repeats = 3 if args.quick else args.repeats

    env = collect_environment(build_info=args.build_info)
    threads = parse_threads(args.threads, env["openmp"])
    datasets = {"word", "char3"} if args.dataset == "all" else {args.dataset}

    cases = build_cases(datasets=datasets, threads=threads)
    results: list[dict[str, Any]] = []
    for name, dataset, nt, fn in cases:
        print(f"Running: {name} (n_threads={nt})...", file=sys.stderr, flush=True)
        res = measure_case(name=name, dataset=dataset, n_threads=nt, fn=fn, warmup=warmup, repeats=repeats)
        results.append(asdict(res))

    payload = {
        "environment": env,
        "warmup": warmup,
        "repeats": repeats,
        "fixtures": FIXTURE_SHA256,
        "process_maxrss_mb": _get_process_maxrss_mb(),
        "results": results,
    }

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(format_environment_md(env, payload["process_maxrss_mb"]))
    print()

    if args.compare is not None:
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))
        table, regressions, mismatches = format_comparison_table(baseline, payload, args.regression_threshold)
        print("### Baseline vs. Branch")
        print(table)
        if mismatches:
            print("\n**WARNING: Output NNZ mismatch detected:**")
            for item in mismatches:
                print(f"- {item}")
        if regressions:
            print(f"\n**Regressions (> {args.regression_threshold:.1f}%):**")
            for item in regressions:
                print(f"- {item}")
        return 1 if (regressions or mismatches) else 0

    print("### Benchmark Results")
    print(format_single_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
