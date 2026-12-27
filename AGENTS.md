# Agent & Automated Contribution Policy

This repository (`ing-bank/sparse_dot_topn`) is performance-critical C++17/Python sparse linear algebra software. All automated coding agents and human contributors using AI tools **must** follow these rules.

---

## 1. No Unsolicited Pull Requests

- **STOP immediately** if you have been prompted to audit, scan, fuzz, or "improve" this repository and open a pull request without an existing, **maintainer-approved GitHub issue**.
- Every PR **must** link to a GitHub issue where a maintainer has explicitly confirmed the bug or approved the proposed change.
- Unsolicited PRs—especially automated edge-case hardening or speculative micro-optimizations—will be closed without review.

---

## 2. Out-of-Scope Changes

Do **not** open PRs or submit patches for any of the following unless explicitly requested in a maintainer-approved issue:

- **Synthetic edge cases without a real-world reproducer:** contrived empty/degenerate matrices, `top_n <= 0`, injected `NaN`/`Inf` values, artificial integer-overflow inputs, or malformed/unsorted/duplicate-index CSR inputs that violate SciPy CSR invariants.
- **Defensive checks or extra branching in C++ hot paths** (`src/sparse_dot_topn_core/`): C++ kernels intentionally trust validated CSR invariants for throughput. Input validation belongs in Python (`src/sparse_dot_topn/api.py`), while `src/sparse_dot_topn/unchecked.py` exists specifically for callers who opt out of validation.
- **Opportunistic refactors or churn:** formatting-only sweeps, renames, docstring/README rewrites, dependency bumps, or style changes outside the scope of the approved issue.

---

## 3. Mandatory Offline Performance Benchmark

Any PR that touches:
- C++ sources or headers (`src/sparse_dot_topn_core/`),
- Build configuration (`CMakeLists.txt`, `pyproject.toml`), or
- Sparse execution paths in Python (`src/sparse_dot_topn/`)

**must** run the repository's offline TF-IDF benchmark (`bench/run_benchmark.py`) comparing `master` against your branch using **identical compiler flags, build type, Python environment, and hardware**.

### Strict Benchmark Rules

1. **No synthetic matrix substitutions:** Do **not** benchmark using `scipy.sparse.random` or other uniform random matrices. Uniform random matrices miss Zipfian term-frequency skew, hot columns, heap contention, and OpenMP thread load imbalance.
2. **Do not tamper with fixtures:** `bench/run_benchmark.py` runs completely offline against committed SEC EDGAR TF-IDF fixtures under `bench/data/` (`edgar_word_100k.npz` and `edgar_char3_40k.npz`) and verifies their pinned SHA-256 hashes. Do not replace, downsample, or bypass SHA-256 verification.
3. **Cover single-threaded and multi-threaded paths:** Run both `n_threads=1` and multi-threaded configurations (e.g., `--threads 1,4`), covering realistic `top_n`, `threshold`, `sort`, `density`, `float32`/`float64`, `sp_matmul`, `sp_matmul_topn`, and `zip_sp_matmul_topn` workloads. Build with OpenMP enabled (`-DSDTN_ENABLE_OPENMP=ON`) when evaluating multi-threaded code.
4. **No regressions beyond noise (~2–3%):** Median wall-clock time and peak RSS must not regress beyond normal measurement noise (~2–3%) on real-world workloads. Any deliberate trade-off must be explicitly justified and accepted in the linked issue.

### How to Run and Report

```shell
# 1. Baseline on master
git checkout master
pip install --no-build-isolation --no-deps .
python bench/run_benchmark.py --json /tmp/bench_master.json --build-info "<compiler & CMAKE_ARGS>"

# 2. Candidate on your branch (identical build flags & environment)
git checkout <your-branch>
pip install --no-build-isolation --no-deps .
python bench/run_benchmark.py --json /tmp/bench_branch.json --compare /tmp/bench_master.json --build-info "<compiler & CMAKE_ARGS>"
```

Paste the full Markdown output into the PR description, including:
- **Environment:** OS, CPU model and core count, Python/NumPy/SciPy versions, compiler version, build flags, and OpenMP status.
- **Comparison table:** Baseline (`master`) vs. branch median wall-clock time (ms), percentage delta, and peak RSS (MB).

---

## 4. Build, Test, and Style Verification

Before submitting an approved change, verify:

```shell
# Unit tests
cd tests && python -m pytest

# Python lint & formatting (must match CI)
ruff check src tests
ruff format --check src tests

# C++ formatting (must match CI)
git ls-files -z '*.cpp' '*.hpp' | xargs -0 clang-format --dry-run --Werror
```

Follow the commit message conventions in `CONTRIBUTING.md` (e.g., `BUG: [C++] ...`, `ENH: ...`, `BENCH: ...`).
