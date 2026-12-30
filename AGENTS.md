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

**must** run the repository's offline A/B benchmark (`bench/run_benchmark.py`), which compares a `master` build against your branch build interleaved on the same machine.

### Strict Benchmark Rules

1. **Use master's benchmark, unmodified:** Run `bench/run_benchmark.py` from a `master` checkout. The report records the script's git blob hash, the SHA-256 of each loaded extension binary, and the source revision of each build. Changes to `bench/` require their own maintainer-approved issue and must not be bundled with the change being measured.
2. **No synthetic matrix substitutions:** Do **not** benchmark using `scipy.sparse.random`, uniform random matrices, or your own generated data. The only synthetic input is the built-in `wide` case: a pinned, deterministic corpus resampled from the word fixture's empirical term-frequency and document-length distributions, which exercises accumulators that exceed the CPU caches. Do not modify it.
3. **Do not tamper with fixtures:** The committed SEC EDGAR TF-IDF fixtures under `bench/data/` (`edgar_word_100k.npz`, `edgar_char3_40k.npz`) and the wide corpus structure are SHA-256 verified. Do not replace, downsample, or bypass verification.
4. **Run the full configuration:** Run all cases (no `--filter`, `--dataset`, or `--quick`) with `--threads 1,4`, both builds compiled with identical flags and OpenMP enabled (`-DSDTN_ENABLE_OPENMP=ON`), and identical Python/NumPy/SciPy versions. The report's **Validity** section must say the configuration is valid.
5. **Outputs must be bit-identical:** The benchmark compares SHA-256 hashes of every output (`data`, `indices`, `indptr`). Any difference fails the run and must be explained and accepted in the linked issue.
6. **No regressions:** No case may receive a `REGRESSED` verdict for time or peak memory. Any deliberate trade-off must be explicitly justified and accepted in the linked issue.
7. **Only `IMPROVED` verdicts are improvements:** A case is `IMPROVED` only when its 95% confidence interval excludes zero and the median change exceeds the threshold (default 3%). `NEUTRAL` and `INCONCLUSIVE` are not speed-ups. If the A/A column flags noise (⚠), use a quieter machine; do not rerun until a favourable result appears. Report every run you performed.

### How to Run and Report

Build each revision from a **clean worktree** into its own virtual environment, with a separate build directory (the default `build/{wheel_tag}` cache is shared between checkouts, and stray untracked extension modules in `src/` get packaged). Pin identical NumPy/SciPy versions in both environments; the benchmark refuses to compare mismatched environments or identical binaries:

```shell
git worktree add /tmp/sdtn-master master
git worktree add /tmp/sdtn-branch <your-branch>
NUMPY=2.2.6 SCIPY=1.15.3  # any versions, but identical for both builds
for name in master branch; do
  python3 -m venv /tmp/venv-$name
  /tmp/venv-$name/bin/pip install "scikit-build-core>=0.4.3" "nanobind>=1.3.2" "numpy==$NUMPY" "scipy==$SCIPY" psutil
  CMAKE_ARGS="-DSDTN_ENABLE_OPENMP=ON" /tmp/venv-$name/bin/pip install --no-build-isolation --no-deps \
      -C build-dir=/tmp/sdtn-build-$name /tmp/sdtn-$name
done

# Interleaved A/B run using master's script (takes roughly 20-30 minutes)
/tmp/venv-master/bin/python /tmp/sdtn-master/bench/run_benchmark.py \
    --baseline /tmp/venv-master/bin/python --candidate /tmp/venv-branch/bin/python \
    --threads 1,4 --build-info "<compiler version & CMAKE_ARGS>" --json bench_ab.json
```

Paste the **full, unedited** Markdown output into the PR description and attach `bench_ab.json` (it contains every raw sample; maintainers re-render it with `python bench/run_benchmark.py --report bench_ab.json` and may rerun the benchmark themselves). The exit code is non-zero when any case regresses or outputs differ.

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
