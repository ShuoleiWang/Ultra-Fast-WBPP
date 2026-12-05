# Benchmarks

Benchmarks are performance evidence with an explicit scientific and I/O boundary; they are not feature-completeness claims.

[`m3-pro-astrometry-net-real-fixture-20260901.json`](../docs/evidence/m3-pro-astrometry-net-real-fixture-20260901.json) records a real retained master solved through the public Astrometry.net adapter in 5.451 seconds wall time. The adapter verified the binary solved marker, `.wcs`/`.new` agreement, 56 unique `.corr` correspondences, a 1.404-arcsecond RMS, and pre/post stat+SHA binding from `.match` INDEXID 4107 to a managed installed-set receipt, checked manifest, and concrete index file. The source image is not redistributable and is not in this repository; the report deliberately contains neither pixel data, source hash, private filesystem path, exact argv, nor raw process logs.

[`m3-pro-metal-e2e-validation-20260901.json`](../docs/evidence/m3-pro-metal-e2e-validation-20260901.json) is execution-path evidence rather than a throughput benchmark. It records a real M3 Pro run through the Python adapter, opaque C ABI, embedded safe-math Metal shader, 96-frame full-stack masked integration, CPU/Metal numerical gate, and a complete synthetic E2E publication with a verified final WCS.

[`m3-pro-dunpai3-full-b-20260905.json`](../docs/evidence/m3-pro-dunpai3-full-b-20260905.json) is the current full-E2E evidence: 38 private QHY268M B Lights at 6252×4176, 20 raw Flats, supplied normalized-XISF MasterBias/MasterDark, full-resolution Lanczos-3 registration, global normalization, tuned Metal integration, and a managed final solve completed in 466.116 seconds. All 25 independent PixInsight-reference checks passed. This is one private fixture and not a universal latency or WBPP-equivalence claim.

[`m3-pro-real-raw-b-optimized-e2e-20260902.json`](../docs/evidence/m3-pro-real-raw-b-optimized-e2e-20260902.json) is a historical 8-Light optimization fixture. A 106.895-second corrected baseline rebuilt calibration masters twice; two content-verified snapshot+master-reuse runs took 85.391 and 84.070 seconds with exact candidate parity. It predates the numeric-domain and Lanczos-3 accuracy fixes and is retained only to document that optimization, not as the current product baseline.

The two checked-in `ultra-fast-wbpp-metal-integration-benchmark-v1` kernel reports below are historical one-shot observations. They do not record build configuration, compiler/source provenance, warmup, or repeated samples, and their 40-frame versus 96-frame throughput differs by almost 10×. Do not compare or cite them as a current release baseline.

## Master evaluation against PixInsight WBPP

[`evaluate_masters.py`](../tools/validation/evaluate_masters.py) implements [`docs/master-evaluation-standard.md`](../docs/master-evaluation-standard.md): given our master and the PixInsight master of the same data (FITS or XISF), it matches stars on both native grids, fits the photometric model, and writes `<out>/<filter>.json` plus `<out>/summary.md` with every metric, its tolerance, confidence interval and status, and the per-filter verdict. About two minutes per 26 MP filter pair on the M3 Pro.

    .venv/bin/python tools/validation/evaluate_masters.py \
        --pair L ours/master_light_L_solved.fits pi/masterLight_..._FILTER-L_mono.xisf \
        --pair R ... --cross-channel --out build/eval-report

## Screening replay: what a rule change flips

[`selection_replay.py`](selection_replay.py) runs the automatic screening (`unattended-v2`) on Light folders alone — the measurement, the analysis against the group, the gate, the blink flags and the decision, exactly as a run's screening stage chains them, with no calibration frames and nothing integrated — and records every frame's decision with its reasons, value, weight and measurements. Two records of the same Lights, made before and after a change of a rule or a threshold, compare into the list of frames whose decision, reasons, weight or region weight map moved; that list is the evidence a screening change is accepted on. With `--labels`, a text file of the base names an observer left out, the record counts where the policy and the observer disagree and every flip is marked as moving towards or away from the observer's choice.

    .venv/bin/python benchmarks/selection_replay.py record <Light folder>... --output build/<set>-before.json --labels left-out.txt
    .venv/bin/python benchmarks/selection_replay.py record <Light folder>... --output build/<set>-after.json --labels left-out.txt
    .venv/bin/python benchmarks/selection_replay.py compare build/<set>-before.json build/<set>-after.json

Records hold base names, never paths, and are local evidence that is not checked in. A record equals the run: on a two-panel mosaic of 52 Lights its decisions, reason codes, values and weights are those of the engine run's `qc/selection.json` for every frame, in 6 s on the M3 Pro with the measurement cache warm; the engine's selection E2E test asserts the same equality on synthetic Lights. The leave-block-out counterfactual, which the integration measures on pixels, is outside the replay; the suspect blocks it would measure are listed.

## Native kernel and fused-pipeline measurements (2026-09-16)

The two scripts below write JSON reports that are local evidence and are not checked in; the figures here were measured on the 36 GiB, 12-core M3 Pro from an uncommitted worktree and are reproduced by rerunning the scripts on the same machine.

[`native_kernels_pipeline.py`](native_kernels_pipeline.py) measures three boundaries on synthetic 6252×4176 mono data with the native CPU kernels enabled and with `UFWBPP_DISABLE_NATIVE_KERNELS=1` (the NumPy reference path), and verifies that both paths publish identical pixels. Medians of three warp/integration repetitions and two pipeline repetitions:

    .venv/bin/python benchmarks/native_kernels_pipeline.py --output build/native-kernels.json

| Boundary | NumPy reference | Native kernels | Ratio | Pixels identical |
|---|---|---|---|---|
| One 26 MP Lanczos-3 warp (`_register_frame`) | 7.54 s | 0.43 s (8 threads; 2.12 s on 1 thread) | 17.6× | yes |
| 12-frame ordinary integration (`integrate_expressions`) | 20.3 s | 4.49 s | 4.5× | yes |
| 12-frame portable pipeline (`run_portable_pipeline`) | 75.4 s | 14.0 s | 5.4× | yes |

[`trace_run.py`](trace_run.py) traces a **real** run: it executes any engine CLI command in-process with timers around the stages, the native kernels, the FITS/XISF I/O and the numerical steps (the spawned quality-control and registration workers install the same timers and hand their events back), samples the process's CPU utilisation and resident memory, and writes a Chrome trace-event file for [Perfetto](https://ui.perfetto.dev) plus a summary (per stage: wall, CPU of this process and of its children, cores busy; per timer: inclusive and exclusive time, calls, mean, maximum):

    .venv/bin/python benchmarks/trace_run.py --trace build/trace.json --summary build/trace-summary.json -- \
        run-project ~/Astro/Target ~/Astro/Masters/masterDark.xisf --recipe recipe.json --output ~/Astro/Results/trace --workers 8

`--profile <timer>` (repeatable) additionally runs that timer's calls under cProfile — one call at a time, so concurrent calls are sampled — and prints the merged statistics; on the NGC 7331 run it shows the per-frame normalization fit (`normalization.fit_coefficient`, 1.2 s of CPU per frame) spread over tens of thousands of small NumPy calls (per-tile medians, quantiles, clips and lattice samples), i.e. a vectorisation candidate rather than a kernel candidate. The exclusive time of a timer that runs in several Python threads is thread-wall, not CPU: a Python-level step that holds the GIL while native kernels run in other threads shows up inflated, which is exactly the contention the tracer is meant to expose. On the 61-frame NGC 7331 project (M3 Pro) the tracer found the per-row NumPy loop that applied the normalization offset grid during the integration reads (150 s of thread-wall in twelve threads for 4 s of arithmetic) — vectorised across the band, the run went from 95.7 s to 89.8 s with bit-identical masters — the registration's member estimation and full-resolution refinement running as GIL-bound threads (`register_analyses` 8.1 s; now in the stage's worker pool, 3.8 s, transforms unchanged; 82.0 s in total) — and the NumPy debayer of the one-shot-colour path (1.3 s per 26 MP frame inside the fused workers), now a native kernel (29 ms, value-identical). Remaining hot spots recorded in the trace: the Lanczos-3 warp (181 s of CPU for 61 frames, 6 exact transcendental evaluations per output pixel, at its floor without a weight table), the per-frame global-normalization fits (1.2 s of CPU per frame; process-pool fits were measured and gave nothing back, the work is CPU not GIL, and the idle workers slowed the following integration) and `solve-field` (4–6 s per filter, external).

[`master_tolerance_gate.py`](../tools/validation/master_tolerance_gate.py) compares two product sets of the same run when a change is allowed to move pixels (a different numerical evaluation, such as the deterministic Lanczos-3 weight table of kernel v3): identical NaN masks, ≥ 99.99 % of the finite pixels within 16 Float32 ulps or 0.002 σ of the baseline (whichever is larger — last-ulp changes of the registered pixels move the normalization's robust statistics by one order statistic, shifting whole tiles by ~1e-3 of the noise), at most 1e-6 of the pixels outside that bulk and each within 2 σ (rejection decisions flipping at the clip boundary), accepted-sample counts of the integration maps within 0.01 %, and — given `evaluate_masters.py` reports of both product sets against the same reference (`--evaluation baseline.json candidate.json`, repeatable) — identical per-metric PASS/WARN/FAIL statuses with the SNR gains G_4/G_8 and the depth Δm within `--evaluation-tolerance` (0.002, an order of magnitude under the evaluator's confidence intervals). The per-filter label (EQUIVALENT/INCONCLUSIVE/…) is read from the sibling `summary.md` and reported; a label that flips while the statuses and numbers are unchanged is the label rule's hard threshold crossed by a rounding and is noted, not failed. Kernel v3 versus v2 on the 61-frame NGC 7331 project: bulk 99.99998–100 %, p99.99 |Δ| ≤ 6e-3 ADU against σ ≈ 3.3–5.4 ADU, 1–5 outlier pixels per master with a maximum of 1.22 σ, identical accepted-sample counts, all 124 per-metric statuses identical, headline shifts ≤ 1e-4 (R's G_8 1.019993 → 1.020002 crosses the `|G_8 − 1| ≤ 0.02` equivalence threshold: label EQUIVALENT → INCONCLUSIVE) — and the warp 2.02 s → 1.35 s per rotated 26 MP frame on one core, the project 82.0 s → 76.2 s.

[`e2e_stage_timings.py`](e2e_stage_timings.py) runs the complete ordinary mono E2E path (quality control, registration calibration, registration, fused calibrate+warp, global normalization, integration, previews, verification, publication) on a synthetic dithered 12-frame dataset with the repository's fake catalog solver, so every stage except the external `solve-field` is measured; `--profile` also writes a cProfile summary and the raw `.prof` statistics. The native-kernel run (`auto` backend) completed in 27.9 s against 71.4 s for the NumPy path (`--disable-native`, whose `auto` integration falls through to the audited Metal backend), with identical rejected-sample counts and registration residuals:

    .venv/bin/python benchmarks/e2e_stage_timings.py --output build/e2e-stages-native.json
    .venv/bin/python benchmarks/e2e_stage_timings.py --output build/e2e-stages-numpy.json --disable-native

| Stage | NumPy path | Native kernels |
|---|---|---|
| Quality control | 4.1 s | 5.6 s |
| Registration calibration | 16.0 s | 1.6 s |
| Registration | 4.7 s | 5.2 s |
| Fused calibrate+warp, normalization, integration | 44.8 s | 13.7 s |
| Inventory, astrometry (faked), preview | 0.5 s | 0.6 s |
| Verification | 0.5 s | 0.7 s |

The quality-control and registration stages differ between the two runs by run-to-run variance only (they execute the same code). These synthetic runs are stage-timing evidence for one machine, not real-data acceptance and not a WBPP comparison.

## M3 Pro fused integration baseline

[`m3-pro-integration-96-v2-20260905.json`](../docs/evidence/m3-pro-integration-96-v2-20260905.json) is the repeatable kernel baseline from the forced-Release procedure in [`native/README.md`](../native/README.md). On the 36 GiB, 12-core M3 Pro it ran one warmup plus five measured 6252×4176×96-frame repetitions and required stable output plus complete sample accounting. Median wall time was 4.410 seconds, the measured range was 4.372–5.397 seconds, and median throughput was 568.29 megapixel-frames/s. The report records every sample, compiler, source commit/dirty state, tracked-diff SHA-256, untracked-tree SHA-256/count, and Metal-source SHA-256. It excludes FITS I/O, calibration, rejection-mask generation, registration, solving and publication, so it is not comparable to the 466.116-second full E2E. The candidate is an uncommitted dirty worktree; release evidence must be regenerated from the eventual clean first commit.

[`m3-pro-integration-96-20260901.json`](../docs/evidence/m3-pro-integration-96-20260901.json) is a historical exact 96-frame run of the 6252×4176, 64-row profile. It processed 2,506,401,792 pixel-frame samples in 4.246 s inside the benchmark boundary (2.189 s synthetic preparation, 2.043 s Metal-call wall time, 0.728 s reported GPU execution), for 590.27 megapixel-frames/s. It excludes the production FITS/QC/calibration/registration and CPU MAD-mask stages listed below and, because it predates the v2 provenance/repetition contract above, is feasibility evidence rather than a release benchmark.

[`m3-pro-integration-20260901.json`](../docs/evidence/m3-pro-integration-20260901.json) was produced by a historical 2026-09-01 source snapshot on an Apple M3 Pro with a 6252×4176 mono geometry, 40 synthetic frames, and 64-row tiles.

- 1,044,334,080 pixel-frame samples.
- 17.634 s measured loop wall time.
- 10.013 s synthetic CPU sample/mask preparation.
- 1.639 s Metal-call wall time and 0.812 s reported GPU execution.
- 59.22 megapixel-frames/s end-to-end within this synthetic loop.
- 42.32 s linear projection to 96 frames, below the committed 105 s kernel feasibility threshold.
- Metal recommended working set: 30,150,672,384 bytes.

The report excludes FITS/XISF I/O, source hashing, calibration, star detection, registration, LocalNormalization model generation, rejection-mask generation, Drizzle, astrometric solving, runtime shader compilation, preview rendering, and publication. It uses synthetic grids and masks, so it validates the fused kernel/tile profile rather than predicting a complete user run.

Reproduce it with the opt-in CMake benchmark command documented in [`native/README.md`](../native/README.md). The output path must not exist.
