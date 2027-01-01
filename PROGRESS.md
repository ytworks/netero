# netero progress

## Product

netero targets native UMA-S and UMA-M inference for OpenMM, including optional
ytworks/cuPotential integration. The target is a 100x speedup per single
trajectory at matching precision and MD conditions, separately for each model.

## Current Status

The owner approved GPU validation of `dec5e3f`. Its official dimer
comparisons passed on one RTX PRO 6000 Blackwell for both synthetic
models. The original conversion failed the automatic LJPME comparison.
The [repair](docs/plans/2027-01-01-device-ljpme.md) keeps the OpenMM dispersion
mesh and transfers electrostatics to ytworks. It awaits owner review and
fresh device qualification. The [device results](benchmarks/results/sm120-dec5e3f.json)
describe only the original revision.

[Solvated examples](docs/solvated.md) use the same 27-atom 8W9 ligand in
water (723 atoms) and bound to 5YJ8 (8,959 atoms). Benchmark preparation
accepts paired checkpoints, optional reference tables and a timestep. New conversion
metadata identifies the role of each table. All four full-width synthetic
comparisons passed the snapshot limits again. Native Reference took
6.64 to 18.79 times as long per step as FAIR-Chem with ASE on the same core.
See the [latest measurements](benchmarks/results/solvated-review.csv).

[Round two](docs/plans/2027-01-01-uma-recovery.md) is implemented in
[Draft PR #2](https://github.com/ytworks/netero/pull/2).
FP32 accuracy is the acceptance criterion. TF32 is advisory. NETUMA02 and
XML v2 remain compatible with the previous revision. Each Force can reserve
up to 256 MiB of extra geometry by default in each Context.

All 203 CPU checks passed without skips. Both full-width synthetic models
ran full and mixed Reference MD. The [FAIR-Chem CPU comparisons](tests/uma/cpu-results.json)
covered 18 cases and two repeatability checks. Both SM120 wheels linked
offline. See the [kernel resource report](docs/sm120-resources.tsv).
Licensed checkpoints, production systems and current execution logs are
unavailable. Neither model is qualified for GPU timing.

Any revised commit requires fresh approval in chat before a GPU run.
See [OWNER_REVIEW.md](OWNER_REVIEW.md).

## Change Log

### 2027-01-01 — Preserve stock LJPME dispersion

Completed the [repair](docs/plans/2027-01-01-device-ljpme.md) and checked
the split on Reference. Separated the CUDA 13.4.3 validation dependencies
from the PyTorch benchmark environment. Both sets of native hashes matched.
The revised code has only been tested on CPU and built offline.

### 2027-01-01 — Start device checks and investigate LJPME

Recorded an energy discrepancy in the automatic LJPME comparison. The
[repair plan](docs/plans/2027-01-01-device-ljpme.md) keeps the original
reference and tolerances.

### 2027-01-01 — Complete the solvated example revisions

Implemented the [review plan](docs/plans/2027-01-01-solvated-review.md).
Both examples now share runtime options and update virtual sites. Rechecked
all four CPU pairs with unchanged input hashes. After approval, the official
comparison will precede the chunk boundary and multi-chunk graph checks.

### 2027-01-01 — Start the solvated example review

Plan [checkpoint and timestep options](docs/plans/2027-01-01-solvated-review.md) for
both solvated cases and prioritize the nested graph checks after approval.

### 2027-01-01 — Measure solvated 8W9 on CPU

Completed the [solvated plan](docs/plans/2027-01-01-solvated.md). Repeated all
four cases after an interrupted run and removed the benchmark callback's
unnecessary model serialization. Saved [measurements](benchmarks/results/solvated-cpu.json)
and kept GPU comparisons behind explicit owner approval.

### 2027-01-01 — Plan two matched solvated examples

Use the 60-residue 5YJ8 structure for a short [CPU comparison](docs/plans/2027-01-01-solvated.md)
of both UMA families and reuse the inputs for the manual performance suite.

### 2027-01-01 — Submit the second PR 2 revision

[Review record](OWNER_REVIEW.md) covers the cuBLASLt bias retry, cumulative
plan counts, recoverable faults, bounded geometry reuse and empty-row handling.
Added CPU regressions for grid conversion and allocation failures.
