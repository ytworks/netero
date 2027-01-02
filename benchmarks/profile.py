"""Read an exported Nsight Systems SQLite trace on CPU. Never launch a profiler here."""

import argparse
from collections import Counter
from contextlib import closing
import heapq
import json
from pathlib import Path
import re
import sqlite3

from .report import write


def stage(name):
    """Classify demangled kernels conservatively. Unknown time stays visible."""
    name = name.lower()
    native = re.search(r"\bnetero::cuda_native::(\w+)(?:<([^>]+)>)?", name)
    if native:
        kernel, param = native.groups()
        if kernel in ("bulk", "perrow") and param:
            # CUDA may print "struct netero::GatherRadial" or "netero::GatherRadial".
            functor = param.rsplit("::", 1)[-1].strip()
            if functor in ("gathergrad", "scattergrad", "featuregrad", "pairforce", "seed"):
                return "backward"
            return {"gatherradial": "rotation", "features": "features",
                    "segments": "aggregation"}.get(functor, "other_uma")
        if kernel in ("checkbox", "checkmove", "cleargrid", "binatoms", "buildcandidates",
                      "resetstate", "selectlimits", "compact", "finishsearch", "neighborssmalln"):
            return "neighbors"
        if kernel in ("setwindow", "setslot", "setslotsingle", "eagerwindow", "setrebuild"):
            return "control"
        if kernel in ("tiled", "so3fast", "so3groupedfast"):
            first_param = param.split(",")[0].strip() if param else ""
            return "backward" if first_param in ("true", "(bool)1") else "gemm"
        if kernel == "batchednormalizel0fast":
            first_param = param.split(",")[0].strip() if param else ""
            return "backward" if first_param in ("true", "(bool)1") else "other_uma"
        return {"rotations": "rotation", "gatherradialfast": "rotation",
                "boundaries": "edge_sort", "sortedges": "edge_sort",
                "segmentsfast": "aggregation",
                "gathergradfast": "backward", "scattergradfast": "backward",
                "featuregradfast": "backward", "headbackseedactfast": "backward",
                "addbias": "gemm", "quantize3slabs": "gemm",
                "combine3mx3n": "gemm", "transposef32": "gemm",
                "transposebatchf32": "gemm", "packfirstbasis": "gemm",
                "sgemm128x64_nn": "gemm", "sgemm128x32_nn": "gemm",
                "sgemm64x64_nn": "gemm", "reducesplitkpred": "gemm",
                "smalllinearfast": "gemm", "smalllinearsplitk4fast": "gemm",
                "headenergydotfast": "gemm"}.get(kernel, "other_uma")
    if "netero::" in name:
        if "::gatherpositions" in name or "::addforces" in name:
            return "adapter"
        return "other_uma"
    if "cub::" in name:
        if "deviceradixsort" in name or "::radix_sort::" in name:
            return "edge_sort"
        if "devicescan" in name or "::scan::" in name:
            return "neighbors"
    if any(x in name for x in ("gemm", "cublas", "cutlass", "imma", "xmma", "nvjet")):
        return "gemm"
    if any(
        x in name for x in ("langevin", "verlet", "settle", "shake", "ccma", "constraint", "integrat")
    ):
        return "integration"
    if any(x in name for x in ("pme", "nonbonded", "bonded", "cupo", "ewald", "cufft")):
        return "mm"
    return "unknown"


def partition(intervals, start, end):
    """Sweep start-ordered events. Count concurrent categories once under overlap."""
    counts = Counter()
    result = Counter()
    pending = []
    cursor = start

    def advance(to):
        nonlocal cursor
        if to > cursor:
            label = "gap" if not counts else next(iter(counts)) if len(counts) == 1 else "overlap"
            result[label] += to - cursor
            cursor = to

    for a, b, label in intervals:
        if b <= start or a >= end or b <= a:
            continue
        a, b = max(start, a), min(end, b)
        while pending and pending[0][0] <= a:
            t, category = heapq.heappop(pending)
            advance(t)
            counts[category] -= 1
            if not counts[category]:
                del counts[category]
        if a < cursor:
            raise ValueError("Unordered trace")
        advance(a)
        counts[label] += 1
        heapq.heappush(pending, (b, label))
    if not pending:
        raise ValueError("No GPU activity in steady NVTX range")
    while pending:
        t, category = heapq.heappop(pending)
        advance(t)
        counts[category] -= 1
        if not counts[category]:
            del counts[category]
    advance(end)
    return result


def trace(path, steps):
    if steps <= 0:
        raise ValueError("Expected a positive step count")
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        windows = db.execute("""SELECT e.start,e.end FROM NVTX_EVENTS AS e
            LEFT JOIN StringIds AS s ON e.textId=s.id
            WHERE (e.text='steady' OR s.value='steady') AND e.end>e.start""").fetchall()
        if len(windows) != 1:
            raise ValueError("Expected one steady NVTX range")
        start, end = windows[0]
        tables = {row[0] for row in db.execute("select name from sqlite_master where type='table'")}
        kernels = db.execute(
            """SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            JOIN StringIds AS s ON k.demangledName=s.id WHERE k.end>? AND k.start<? ORDER BY k.start""",
            (start, end),
        )
        streams = [((a, b, stage(name)) for a, b, name in kernels)]
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if table in tables:
                streams.append(
                    db.execute(
                        f"SELECT start,end,'transfer' FROM {table} WHERE end>? AND start<? ORDER BY start",
                        (start, end),
                    )
                )
        totals = partition(heapq.merge(*streams), start, end)
        return {name: ns / (steps * 1000) for name, ns in totals.items()}


def analyze(folder, profile):
    summary = write(folder)
    case = summary["fastest"]
    trial = json.loads((folder / f"{case}-0.json").read_text())
    profiled = json.loads((profile / f"{case}-0.json").read_text())
    for key in (
        "case",
        "conditions",
        "revision",
        "gpu_uuid",
        "steps",
        "backend",
        "math_mode",
        "chunk_size",
        "graph",
        "search",
        "edge_checkpointing",
        "gemm_plan",
        "geometry_policy",
        "geometry_cache_mib",
    ):
        if trial[key] != profiled[key]:
            raise ValueError(f"Different profile and timing inputs for {key}")
    stages = trace(profile / f"{case}.sqlite", trial["steps"])
    (folder / "profile-us.json").write_text(json.dumps(stages, indent=2) + "\n")
    write(folder)
    return stages


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurement", type=Path)
    p.add_argument("profile", type=Path)
    args = p.parse_args()
    print(json.dumps(analyze(args.measurement, args.profile), indent=2))
