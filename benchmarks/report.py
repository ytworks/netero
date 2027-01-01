"""Aggregate synchronized, sequential wall timings. No device imports."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, pstdev

from .manifest import sha

LIMITS = json.loads((Path(__file__).resolve().parents[1] / "acceptance.json").read_text())
METRICS = ("energy_abs_ev", "energy_per_atom_ev", "force_rmse_ev_A", "force_max_ev_A")


def summarize(samples):
    if not samples:
        raise ValueError("No timing samples")
    groups = defaultdict(list)
    key = None
    seen = set()
    for row in samples:
        current = tuple(
            row[k]
            for k in (
                "conditions",
                "model",
                "weights",
                "gpu_uuid",
                "fs",
                "steps",
                "target",
                "revision",
                "precision",
            )
        )
        if key is not None and key != current:
            raise ValueError("Mismatched conditions, checkpoint, hardware or revision")
        key = current
        label = row["case"]
        if (label, row["round"]) in seen:
            raise ValueError("Duplicate trial")
        seen.add((label, row["round"]))
        if not math.isfinite(row["ms_step"]) or row["ms_step"] <= 0 or row["fs"] <= 0:
            raise ValueError("Invalid timing or timestep")
        if row["steps"] <= 0 or not math.isclose(
            row["ms_step"], row["elapsed_ns"] / (1e6 * row["steps"]), rel_tol=1e-12
        ):
            raise ValueError("Inconsistent wall time")
        if groups[label] and any(
            row.get(k) != groups[label][0].get(k)
            for k in (
                "backend",
                "graph",
                "recompute",
                "search",
                "integrator",
                "warmup",
                "atoms",
                "ml_atoms",
            )
        ):
            raise ValueError("Execution path changed between trials")
        if label not in ("A", "B", "C", "D", "S") or not all(0 <= row[k] <= LIMITS[k] for k in METRICS):
            raise ValueError("Unrecognized case or failed snapshot acceptance")
        if not row["passed"]:
            raise ValueError("Unqualified timing path " + label)
        if label in ("C", "D") and not row.get("mm_evaluations"):
            raise ValueError("No measured cuPotential contribution")
        groups[label].append(row)
    if "A" not in groups or "B" not in groups:
        raise ValueError("Missing baseline or native comparison")
    stats = {}
    for label, group in groups.items():
        values = [s["ms_step"] for s in group]
        t = median(values)
        stats[label] = dict(
            ms_step=t,
            ns_day=86.4 * key[4] / t,
            std_ms=pstdev(values),
            min_ms=min(values),
            max_ms=max(values),
            trials=len(group),
            peak_mib=max(s["peak_mib"] for s in group),
            max_force_error=max(s["force_max_ev_A"] for s in group),
            force_rmse_ev_A=max(s["force_rmse_ev_A"] for s in group),
            energy_abs_ev=max(s["energy_abs_ev"] for s in group),
            energy_per_atom_ev=max(s["energy_per_atom_ev"] for s in group),
            init_s=median(s.get("init_s", 0) for s in group),
            warmup_s=median(s.get("warmup_s", 0) for s in group),
            atoms=group[0].get("atoms"),
            ml_atoms=group[0].get("ml_atoms"),
            edges=group[0].get("edges"),
            equivalent=all(s["equivalent"] for s in group),
        )
    ratios = {
        f"{a}/{b}": stats[a]["ms_step"] / stats[b]["ms_step"]
        for a, b in ("AB", "BC", "CD", "AC", "AD", "AS")
        if a in groups and b in groups
    }
    target = stats["A"]["ms_step"] / 100
    eligible = [k for k in ("B", "C", "D") if k in groups and all(s["equivalent"] for s in groups[k])]
    if not eligible:
        raise ValueError("No equivalent native path")
    best = min(eligible, key=lambda k: stats[k]["ms_step"])
    duration = stats[best]["ms_step"]
    complete = all(
        len(g) >= 5 and {r["round"] for r in g} == {r["round"] for r in groups["A"]}
        for g in groups.values()
    )
    allowed = (
        key[6] == "production"
        and complete
        and key[5] >= 1000
        and all(s["warmup"] >= 100 and s["real_weights"] and s["actual_baseline"] for s in samples)
    )
    return dict(
        model=key[1],
        target=key[6],
        timings=stats,
        ratios=ratios,
        fastest=best,
        target_ms=target,
        remaining_factor=duration / target,
        reduction_us=max(0, (duration - target) * 1000),
        qualified=allowed,
        achieved_100x=allowed and duration <= target,
    )


def write(folder):
    rows = [json.loads(line) for line in (folder / "samples.jsonl").read_text().splitlines()]
    result = summarize(rows)
    manifest = folder / "manifest.json"
    config = json.loads(manifest.read_text())["settings"] if manifest.exists() else {}
    if config.get("legacy_result"):
        legacy = config["legacy_result"]
        if sha(legacy["path"]) != legacy["sha256"]:
            raise ValueError("Older comparison data have changed")
        result["legacy"] = json.loads(Path(legacy["path"]).read_text())
        result["qualified"] = result["achieved_100x"] = False
    if config.get("repeats"):
        expected = {"A", "B"}
        if config["ml_atoms"]:
            expected.update(("C", "D"))
            if config["mm_backend"] == "cupotential":
                expected.add("S")
        if set(result["timings"]) != expected or any(
            stat["trials"] != config["repeats"] for stat in result["timings"].values()
        ):
            raise ValueError("Missing required results")
    (folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (folder / "summary.csv").open("w", newline="") as f:
        first = next(iter(result["timings"].values()))
        writer = csv.DictWriter(f, ["case", *first])
        writer.writeheader()
        for k, v in result["timings"].items():
            writer.writerow(dict(case=k, **v))
    status = "参考測定" if not result["qualified"] else ("達成" if result["achieved_100x"] else "未達")
    text = [
        f"# {result['model']}  {status}",
        "",
        "| 構成 | ms/step | ns/day | 標準偏差 (ms) | peak MiB |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in result["timings"].items():
        text.append(
            f"| {k} | {v['ms_step']:.6f} | {v['ns_day']:.3f} | {v['std_ms']:.5f} | {v['peak_mib']} |"
        )
    text += [
        "",
        "、".join(f"{k} {v:.3f} 倍" for k, v in result["ratios"].items()),
        "",
        f"最速の等価構成は {result['fastest']}。目標の {result['remaining_factor']:.3f} 倍の時間を要し、"
        f"必要な短縮は {result['reduction_us']:.3f} µs/step。",
    ]
    text += [
        "",
        "| 構成 | 原子数 | ML 原子 | 最終実辺数 | 最大 ΔE (eV) | 力 RMSE (eV/Å) | 力の最大差 (eV/Å) | 初期化 (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in result["timings"].items():
        title = k if v["equivalent"] else k + " (参考)"
        edges = v["edges"] if v["edges"] is not None else "未取得"
        text.append(
            f"| {title} | {v['atoms']} | {v['ml_atoms']} | {edges} | {v['energy_abs_ev']:.3g} | {v['force_rmse_ev_A']:.3g} | {v['max_force_error']:.3g} | {v['init_s']:.3f} |"
        )
    if "legacy" in result:
        old = result["legacy"]
        text += [
            "",
            f"旧環境 OpenMM {old['openmm']} の別記録は {old['ms_step']} ms/step。倍率計算の A は 8.6.1 の対照。",
        ]
    if config.get("short_reason"):
        text += ["", "測定短縮の理由は " + config["short_reason"] + "。"]
    breakdown = folder / "profile-us.json"
    if breakdown.exists():
        # Timings must be exclusive wall-time attribution, not overlapping kernel totals.
        stages = json.loads(breakdown.read_text())
        total = sum(stages.values())
        if not math.isfinite(total) or total <= 0 or min(stages.values()) < 0:
            raise ValueError("Invalid stage timing")
        text.extend(["", "## 各工程に所要時間比で配分した削減目標"])
        actions = {
            "rotation": "回転行列の再計算と保存を比較",
            "gemm": "同精度の行列積候補を比較",
            "neighbors": "セルリストと余白を調整",
            "backward": "逆伝播の融合を検討",
            "mm": "置換可能な項を確認",
            "integration": "拘束と再生回数を確認",
            "transfer": "同期と転送を確認",
            "gap": "GPU 活動の空白。CPU 待機と発行間隔をタイムラインで確認",
            "overlap": "並行区間の依存関係を確認",
            "other_uma": "正規化、ゲートと集約を確認",
            "unknown": "カーネルの所属を確認",
        }
        for k, val in sorted(stages.items(), key=lambda item: -item[1]):
            text.append(
                f"- {k} は実測 {val:.3f} µs、削減目標 {result['reduction_us'] * val / total:.3f} µs。{actions.get(k, '個別に計測')}"
            )
    (folder / "report.md").write_text("\n".join(text) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(write(p.parse_args().folder), indent=2))
