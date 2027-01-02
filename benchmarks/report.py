"""Aggregate synchronized, sequential wall timings. No device imports."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, pstdev

from .manifest import sha
from .accuracy import MM_METRICS, TOTAL_ABS_METRICS, validate_errors

LIMITS = json.loads((Path(__file__).resolve().parents[1] / "acceptance.json").read_text())
EDGE_CHECKPOINTING = "recompute_per_chunk"
EDGE_CHECKPOINTING_MODES = (
    "recompute_per_chunk",
    "single_chunk_activation_cache",
    "single_chunk_batched_radial_cache",
)
GEOMETRY_POLICIES = {"0": "bounded_frame_cache", "1": "recompute_per_layer"}
GEOMETRY_COUNTS = ("geometry_cache_bytes", "geometry_cached_chunks", "geometry_builds", "geometry_reuses")
NATIVE_COUNTS = ("fallback_plans", "separate_bias_plans", *GEOMETRY_COUNTS)


def check_geometry_limit(value):
    if type(value) is not int or not 0 <= value < 2**31:
        raise ValueError("geometry_cache_mib must be an integer from 0 through 2147483647")


def summarize(samples):
    if not samples:
        raise ValueError("No timing samples")
    groups = defaultdict(list)
    key = None
    native = None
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
                "mixed",
                "ml_group",
                "mm_reference",
            )
        )
        if key is not None and key != current:
            raise ValueError("Mismatched conditions, checkpoint, hardware or revision")
        key = current
        label = row["case"]
        if label not in ("A", "B", "C", "D", "S"):
            raise ValueError("Unrecognized benchmark case")
        if row["mixed"]:
            if row["mm_reference"] not in ("A", "S") or not 1 <= row["ml_group"] <= 31:
                raise ValueError("Invalid ML force group or stock reference")
        elif label not in ("A", "B") or row["ml_group"] != -1 or row["mm_reference"] != "A":
            raise ValueError("All-UMA trials cannot compare MM backends")
        passed = validate_errors(row, LIMITS)
        if row["passed"] != passed:
            raise ValueError("Inconsistent numerical qualification")
        if label in ("A", "S"):
            if row["math_mode"] != "fp32" or row["backend"] != "single_point":
                raise ValueError("The official reference must use FP32 single_point")
            if any(row.get(key) is not None for key in (
                    "edge_checkpointing", "gemm_plan", "geometry_policy", "geometry_cache_mib", *NATIVE_COUNTS)):
                raise ValueError("Native checkpoint policies and counters do not apply to the official reference")
        else:
            if row["chunk_size"] not in (512, 1024, 2048, 4096):
                raise ValueError("Invalid edge chunk size")
            if row["backend"] not in ("custom", "cublaslt", "cutlass"):
                raise ValueError("Unknown GEMM backend")
            if (row.get("edge_checkpointing") not in EDGE_CHECKPOINTING_MODES
                    or row.get("geometry_policy") not in GEOMETRY_POLICIES.values()):
                raise ValueError("Unknown edge checkpointing or geometry policy")
            if not isinstance(row.get("gemm_plan"), str) or not row["gemm_plan"]:
                raise ValueError("Missing or invalid gemm_plan")
            check_geometry_limit(row.get("geometry_cache_mib"))
            for count in NATIVE_COUNTS:
                if type(row.get(count)) is not int or row[count] < 0:
                    raise ValueError(f"Missing or invalid {count}")
            if row["geometry_cache_bytes"] > row["geometry_cache_mib"] * 2**20:
                raise ValueError("Geometry allocation exceeds the configured limit")
            if row["geometry_policy"] == "recompute_per_layer" and (
                    row["edge_checkpointing"] != "recompute_per_chunk"
                    or row["geometry_cache_bytes"] or row["geometry_cached_chunks"] or row["geometry_reuses"]):
                raise ValueError("Geometry reuse was disabled")
            settings = tuple(row.get(k) for k in ("math_mode", "chunk_size", "backend", "graph",
                                                   "search", "edge_checkpointing", "gemm_plan",
                                                   "geometry_policy", "geometry_cache_mib"))
            if native is not None and settings != native:
                raise ValueError("Native execution settings differ between cases")
            native = settings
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
                "search",
                "integrator",
                "warmup",
                "atoms",
                "ml_atoms",
            )
        ):
            raise ValueError("Execution path changed between trials")
        uses_cupo = label in ("C", "D") or (row["mm_reference"] == "S" and label != "S")
        if uses_cupo and row.get("mm_evaluations", 0) <= 0:
            raise ValueError("No measured cuPotential contribution")
        groups[label].append(row)
    if "A" not in groups or "B" not in groups:
        raise ValueError("Missing baseline or native comparison")
    stats = {}
    for label, group in groups.items():
        values = [s["ms_step"] for s in group]
        t = median(values)
        counts = {
            name: max(s[name] for s in group) if label in ("B", "C", "D") else None
            for name in NATIVE_COUNTS
        }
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
            backend=group[0]["backend"],
            math_mode=group[0]["math_mode"],
            chunk_size=group[0]["chunk_size"],
            edge_checkpointing=group[0].get("edge_checkpointing"),
            gemm_plan=group[0].get("gemm_plan"),
            geometry_policy=group[0].get("geometry_policy"),
            geometry_cache_mib=group[0].get("geometry_cache_mib"),
            max_fallbacks=counts["fallback_plans"],
            max_separate_bias_plans=counts["separate_bias_plans"],
            **{"max_" + name: counts[name] for name in GEOMETRY_COUNTS},
            max_host_syncs=max(s.get("steady_counters", {}).get("host_syncs", 0) for s in group),
            **{metric: max(s[metric] for s in group) if group[0]["mixed"] else None
               for metric in MM_METRICS + TOTAL_ABS_METRICS},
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
    expected = {"A", "B"}
    if samples[0]["mixed"]:
        expected.update(("C", "D"))
        if samples[0]["mm_reference"] == "S":
            expected.add("S")
    complete = set(groups) == expected and all(
        len(g) >= 5 and {r["round"] for r in g} == {r["round"] for r in groups["A"]}
        for g in groups.values()
    )
    allowed = (
        native[0] == "fp32"
        and key[6] == "production"
        and complete
        and key[5] >= 1000
        and all(s["warmup"] >= 100 and s["real_weights"] and s["actual_baseline"] for s in samples)
    )
    return dict(
        model=key[1],
        math_mode=native[0],
        accuracy_passed=True if native[0] == "fp32" else None,
        speed_goal=100,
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
    status = (
        "FP32 数値検収合格"
        if result["accuracy_passed"]
        else f"{result['math_mode'].upper()} 参考測定・検収対象外"
    )
    speed = "参考値" if not result["qualified"] else ("目標到達" if result["achieved_100x"] else "目標未達")
    text = [
        f"# {result['model']}  {status}",
        "",
        f"単一軌道 100 倍は速度目標。今回の速度判定は{speed}。",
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
        f"同じ積分条件での最速は {result['fastest']}。目標の {result['remaining_factor']:.3f} 倍の時間を要し、"
        f"必要な短縮は {result['reduction_us']:.3f} µs/step。",
    ]
    text += [
        "",
        "| 構成 | 原子数 | ML 原子 | 最終実辺数 | ML 最大 ΔE (eV) | ML 力 RMSE (eV/Å) | ML 力の最大差 (eV/Å) | 初期化 (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in result["timings"].items():
        title = k if v["equivalent"] else k + " (参考)"
        edges = v["edges"] if v["edges"] is not None else "未取得"
        text.append(
            f"| {title} | {v['atoms']} | {v['ml_atoms']} | {edges} | {v['energy_abs_ev']:.3g} | {v['force_rmse_ev_A']:.3g} | {v['max_force_error']:.3g} | {v['init_s']:.3f} |"
        )
    if rows[0]["mixed"]:
        b = result["timings"]["B"]
        text += ["", f"B 全系の A に対する絶対差はエネルギー {b['total_energy_abs_ev']:.3g} eV"
                 f"（原子当たり {b['total_energy_per_atom_ev']:.3g} eV）、"
                 f"力の成分 RMSE {b['total_force_rmse_ev_A']:.3g} eV/Å、"
                 f"最大差 {b['total_force_max_ev_A']:.3g} eV/Å。",
                 "", f"ML 単独は group {rows[0]['ml_group']}。MM と全系の相対誤差は標準 MM の {rows[0]['mm_reference']} と比較。",
                 "", "| 構成 | MM ΔE | MM 力 | 全系 ΔE | 全系 力 | 加算性 ΔE | 加算性 力 |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for k, v in result["timings"].items():
            text.append(f"| {k} | " + " | ".join(f"{v[name]:.3g}" for name in MM_METRICS) + " |")
    text += ["", f"独自推論の辺の中間値は {result['timings']['B']['edge_checkpointing']}、"
             f"GEMM 計画は `{result['timings']['B']['gemm_plan']}`、"
             f"回転と整列の設定は {result['timings']['B']['geometry_policy']}、"
             f"追加容量の上限は {result['timings']['B']['geometry_cache_mib']} MiB。",
             "", "以下の計画数は初期化と再計画を含む Context ごとの累計で、各構成で試行間の最大値を示す。",
             "", "| 構成 | 行列積 | 演算精度 | 辺チャンク | 専用積への代替計画数 | バイアス分離計画数 | 定常時ホスト同期回数 |",
             "|---|---|---|---:|---:|---:|---:|"]
    for k, v in result["timings"].items():
        plans = "— | —" if k in ("A", "S") else f"{v['max_fallbacks']} | {v['max_separate_bias_plans']}"
        text.append(f"| {k} | {v['backend']} | {v['math_mode']} | {v['chunk_size'] or '—'} | "
                    f"{plans} | {v['max_host_syncs']} |")
    text += ["", "回転と索引の統計は各試行の計測区間の最終評価を採り、列ごとに試行間の最大値を示す。",
             "", "| 構成 | 追加確保量 (B) | 保存チャンク数 | 構築回数 | 再利用回数 |",
             "|---|---:|---:|---:|---:|"]
    for k, v in result["timings"].items():
        if k in ("B", "C", "D"):
            text.append(f"| {k} | " + " | ".join(str(v["max_"+name]) for name in GEOMETRY_COUNTS) + " |")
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
            "control": "条件分岐とチャンク数を確認",
            "edge_sort": "辺の整列とチャンク内の索引再利用を確認",
            "features": "距離基底と原子特徴量の読み出しを確認",
            "aggregation": "区間ごとの辺の集約を確認",
            "adapter": "OpenMM との座標変換と力の加算を確認",
            "backward": "逆伝播の融合を検討",
            "mm": "置換可能な項を確認",
            "integration": "拘束と再生回数を確認",
            "transfer": "同期と転送を確認",
            "gap": "GPU 活動の空白。CPU 待機と発行間隔をタイムラインで確認",
            "overlap": "並行区間の依存関係を確認",
            "other_uma": "正規化、ゲートとエネルギーの集計を確認",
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
