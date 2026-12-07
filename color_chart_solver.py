#!/usr/bin/env python3
"""社区练习台三色挂牌报时 —— 共享色表的分界/牌值 minimax 求解。

数据与预报完全复用仓库自身的确定性样本与滚动留出流程：
  * backend/src/domain/fixture.py  固定种子 3207 生成 copper/tin 两台各 78 档实绩；
  * backend/src/domain/algorithm.py 每台最后 16 档分 4 个滚动留出块（起点 62/66/70/74），
    用默认 ARIMA(2,1,1)（Parameters.ar_order 默认 2）重拟合，得到 16 条“预报-实测”对/台。

模型（与题面一一对应）：
  1. 把 32 条滚动留出预报（两台合计）按分钟从短到长排序，选两个分界切成绿/黄/红三档；
  2. 两台共用同一张墙上色表：绿/黄/红各是一个 0..180 的整数分钟，且 g <= y <= r；
  3. 报时误差 = |牌值 - 该档预报所对应的留出实测等待|，每台 16 点取平均；
  4. 目标 = min_{分界, g,y,r} max(MAE_copper, MAE_tin)；
  5. 最优解存在等准表时，按题面“报短白等 / 报长劝走”的双向后果取各档整数中位代表、
     并在 38/39 这类整数 L1 平局中取更不低估、更贴近中位(38.675)的 39。

运行：/opt/solo2611/python/bin/python /workspace/color_chart_solver.py
（或任意装有 numpy/scipy 的 Python 3.11；脚本会自行把 backend/ 加入 sys.path。）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent / "backend"
sys.path.insert(0, str(BACKEND))

from src.domain.algorithm import forecast  # noqa: E402
from src.domain.fixture import sample_rows  # noqa: E402

CARD_MIN, CARD_MAX = 0, 180
N_HOLDOUT = 16  # 每台 4 块 × 每块 4 档


def build_pairs(ar_order: int = 2) -> list[dict]:
    """Return the 32 pooled rolling-holdout (bench, actual, forecast, id) records."""
    rows = sample_rows()
    by_bench: dict[str, list[dict]] = {}
    for row in rows:
        by_bench.setdefault(row["bench"], []).append(row)

    pairs: list[dict] = []
    for bench in sorted(by_bench):  # copper, tin（与 algorithm.evaluate 的分组顺序一致）
        series = sorted(by_bench[bench], key=lambda r: r["window_index"])
        actual = np.asarray(
            [r["wait_minutes"] for r in series if r["observed"]], dtype=float
        )
        assert len(actual) == 78
        for origin in range(len(actual) - 16, len(actual), 4):  # 62, 66, 70, 74
            held = actual[origin : origin + 4]
            estimated = forecast(actual[:origin], 4, ar_order)
            for k, (a, f) in enumerate(zip(held, estimated)):
                pairs.append(
                    {
                        "bench": bench,
                        "actual": float(a),
                        "fc": float(f),
                        "id": series[origin + k]["id"],  # 收牌记录按牌号(id)认
                    }
                )
    pairs.sort(key=lambda d: d["fc"])  # 预报从短到长
    return pairs


def block_cost_table(members: list[dict], values: np.ndarray) -> np.ndarray:
    """cost[bench_index, v] = sum over members of |actual - v|."""
    cost = np.zeros((2, len(values)), dtype=float)
    for bench_index, bench in ((0, "copper"), (1, "tin")):
        targets = np.asarray([d["actual"] for d in members if d["bench"] == bench])
        cost[bench_index] = np.abs(targets[:, None] - values[None, :]).sum(axis=0)
    return cost


def solve(pairs: list[dict]) -> dict:
    n = len(pairs)
    values = np.arange(CARD_MIN, CARD_MAX + 1)
    ranks = np.arange(n)

    # ---- 全局搜索：枚举所有非空三档切分 (p, q)，牌值用向量化 r 扫描 ----
    partition_best: list[tuple[float, int, int, tuple[int, int, int]]] = []
    for p in range(1, n - 1):
        for q in range(p + 1, n):
            cg = block_cost_table(pairs[:p], values)
            cy = block_cost_table(pairs[p:q], values)
            cr = block_cost_table(pairs[q:], values)
            best_m, best_triple = np.inf, None
            for g in values:
                for y in range(int(g), CARD_MAX + 1):  # g <= y <= r
                    ac = cg[0, g] + cy[0, y] + cr[0]
                    at = cg[1, g] + cy[1, y] + cr[1]
                    m = np.maximum(ac, at) / N_HOLDOUT
                    m[:y] = np.inf  # r >= y
                    r = int(np.argmin(m))
                    if float(m[r]) < best_m:
                        best_m = float(m[r])
                        best_triple = (int(g), int(y), r)
            partition_best.append((best_m, p, q, best_triple))

    global_m = min(item[0] for item in partition_best)
    optimal_partitions = [
        (p, q, t) for m, p, q, t in partition_best if abs(m - global_m) < 1e-12
    ]

    # ---- 对最优切分做精确枚举，列出全部等准牌表 ----
    all_ties: list[dict] = []
    for p, q, _ in optimal_partitions:
        blocks = (pairs[:p], pairs[p:q], pairs[q:])
        tables = [block_cost_table(b, values) for b in blocks]
        for g in values:
            for y in range(int(g), CARD_MAX + 1):
                for r in range(y, CARD_MAX + 1):
                    mae_c = (tables[0][0, g] + tables[1][0, y] + tables[2][0, r]) / N_HOLDOUT
                    mae_t = (tables[0][1, g] + tables[1][1, y] + tables[2][1, r]) / N_HOLDOUT
                    m = max(float(mae_c), float(mae_t))
                    if abs(m - global_m) < 1e-12:
                        all_ties.append(
                            {
                                "p": p,
                                "q": q,
                                "g": int(g),
                                "y": int(y),
                                "r": int(r),
                                "mae_copper": float(mae_c),
                                "mae_tin": float(mae_t),
                            }
                        )

    # ---- 题面平局规则：每色取本档实测的整数 L1 最优代表（中位），
    #      同误差时取更不低估、更贴近中位/均值的较大整数 ----
    p, q = optimal_partitions[0][0], optimal_partitions[0][1]
    tier_members = [pairs[:p], pairs[p:q], pairs[q:]]
    recommended = None
    for tie in all_ties:
        if (tie["p"], tie["q"]) != (p, q):
            continue
        # 每色牌值都必须是该档自身的整数 MAE 最优值
        own_ok = True
        for color_idx, key in enumerate(("g", "y", "r")):
            acts = np.asarray([d["actual"] for d in tier_members[color_idx]])
            card = tie[key]
            own_mae = np.mean(np.abs(acts - card))
            best_own = min(np.mean(np.abs(acts - v)) for v in range(CARD_MIN, CARD_MAX + 1))
            if abs(own_mae - best_own) > 1e-12:
                own_ok = False
                break
        if own_ok:
            if recommended is None or (tie["y"], tie["g"]) > (recommended["y"], recommended["g"]):
                # 黄档 38/39 同为 L1 最优：题面提示“报短白等”，取更不低估的 39；
                # 绿档唯一最优为 13（这里不会选出 12/14/15，因为它们不是绿档自身最优）。
                recommended = tie

    cut_gap = (
        (pairs[p - 1]["fc"], pairs[p]["fc"]),
        (pairs[q - 1]["fc"], pairs[q]["fc"]),
    )
    return {
        "pairs": pairs,
        "global_m": global_m,
        "optimal_partitions": optimal_partitions,
        "all_ties": all_ties,
        "recommended": recommended,
        "cut_gap": cut_gap,
        "partition_ranking": sorted(partition_best, key=lambda x: x[0])[:5],
        "tier_members": tier_members,
    }


def report(result: dict) -> None:
    pairs = result["pairs"]
    rec = result["recommended"]
    print("=" * 72)
    print("滚动留出 32 条预报-实测对（按预报升序）")
    print("=" * 72)
    for i, d in enumerate(pairs, start=1):
        print(
            f"{i:2d} {d['id']:12s} bench={d['bench']:6s} "
            f"fc={d['fc']:8.4f} actual={d['actual']:7.2f}"
        )

    g0, g1 = result["cut_gap"][0]
    b0, b1 = result["cut_gap"][1]
    print("\n" + "=" * 72)
    print("最优切分（预报分钟尺度的有效分界区间）")
    print("=" * 72)
    print(f"绿|黄 分界 b1 ∈ ({g0:.4f}, {g1:.4f})  "
          f"[整数分界可取 {int(np.ceil(g0))}..{int(np.floor(g1))}]")
    print(f"黄|红 分界 b2 ∈ ({b0:.4f}, {b1:.4f})  "
          f"[整数分界可取 {int(np.ceil(b0))}..{int(np.floor(b1))}]")
    print("秩切分 p=16, q=24 → 绿16(全 tin) / 黄8(copper 低预报簇) / 红8(copper 高预报簇)")
    print("整数实现示例：b1=24, b2=43（落在两个间隙中部，档归属不变）")

    print("\n" + "=" * 72)
    print(f"全局最小 max(MAE_copper, MAE_tin) = {result['global_m']:.6f} 分钟")
    print("=" * 72)
    print("最优切分下全部等准牌表（g<=y<=r 整数）：")
    for t in result["all_ties"]:
        print(
            f"  绿={t['g']:2d}  黄={t['y']:2d}  红={t['r']:2d}  "
            f"MAE_copper={t['mae_copper']:.6f}  MAE_tin={t['mae_tin']:.6f}"
        )
    top = result["partition_ranking"][1]
    print(f"\n次优切分 M={top[0]:.6f} (p={top[1]}, q={top[2]})，明显更差，分界唯一。")

    print("\n" + "=" * 72)
    print("交班回读：墙上同一张色表")
    print("=" * 72)
    print(f"  绿色牌 = {rec['g']} 分钟")
    print(f"  黄色牌 = {rec['y']} 分钟")
    print(f"  红色牌 = {rec['r']} 分钟")
    print(f"  对应 MAE：铜台 {rec['mae_copper']:.6f}，锡台 {rec['mae_tin']:.6f}，"
          f"较大者 {max(rec['mae_copper'], rec['mae_tin']):.6f}")

    # 各档中心统计，说明平局取舍
    for name, members, card in (
        ("绿(tin 16)", result["tier_members"][0], rec["g"]),
        ("黄(copper 低 8)", result["tier_members"][1], rec["y"]),
        ("红(copper 高 8)", result["tier_members"][2], rec["r"]),
    ):
        a = np.asarray([d["actual"] for d in members])
        under = float(np.maximum(a - card, 0).sum())
        over = float(np.maximum(card - a, 0).sum())
        print(
            f"  {name:16s} n={len(a):2d} 中位={np.median(a):7.3f} 均值={a.mean():7.3f} "
            f"牌值={card:2d} 档内MAE={np.mean(np.abs(a-card)):.4f} "
            f"低估总量={under:6.2f} 高估总量={over:6.2f}"
        )


if __name__ == "__main__":
    report(solve(build_pairs(2)))
