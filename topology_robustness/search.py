"""固定真实评估预算下的候选选择与局部搜索。

核心问题：给定同样的真实评估次数（每次评估 = 一次攻击序列求解 + 一次 R 计算），
多抽几个候选再挑最好的，能比"抽一个就试"多得到多少鲁棒性提升？
这个对比把"候选排序能力"的价值量化出来，而不依赖任何学习模型。

术语：
    评估预算    允许调用真实 R 计算的次数
    k           每轮抽样并评估的候选动作数量（k=1 即首次改进随机游走）
    oracle 参照 每轮评估 k 个候选、事后按真实收益取最好（诊断上界，披露其评估成本）
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

from .attacks import attack_order
from .edits import Swap, SwapGenerator, apply_inplace, edge_degree_contribution, undo_inplace
from .graphs import Graph
from .robustness import robustness_r


def evaluate_r(g: Graph, attack: str = "hda", seed: int = 0) -> float:
    return robustness_r(g, attack_order(g, attack, seed))


def delta_r_of(g: Graph, swap: Swap, r_current: float, attack: str, seed: int = 0) -> float:
    """应用动作后的真实 R 变化量。调用方负责在图已恢复原状的情况下使用。"""
    apply_inplace(g, swap)
    try:
        r_new = evaluate_r(g, attack, seed)
    finally:
        undo_inplace(g, swap)
    return r_new - r_current


def scan_candidates(
    g: Graph,
    attack: str = "hda",
    count: int = 200,
    strategy: str = "uniform",
    seed: int = 0,
    require_connected: bool = True,
) -> Dict[str, object]:
    """在当前图上抽样 count 个合法动作，逐个计算真实收益。

    这是诊断性测量：每个候选都付出一次真实评估，因此它是"事后按真实收益
    挑选"的成本上界，不用于日常优化循环。
    """
    r0 = evaluate_r(g, attack, seed)
    degs = [len(a) for a in g.adj]
    gen = SwapGenerator(g, strategy, seed=seed + 1, require_connected=require_connected)
    t_gen = 0.0
    t_eval = 0.0
    rows: List[Tuple[Swap, float, float]] = []
    guard = 0
    while len(rows) < count and guard < count * 10:
        guard += 1
        t0 = time.perf_counter()
        swap = gen.sample()
        t_gen += time.perf_counter() - t0
        if swap is None:
            continue
        t0 = time.perf_counter()
        apply_inplace(g, swap)
        try:
            r_new = robustness_r(g, attack_order(g, attack, seed))
        finally:
            undo_inplace(g, swap)
        t_eval += time.perf_counter() - t0
        h1 = edge_degree_contribution(degs, swap)
        rows.append((swap, r_new - r0, h1))
    return {
        "R0": r0,
        "candidates": rows,
        "t_generate_s": t_gen,
        "t_evaluate_s": t_eval,
        "strategy": strategy,
    }


def run_search(
    g: Graph,
    attack: str = "hda",
    budget: int = 200,
    k: int = 1,
    strategy: str = "uniform",
    seed: int = 0,
    tolerance: float = 0.0,
    patience: Optional[int] = None,
    require_connected: bool = True,
) -> Dict[str, object]:
    """在评估预算内做贪心局部搜索。"""
    r0 = evaluate_r(g, attack, seed)
    r_cur = r0
    evals = 1
    rounds = 0
    accepted = 0
    failures = 0
    t_eval = 0.0
    t_generate = 0.0
    best_deltas: List[float] = []
    started = time.perf_counter()

    gen = SwapGenerator(g, strategy, seed=seed + 1, require_connected=require_connected)
    while evals < budget:
        if patience is not None and failures >= patience:
            break
        rounds += 1
        t0 = time.perf_counter()
        cands = gen.sample_many(k)
        t_generate += time.perf_counter() - t0
        if not cands:
            break
        best: Optional[Swap] = None
        best_d = 0.0
        for swap in cands:
            if evals >= budget:
                break
            t0 = time.perf_counter()
            apply_inplace(g, swap)
            try:
                r_new = robustness_r(g, attack_order(g, attack, seed))
            finally:
                undo_inplace(g, swap)
            t_eval += time.perf_counter() - t0
            evals += 1
            d = r_new - r_cur
            if best is None or d > best_d:
                best, best_d = swap, d
        if best is not None and best_d > tolerance:
            apply_inplace(g, best)
            r_cur += best_d
            accepted += 1
            failures = 0
            best_deltas.append(best_d)
        else:
            failures += 1
            best_deltas.append(0.0)

    elapsed = time.perf_counter() - started
    return {
        "attack": attack,
        "strategy": strategy,
        "k": k,
        "budget": budget,
        "evals": evals,
        "rounds": rounds,
        "accepted": accepted,
        "R_initial": r0,
        "R_final": r_cur,
        "gain": r_cur - r0,
        "gain_relative": (r_cur - r0) / r0 if r0 else 0.0,
        "elapsed_s": elapsed,
        "t_evaluate_s": t_eval,
        "t_generate_s": t_generate,
        "deltas": best_deltas,
    }