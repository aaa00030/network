"""节点移除顺序（攻击策略）。

- hda        每步移除当前度数最大的节点，度数随移除动态更新（懒更新堆，O(m log n)）
- malicious  按初始度数从大到小一次性排序后移除，攻击者不观察中间状态
- random     随机顺序，由 seed 固定

节点编号相同时按编号升序处理，保证结果确定、可复现。
"""

from __future__ import annotations

import heapq
import random
from typing import List

from .graphs import Graph

ATTACKS = ("hda", "malicious", "random")


def hda_order(g: Graph) -> List[int]:
    """高角度（high degree adaptive）攻击的移除顺序。"""
    n = g.n
    deg = [len(a) for a in g.adj]
    alive = [True] * n
    heap = [(-deg[v], v) for v in range(n)]
    heapq.heapify(heap)
    order: List[int] = []
    while heap:
        negd, v = heapq.heappop(heap)
        if not alive[v]:
            continue
        if -negd != deg[v]:
            heapq.heappush(heap, (-deg[v], v))
            continue
        order.append(v)
        alive[v] = False
        for u in g.adj[v]:
            if alive[u]:
                deg[u] -= 1
    return order


def malicious_order(g: Graph) -> List[int]:
    """按初始度数从大到小的移除顺序。"""
    return sorted(range(g.n), key=lambda v: (-len(g.adj[v]), v))


def random_order(n: int, seed: int = 0) -> List[int]:
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order


def attack_order(g: Graph, mode: str = "hda", seed: int = 0) -> List[int]:
    if mode == "hda":
        return hda_order(g)
    if mode == "malicious":
        return malicious_order(g)
    if mode == "random":
        return random_order(g.n, seed)
    raise ValueError(f"unknown attack: {mode}")


def removal_curve(order: List[int], n: int) -> List[int]:
    """返回每一步移除后的剩余节点数，用于核对攻击序列长度。"""
    return [n - q for q in range(len(order) + 1)]