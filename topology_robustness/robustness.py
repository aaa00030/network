"""Schneider 鲁棒性指标 R。

定义（与本项目旧实现一致，便于横向对照）：
    R = (1 / N^2) * sum_{q=1}^{N-1} s(q)
其中 s(q) 是移除攻击序列前 q 个节点后最大连通分量的节点数。
求和从 q=1 到 N-1，不含空图状态 s(N)=0。

计算用逆序并查集：从空图出发，按攻击序列的逆序逐个加回节点，每加一个节点
记录当前最大连通分量，即得该移除步数下的 s(q)。单次评估 O((N+E) a(N))。

正确性由 robustness_curve（显式 BFS 的朴素实现）在测试中交叉验证。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .attacks import attack_order
from .graphs import Graph


def robustness_r(g: Graph, order: List[int]) -> float:
    """给定攻击序列计算 R。"""
    n = g.n
    if n <= 1:
        return 0.0
    parent = list(range(n))
    size = [1] * n
    alive = bytearray(n)
    adj = g.adj
    total = 0
    largest = 1

    for q in range(n - 1, 0, -1):
        v = order[q]
        alive[v] = 1
        for u in adj[v]:
            if not alive[u]:
                continue
            # find(u)
            ru = u
            while parent[ru] != ru:
                parent[ru] = parent[parent[ru]]
                ru = parent[ru]
            # find(v)
            rv = v
            while parent[rv] != rv:
                parent[rv] = parent[parent[rv]]
                rv = parent[rv]
            if ru == rv:
                continue
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
            if size[ru] > largest:
                largest = size[ru]
        total += largest
    return total / float(n * n)


def robustness_curve(g: Graph, order: List[int]) -> List[int]:
    """朴素实现：逐步删除并用 BFS 求最大连通分量。仅用于交叉验证与可视化。"""
    n = g.n
    alive = [True] * n
    curve = [n]
    for v in order:
        alive[v] = False
        best = 0
        seen = [False] * n
        for s in range(n):
            if not alive[s] or seen[s]:
                continue
            seen[s] = True
            stack = [s]
            count = 1
            while stack:
                x = stack.pop()
                for y in g.adj[x]:
                    if alive[y] and not seen[y]:
                        seen[y] = True
                        count += 1
                        stack.append(y)
            if count > best:
                best = count
        curve.append(best)
    return curve


def robustness_r_from_curve(curve: List[int]) -> float:
    """由 robustness_curve 的结果计算 R，用于核对逆序并查集实现。"""
    n = len(curve) - 1
    return sum(curve[1:n]) / float(n * n)


def evaluate(g: Graph, attack: str = "hda", seed: int = 0) -> Dict[str, object]:
    """一次完整评估：返回攻击序列与 R。"""
    order = attack_order(g, attack, seed)
    return {"attack": attack, "R": robustness_r(g, order), "order": order}


def evaluate_r(g: Graph, attack: str = "hda", seed: int = 0) -> float:
    """只要 R 值，省去返回攻击序列的开销，用于优化循环内部。"""
    return robustness_r(g, attack_order(g, attack, seed))