"""保持度序列的双边交换（double edge swap）动作及其合法性检查。

一次动作：删掉两条边 (a,b) 与 (c,d)，再加入 (a,c) 与 (b,d)（或另一种配对
(a,d) 与 (b,c)）。节点度不变，因而网络的度分布被固定，鲁棒性变化只能来自
边的重连方式。这是网络鲁棒性优化中最常用的编辑动作族。

合法性约束（全部逐项检查，不用自然语言解释代替）：
    1. 四条新边端点两两不同，不产生自环
    2. 新边在原图中不存在，不产生重边
    3. 交换后图仍然连通（优化目标在断图上没有定义）

候选生成策略：
    uniform          在边对中均匀抽样
    degree_targeted  倾向把高度节点连到低度节点（降低度-度相关性）
"""

from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

from .graphs import Edge, Graph, canonical_edge


class Swap:
    """一次双边交换动作。"""

    __slots__ = ("removed", "added")

    def __init__(self, removed: Tuple[Edge, Edge], added: Tuple[Edge, Edge]) -> None:
        self.removed = removed
        self.added = added

    def to_dict(self) -> dict:
        return {
            "removed": [list(e) for e in self.removed],
            "added": [list(e) for e in self.added],
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"Swap(-{self.removed}+{self.added})"


def stays_connected(g: Graph, removed: Sequence[Edge], added: Sequence[Edge]) -> bool:
    """检查删掉 removed、加入 added 之后图是否仍然连通。

    added 的两条边尚未写入图，遍历时把邻居集合临时加上它们。
    """
    n = g.n
    rem = {canonical_edge(u, v) for u, v in removed}
    extra = {}
    for u, v in added:
        extra.setdefault(u, set()).add(v)
        extra.setdefault(v, set()).add(u)
    seen = bytearray(n)
    seen[0] = 1
    count = 1
    stack = [0]
    while stack:
        x = stack.pop()
        nb = g.adj[x]
        for y in nb:
            if not seen[y] and canonical_edge(x, y) not in rem:
                seen[y] = 1
                count += 1
                stack.append(y)
        for y in extra.get(x, ()):  # 新加的边一定不在 rem 里
            if not seen[y]:
                seen[y] = 1
                count += 1
                stack.append(y)
    return count == n


def is_legal(g: Graph, swap: Swap, require_connected: bool = True) -> bool:
    """逐项检查合法性。不做任何近似。"""
    (a, b), (c, d) = swap.removed
    for u, v in swap.removed:
        if not g.has_edge(u, v):
            return False
    if len({a, b, c, d}) != 4:
        return False
    for u, v in swap.added:
        if u == v or g.has_edge(u, v):
            return False
    if require_connected and not stays_connected(g, swap.removed, swap.added):
        return False
    return True


def apply_inplace(g: Graph, swap: Swap) -> None:
    for u, v in swap.removed:
        g.remove_edge(u, v)
    for u, v in swap.added:
        g.add_edge(u, v)


def undo_inplace(g: Graph, swap: Swap) -> None:
    for u, v in swap.added:
        g.remove_edge(u, v)
    for u, v in swap.removed:
        g.add_edge(u, v)


def edge_degree_contribution(degrees: Sequence[int], swap: Swap) -> float:
    """交换对 sum_{(u,v) in E} deg(u)*deg(v) 的改变量。

    度序列不变，所以这一项只由新的邻接关系决定，是判断动作是否降低
    度-度相关性（同配性）的廉价启发式评分。
    """
    (a, b), (c, d) = swap.removed
    old = degrees[a] * degrees[b] + degrees[c] * degrees[d]
    (x1, y1), (x2, y2) = swap.added
    new = degrees[x1] * degrees[y1] + degrees[x2] * degrees[y2]
    return new - old


class SwapGenerator:
    """按指定策略抽样合法双边交换动作。"""

    STRATEGIES = ("uniform", "degree_targeted")

    def __init__(self, g: Graph, strategy: str = "uniform", seed: int = 0,
                 require_connected: bool = True, max_tries: int = 64) -> None:
        if strategy not in self.STRATEGIES:
            raise ValueError(strategy)
        self.g = g
        self.strategy = strategy
        self.rng = random.Random(seed)
        self.require_connected = require_connected
        self.max_tries = max_tries
        self._edges = g.edge_list()
        self._dirty = False

    # ---------------- 内部：抽样 ----------------

    def _refresh(self) -> None:
        if self._dirty:
            self._edges = self.g.edge_list()
            self._dirty = False

    def _finish(self, a: int, b: int, c: int, d: int) -> Optional[Swap]:
        """给定两条边的四个端点，尝试两种配对，返回第一个合法动作。"""
        if len({a, b, c, d}) != 4:
            return None
        removed = (canonical_edge(a, b), canonical_edge(c, d))
        pairings = (((a, c), (b, d)), ((a, d), (b, c)))
        if self.rng.random() < 0.5:
            pairings = (pairings[1], pairings[0])
        for p in pairings:
            swap = Swap(removed, (canonical_edge(*p[0]), canonical_edge(*p[1])))
            if is_legal(self.g, swap, self.require_connected):
                return swap
        return None

    def _uniform(self) -> Optional[Swap]:
        g = self.g
        edges = self._edges
        if len(edges) < 2:
            return None
        for _ in range(self.max_tries):
            e1 = edges[self.rng.randrange(len(edges))]
            e2 = edges[self.rng.randrange(len(edges))]
            if e1 == e2:
                continue
            swap = self._finish(e1[0], e1[1], e2[0], e2[1])
            if swap is not None:
                return swap
        return None

    def _degree_targeted(self) -> Optional[Swap]:
        """把高度节点连到低度节点：抽一个高分节点 a、一个低分节点 c，
        再各取它们的一个邻居 b、d，形成 (a,c) 与 (b,d)。"""
        g = self.g
        n = g.n
        degs = [len(x) for x in g.adj]
        top = sorted(range(n), key=lambda v: -degs[v])[:max(3, n // 10)]
        bottom = sorted(range(n), key=lambda v: degs[v])[:max(3, n // 3)]
        for _ in range(self.max_tries):
            a = top[self.rng.randrange(len(top))]
            if not g.adj[a]:
                continue
            c = bottom[self.rng.randrange(len(bottom))]
            if c == a or g.has_edge(a, c) or not g.adj[c]:
                continue
            ne = list(g.adj[a])
            nd = list(g.adj[c])
            b = ne[self.rng.randrange(len(ne))]
            d = nd[self.rng.randrange(len(nd))]
            swap = self._finish(a, b, c, d)
            if swap is not None:
                return swap
        return None

    # ---------------- 对外接口 ----------------

    def sample(self) -> Optional[Swap]:
        self._refresh()
        if self.strategy == "uniform":
            return self._uniform()
        return self._degree_targeted()

    def sample_many(self, count: int) -> List[Swap]:
        out: List[Swap] = []
        seen = set()
        guard = 0
        while len(out) < count and guard < count * 20:
            guard += 1
            s = self.sample()
            if s is None:
                break
            key = tuple(sorted(s.removed)) + tuple(sorted(s.added))
            if key in seen:
                continue
            seen.add(key)
            out.append(s)
        return out

    def apply(self, swap: Swap) -> None:
        apply_inplace(self.g, swap)
        self._dirty = True

    def undo(self, swap: Swap) -> None:
        undo_inplace(self.g, swap)
        self._dirty = True