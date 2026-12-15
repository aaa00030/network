"""图结构表示与合成网络生成。

只依赖标准库。无向简单图用邻接集合表示：adj[v] 是节点 v 的邻居集合。
节点编号固定为 0..n-1，报告与日志中一律使用同一套编号。

生成函数都接受 seed，可复现。若生成结果不连通，取最大连通分量并重新编号，
返回的图名里记录实际节点数，避免后续攻击和鲁棒性定义在断图上产生歧义。
"""

from __future__ import annotations

import random
from typing import Iterable, List, Sequence, Tuple

Edge = Tuple[int, int]


def canonical_edge(u: int, v: int) -> Edge:
    """把一条边规范成 (小号, 大号)。"""
    return (u, v) if u < v else (v, u)


class Graph:
    """无向简单图，节点编号 0..n-1。"""

    __slots__ = ("n", "adj", "name")

    def __init__(self, n: int, name: str = "") -> None:
        self.n = n
        self.adj = [set() for _ in range(n)]
        self.name = name

    # ---------------- 基本操作 ----------------

    def has_edge(self, u: int, v: int) -> bool:
        return v in self.adj[u]

    def add_edge(self, u: int, v: int) -> None:
        if u == v:
            raise ValueError("self loop")
        if v in self.adj[u]:
            raise ValueError("edge already exists")
        self.adj[u].add(v)
        self.adj[v].add(u)

    def remove_edge(self, u: int, v: int) -> None:
        self.adj[u].remove(v)
        self.adj[v].remove(u)

    def degree(self, v: int) -> int:
        return len(self.adj[v])

    def degrees(self) -> List[int]:
        return [len(a) for a in self.adj]

    def edge_list(self) -> List[Edge]:
        return [(v, u) for v in range(self.n) for u in self.adj[v] if v < u]

    def edge_count(self) -> int:
        return sum(len(a) for a in self.adj) // 2

    def mean_degree(self) -> float:
        return (2.0 * self.edge_count() / self.n) if self.n else 0.0

    def copy(self) -> "Graph":
        g = Graph(self.n, self.name)
        g.adj = [set(a) for a in self.adj]
        return g

    # ---------------- 连通性 ----------------

    def is_connected(self) -> bool:
        return self.n > 0 and self.largest_component_size() == self.n

    def components(self) -> List[List[int]]:
        seen = [False] * self.n
        out = []
        for s in range(self.n):
            if seen[s]:
                continue
            seen[s] = True
            stack = [s]
            comp = [s]
            while stack:
                v = stack.pop()
                for u in self.adj[v]:
                    if not seen[u]:
                        seen[u] = True
                        comp.append(u)
                        stack.append(u)
            out.append(comp)
        return out

    def largest_component_size(self) -> int:
        if self.n == 0:
            return 0
        best = 0
        comps = self.components()
        for c in comps:
            if len(c) > best:
                best = len(c)
        return best

    def __repr__(self) -> str:  # pragma: no cover - 仅调试
        return f"Graph(n={self.n}, m={self.edge_count()}, name={self.name!r})"


def from_edgelist(n: int, edges: Iterable[Edge], name: str = "") -> Graph:
    g = Graph(n, name)
    for u, v in edges:
        g.add_edge(u, v)
    return g


def _keep_largest_component(g: Graph, name: str) -> Graph:
    """取最大连通分量并重新编号。生成图不连通时使用。"""
    comps = g.components()
    comps.sort(key=len, reverse=True)
    biggest = comps[0]
    index = {v: i for i, v in enumerate(biggest)}
    out = Graph(len(biggest), name)
    for v in biggest:
        for u in g.adj[v]:
            if u in index and index[v] < index[u]:
                out.add_edge(index[v], index[u])
    return out


def reindex(g: Graph, seed: int = 0) -> Graph:
    """随机重编号：拓扑完全相同，只有节点标签顺序不同。用于检验表示不变性。"""
    perm = list(range(g.n))
    random.Random(seed).shuffle(perm)
    out = Graph(g.n, g.name + "|reindexed")
    for u, v in g.edge_list():
        out.add_edge(perm[u], perm[v])
    return out


def degree_sequence_text(g: Graph, limit: int = 0) -> str:
    degs = sorted(g.degrees(), reverse=True)
    if limit and len(degs) > limit:
        degs = degs[:limit]
    return " ".join(str(d) for d in degs)


def edgelist_text(g: Graph, max_edges: int = 0) -> str:
    edges = sorted(g.edge_list())
    if max_edges and len(edges) > max_edges:
        edges = edges[:max_edges]
    return "\n".join(f"{u} {v}" for u, v in edges)


# ------------------------------------------------------------------ 生成器


def erdos_renyi(n: int, mean_degree: float = 6.0, seed: int = 0) -> Graph:
    """Erdos-Renyi 随机图 G(n, m)，m 由平均度决定。"""
    rng = random.Random(seed)
    m = int(round(n * mean_degree / 2.0))
    m = min(m, n * (n - 1) // 2)
    g = Graph(n, f"erdos_renyi(n={n},k={mean_degree:g},seed={seed})")
    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    rng.shuffle(pairs)
    for u, v in pairs[:m]:
        g.add_edge(u, v)
    if not g.is_connected():
        g = _keep_largest_component(g, f"erdos_renyi(n={n},k={mean_degree:g},seed={seed},giant)")
    return g


def barabasi_albert(n: int, m_attach: int = 3, seed: int = 0) -> Graph:
    """Barabasi-Albert 无标度网络：每次新增一个节点，按度偏好连 m_attach 条边。"""
    rng = random.Random(seed)
    if m_attach < 1 or m_attach >= n:
        raise ValueError("need 1 <= m_attach < n")
    g = Graph(n, f"barabasi_albert(n={n},m={m_attach},seed={seed})")
    m0 = m_attach + 1
    for u in range(m0):
        for v in range(u + 1, m0):
            g.add_edge(u, v)
    repeated = []  # 每个节点按度数重复出现，用于偏好抽样
    for v in range(m0):
        repeated.extend([v] * g.degree(v))
    for v in range(m0, n):
        chosen = set()
        while len(chosen) < m_attach:
            chosen.add(rng.choice(repeated))
        for u in chosen:
            g.add_edge(v, u)
            repeated.append(u)
            repeated.append(v)
            repeated.extend([u] * (g.degree(u) - 1))
    return g


def watts_strogatz(n: int, k: int = 4, p: float = 0.1, seed: int = 0) -> Graph:
    """Watts-Strogatz 小世界网络：环形规则图，每条边以概率 p 重连。"""
    rng = random.Random(seed)
    if k % 2 or k < 2:
        raise ValueError("k must be even and >= 2")
    g = Graph(n, f"watts_strogatz(n={n},k={k},p={p:g},seed={seed})")
    half = k // 2
    for v in range(n):
        for d in range(1, half + 1):
            u = (v + d) % n
            if u != v and not g.has_edge(v, u):
                g.add_edge(v, u)
    for v in range(n):
        for d in range(1, half + 1):
            u = (v + d) % n
            if not g.has_edge(v, u):
                continue
            if rng.random() < p:
                for _ in range(20):
                    w = rng.randrange(n)
                    if w != v and not g.has_edge(v, w):
                        g.remove_edge(v, u)
                        g.add_edge(v, w)
                        break
    if not g.is_connected():
        g = _keep_largest_component(g, f"watts_strogatz(n={n},k={k},p={p:g},seed={seed},giant)")
    return g


FAMILIES = {
    "erdos_renyi": erdos_renyi,
    "barabasi_albert": barabasi_albert,
    "watts_strogatz": watts_strogatz,
}


def make_graph(family: str, n: int, seed: int = 0) -> Graph:
    """按族名生成图，统一入口，保证实验配置可完整记录。"""
    if family in FAMILIES:
        return FAMILIES[family](n, seed=seed)
    raise KeyError(family)