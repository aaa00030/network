"""候选换边生成与结构评分辅助模块。

工作台与图 Transformer 搜索共用的候选构造工具：随机保度换边提议、失效快照、
度数相似性评分、失效分裂评分以及合法候选批生成。
"""

import random

from topology_robustness.attacks import hda_order
from topology_robustness.edits import Swap, is_legal


def swap_key(swap):
    """返回换边的规范化键，用于候选去重。"""
    return tuple(tuple(sorted(tuple(sorted(e)) for e in edges))
                 for edges in (swap.removed, swap.added))


def random_proposal(edges, rng):
    """从当前边表中随机抽取两条边，构造一个保度双边交换提议。"""
    (a, b), (c, d) = rng.sample(edges, 2)
    if rng.randrange(2):
        c, d = d, c
    return Swap(((a, b), (c, d)), ((a, c), (b, d)))


def failure_snapshots(g, limit=3):
    """记录动态最高度失效过程中最大连通分量下降最明显的最多 limit 个快照。"""
    alive = set(range(g.n))
    previous = g.n
    snapshots = []
    for step, node in enumerate(hda_order(g), 1):
        alive.remove(node)
        remaining = alive.copy()
        labels = [-1] * g.n
        sizes = []
        while remaining:
            root = remaining.pop()
            stack = [root]
            size = 0
            while stack:
                u = stack.pop()
                labels[u] = len(sizes)
                size += 1
                neighbors = g.adj[u] & remaining
                remaining.difference_update(neighbors)
                stack.extend(neighbors)
            sizes.append(size)
        largest = max(sizes, default=0)
        drop = previous - largest
        previous = largest
        if drop > 1 and len(sizes) > 1:
            snapshots.append((drop, step, labels, sizes))
    snapshots.sort(key=lambda entry: (-entry[0], entry[1]))
    return snapshots[:limit]


def degree_similarity_score(degrees, swap):
    """新边与旧边的端点度数相似性平均差值。"""
    def similarity(edges):
        return sum(min(degrees[u], degrees[v]) / max(degrees[u], degrees[v]) for u, v in edges)

    return similarity(swap.added) - similarity(swap.removed)


def failure_split_score(snapshots, swap):
    """按失效快照中的分量规模估计新增边可连接的分量。"""
    total = 0
    for drop, _, labels, sizes in snapshots:
        joined = set()
        for u, v in swap.added:
            a, b = labels[u], labels[v]
            if a >= 0 and b >= 0 and a != b:
                joined.add(tuple(sorted((a, b))))
        total += drop * sum(min(sizes[a], sizes[b]) for a, b in joined)
    return total


def candidate_batch(g, method, rng, count, proposal_limit, excluded):
    """生成一批不重复、通过合法性检查的候选换边。

    method: 'legal_random' | 'degree_similarity' | 'failure_split'
    返回 (合法候选列表, 提议次数, 合法性检查次数)。
    """
    edges = sorted(g.edge_list())
    seen = set(excluded)
    proposals = []
    draws = 0
    checks = 0
    if method == 'degree_similarity':
        degrees = g.degrees()
        priority = lambda swap: degree_similarity_score(degrees, swap)
    elif method == 'failure_split':
        snapshots = failure_snapshots(g)
        priority = lambda swap: failure_split_score(snapshots, swap)
    else:
        priority = None
    selected = []
    for _ in range(proposal_limit):
        draws += 1
        swap = random_proposal(edges, rng)
        key = swap_key(swap)
        if key in seen:
            continue
        seen.add(key)
        if priority is not None:
            proposals.append((priority(swap), swap))
        else:
            checks += 1
            if is_legal(g, swap):
                selected.append(swap)
                if len(selected) == count:
                    break
    if priority is not None:
        proposals.sort(key=lambda entry: entry[0], reverse=True)
        for _, swap in proposals:
            checks += 1
            if is_legal(g, swap):
                selected.append(swap)
                if len(selected) == count:
                    break
    return selected, draws, checks
