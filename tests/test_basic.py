"""基础正确性检查。

运行： python -m unittest discover -s tests -v

检查内容：
1. 逆序并查集算出的 R 与显式 BFS 逐步删除算出的 R 完全一致
2. 攻击序列是 0..n-1 的排列
3. 双边交换保持所有节点度不变、边数不变、图仍连通
4. 拓扑相同而编号不同的图，在 hda 攻击下 R 基本不变
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topology_robustness.attacks import attack_order
from topology_robustness.edits import SwapGenerator, apply_inplace, undo_inplace
from topology_robustness.graphs import barabasi_albert, erdos_renyi, reindex, watts_strogatz
from topology_robustness.robustness import robustness_curve, robustness_r, robustness_r_from_curve


class TestRobustness(unittest.TestCase):
    def test_union_find_matches_bfs(self):
        graphs = [
            erdos_renyi(30, 4.0, seed=1),
            barabasi_albert(30, 2, seed=2),
            watts_strogatz(30, 4, 0.2, seed=3),
        ]
        for g in graphs:
            for mode in ("hda", "malicious", "random"):
                order = attack_order(g, mode, seed=7)
                fast = robustness_r(g, order)
                slow = robustness_r_from_curve(robustness_curve(g, order))
                self.assertAlmostEqual(fast, slow, places=12, msg=f"{g.name} {mode}")

    def test_order_is_permutation(self):
        g = barabasi_albert(40, 3, seed=5)
        for mode in ("hda", "malicious", "random"):
            order = attack_order(g, mode, seed=0)
            self.assertEqual(sorted(order), list(range(g.n)))

    def test_reindex_keeps_hda_robustness(self):
        # hda 在度数并列时按节点编号打破并列，重编号会改变并列顺序，
        # 因此 R 只有近似不变（差异来自并列节点谁先被移除）。
        g = barabasi_albert(60, 3, seed=6)
        g2 = reindex(g, seed=11)
        r1 = robustness_r(g, attack_order(g, "hda"))
        r2 = robustness_r(g2, attack_order(g2, "hda"))
        self.assertLess(abs(r1 - r2) / max(r1, 1e-12), 0.05)


class TestSwap(unittest.TestCase):
    def test_degrees_preserved_and_connected(self):
        cases = [
            (erdos_renyi(40, 4.5, seed=8), "uniform"),
            (barabasi_albert(40, 3, seed=9), "uniform"),
        ]
        for g, strategy in cases:
            degs = g.degrees()
            m = g.edge_count()
            gen = SwapGenerator(g, strategy, seed=3)
            for _ in range(5):
                swap = gen.sample()
                self.assertIsNotNone(swap, msg=f"{g.name} {strategy}")
                apply_inplace(g, swap)
                self.assertEqual(g.degrees(), degs, msg=g.name)
                self.assertEqual(g.edge_count(), m, msg=g.name)
                self.assertTrue(g.is_connected(), msg=g.name)
                undo_inplace(g, swap)

    def test_no_duplicate_or_self_loops(self):
        g = erdos_renyi(50, 4.0, seed=12)
        gen = SwapGenerator(g, "uniform", seed=4)
        for _ in range(20):
            swap = gen.sample()
            if swap is None:
                continue
            for u, v in swap.added:
                self.assertNotEqual(u, v)
                self.assertFalse(g.has_edge(u, v))

if __name__ == "__main__":
    unittest.main()