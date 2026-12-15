"""网络拓扑鲁棒性优化的基础组件。

模块划分：
    graphs       图结构表示与合成网络生成
    attacks      节点移除顺序（攻击）
    robustness   Schneider 鲁棒性指标 R 的计算
    edits        保持度序列的换边动作及其合法性检查
    search       在固定评估预算下的候选选择与局部搜索
"""

from .graphs import Graph, erdos_renyi, barabasi_albert, watts_strogatz
from .attacks import attack_order
from .robustness import robustness_r
from .edits import SwapGenerator

__all__ = [
    "Graph",
    "erdos_renyi",
    "barabasi_albert",
    "watts_strogatz",
    "attack_order",
    "robustness_r",
    "SwapGenerator",
]