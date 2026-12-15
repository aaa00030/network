# 网络拓扑鲁棒性优化工作台

本目录是网络拓扑鲁棒性优化工作台的独立工程包，包含 Web 服务、页面资源、核心图计算模块、运行所需模型权重与核心正确性测试。研究实验脚本、实验数据和论文探索文档不包含在内。

工作台对连通无向简单图执行保度双边交换：每次删除两条边并加入两条边，保持每个节点的度数以及整图连通性。每个进入真实评估的候选都会重新计算动态最高度节点失效顺序（HDA），以各阶段最大连通分量规模计算鲁棒性 R。单步搜索只接受正收益修改；遗传搜索和 Q 学习返回所见最佳轨迹前缀。

## 目录

```
index.html             GitHub Pages 静态页面（浏览器内计算，无需 Python 服务）
workbench/             Web 服务、页面资源、优化算法与候选生成辅助模块
  server.py            HTTP 服务与 API 分发
  optimizers.py       抽样贪心、Smart Rewiring、度数同配、随机森林、线性预测、遗传搜索、Q 学习
  model_search.py     图 Transformer 初筛与“图 Transformer + 大模型复选”
  candidate_generation.py  候选换边生成、失效快照与结构评分
  static/             页面、样式与前端脚本
  samples/            WS/BA/ER 示例网络
topology_robustness/   图结构、攻击顺序、鲁棒性 R、换边合法性、模型客户端、图 Transformer
results/               工作台运行所需的图 Transformer 权重
tests/                 核心正确性测试
docs/                  工作台优化算法说明
```

## GitHub Pages 静态页面

仓库根目录的 `index.html` 是独立的浏览器端版本，不依赖 Python 服务，随仓库部署到 GitHub Pages 后可直接打开。它把导入、HDA 失效顺序、鲁棒性 R、保度换边合法性以及抽样贪心、Smart Rewiring、度数同配、在线线性收益预测、表格 Q 学习、遗传搜索放在页面内计算，示例网络也内嵌在页面中。

静态版不包含随机森林、图 Transformer、大模型解析与解读；这些功能仍由本地 Python 服务提供。页面上的优化结果与本地服务使用同一组算法定义，但静态版使用页面内的伪随机数发生器，数值与 Python 服务不保证逐次一致。根目录页面与 `workbench/static/` 下的原页面互不引用，仍按上面的命令启动本地服务时原页面不受影响。

## 运行

需要 Python 3.9 及以上标准库环境：

```text
python -m unittest discover -s tests
python -m workbench.server --port 8766
```

在浏览器访问 http://127.0.0.1:8766/ 。`server.py` 默认端口为 8765，示例命令使用 8766。

随机森林、遗传搜索、图 Transformer 模式需要安装依赖：

```text
python -m pip install -r workbench/requirements.txt
```

图 Transformer 模式还需要 PyTorch、NumPy 与权重文件 `results/multi_attack_graph_transformer.pt`；现有权重使用 PyTorch 2.8.0 CPU 版验证。

## 页面功能

- 载入 WS/BA/ER 示例网络，或上传 UTF-8 边表、0/1 邻接矩阵，最多 250 个节点。
- 核对换边预算与优化算法后执行优化；运行记录保存在当前页面内，可导出优化边表或 JSON 记录。
- 比较图使用相同节点位置；滑块和曲线支持逐步回放。导出边表保留节点名和孤立节点声明。
- 设置服务进程的 `QWEN_API_KEY` 后可调用大模型解析需求和解读结果，`WORKBENCH_MODEL` 可指定模型名；未配置时使用本地解析、手动设置和运行摘要。

## 优化算法

| 方法 | 来源和实现 |
|---|---|
| 抽样贪心 | [Schneider 等](https://doi.org/10.1073/pnas.1009440108)的保度换边与改善接受思路，每轮至多抽 32 个。 |
| Smart Rewiring | 按 [Louzada 等的论文](https://doi.org/10.1093/comnet/cnt010)适配候选构造，本地检查连通性。 |
| 度数同配启发式 | 本地规则按端点度数相似性变化预选至多 8 个候选。 |
| 遗传搜索 | 用 [DEAP](https://github.com/DEAP/deap) 的 selBest 精英选择，结合交叉、变异与真实收益评估滚动搜索。 |
| 在线线性收益预测 / 随机森林收益预测 | 用当前图的候选特征和实测 ΔR 在线训练；随机森林调用 [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)。 |
| 表格 Q 学习 | 在输入图上探索 12 条轨迹，在三种提案规则间学习选择，奖励为 ΔR。 |
| 图 Transformer 初筛 / 大模型复选 | 用已有权重对每轮至多 64 个合法候选排序；初筛模式实测前 4 个，组合模式由大模型从前 16 个中复选 4 个。 |

方法原理、来源与比较口径见 [工作台优化算法说明](docs/workbench_optimizer_foundations.md)。

## 测试

```text
python -m unittest discover -s tests -v
```

测试覆盖鲁棒性计算与 BFS 对齐、攻击顺序为排列、换边保持度数与连通性、换边无重复边或自环，以及大模型客户端对标准与网关包装响应的解析。
