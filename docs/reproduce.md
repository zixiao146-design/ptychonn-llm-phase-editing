# 报告页码、表图和可执行入口

命令从仓库根目录运行。表格只需 Python 标准库。模型与作图使用首页的 Python 3.11 虚拟环境。下表用 `PY` 指代该环境的解释器，先在终端运行 `PY=.venv/bin/python`。Apple Silicon 可显式传 `--device mps`；CPU 可运行相同前向，硬件浮点差异按原容差检查。

| 报告位置 | 产生这项证据的实现 | 配置与输入 | 运行及输出 |
|---|---|---|---|
| 第 1 页图 1，第 2 页基座 | [网络](../src/model.py)、[训练](../scripts/train_base_r1.py)、[空间分区和预处理](../scripts/prepare_data.py) | [基座配置](../configs/base_repaired_r1.yaml)、[封存权重与干净测试帧](../assets/formal)；图位 (122,122) | `$PY -I reproduce/figures.py` → `output/figures/figure1.png` |
| 第 2 页提案，第 3 页表 1 | [数值写入](../src/edit_space.py)、[候选生成](../src/formal.py)、[选模和封存](../scripts/run_formal.py)、[测试](../scripts/evaluate_formal_test.py) | [正式配置](../configs/editing_formal_v1.yaml)、[逐次原值](../evidence/formal/final_test_raw.csv)、[选中张量与系数](../evidence/formal/selected.json) | `python3 -I reproduce/tables.py --table 1` → 2 种条件的均值、差异核对；`$PY -I reproduce/forward.py --study formal --device cpu` → 全部模型的重新前向 |
| 第 3 页图 2 | [配对图脚本](../reproduce/figures.py) | 同一模型与测试区的逐次 J；冻结值只算一次 | `$PY -I reproduce/figures.py` → `output/figures/figure2.png`；[报告原图](../evidence/figures/figure2.png) |
| 第 4 页表 2、3 | [原归并函数](../experiments/lfp/original/table_reduction.py)、[剖面与界面](../src/lfp/structure.py)、[衍射正演](../src/lfp/propagation.py)、[离线复算](../reproduce/tables.py) | [v10 方案](../configs/journal_optical_v10/design.json)、[逐轨迹查询得分](../evidence/lfp/query_trajectories.csv)、[原汇总](../evidence/lfp/query_summary.csv)、[原配对差](../evidence/lfp/memory_pairs.csv) | `python3 -I reproduce/tables.py --table 23` → 两套基座的三项指标与三对 M2−M0；`$PY -I reproduce/forward.py --study lfp --device cpu` → 由封存状态重算 |
| 第 5 页图 3a、3b | [封存模型前向](../reproduce/figures.py)、[剖面定义](../src/lfp/structure.py)、[作图](../reproduce/lfp_case.py) | [登记帧 2559 与基座一选中权重](../assets/lfp)、[两条剖面的 204 个归档值](../evidence/lfp/frame2559_profiles.csv)。M0、M2 取首条轨迹 | `$PY -I reproduce/figures.py` → `output/figures/figure3.png`、`figure3b.pdf`。从完整相位图重新取点，与归档逐点核对并打印最大偏差 |
| 第 6 页图 4 | [同探针正演](../src/lfp/propagation.py)、[重绘入口](../reproduce/figures.py) | [同一帧的实测强度、探针、两基座 Adam 权重](../assets/lfp) | 同一命令生成 `output/figures/figure4.pdf`；[原实验衍射图](../evidence/figures/figure4.png) |
| 仓库独立扫描示例 | [测量读取](../examples/scan/input_contract.py)、[重建入口](../examples/scan/replay.py) | [固定 12＋12 求解器](../examples/scan/solver.json)、[示例](../examples/scan/example) | [演示命令](../examples/scan/README.md) → 复场、预测衍射、逐帧残差与 HTML |

重绘使用封存数值，图 1、3 的相位色限固定为 [−π,π] rad，图 4 的有符号残差取预测减观测，各行共用色限。原版构图可直接查看留档 PNG。表 1 的 MAE 为全图原生相位的绝对圆周误差，复场相对 L2 在全部像素累积后求比；没有掩膜、相位拟合或逐图缩放。LFP 衍射 TV 使用实测单模复探针，按帧归一化到总强度 1，再求半个 L1 距离。

图 3b 使用图 3a 参考图的白线和黄线，各取 17 个原像素。每条曲线以偏移 −7、−6、−5 的相位圆周均值为原点。右侧三个锚点的偏移为 +5、+6、+7。两幅图共享纵轴。公开数值是原实验 `fixed_profiles.csv` 中基座一、固定帧 2559 的对应记录。相同脚本在具有中文字体的环境使用中文标签，其他环境使用英文标签。

## 第一层：从原值重算

```sh
python3 -I reproduce/tables.py --table 1
python3 -I reproduce/tables.py --table 23
python3 -I reproduce/tables.py --json
python3 -I reproduce/check_files.py
```

第一张表读 20 条模型×输入条件记录。每个适应方法以三次重复为单位，冻结只实算一次。第二、三张表读取每个基座 × 控制轨迹的查询分数，先逐轨迹配对 M2−M0，再求均值。两处都是先重算，与报告所引用的汇总作独立核对，表格核对容差为 1e−12。

## 第二层：从权重计算

```sh
.venv/bin/python -I reproduce/forward.py --study proposal --device cpu
.venv/bin/python -I reproduce/forward.py --study all --device mps
.venv/bin/python -I reproduce/candidates.py --run all --device mps
.venv/bin/python -I reproduce/action.py --base B_new1 --device mps
.venv/bin/python -I reproduce/figures.py
```

- 八维实验重载 `assets/formal/base.pth`，校验 SHA-256，将每组系数写入真实目标张量并核对封存摘要。缓存输入统一乘回 14135.9765625 一次，振幅乘回 0.17559166699647905。每个条件有同一扫描的 1,521 个测试位置；十个模型前向的振幅逐元素相同。
- `candidates.py` 用原顺序、固定泊松输入重放 180 个候选，逐个对比 fit 反馈、189 条独立选模评分（含每组冻结回退）与九个胜出的目标权重摘要。历史选模使用的分组响应缓存与完整卷积可能有浮点尾差，误差上限为 1e−6。真实例子中 R1 第 18 次 fit J = 0.22866197，下一次降至 0.22822523；第 19 次选模 J = 0.27794777，权重改变量 L2 = 0.10623197。[八个数、前次反馈、实际改变量与封存记录](../evidence/formal/r1_proposal_19.json)
- LFP 两套基座来自 TestPattern2，初始化种子为 731101 和 731102。每条所选轨迹用基座加完整的相位解码器张量无损重组，逐张量核对整网摘要。128 个查询位置用原 LSQML 相位、冻结振幅与发布探针重算剖面、对比、漏检数及衍射 TV。支持区均值图只用 F1/F2 的复相量平均。[两基座训练实现](../experiments/lfp/original/train_bases.py) · [状态索引](../assets/lfp/inference.json)
- `action.py` 从一个真实基座和六个支持条件开始，复算固定规则第一回合的五次 Adam 更新，仅开放相位分支 480,321 个参数，再与原动作各区剖面、对比误差对照。历史固定规则和 M0/M2 共用数值工具，完整的更新、探针、回退、选模源码和实际动作记录可逐条阅读。[实际历史控制器](../experiments/lfp/original/controller.py) · [原优化目标与选模](../experiments/lfp/original/experiment.py) · [检索经验卡](../experiments/lfp/original/memory.py) · [逐回合数值](../evidence/lfp/actions.csv)

## 第三层：开始一轮新的 LLM 搜索

历史 LLM 每次重复各开独立会话，全程只见该次的 fit 基线、自己历次的数值提案与反馈。重新征集产生新轨迹，可能导致不同的系数和成绩，调用费用取决于所用服务。本库常规复算完全离线。只看新提案的真实 fit 反馈可直接执行下式，最后八个数可替换为提案者的输出。

```sh
.venv/bin/python -I reproduce/candidates.py --run R1 --gains 0.925 1.11 0.8 0.8 1.16 1.2 1.16 0.925
```

完整八维正式流程的入口如下。另开新克隆，在 MPS 机器上按[原数据获取步骤](sources.md)生成全量缓存。可选地用 `.venv/bin/python scripts/train_base_r1.py --config configs/base_repaired_r1.yaml` 在另一份克隆重新训练基座。正式搜索使用仓库提供的原封存基座。

```sh
PY=.venv/bin/python
$PY -I reproduce/bootstrap_formal.py
$PY scripts/run_formal.py --stage init
$PY scripts/prepare_formal_references.py
for r in R1 R2 R3; do $PY scripts/run_formal.py --stage prepare --run "$r"; done
$PY scripts/run_formal.py --stage prompt --run R1 --round 1
```

原提示模板见 `scripts/run_editing_pilot.py` 的 `LLM_INSTRUCTIONS`。只将当次 prompt 的正文交给无工具的独立提案者；将其原始 JSON 回复保存为 `runs/editing_formal_v1/R1/llm/response_01.txt`，运行 `$PY scripts/run_formal.py --stage llm --run R1 --round 1`。按同一方式完成每次重复的 20 个回合，替换 run 与轮号（回复文件采用两位轮号）。非法和重复提案消耗预算。全部 LLM 轨迹完成后按原顺序运行数值对照、封存及测试。

```sh
for r in R1 R2 R3; do $PY scripts/run_formal.py --stage random --run "$r"; $PY scripts/run_formal.py --stage adam --run "$r"; done
for r in R1 R2 R3; do $PY scripts/run_formal.py --stage select --run "$r"; $PY scripts/run_formal.py --stage reload --run "$r"; done
$PY scripts/run_formal.py --stage seal
$PY scripts/evaluate_formal_test.py
```

v10 的 `experiments/lfp/original/` 保存产生报告的原研究代码，其中完整编排引用历史缓存、经验库、请求回执及多轮实验布局。公共仓库提供脱敏的逐动作和逐轨迹数据、实际基座、选中权重及可执行的数值更新、前向评分入口。新的在线 M0/M2 调度须由研究者另接提案服务并构建自己的经验库。两项历史实验已经使用过的查询区不再充当新方法的独立盲测。
