# 基于大语言模型权重编辑的 PtychoNN 相位重建

**先复核报告表 1–3**。在终端运行以下三行。复算只用 Python 3 标准库，读取已封存的逐次成绩与逐轨迹记录，比较归档汇总并报告偏差。无需账户、API 密钥或 GPU。

```sh
git clone https://github.com/zixiao146-design/ptychonn-llm-phase-editing.git
cd ptychonn-llm-phase-editing
python3 -I reproduce/tables.py
```

[匿名克隆实测数值、设备与偏差](docs/verification.md) · [报告表图与复核命令](docs/reproduce.md)

衍射探测器记录强度，重建需要推断相位。本项目研究，大语言模型能否通过改写网络的一小部分权重改善相位重建，以及平均误差的下降能否反映样品界面的恢复。两条实验使用不同形式的模型参与。

| 课程实验 | LLM 做什么 | 本地数值程序做什么 | 入口 |
|---|---|---|---|
| 八维直接权重编辑 | 给出八个增益，从自己的适应区反馈提出下一个向量 | 把每个增益乘到固定基座的一组权重上，独立选模、封存并测试 | [写入实现](src/edit_space.py) · [历史正式流程](src/formal.py) · [真实第 19 次提案](evidence/formal/r1_proposal_19.json) |
| 磷酸铁锂（LFP）实测验证 | M0 据支持区反馈选择动作，M2 另读跨轨迹经验卡 | 数值工具执行更新、探针或回退，计算剖面、界面和衍射误差 | [动作与固定规则](experiments/lfp/original/controller.py) · [真实动作记录](evidence/lfp/actions.csv) · [支持区更新复验](reproduce/action.py) |

## 八个数怎样改变网络

模型沿用 PtychoNN 共享编码器和振幅、相位两个解码器。基座由本项目重新训练。相位末层的 64 个输入通道按连续 8 个一组，八个增益各乘 72 个核元素，合计 576 个。每次都从同一个基座构造权重，偏置冻结。项目还实现了空间隔离、附加泊松噪声、随机和梯度对照、候选留档及重载核验。[模型](src/model.py) · [正式配置](configs/editing_formal_v1.yaml) · [上游与数据出处](docs/sources.md)

```mermaid
flowchart LR
    B["固定基座和空间划分"] --> P["LLM 提八个数 / 随机采样 / Adam 更新"]
    P --> W["从基座写入相位末层"]
    W --> F["适应区 256 帧反馈"]
    F -->|"仅本方法的历史"| P
    W -->|"三次重复候选全部生成"| S["另一区域 256 帧，取附噪 J 最低者"]
    S --> L["封存并重载选中权重"]
    L --> T["固定测试区 1,521 帧，干净与附噪分别评分"]
```

**封存后的附噪测试**。同一扫描、同一基座，三次配对适应共享测试帧。计数尺度上加入 Poisson(0.01 × 强度) / 0.01 的模拟扰动，缺少实测剂量标定。相位周期目标 J、复场相对 L2 均无量纲，圆周 MAE 单位 rad，三项越低越好。

| 方法 | 适应重复 | 测试 J | 圆周 MAE（rad） | 复场相对 L2 |
|---|---:|---:|---:|---:|
| 冻结基座 | 共享，实算 1 次 | 0.294639 | 0.658968 | 0.757896 |
| 均匀随机 | 3 | 0.276621 | 0.632994 | 0.736642 |
| 同空间 Adam | 3 | 0.261197 | 0.601784 | 0.715221 |
| LLM 直接提案 | 3 | 0.260449 | 0.599203 | 0.713927 |

LLM 在三次重复中都改善了冻结和随机的附噪 J。相对 Adam 的平均差为 −0.000748，三次中两次较低。每种方法留下 20 个候选，Adam 还为每次适应执行 100 次全批量梯度更新。跨样品优势仍待验证。[逐次原值](evidence/formal/final_test_raw.csv) · [干净与附噪完整汇总](evidence/formal/final_test_summary.csv)

## 实测反例：剖面误差下降，界面依然漏检

在 ALS COSMIC 的一份 LFP 实测采集上，基座一开放相位分支后，Adam 将查询区平均剖面误差由 0.1945 降至 0.0978 rad。固定帧 2559 中，界面阶跃从参考的 −0.4774 rad 被压低到 −0.1578 rad，另一处局部对比由参考的 −0.1708 rad 变成 +0.0447 rad。128 帧中有 91 处参考界面可定位，两个基座的 Adam 均漏检 91 处。查询区在先前研究中已经使用。M2 相对 M0 的平均剖面误差在两个基座上分别改变 −0.00144 和 +0.04562 rad。[固定帧相位图](evidence/figures/figure3.png) · [两条逐像素剖面](evidence/figures/figure3b.png) · [衍射正演图](evidence/figures/figure4.png) · [经验卡配对原值](evidence/lfp/memory_pairs.csv)

## 从记录到一次真实前向

数值环境采用 Python 3.11，历史计算使用 PyTorch 2.13.0、MPS、FP32。以下 CPU 命令读取本仓库的基础权重，在真实 R1 适应集上写入第 19 次提案，执行前向并核对评分和张量哈希。

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -I reproduce/forward.py --study proposal --device cpu
```

成功时应看到 576 个权重改变、fit J 约 0.22822523。完整复核可逐一检查两个实验的所有报告模型。重新征集 LLM 提案需要独立的新会话，旧回复的数值重放已有离线入口。[报告页码、表图与命令索引](docs/reproduce.md)

## 项目范围与后续目标

这是一个单人光学工程课程项目。作者负责研究设计、数据与对照选择、实验审阅和证据解释；开发与复核使用 Codex 辅助编写、运行和检查代码。历史实验中的 LLM 提案和动作另有逐轮数值记录。基础网络和公开测量由原作者贡献，目录中的来源索引保留了对应文件与版本。[来源和使用条件](docs/sources.md) · [源码对应与哈希](docs/source_index.json)

长期目标是用 LLM 帮助发现可迁移的衍射重建方法，在新样品上线时仅依靠测量。仓库另附一个从强度、复探针和扫描位置重建复场的离线工具。固定 12＋12 扫描方案的模拟收益归于数值求解器，30 nm 线宽仍待实测。[独立扫描示例](examples/scan/README.md) · [已完成的证据与下一项可检验实验](docs/roadmap.md)
