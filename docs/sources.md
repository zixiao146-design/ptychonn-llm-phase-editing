# 作者、数据和使用条件

| 材料 | 公开来源和版本 | 本仓库的处理 |
|---|---|---|
| PtychoNN 双解码器和原始数据处理思路 | M. J. Cherukara 等，*AI-enabled high-resolution scanning coherent diffraction imaging*，Applied Physics Letters 117, 044103。模型以 `PyTorch/CNN_encoder_decoder/train_noplotting.py` 为准 | 保留 1,247,074 参数结构和上游署名。拆成可安全导入的模型，独立实现训练循环、周期损失、按样本累计、空间划分与尺度修复。[论文](https://doi.org/10.1063/5.0013065) · [固定源码 cd8c445](https://github.com/mcherukara/PtychoNN/blob/cd8c4459861872a6b069f8c36ebc87d5d4484ddc/PyTorch/CNN_encoder_decoder/train_noplotting.py) · [原许可证全文](../THIRD_PARTY_LICENSE.txt) |
| 八维实验的强度与 ePIE 参考 | Mathew Cherukara 发布的 PtychoNN_data，版本 `4b097d92e32e9549e1f2c6a079db0cdd292de805`。数据卡的 license_link 指向 PtychoNN 的原许可证 | 公开原强度和复参考的固定空间子集、预处理结果、模拟泊松输入与样本 ID，使用无损 NPZ 压缩。网络权重由本项目独立训练和封存。[固定数据版本](https://huggingface.co/datasets/mcherukara/PtychoNN_data/tree/4b097d92e32e9549e1f2c6a079db0cdd292de805) · [数据卡](https://huggingface.co/datasets/mcherukara/PtychoNN_data/blob/4b097d92e32e9549e1f2c6a079db0cdd292de805/README.md) |
| LFP、TestPattern2 测量、复探针和迭代参考 | Albert Vong 等，Zenodo 记录 16968020，CC BY 4.0；论文见 *npj Computational Materials*。LFP 源成员为 `data/LFP/supervised_pinn_micro_lfp.npz` | 引用固定支持区与查询区帧；抽取 ID、强度、复参考、探针，按登记的扰动及训练尺度保存部分支持区输入。施加到参考剖面和衍射强度上的评分为本项目工作。这些派生数据继续按 CC BY 4.0 提供。[作者数据与许可](https://doi.org/10.5281/zenodo.16968020) · [许可全文](https://creativecommons.org/licenses/by/4.0/) · [论文](https://doi.org/10.1038/s41524-026-02198-4) |
| 提案、模型与扫描示例 | 本课程研究的实际运行。两个 LFP 基座在 TestPattern2 上从不同初始化训练；八维基座使用第一套公开数据 | 发布本项目训练的纯 state_dict、获选相位解码器张量、逐次记录和合成测量示例。M0/M2 的历史通信保留为结构化动作和数值反馈。[两个基座的来源、种子与哈希](../assets/lfp/inference.json) · [固定目标与行动规则](../configs/journal_optical_v10/design.json) |

上游许可证的版权声明为 © 2022 UChicago Argonne, LLC。仓库按上述各自来源列明使用条件，未对整套材料另授统一许可证。Codex 辅助实现与验证；作为实验参与者的模型所给出的数值提案、动作及对应证据另行记录。

## 取得全量原始文件

日常前向和表格复核直接使用仓库中的固定子集。需要重新预处理或开展独立训练时，从仓库根目录获取两个原件。

```sh
mkdir -p data/raw
source_url=https://huggingface.co/datasets/mcherukara/PtychoNN_data/resolve/4b097d92e32e9549e1f2c6a079db0cdd292de805
for name in 20191008_39_diff.npz 20191008_39_amp_pha_10nm_full.npy; do
  curl -fL -C - "$source_url/$name" -o "data/raw/$name"
done
.venv/bin/python scripts/prepare_data.py --config configs/base.yaml
```

| 原始文件 | 字节 | SHA-256 |
|---|---:|---|
| 20191008_39_diff.npz | 588494609 | `ac298377ea7885902a91ba098bd00307518743c47a5d57396e435f31e0f9beca` |
| 20191008_39_amp_pha_10nm_full.npy | 849379456 | `2f0740e8aeb1d3866d6dfecd58e4d4aa5553e0ca53fe1ebbf6df1e82271d6395` |

脚本核对文件长度及 SHA-256，流式解压后进行裁剪、缩放和阈值处理。LFP 整包为 2352496705 字节，Zenodo 发布的 MD5 为 `2b230e4b2f2d71753ca589684deb275c`；固定子集足以执行本库全部 LFP 评分。[原始 data.tar.gz](https://zenodo.org/records/16968020/files/data.tar.gz?download=1) · [探针和测量约定](../configs/journal_optical_v10/optical_sources.json)
