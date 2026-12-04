# 公开仓库复算记录

2026 年 12 月 4 日，通过无凭据 HTTPS 克隆本人账号下的公开仓库，在新的工作目录和独立 Python 3.11.15 虚拟环境内，从 PyPI 安装锁定依赖。仓库主页与关键数据、权重和源码分别通过匿名 HTTP 访问核对。以下为首次发布的数值版本。[受验提交 86029b9](https://github.com/zixiao146-design/ptychonn-llm-phase-editing/tree/86029b9fc014b4356f1f86472adbfe42b3de2542)

| 从新克隆执行的命令 | 归档预期 | 新克隆实算 | 最大绝对偏差 |
|---|---|---|---|
| `python3 -I reproduce/tables.py --table 1` | 附噪 J，冻结、随机、Adam、LLM 依次 0.294639、0.276621、0.261197、0.260449 | 四项按报告精度相同；干净条件、MAE、复场 L2、振幅误差、重复数与样本标准差均作独立核对 | 1.12×10⁻¹⁶ 以内 |
| `python3 -I reproduce/tables.py --table 23` | 两基座 M2−M0 剖面均差 −0.00144、+0.04562 rad | −0.00144134734、+0.04562323091 rad；6 对原值及表 2 三项均已复算 | 2.78×10⁻¹⁷ 以内 |
| `.venv/bin/python -I reproduce/forward.py --study all --device mps` | 八维实验 10 模型×2 条件×1,521 帧；LFP 共 20 条方法或轨迹记录×128 帧 | 所有指标通过；LFP 两基座 Adam 剖面误差 0.09776312、0.10478584 rad，各漏检 91/91 处参考界面 | 八维 3.34×10⁻¹⁶ 以内；LFP 1.39×10⁻¹⁷ 以内 |
| `.venv/bin/python -I reproduce/forward.py --study proposal --device cpu` | R1 提案 19，256 帧，fit J = 0.22822523246 | CPU 0.22822530692；MPS 0.22822523246；两个后端均重建同一目标张量摘要 | CPU 四指标 1.18×10⁻⁷ 以内；MPS 0 |
| `.venv/bin/python -I reproduce/candidates.py --run all --device mps` | 180 个提案，189 条选模记录，9 个胜出权重摘要 | 9/9 的候选编号和目标权重摘要一致 | fit/选模各指标 4.32×10⁻⁹ 以内 |
| `.venv/bin/python -I reproduce/action.py --base B_new1 --device mps`，基座二同样执行 | 固定规则第一回合，六个支持条件、五次 Adam 更新 | 两基座各自在两块实测支持区重算剖面与对比 | 0 |
| `.venv/bin/python -I reproduce/figures.py` 与[测量重建命令](../examples/scan/README.md) | 报告的固定展示位置；独立模拟测量的 3 个初值 | 四组图成功输出；独立扫描示例强度相对残差 0.00866168、0.00861064、0.00868888 | 示例与原工作区三个残差一致 |

表格容差为 1e−12。八维前向与归档测量的容差为 1e−6。LFP 漏检数逐项要求整数一致。单次适应、训练轨迹和图像像素分别承担不同的统计角色。

全量原始数据的重新预处理另在本机新工作目录用已校验的两个原件运行，核对所有基础训练、开发缓存张量及空间划分，生成了新搜索的协议和 R1 第 1 轮 fit 提示。发布复验使用封存基座与历史轨迹；本次在线 LLM 调用及完整基座重训次数均为 0。部署用无参考验证和开发时的参考评分范围见[路线图](roadmap.md)。
