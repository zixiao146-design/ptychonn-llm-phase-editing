# 已知探针和位置的离线叠层扫描示例

从仓库根目录运行，使用首页安装的数值环境。输出目录需为空或尚未创建。

```sh
.venv/bin/python -I -B examples/scan/replay.py --input examples/scan/example/双弧与斜纹.npz --out output/scan --conventions 008
```

示例是本项目生成的模拟**测量**。输入为线性衍射强度、已知单模复探针、位置及物体尺寸，另可带照明和有效区元数据。支持 36 帧、24×24 探测器或探针、64×64 复透射物、6×6 正方形整数栅格。位置按左上角 (y,x) 给出，每轴像素坐标为 0、8、16、24、32、40。同一套单位与曝光，远场傅里叶传播采用正交归一化，探测器零频落在 (12,12)。输入检验会核对帧与位置配对。[输入约定](input_contract.py) · [传播与反传](physics.py)

算法依次执行 12 扫 rPIE 和 12 扫批量加速，三个初值均有各自的复物场、振幅、相位、预测衍射和残差。打开 `output/scan/report.html` 可查看，数组在 `arrays.npz`，逐帧量在 `per_frame.csv`。示例三个强度相对残差约为 0.008662、0.008611、0.008689。它们衡量对输入测量的吻合。独立结构或纳米线宽需要额外验证。[数值配置](solver.json) · [课程主实验](../../README.md)

报告第 6 页的 32 物体比较可用 `python3 -I reproduce/solver_summary.py` 单独复核。脚本读取两种已登记方法的 192 条模拟运行，先在每个物体内对 3 个初值取均值，再按 32 个物体汇总并与原配对表核对。[逐运行数据](../../evidence/scan/simulation_runs.csv) · [逐物体原值](../../evidence/scan/simulation_pairs.csv)
