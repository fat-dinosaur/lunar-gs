# 算法复现与代码开发

[E025 模拟复算](../06_实验与结果/records/E025/)使用披露种子从头生成高程及预测，核对五份评分文件。该重演锁定 Windows 及库版本。异机可先用 `tools/lunar.py report` 核对记录与结论。

从项目仓库根目录执行。Python 3.12 的轻量依赖见 [CPU 清单](environments/cpu.txt)，地理数据和绘图依赖见 [研究清单](environments/research.txt)。高斯基线在 PyTorch 2.2.2 CPU 上通过测试，默认无需 GPU。现有项目为本地正交、固定格点的可微高斯基线，不能代替完整的上游 3DGS、ASP 或 LNEM。

```powershell
conda run -n py312 python tools/lunar.py doctor
conda run -n py312 python tools/lunar.py check --light
conda run -n py312 python tools/lunar.py reproduce E000
conda run -n py312 python tools/lunar.py report
conda run -n py312 python tools/lunar.py resume
```

完整测试去掉 `--light` 并安装与设备适配的 PyTorch。运行 `run E001` 会按场景写入本地拟合缓存，重复运行用配置、输入、模型和设备签名检查缓存。指向新目录的 `--out local/new-E001` 可强制独立重算。对别处取得的数组和代码先核验来源。原始数据下载与复算按 [月球数据](../04_月球数据/README.md) 中各产品的说明进行。

核心入口包括[配对模拟](src/lunargs/scene.py)、[理想判别](src/lunargs/oracle.py)、[高斯训练](src/lunargs/splat.py)、[传统平面扫描](src/lunargs/sweep.py)及[评价器](src/lunargs/metrics.py)。

## 大实验复算

- [E003](../06_实验与结果/records/E003/README.md) 可用 CPU 分片复训。[E004](../06_实验与结果/records/E004/README.md) 需要本地测绘数据和轨道内核。
- [E005](../06_实验与结果/records/E005/README.md) 仅复算几何资格。输出的本地几何任务表包含历史暴露轨，禁止直接用于新试验。
- [E006](../06_实验与结果/protocols/E006_实施.md) 的正式运行需要带 CUDA 的 PyTorch 2.5.1。运行 `python tools/lunar.py run E006` 进行整批生成和评分。若从零重新训练，选用全新的忽略目录，按 `python tools/lunar.py reproduce E006 --out local/replica-E006` 执行。保留设备、驱动和缓存签名。不同硬件的数值相等性待检验。轻量 CI 不训练该模型。

## 第一项复现的交付标准

1. 明确方法、上游仓库地址、版本或提交号和许可范围。在引入上游代码前先确认可用方式。
2. 记录操作系统、显卡与显存、驱动、PyTorch 和 CUDA 版本。遵循 [项目约定](../AGENTS.md) 中的 Python 环境偏好，先检查依赖兼容性。
3. 从小规模、已知相机位姿的样例开始，固定数据划分、随机种子与配置。原始输入和输出分别放到 `local/02_原始数据/` 与 `local/04_训练输出/`。
4. 记录最小运行命令、耗时、峰值显存和输出位置。核对深度类型、单位和无效值。把可复核的摘要填入 [实验记录](../06_实验与结果/实验记录模板.md)。
5. 换一个干净的输出目录重跑一次，写出是否复现及差异。缺少依赖或数据时保留错误摘要和未验证项。

首次几何检查可以复算 [两层高斯示例](../02_高斯泼溅学习/README.md)。先确认代码的深度定义与算例一致，再比较数值。
