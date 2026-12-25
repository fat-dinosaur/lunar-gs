# R036　PC01 独立理论审稿

审阅基线为 5089ba003935703e549598bc50636eb18f0d6e27 的 [PC01](../../../01_基础知识/planar_certificate/README.md)。本目录独立于作者实现。只审查所给的人工积分问题。

**主要发现**　原 0.57 m 排除和两点松弛最优性成立。条件质量归一化已排除 0.58 m。进一步可证明原模型最小可行原点高度在 **(0.609874621132, 0.609874621133) m** 内，并构造达到最小值的世界。单独将配准上限放宽至 0.35 m 已允许零高世界。

- [首次登记](plan.md)、[截线与可达性预记](extension-plan.md)、[失配补记](mismatch-plan.md) 区分复核与利用已披露结果设计的新问题。
- [首轮独立评审](review.md) 包括观测模型、界、原始成像、全部非空真子集、更新与新增失配反例。
- [最小值证明](minimum.md) 给出从共同位移到边界截线的严格证明、根的有理隔离和单一地形材质的构造。
- [独立提交后与原件对照](comparison.md) 列出原始散列、数值检查、适用限制和修订建议。
- [原判据审查](audit.py)、[边界核算](edge.py)、[临界见证](world.py)、[失配见证](mismatch.py) 的 [80 行独立记录](independent.txt) 可逐行重算。

在工作树根目录用 PowerShell 7 执行以下只读复核。Python 代码只有标准库和本目录模块，以单线程精确分数完成。第一条命令重算独立记录，除换行符外须一致。第二条命令只读 PC01 的两张表及散列所需原始字节。

~~~powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B '06_实验与结果/reviews/R036/verify.py'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B '06_实验与结果/reviews/R036/compare.py'
~~~

没有运行或导入作者实现。未进行实测、训练、包安装或全仓闸门测试。新定理限于人工例，达到下界允许整景原子核和任意远的少量光学尾部。
