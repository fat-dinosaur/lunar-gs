# E020 正式相机绑定和人工接线核验

[接口](INTERFACE.md) 与 [算法核对](README.md) 继续适用。[正式入口](target.py) 随 `750645c` 提交，在 `23da0e3` 整合树按 [清单](camera_sources.json) 锁定 #12 的 `122d5a8`，只绑定主解。

## 总控调用约定

- 调用 `with model.rt.pair() as cams`，其中 `model` 为 `eimmart_pair`。保留公开原签名 `pair(shared=None, solution="grail", timing="pds3", bus="v02", *, head="v07", engine="cspice")`。主解禁共享目录，禁备用轨道、行时、姿态、头部版本和引擎。调用者从作业根启动，事前准备好原生绝对的 04 与 05 目录及授权运行依赖，负责进入前与退出后空池检查。使用阶段的预期计数是 12。
- 公开 [水平相机表](../../04_月球数据/eimmart_region/cameras.csv) 的 `label_ms` 与 [影像身份检查](../../04_月球数据/eimmart_images/sealed.py) 一致。两景均为右头、原生负号像距，PDS3 的 0.422933 ms 按 1.0045 因子得 0.0004248361985 s。产品按 M1098408548RC、M1098422839RC 排列，轨号依次 14225、14227。
- [相机代码](../../04_月球数据/eimmart_orbit/runtime.py) 依据清单的 `both,grail,v02,v07` 类别检查 16 项，含 4 个标签和 12 个入池对象。两段平台姿态在同一 `e020_v02.bc` 内。每景各自要求 −85 的 `lro_sm_25_grgm900c_l600.bsp`、−85000 的 `e020_v02.bc`、−85610 的 `lrolc_2012213_2012245_v07.bc`。每个覆盖余量须存在、有限且非负。相机组件核验实际文件、连续曝光覆盖、时钟与清池。求解器复核上下文标志、标签、探测器、覆盖元数据和池计数。伪造的内存对象不能证明输入真实性，正式作业仍需外层签名和隔离。
- 两个源码清单共 33 项，均为公开 Python 源文件。相机清单不含站窗读取程序，`support.read_windows()` 由 #12 与外层负责。不要求 E020 的 `plan.json,lock.json,index.csv`。注意 [contract.py](../../04_月球数据/eimmart_orbit/contract.py) 仍会通过 `frozen` 访问 `next_orbit/plan.json` 及锁定的水平对象，[reference.py](../../04_月球数据/next_orbit/reference.py) 会检查右头和宽域几何的历史代码对象。孤立作业须由外层提供这些公开依赖及核验通路。仅复制两份源码清单不足以构成独立实景作业。无需旧区图像或读数。
- 现有 [图像调用顺序](../eimmart_image/predict_track.py) 为同一进程先密集再旁证。保留该 API，不变更外部流程。此前单进程人工开发曾超过 800 MB，详见 [内存记录](README.md)。完整实景作业的额度和并发须由总控另核算。

## 复算与边界

从整合树的 `05_算法代码` 目录按 [README](README.md) 设置同一临时单线程环境，然后单独执行以下命令。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run -n py312 --no-capture-output python -B -m eimmart_pair.test_target
```

本次三项通过，耗时 39.87 s。正式求解入口人工对算峰值工作集 432,619,520 字节。另七项求解器测试及稀疏非空对算见 [开发记录](synthetic_check.json)。

1. 导入实际公开相机模块并核对签名。人工造出主解相机字典，检查错误平台、头部、时钟、解、引擎、触发周期、光学参数、文件、轨号、覆盖和失活等拒绝路径。
2. 在私有命名空间只取 #12 的 `load,pair` 函数，把唯一的 SpiceyPy 导入改为内存池，文件、散列、相机、覆盖与校时由替身提供。人工 19 行经原分类选 16 行，装入 12 项。正常返回与引发异常均从 0 经 12 回到 0，清空相机。此项只检验控制流和计数。
3. 使用真实的 `rt.build,world,esu` 公开函数与人工推扫相机、人工图像，调用顶层 `model.solve_pair`、两种运动检查和空区间旁证。与旧求解器在同一人工几何上逐项核对，结果字典及 41 个数组全部相同，含十法与两种交集。选中 53.99859 m、−4.49773 行。真实 `rt.pair()` 从未调用。未导入 SpiceyPy，未读取任何实际内核、实拍像元、贴片、测高或验证读数。
