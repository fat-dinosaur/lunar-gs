# E020 算法迁移自检

[接口说明](INTERFACE.md) 在 `c58eeac` 登记。这里验证实现和接口，不估计实际地形精度。开发过程只用已提交的公开程序与自造数组。未打开测高、验证读数、原图、缓存或真贴片，也未运行任何实际姿轨上下文。

## 固定实现

- [源码清单](sources.json) 锁定 `160d60a`。E014 的 19 个计算依赖逐个摘要未变。额外固定该版 `jackson_pair` 的 4 个薄层源码。[_frozen.py](_frozen.py) 只在对应的四个 E020 模块字典内编译固定源码，先校验路径和 LF 摘要，再逐条检查定长字符串匹配次数。相对导入、所属文件与依赖清单均指新包，不修改旧模块或 Python 全局搜索路径。
- 全部替换在 `_EDITS` 列出。替换内容为 PID 赋值、区域名和上下文标记、按有序 PID 选择核验文件名、延至第一次精化时才导入三个原估计包。后者让只算旁证的进程避免 Torch 常驻。它们仍一并通过原身份核验，传入的所有位置参数和关键字原样转交。
- 不重写 `double_right` 的 ±11 km 搜索、行偏差符号、竞争峰或拟合，亦不重写十法与支撑更新。由原实现选取函数定义，不执行旧数据入口。保留冻结失败处理和无回填约束。`test_solver.py` 除签名外核对求解、旁证、方向及扩展函数的代码对象等价，人工试验另核对数值。
- 正式调用仅需本包 `__init__.py,_frozen.py,bindings.py,solver.py,diagnostics.py,sparse.py,target.py` 和两份运行清单、清单所列源码及总控登记的其他依赖。开发树的 `synthetic.py,replay.py,test_*.py,synthetic_check.json` 不进入正式求解。正式加载相机还需 #12 交付和总控的输入审计。

## 人工复现

从同一开发树的 `05_算法代码` 目录，用 PowerShell 7 运行。环境变量仅限本次命令所在的临时进程。测试按顺序分别退出，不并行。人工对算需要完整的旧包公开源码和旧包的源码清单。

```powershell
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = $env:OMP_THREAD_LIMIT = '1'
$env:OPENCV_OPENCL_RUNTIME = 'disabled'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
& $conda run -n py312 --no-capture-output python -B -m eimmart_pair.test_solver
if ($LASTEXITCODE) { throw 'solver tests' }
foreach ($part in 'dense','sparse','sparse-reference') {
    $out = & $conda run -n py312 --no-capture-output python -B -m eimmart_pair.replay $part
    if ($LASTEXITCODE) { throw $part }
    $out
    if ($part -eq 'sparse') { $expected = ($out | ConvertFrom-Json).raw_sha256 }
    if ($part -eq 'sparse-reference' -and ($out | ConvertFrom-Json).raw_sha256 -ne $expected) {
        throw 'different sparse result'
    }
}
```

[人工记录](synthetic_check.json) 来自本机 Windows py312、Torch 2.2.2、单 CPU 线程。脚本对同进程的两次密集计算检查结果字典的规范 JSON，以及每个数组的形状、类型与 C 序全部字节。稀疏对算从 E020 旁证还原未添报告字段的完整 `coarse` 字典，与旧实现分别打印规范 JSON 的 SHA-256。不同平台与库版本的散列可能不同，核验的是同环境两条实现之差。

| 人工项目 | 本次结果 | 进程峰值工作集 |
|---|---|---|
| 密集求解与旧版十法对算 | E020 一次 12.77 s，搜索、计数和 41 个数组完全一致 | 376.4 MB |
| E020 单独旁证 | 8.04 s，54.01732 m，−4.49944 行，47 个支撑 | 665.9 MB |
| 旧版单独旁证 | 8.51 s，完整字典散列相同 | 651.1 MB |

时间从求解调用附近开始，不含启动和影像生成，包含各路径按需导入的开销。峰值取 Windows `peak_wset`，按十进制 MB。首次在已运行密集求解的同一进程调用原全幅 SIFT 旁证，实测峰值 **871.6 MB，超过 800 MB**。因此单独进程验证旁证，未裁切或下采样，未减特征数。若外层在同一进程连续调用两者，延迟导入也无法卸掉已经导入的 Torch。实际姿轨、额外缓存、图像和作业进程的峰值未经此试验保证。

人工世界用 `200501` 生成双尺度随机纹理，沿相机 X 以每行 −1.25 m 匀速飞行，不翻转任何数组。两景从射线与平面 `X=R+54 m` 的解析交点独立取样，中心径向高度为 54 m，观测第二行偏移 −4.5 px。几何投影两景各核对 27 点，最大误差 3.41×10⁻¹² px。稠密选择为 53.99859 m、−4.49773 行，初值 16,129 格，`fixed,common6,common` 各 15,625 格。三项门控输出本例均与 prior 同字节，不能据此宣称新增方法有效。独立构造的掩膜测试另覆核新方法产生反转、越界与缺失时十法交集收缩、六法交集保持。空条带给出 `no_overlap`，无旁证区间或无足够像素均保留失败。

人工相机用于覆盖负向扫描、双景不同平台标识与输出约定。没有模拟 EIMMARTA 的真实指向、复杂照明、姿态插值或地形，不把模拟成败外推成实景可用性。
