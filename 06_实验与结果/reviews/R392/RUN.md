# R392 / E080 交接和只读复算

主入口为 [E080/predictions.json](../../records/E080/predictions.json)，SHA-256 为 `40ec90924f4f9d88019481d365dda8ae7aba8b0e6065a693832509892dc11886`。本机成果根的同名文件与其同字节，files 为不含自身的完整相对键清单。上游为 [E080/candidates.json](../../records/E080/candidates.json)，后者在 R399 独立根内。不得用失败或缺件目录替代。

## 接口

- [cpu.json](cpu.json) 锁来源、环境引用和八臂初始物理场。每臂 cpu/角色/state.npz、trace.json 和 cpu.npz 分别是八字段原输入、原决策、R399 独立 CPU 读出和原始双眼 footprint。左眼作用域取比较双方此原始新增足迹的并集，留给协议指定的后续独立任务，不能从末态 alpha 重定义。没有使用任何真实参考构造本次预测。
- [ready.json](ready.json) 锁初态、等价、映射和顺序。keepA 和 keepB 的源角色均为 keep。按角色键找初态；训练文件夹名为 b加零起块号、下划线、mapping 给出的执行角色。八臂本次无别名。状态的 xyz 与三正轴 scale 单位为 m，规范化 wxyz 主动旋转从局部到左相机；外观是开方域灰度。id、parent、born 用原顺序。新根来源对照 cpu 下对应角色 trace 的 birth.order，ID 只在臂内表示身份，不能按不同臂的同号新增核配对。
- 角色/init 与 b块号_执行角色/final 为两个时点的文件前缀。正式读出取前缀加 _view.npz、_right.npz，键 image、alpha、z。每眼 385×1281，Z 单位 m，左原点、X 右 Y 下 Z 前、像心整数，d=uL−uR。_native_view 与 _native_right 是物理重载前的读数，不能替代正式帧。不带后缀的 npz 为原生模型首次导出，_reload.npz 为从该物理场重建 Model 后再次导出的物理参数；不要再次重编码后代替正式读出。
- ready 下各角色和逐次同名 npz 存五块及谱系。各次 trace.npz 存逐参数 31 帧及 30 个 loss，history.npz 保存 Adam 最后状态、热度和出现次数，end.npz 保存末态原生块。trained.json 标记训练本体，complete.json 再锁额外真实贡献测量，b0 至 b7 的 json 记录顺序和前块散列。CPU 验证入口复算原生端点和最后一次 Adam 更新，核每步、两眼、实际文件与时序。不能用合成测试冒充实拍 GPU 重训。
- 每次 _weights.npz 的 mass、fit、radius 是所有行的全幅权重和、训练域权重和与足迹半径；direct、train、isolated、share、gray_mass、near、shift_mm、id 只含新增行。权重和与单颗独立渲染比值用零分母记零。shift_mm 相对本臂原始 CPU 场，[逐核 CSV](new.csv) 的 from_init 则比较两个时点各自的实际重载。L、R 依次为左、右。三组 end_blocks 计八块中双眼均达相应条件的次数，end_mean 为八块算术均值。encode_shift_mm 为第 0 步重读对 CPU 的空间位移。
- [bounds.json](bounds.json) 初态与末态依次列首次物理导出、重读物理导出、重读原生参数。各向量顺序为 d、log σ1、log σ2、log σ3。end_max 是各分量的跨块最大值。native_max 专指实际训练原生超界量，interior 指跨界但训练原生不在边缘的项数。第三项的 ids、d 按原块顺序保存。该补查在看到物理边界后追加，不改初始门、已封存训练或读数。

## 复核

在获准工作树根使用 PowerShell 7 和 conda py312。只核公开统计不用实物。下列 root 指向 E080 的本机 R392 目录，candidates 指向同级 R399 目录。GPU 复算要有已验 [E012 运行库和扩展](../../../05_算法代码/official_probe/README.md)，verifiedGpu 和 objects 由本机保管者提供，仅在进程内设置。GPU 单进程串行，不和其他训练并行。

~~~powershell
conda activate py312
$c = '05_算法代码/ellipsoid_gs'
$r = '06_实验与结果/reviews/R392'
$env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$env:VECLIB_MAXIMUM_THREADS = $env:NUMEXPR_NUM_THREADS = $env:OMP_THREAD_LIMIT = '1'
$env:PYTHONDONTWRITEBYTECODE = $env:PYTHONNOUSERSITE = '1'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python -B "$r/sanity.py"
python -B "$c/birth80.py" verify "$candidates"
python -B "$c/verify80.py" all "$root"
$env:PYTHONPATH = $verifiedGpu
$env:LUNAR_DGR = $objects
$env:CUDA_MODULE_LOADING = 'LAZY'
$env:CUDA_CACHE_DISABLE = '1'
$env:NVIDIA_TF32_OVERRIDE = '0'
python -B "$r/replay.py" "$root"
python -B "$r/bounds.py" "$root"
~~~

[replay.py](replay.py) 使用独立的新进程，不创建优化器或加载照片，重新按原生块和物理场分别渲染。其计时不是逐值不变量。[measure.py](measure.py) 为一次性提取器，拒绝覆盖既有 CSV 和摘要。已签署初态和预测均不可再运行生成步骤；运行记录依次为合成、train80 cpu、ready、verify80 ready、提交第 0 步、blocks 0 8、seal、全量复核。公开材料不含实际模型、原图、地址或评分。

## 人员与已知限制

两位只读反方已分别完成独立 CPU 逐行核对和原生接口静态审查，未接触下游评分或自行训练。独立重画是作者另起进程走同一 DGR 后端，区分重放正确性与第三方验收。训练末态的 joint 端点重编码例外详见[结果与边界](README.md)。禁止据此直接重启未获准的新训练。
