# R367　复算和表字段

仅人工数据。CPU 单线程，无外部资料、照片和 GPU 依赖。以仓库根为起点，`$py` 是指定的 conda，`$out` 指向新的本地目录，不能覆盖归档。环境需要 NumPy 和 OpenCV。运行前清空本进程自定的库搜索目录，使用项目原 py312。

```powershell
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENCV_OPENCL_RUNTIME='disabled'
$env:PYTHONNOUSERSITE='1'
$r='06_实验与结果/reviews/R367'
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/test75.py"
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/independent/scenes.py"
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/evaluate.py" $out
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/verify.py" $out
# 不带目录只读归档表
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/verify.py"
```

[R362 旁证与手算](EVIDENCE.md)对应的两条命令把脚本换为同级 R362 的 `probe.py` 和 `paired.py`。代价分段求极值不包含在 E075 的调用里。文件指纹按本机工作副本原字节计算，重放请保留行尾。

## 计数层级

[trials.csv](tables/trials.csv) 有 14 个场景 × 3 个斜率来源 × 3 种槽内处理 × 2 种域 × 3 层。old_flat、old_plane 是旧例，其余由[新条件](independent/DESIGN.md)生成。`zero` 不整形；`photo` 从原双目视差读斜率，缺失位置按旧规则置零；`analytic` 用人工设置的几何导数，只诊断机制。每臂共用预先构建的纯照片候选，只有手算测试另加模拟场槽。`strict/admit/endpoints` 见 [API](API.md)。

- `fixed` 是冻结矩形；`canvas` 是原样整幅，含不可投影到右图的左点，只查全输出，不替换主分母。两者重叠，不可相加。`all` 精确分成原 SGBM 已答 `raw` 和未答 `gap`；不是根据新方法或真值选点。`n` 是该行地址数。跨斜率是同一组图，不能合成独立样本数。
- 近解均含等号，误差 ≤1 px。`original_ok` 为原双目正确地址。`raw_near` 表示任一原始候选近真值，`usable_near` 还要求共同支持。`eligible_near` 统计每槽按规则提出的唯一视差中存在近解；可与原槽中心不同。`competing_near` 再除去原解保护锁死。`dropped` 为有近可采、无近提名，`dropped_fail` 再限最终失败，`lost_vote` 指有近提名仍失败。合格提名可能由非近槽中心移动而来，不能直接用两列总数相减算漏失。
- `answer/missing/bad/fail` 是终值已答、未答、已答超 1 px、后二项之和。`accepted/fallback` 是赢得更新或用 backup。未获更新且无 backup 也记 fallback。`filled` 在原缺失上有终值，`raw_to_bad/raw_fixed` 表示原 SGBM 正确转坏或原答大错转好。`damaged/corrected` 则相对同斜率 strict，含缺失。`zeroed` 为斜率回退。
- `mae_answered` 为已答 MAE，空集留空；`loss304` 为缺失罚 304 px 的全域平均绝对误差；`cap1` 每点误差封顶 1 px，缺失记 1 px。后两项不移除大错。
- `slots` 为可用槽次，`taps` 为 196 倍样本对数。`proposed` 为合格提名槽次；`competes` 为未被保护锁死的提名数。`penalized` 按提交值实际落入原解 ±1 px 外的提名数。`entered/left` 比较提名值与槽中心相对原解的罚区归属，`entered_competes/left_competes` 再限可竞争者。无原答不触发罚区。`switches` 是赢得一次当前比较的槽数，同一地址可能多次更新。一次实测只参与一个槽内排序，不是四次互相独立的投票。
- [summary.json](tables/summary.json) 只对新例做分斜率汇总，均为 12 幅等尺寸全分母。`replay442` 独立列出旧子集。`allow_default` 只表示筛查，不能提升为真实影像准确性的证明。
