# E025 接口

[登记](PLAN.md) `392eaf2`。将 `04_月球数据` 加入模块路径。公开端只需 `relief_fission/public.py`，通过包导入时再提供 `__init__.py`。公开因子仅用 NumPy，不导入保管端。

```python
from relief_fission.public import factor
Lz = factor(z)
var = (1 + tau**-2) * (factor(qd)**2).sum(axis=(-2, -1))
```

- `factor(z)` 接受 float64、形如 `(...,65,65)`、有限的数组，允许非连续、只读和任意前导维，返回新分配的 C 连续 `<f8`。每格 1.5 m，行南列东，原点 (32,32)。只沿最后两轴回绕。h=[1,6,16,6,1]，`L=(0.65/330)(K⊗K)`。白噪声通过一次 L 后逐格名义标准差 0.65 m。若需要协方差乘向量才连续应用两次。
- 示例中的 qd 是 `Q_m d_j(T)` 的全尺寸格网。固定场景和非零 τ，名义条件下 `d_jᵀQ_m(V−x)` 的方差为上述 var，前提是 `Q_m B=0`。该标量尚未乘改善量中的 2 或 α。方向、算子、误差预算划分不能借用 V、另一制度、输入全量 y 或真值。
- 保管侧 `from relief_fission.private import generate`，或 `from relief_fission import generate`。`generate(master, group)` 按 smooth、crater、rim、rough 各先 nominal 后 stress，共 8 个 dict。只含 family、regime 字符串和 x、y、zeta 三个独立的 `(65,65)` C 连续 `<f8` 数组。每次解算只发送同一景的 y、zeta，绝不发送 x、族、组、配对或参数。zeta 是未滤白噪声，切分前另用一次 `factor(zeta)`。压力仍用名义因子切分。
