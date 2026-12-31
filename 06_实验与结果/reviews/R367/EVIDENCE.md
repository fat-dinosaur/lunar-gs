# R367　现有方法、原子复核和计费反例

2026-12-31 UTC。在线核查原论文，不保存第三方文件或原文。下列定位均为原文直接证据，最后两节是本次推导及复算。

## 哪些已经是立体匹配技术

- Szeliski 与 Scharstein，[Symmetric Sub-Pixel Stereo Matching](https://www.microsoft.com/en-us/research/wp-content/uploads/2002/05/Szeliski-ECCV02.pdf#page=8)，ECCV 2002，`3 的 Collapsing the DSI。在每个整数标签附近半像素内找最小代价，暂存偏移，再做整数竞争。各标签亚像素预优化和只精修赢家的区别早已明确。本文四查为 ±1 内的离散试探，不是其对称上采样的复现。
- Stein、Huertas、Matthies，[Attenuating Stereo Pixel-Locking via Affine Window Adaptation](https://publications.ri.cmu.edu/storage/publications/pub_files/pub4/stein_andrew_2006_1/stein_andrew_2006_1.pdf#page=5)，ICRA 2006，图 4–7。三点抛物线可能留下几何偏差，仿射窗方法可以纠正部分初始错配。其 RMS 比较排除了初始误差大于 3 px 的位置，本次分母不采用这一筛选。
- Bleyer、Rhemann、Rother，[PatchMatch Stereo](https://bmva-archive.org.uk/bmvc/2011/proceedings/paper14/paper14.pdf#page=6)，BMVC 2011，`2.2 Plane Refinement。斜窗对应、连续位置与法向精修都有先例。此处固定斜率和所有候选，没有运行 PatchMatch 的传播与随机更新。
- Jospin 等，[IJCV 2025](https://link.springer.com/article/10.1007/s11263-025-02457-9)，相关工作与 `4。插值特征和插值已算出的代价是不同策略，一维 NCC 已有解析精修方法。用抛物线提位置后重新插值亮度、再计算相关，不代表找到连续极值。

据此只检验 **R358 中严格中心资格在同样四个位置预算下的影响**。端点与中点干预来自 R362，未核到完全同式的先例也不支持首创主张。无椭球参数参与这个识别过程。

## 旧证据的两套口径

重跑 [probe.py](../R362/probe.py) 与 [paired.py](../R362/paired.py)。原合成片每六格抽一处的 442 点不含原双目或场槽，1,299 个可用绝对槽。真斜率下，严格门有 405 点能提交近解，36 个已答超 1 px、1 个未答，已答 MAE 6.13732970 px。保留端点且第四查用原精修或重复中心，已答 MAE 为 0.07271383 px。再将胜端的重复中心改为半步，降至 0.04420704 px，二者均全答、无超 1 px。原分段核查为 0.01049844 px，含 51 个分段节点及额外驻点判断，不与四查等价。

对一个插值分段，把中心化右向量写成 $a+tb$，左向量归一为 $l$，分数为 $(n_0+n_1t)/\sqrt{c+2dt+et^2}$。其中 $n_0=l^Ta,n_1=l^Tb,c=a^Ta,d=a^Tb,e=b^Tb$。分母方差合格时导数分子消去二次项，仅余 $n_1c-n_0d+(n_1d-n_0e)t$，这与 R362 分段实现一致。若目标改为扣罚后最大值，另有原双目两侧 ±1 的断点。四查的槽内决定不优化这个分段目标。

本轮在原库上另用 [evaluate.py](evaluate.py) 按相同坐标去掉最终 backup，仅复核提交资格与原子数表，结果记在 summary 的 replay442 中。主结果包含原双目和完整退路。442 点不加入新样汇总。

## 足以暴露错误罚区的两槽例

[测试](test75.py)中，原槽 100 和场槽 101 均有完整支撑。中列信号选零均值单位向量 u，右图对应视差 d 的列为 $a_d u+\sqrt{1-a_d^2}v$，v 与 u 正交且零均值，其他左列常量。亮度同步缩放平移。取 d≤100、d=101、d≥102 的系数分别为 .79、.80、.82，整数相关为 $a_d/\sqrt7$。两次中点复查均未超过各自胜端。

原槽提 101，差恰为 1 不罚。场槽提 102，差 2，扣 2/49 后低于原槽票，故终值 101。按槽中心误收会选 102。若槽内先罚再提名，可能终值相同却隐去越界事件。另以独立构造分数流检查反向切换。程序对实际右图查询计数，两个可用槽共八次 49 点。平手、方差无效、缺窗、强制保原、非有限斜率与分块回放单列检查。
