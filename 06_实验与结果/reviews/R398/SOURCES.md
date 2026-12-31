# R398　先例和需要区分的因素

本轮提出候选前先查下列原始来源。记录的是读到的证据范围，没有把相近想法认作已跑过的基线。没有下载数据、模型或软件。未作穷尽检索和首创声明。

| 先例 | 实际核对的范围 | 不能作为本案独立贡献的做法 |
|---|---|---|
| [ELAS，Geiger 等](https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Geiger2010ACCV.pdf) | 作者 PDF 的摘要、图示与第 3 节三角网、视差先验段 | 从可靠匹配建 Delaunay 网，在网内给稠密匹配一个视差线性先验 |
| [PatchMatch Stereo，Bleyer 等](https://www.microsoft.com/en-us/research/publication/patchmatch-stereo-stereo-matching-with-slanted-support-windows/) | 作者所在机构的论文摘要和 [BMVC 书目](https://bmva-archive.org.uk/bmvc/2011/proceedings/paper14/index.html) | 斜面支撑、空间和跨眼传播 |
| [Yoon 与 Kweon](https://pubmed.ncbi.nlm.nih.gov/16566513/) | PubMed 收录的作者摘要 | 以颜色相似和距离定义匹配支撑权 |
| [Furukawa 与 Ponce](https://www.cvl.iis.u-tokyo.ac.jp/class2017/2017w/papers/5.3DdataProcessing/Furukawa_Multiview_pami08a.pdf) | 论文镜像的摘要与局部原文摘录 | 由多视图得到稠密的小片覆盖，不能把小片间的可见关系本身视为新问题 |
| [GaussianPro，Cheng 等](https://proceedings.mlr.press/v235/cheng24f.html) | ICML 正式摘要与[原稿](https://arxiv.org/html/2402.14650v1)中渲染深度及法线、邻域平面传递和 NCC 的段落 | 以现有几何指导匹配和新生高斯 |
| [MVSplat](https://arxiv.org/abs/2403.14627) | 作者摘要 | 多眼特征平面扫描代价体参与预测中心 |
| [pixelSplat](https://arxiv.org/abs/2312.12337) | 作者摘要 | 从两图预测空间分布并取样生成高斯中心 |
| [ConeGS](https://arxiv.org/html/2511.06810v1) | 原稿 v1 引言与方法概述 | 对高误差像素调用独立深度代理，在像素锥内放置高斯 |
| [StereoGaussians](https://arxiv.org/html/2609.38592v1) | 原稿 v1 摘要与第 4.3 节 | 以标定视差和预训练特征给出高斯，在边界等处赋予第二层容量 |

[本地起点](PLAN.md)要区分两件事。其一，能否让同一测量通过多个对应见证，在原有深度缺口提出并验收新几何。其二，完全相同的证据交给简单平面或图像域对手后，是否仍有一项收益非完整三维协方差不可。已有的加权、插值、代价体、先验、正定提升和可见性操作分别有直接解释。具体新组合必须靠消融和同信息对照，不能只凭串联或不同命名声称区别。
