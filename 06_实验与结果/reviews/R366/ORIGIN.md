# 从查看器推定首像元坐标的适配约定

在首对已通过无内容读入、初版合成回环通过之后，复查了 [Middlebury 指向的查看器](https://vision.middlebury.edu/stereo/code/)源码。初稿将文件主点直接当整数中心坐标。现将**发布文件按 cvkit 默认查看路径解释**，再转给整数中心的算法。改动依据是公开源码，不是影像内容或评分。这里记录改动先于新版回归检查。

固定 [cvkit 提交 86245aa](https://github.com/roboception/cvkit/commit/86245aa101bba704e658f7ad2b101037cc469dc6)，实读以下代码，未运行外部程序或复制代码。

1. [gimage/view.cc 行 522–572](https://github.com/roboception/cvkit/blob/86245aa101bba704e658f7ad2b101037cc469dc6/gimage/view.cc#L522-L572) 的 Middlebury 导入路径取对应相机矩阵、焦距、基线和主点差，右光心沿正 x 方向移动一个基线，未在此指定中心原点。[行 305–330](https://github.com/roboception/cvkit/blob/86245aa101bba704e658f7ad2b101037cc469dc6/gimage/view.cc#L305-L330) 把偏移**加**到视差后再随分辨率变化。
2. [gmath/camera.cc 行 154–190](https://github.com/roboception/cvkit/blob/86245aa101bba704e658f7ad2b101037cc469dc6/gmath/camera.cc#L154-L190) 默认坐标原点为角点，唯有显式声明中心原点才给两个主点分量加 0.5。无覆盖参数时该路径保留文件矩阵。[行 307–325](https://github.com/roboception/cvkit/blob/86245aa101bba704e658f7ad2b101037cc469dc6/gmath/camera.cc#L307-L325) 结合[行 356–366](https://github.com/roboception/cvkit/blob/86245aa101bba704e658f7ad2b101037cc469dc6/gmath/camera.cc#L356-L366)按反投影射线和焦距基线积恢复坐标。
3. [gvr/model.cc 行 673–683](https://github.com/roboception/cvkit/blob/86245aa101bba704e658f7ad2b101037cc469dc6/gvr/model.cc#L673-L683) 在重建顶点时对列、行下标各加 0.5。

因此若文件主点为 c，查看器采用的归一化坐标为 `(i+0.5−c)/f`。本接口的像元下标 i 本身为中心，在整数轴上等价主点为 `c−0.5`。两眼同步变更，主点差和深度不变。若硬把文件主点当整数轴主点，同一像元的 X、Y 相对上述解释各偏 `−0.5Z/f`。这还不能证明采集时校正软件的内部约定。若后续有明确的生成端文档相反，须保留原解释并按版本并列，不据得分选取。

验收采用独立构造的角点轴投影、裁切后半像素缩放、既有 Rig 米制逆投影、两种解释的深度不变性。首版的纯合成整数中心输入仍保持不变。真实图像的裁片下标、像素插值、主点差和输入文件散列均不受此改动影响。
