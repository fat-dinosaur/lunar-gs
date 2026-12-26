# E007 首次外测交付

影像预测先公开于 [2f3419d](https://github.com/fat-dinosaur/lunar-gs/commit/2f3419d64e4a2b4d925a99db2ce43908535dd5bd)。独立 [R022 复核](../../reviews/R022/REVIEW.md) 与[模拟边界测试](../E007_chain/precheck.json)已经完成。总控在远端确认为 [f3029a4](https://github.com/fat-dinosaur/lunar-gs/commit/f3029a4f563f0f146083f7109cd55ae726b4687c) 后使用 [预登记规则](../../protocols/E007_实施.md) 比较一次。

- [登记](claim.json) 在解码前以排他方式持久写入，覆盖 154 个预先指定的地址。此后只需使用公开的衍生表复算。
- [最小参考表](observations.json) 保留原日期、记录号、径向高度以及可核验状态。高度按 km 转整数 m。夹角是已发布方向余弦导出的无符号夹角。相邻标记只能用于同日原始下一行，不能跨越间断。不能据此判定处理弧连续。
- [首份汇总](first_summary.json) 与本地首次计算的 summary.json 完全相同。[交付目录](release.json) 的 SHA-256 为 `1061603a50f5eba73ce9b01663b6d867a0aab3d0fbeb8dda88d30f2d8caa8eba`。外测误差以预测减参考，方法差以对照 MAE 减 gs MAE，正值有利于 gs。名义 D40、80 m 净空要求及失败均按原协议保留。
- 原始数据不在本库。披露的摘要与本地批次记录使过程可审计，不能替代第三方数据托管。

感谢 ISAS/JAXA、LALT 团队和 SELENE Data Archive。SELENE（KAGUYA）由 JAXA 开发与运行。数据取自 DARTS 的 [LALT 地形时序 TS V2](https://darts.isas.jaxa.jp/en/datasets/darts:sln-l-lalt-4-topo-lgt-ts-v2.0/) 及 [LALT 测距 RD V1](https://darts.isas.jaxa.jp/en/datasets/darts:sln-l-lalt-3-range-v1.0/)。日期为 2008 年 3 月 12 日、6 月 29 日和 3 月 26 日。本项目完成选取、转换、状态判断与比较，解释仅代表本项目。来源、修改与再使用参见 [ISAS 数据政策第 6 节](https://www.isas.jaxa.jp/en/researchers/data-policy/)。
