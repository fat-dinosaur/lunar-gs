# R115　披露后复核的导出顺序修正

首次在 1beb541 调用 review.py 的 --compare --repeat a --save 时，载入自有缓存后校验既有文件失败，异常为 “ValueError: R115 evidence differs support.csv”。尚未打开原评分文件。首轮独立投票已在该提交封存。

原因是保存缓存采用键名排序的规范 JSON，重读时 Python 字典按字母序迭代，CSV 表头和列序随之改变。按主键及列名逐行核对，support 的 64 行和 endpoints 的 6 行所有字段的字符串表示都相同。以首轮提交的列序为准，两表导出前断言完整字段集合，再按明确字段序列化，仍需与首轮提交逐字节一致。未改封存 CSV、计分、投票、原重演或任何容差。
