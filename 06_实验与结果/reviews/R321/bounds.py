"""R321 取近相对随机取一灯的超限净减少数锐界。全部用整数，返回量为 2 倍净减少。"""


def limits(a, b, both, overlap=None):
    """a、b 为各灯 (偏近超限，限内，偏深超限)，含仅该灯可用者。
    both 为双解数，overlap 为双超限数，缺省则允许双超限数变化。
    若仅研究入门者，先对入门域做边际，both 也只取入门数。
    """
    if any(type(i) is not int or i < 0 for i in (*a, *b, both)):
        raise ValueError("需要非负整数计数")
    if min(sum(a), sum(b)) < both:
        raise ValueError("双解数大于单灯可用数")
    low = max(0, both - a[1] - b[1])
    high = min(both, a[0] + a[2], b[0] + b[2])
    if overlap is not None:
        if type(overlap) is not int or not low <= overlap <= high:
            raise ValueError("双超限数与边际不相容")
        low = high = overlap

    def maximize(k):
        # k=2 最大化单坏中的偏深数减偏近数，k=0 恰好相反。
        def fixed(r):
            cap = both - r
            total = value = 0
            for m in (a, b):
                left = max(0, cap - m[1])
                right = min(cap, m[0] + m[2] - r)
                x = min(right, max(left, m[k]))
                total += x
                value += 2 * min(x, m[k]) - x
            return value - max(0, total - cap)

        # 固定 r 的最优值为离散凹序列。找左侧最大点。
        start, end = low, high
        while start < end:
            mid = (start + end) // 2
            if fixed(mid) < fixed(mid + 1):
                start = mid + 1
            else:
                end = mid
        return fixed(start)

    return -maximize(0), maximize(2)


def switch_limits(total, p, h, changed):
    """门内仅 k 个原来取远，给出取近相对 M 的可达超限净减少数。"""
    if not (0 <= changed <= total and min(p, h) >= 0 and p+h <= total):
        raise ValueError("实际换解数或单坏数越界")
    lo = max(0, changed - (total - p)) - min(changed, h)
    hi = min(changed, p) - max(0, changed - (total - h))
    return lo, hi
