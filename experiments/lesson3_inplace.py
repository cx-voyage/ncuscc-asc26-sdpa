"""第三课：原地与融合，到底省了什么。

同一份 softmax + P@V，用两种写法各跑一次：
  A. 基线写法：每一步都新建数组
  B. 候选写法：np.empty 占位，out= 写回

运行：
    ..\\.venv\\Scripts\\python.exe experiments\\lesson3_inplace.py
"""
import time

import numpy as np

B, H, Lq, Lk, Dv = 1, 4, 1024, 1024, 64


def clock(fn, repeat=7, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t0)
    return float(np.median(ts)) / 1e6


rng = np.random.default_rng(2)
scores64 = rng.standard_normal((B, H, Lq, Lk)) * 4
v = rng.standard_normal((B, H, Lk, Dv)).astype(np.float32)
out = np.empty((B, H, Lq, Dv), dtype=np.float32)


def baseline_style():
    """每一步都新建一个 [B,H,Lq,Lk] 数组。"""
    row_max = np.max(scores64, axis=-1, keepdims=True)
    safe_max = np.where(np.isfinite(row_max), row_max, 0.0)
    weights = np.exp(scores64 - safe_max)                 # ①减法新数组 ②exp新数组
    denominator = np.sum(weights, axis=-1, keepdims=True)
    probabilities = np.divide(weights, denominator,
                              out=np.zeros_like(weights),  # ③又一个新数组
                              where=denominator != 0)
    return np.matmul(probabilities, v).astype(np.float32, copy=False)


def candidate_style():
    """只新建两块：float64 分数表、float32 分数表。"""
    row_max = scores64.max(axis=-1, keepdims=True)
    np.copyto(row_max, 0.0, where=~np.isfinite(row_max))
    scores32 = np.empty(scores64.shape, dtype=np.float32)   # 唯一的 float32 新数组
    np.subtract(scores64, row_max, out=scores32, casting="unsafe")
    np.exp(scores32, out=scores32)                          # 原地
    denominator = scores32.sum(axis=-1, keepdims=True, dtype=np.float32)
    np.matmul(scores32, v, out=out)                         # 写进现成的输出
    np.divide(out, denominator, out=out, where=denominator != 0)  # 原地
    return out


a = clock(baseline_style)
b = clock(candidate_style)
ra = baseline_style()
rb = candidate_style()

print(f"分数表：{scores64.shape}  float64 {scores64.nbytes/1e6:.1f} MB  "
      f"float32 {scores64.nbytes/2e6:.1f} MB")
print()
print("A 基线写法（每步新建）   : %6.2f ms" % a)
print("B 候选写法（out= 复用）  : %6.2f ms" % b)
print("加速                     : %6.2fx" % (a / b))
print("两者结果最大差           : %.2e   （容差 1e-4 + 1e-3*|ref|）"
      % float(np.abs(ra - rb).max()))
print()
print("A 新建的满尺寸数组 : 3 个（减法、exp、zeros_like）")
print("B 新建的满尺寸数组 : 1 个（float32 分数表），其余全部原地")

print()
print("--- 分步拆解（同一块 float64 分数表） ---")


def t(label, fn):
    print("%-28s %6.2f ms" % (label, clock(fn)))


row_max = scores64.max(axis=-1, keepdims=True)
s32 = np.empty(scores64.shape, dtype=np.float32)
np.subtract(scores64, row_max, out=s32, casting="unsafe")   # 真实流程里 exp 的输入 <= 0
s32buf = np.empty_like(s32)                                  # 反复测试用，避免 exp 叠乘
t("exp(float64) 新建", lambda: np.exp(scores64))
t("exp(float32) 原地", lambda: np.exp(s32, out=s32buf))
t("减法到新数组（临时+转换）", lambda: (scores64 - row_max).astype(np.float32))
t("减法融合写 float32", lambda: np.subtract(scores64, row_max, out=s32, casting="unsafe"))
t("纯拷贝 33.6 MB", lambda: np.copyto(s32, scores64, casting="unsafe"))
