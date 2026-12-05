"""第二课：softmax 那 5 行代码，一步一步打印出来。

运行：
    ..\\.venv\\Scripts\\python.exe experiments\\lesson2_softmax.py

每一段都对应 candidate.py 里 _finish() 的一行。建议边看输出边对照源码。
"""
import numpy as np

np.set_printoptions(precision=6, suppress=True, linewidth=120)

print("=" * 78)
print("第 0 步：一个 2 行的分数表（第 0 行被完全屏蔽，第 1 行正常）")
print("=" * 78)
scores64 = np.array([[-np.inf, -np.inf],
                     [1.0, 2.0]], dtype=np.float64)
print("scores64 =")
print(scores64)
print("shape =", scores64.shape, " dtype =", scores64.dtype)

print()
print("=" * 78)
print("第 1 步：scores64.max(axis=-1, keepdims=True)")
print("=" * 78)
row_max = scores64.max(axis=-1, keepdims=True)
print("row_max =")
print(row_max)
print("shape =", row_max.shape, "   <- 最后一维保留成 1，方便广播")
print()
print("对比：不加 keepdims 会得到 shape", scores64.max(axis=-1).shape)
print("      对非方阵（Lq != Lk）就会广播失败；对 512x1024 一定报错。")

print()
print("=" * 78)
print("第 2 步：np.copyto(row_max, 0.0, where=~np.isfinite(row_max))")
print("=" * 78)
print("np.isfinite(row_max) =")
print(np.isfinite(row_max))
print("~np.isfinite(row_max) =")
print(~np.isfinite(row_max))
np.copyto(row_max, 0.0, where=~np.isfinite(row_max))
print("替换之后 row_max =")
print(row_max)
print("为什么：-inf - (-inf) 会变成 NaN，而题目要求全屏蔽行输出 0。")

print()
print("=" * 78)
print("第 3 步：减最大值，同时转成 float32")
print("=" * 78)
scores32 = np.empty(scores64.shape, dtype=np.float32)
np.subtract(scores64, row_max, out=scores32, casting="unsafe")
print("scores32 =")
print(scores32)
print("shape =", scores32.shape, " dtype =", scores32.dtype)

print()
print("=" * 78)
print("第 4 步：exp（原地）")
print("=" * 78)
np.exp(scores32, out=scores32)
print("scores32 =")
print(scores32)

print()
print("=" * 78)
print("第 5 步：按行求和（分母）")
print("=" * 78)
denom = scores32.sum(axis=-1, keepdims=True, dtype=np.float32)
print("denom =")
print(denom)

print()
print("=" * 78)
print("第 6 步：乘 V，再除以分母（分母为 0 的行保持 0）")
print("=" * 78)
v = np.array([[1.0], [1.0]], dtype=np.float32)
result = scores32 @ v
print("乘 V 之后 =")
print(result)
np.divide(result, denom, out=result, where=denom != 0)
print("除以分母之后 =")
print(result)
print("第 0 行是全 0（正确），第 1 行是 [1.0]（两个概率加权和）。")

print()
print("=" * 78)
print("实验 A：为什么不能在减最大值之前转 float32")
print("=" * 78)
s = np.array([10000.1, 10000.4], dtype=np.float64)
s32 = s.astype(np.float32)
print("真实值        :", s)
print("float32 存成  :", s32.astype(np.float64))
print("存储误差      :", s32.astype(np.float64) - s)
d64 = s - s.max()
d32 = s32 - s32.max()
print("float64 的指数:", d64)
print("float32 的指数:", d32, "   <- 差 7.8e-4")

p64 = np.exp(d64); p64 /= p64.sum()
p32 = np.exp(d32.astype(np.float64)); p32 /= p32.sum()
print("概率 float64  :", p64)
print("概率 float32  :", p32)
print("概率绝对误差  :", p32 - p64)

for name, vv in (("v=[0,1]", np.array([0.0, 1.0])), ("v=[1,-1]", np.array([1.0, -1.0]))):
    o64 = float(p64 @ vv)
    o32 = float(p32 @ vv)
    tol = 1e-4 + 1e-3 * abs(o64)
    print(f"{name}: O_ref={o64:+.9f} O_32={o32:+.9f} "
          f"err={abs(o32-o64):.3e} tol={tol:.3e} err/tol={abs(o32-o64)/tol:.2f}")
print("v=[1,-1] 时误差被放大 2 倍，直接超过容差 —— 这就是全 float32 会失败的原因。")

print()
print("=" * 78)
print("实验 B：alpha 乘在 q 上，而不是 scores 上")
print("=" * 78)
Lq, Lk, D = 1024, 1024, 64
print(f"q     元素数 = Lq*D      = {Lq}*{D} = {Lq*D:,}")
print(f"scores 元素数 = Lq*Lk    = {Lq}*{Lk} = {Lq*Lk:,}")
print(f"倍数 = Lk/D = {Lk}/{D} = {Lk//D}")
print("数学上 alpha*(QK^T) == (alpha*Q)K^T，所以可以挪到小的一边。")
