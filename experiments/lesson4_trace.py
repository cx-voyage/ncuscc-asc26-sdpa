"""第四课：用一个 2x3 的最小例子，把 sdpa 每一步的真实数组打印出来。

运行：
    ..\\.venv\\Scripts\\python.exe experiments\\lesson4_trace.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import candidate as C  # noqa: E402

np.set_printoptions(precision=4, suppress=True, linewidth=110)


def show(name, x):
    x = np.asarray(x)
    print(f"  {name:<26} shape={x.shape} dtype={x.dtype}")
    print("   ", str(x).replace("\n", "\n    "))


def rule(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------------------- #
# 最小例子：1 个 batch、1 个头、2 个 query、3 个 key、每个词 2 维
# --------------------------------------------------------------------------- #
q = np.array([[[[1.0, 0.0],
                [0.0, 1.0]]]], dtype=np.float32)          # [1,1,2,2]
k = np.array([[[[1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0]]]], dtype=np.float32)          # [1,1,3,2]
v = np.array([[[[1.0, 10.0],
                [2.0, 20.0],
                [3.0, 30.0]]]], dtype=np.float32)         # [1,1,3,2]

rule("0. 输入（B=1, H=1, Lq=2, Lk=3, D=2, Dv=2）")
show("q", q[0, 0])
show("k", k[0, 0])
show("v", v[0, 0])

# --------------------------------------------------------------------------- #
rule("1. alpha = 1/sqrt(D)，D = q.shape[-1] = 2")
D = q.shape[-1]
alpha = 1.0 / np.sqrt(D)
print(f"  D = {D}")
print(f"  alpha = 1/sqrt({D}) = {alpha:.6f}")
print(f"  如果调用者传 scale，就用调用者的值（题目允许 |scale| <= 10）")

rule("2. q64 = q.astype(float64)，然后 q64 *= alpha（原地）")
q64 = q.astype(np.float64)
show("q64（乘 alpha 之前）", q64[0, 0])
q64 *= alpha
show("q64（乘 alpha 之后）", q64[0, 0])

rule("3. k64t = swapaxes(k.astype(float64), -1, -2)")
k64t = np.swapaxes(k.astype(np.float64), -1, -2)
show("k64（转置前）", k.astype(np.float64)[0, 0])
show("k64t（转置后）", k64t[0, 0])
print("  注意：swapaxes 不搬数据，只是换了个读法，shape 从 [Lk,D] 变成 [D,Lk]")

rule("4. 通用路径第一句：scores = matmul(q64, k64t)")
scores = np.matmul(q64, k64t)
show("scores", scores[0, 0])
print("  推导：")
print("    第 0 行 = [1*0.7071+0*0, 1*0+0*1, 1*0.7071+0*1] =", scores[0, 0, 0])
print("    第 1 行 = [0*0.7071+1*0, 0*0+1*1, 0*0.7071+1*1] =", scores[0, 0, 1])

# --------------------------------------------------------------------------- #
rule("5. _finish 第 1 步：row_max = max(axis=-1, keepdims=True)")
row_max = scores.max(axis=-1, keepdims=True)
show("row_max", row_max[0, 0])
print("  axis=-1 表示在最后一维（3 个 key）里找最大值；keepdims 让它保持 4 维")

rule("6. _finish 第 2 步：把 -inf 换成 0（这个例子里没有 -inf，所以不变）")
print("  np.isfinite(row_max) =", np.isfinite(row_max).ravel())
print("  ~np.isfinite(row_max) =", (~np.isfinite(row_max)).ravel())
np.copyto(row_max, 0.0, where=~np.isfinite(row_max))
show("row_max（处理后）", row_max[0, 0])

rule("7. _finish 第 3 步：减最大值，同时转 float32")
scores32 = np.empty(scores.shape, dtype=np.float32)
np.subtract(scores, row_max, out=scores32, casting="unsafe")
show("scores32", scores32[0, 0])
print("  第 0 行：[0.7071,0,0.7071] - 0.7071 = [0, -0.7071, 0]")
print("  第 1 行：[0,0.7071,0.7071] - 0.7071 = [-0.7071, 0, 0]")

rule("8. _finish 第 4 步：exp（原地）")
np.exp(scores32, out=scores32)
show("exp 之后", scores32[0, 0])
print(f"  exp(0) = 1, exp(-0.7071) = {np.exp(-0.7071):.4f}")

rule("9. _finish 第 5 步：denominator = sum(axis=-1)")
denominator = scores32.sum(axis=-1, keepdims=True, dtype=np.float32)
show("denominator", denominator[0, 0])
print("  第 0 行和 = 1 + 0.4931 + 1 =", denominator[0, 0, 0, 0])
print("  第 1 行和 = 0.4931 + 1 + 1 =", denominator[0, 0, 1, 0])
print("  分母 >= 1：因为最大项 exp(0)=1 一定在")

rule("10. _finish 第 6 步：result = matmul(P, v)，写进 out")
out = np.empty((1, 1, 2, 2), dtype=np.float32)
np.matmul(scores32, v, out=out)
show("P @ V（除之前）", out[0, 0])

rule("11. _finish 第 7 步：除以分母（原地，跳过分母为 0 的行）")
print("  where=denominator != 0 ->", (denominator != 0).ravel())
np.divide(out, denominator, out=out, where=denominator != 0)
show("最终输出", out[0, 0])
print("  第 0 行：[4.9862/2.4931, 49.862/2.4931] = [2, 20]")

# --------------------------------------------------------------------------- #
rule("12. 用真实的 candidate.sdpa 跑同一个例子，验证上面没算错")
real = C.sdpa(q, k, v)
show("candidate.sdpa 输出", real[0, 0])
print("  与手算一致：", np.allclose(real, out))

# --------------------------------------------------------------------------- #
rule("13. bool mask 路径：mask = [[T,F,T],[F,T,T]]")
mask = np.array([[[[True, False, True],
                   [False, True, True]]]])
scores2 = np.matmul(q64, k64t)
print("  mask 的 shape：", mask.shape)
print("  broadcast_to(mask, scores.shape) 的 shape：",
      np.broadcast_to(mask, scores2.shape).shape, "（视图，不复制内存）")
blocked = ~np.broadcast_to(mask, scores2.shape)
show("blocked = ~mask（True 表示要屏蔽）", blocked[0, 0])
C._apply_bool_mask(scores2, mask, False)
show("写 -inf 之后", scores2[0, 0])
print("  注意：True 的位置保留，False 的位置变成 -inf")

# --------------------------------------------------------------------------- #
rule("14. causal 路径（无 mask）：只看 j <= i")
scores3 = np.matmul(q64, k64t)
C._apply_bool_mask(scores3, None, True)
show("causal 之后", scores3[0, 0])
print("  形状是 2x3：第 0 行只保留 j=0；第 1 行保留 j=0,1")
print("  所以 j=2 那一列对这两行都不可见 -> 分块时根本不算它")

# --------------------------------------------------------------------------- #
rule("15. 分块路径 trace：CAUSAL_BLOCK=1（每块 1 行）")
C.CAUSAL_BLOCK = 1
Lq, Lk, Dv = q.shape[2], k.shape[2], v.shape[3]
out2 = np.empty((1, 1, Lq, Dv), dtype=np.float32)
for i0 in range(0, Lq, C.CAUSAL_BLOCK):
    i1 = min(i0 + C.CAUSAL_BLOCK, Lq)
    k1 = min(i1, Lk)
    print(f"\n  块: i0={i0} i1={i1} k1={k1}")
    bs = np.matmul(q64[:, :, i0:i1, :], k64t[..., :k1])
    show("  block_scores（掩码前）", bs[0, 0])
    if k1 > i0 + 1:
        rows = np.arange(i0, i1)[:, None]
        cols = np.arange(k1)[None, :]
        print("    需要掩码：cols > rows =")
        print("   ", (cols > rows).astype(int))
        np.copyto(bs, -np.inf, where=cols > rows)
        show("  block_scores（掩码后）", bs[0, 0])
    else:
        print("    不需要掩码（k1 <= i0+1）")
    C._finish(bs, v[:, :, :k1, :], out=out2[:, :, i0:i1, :])
    show(f"  写完这块之后 out[{i0}:{i1}]", out2[0, 0, i0:i1])
    print("    （其他行还没写，仍是 np.empty 的垃圾值，这是正常的）")

print("\n  分块结果 == 整表 causal 结果：", np.allclose(out2, C.sdpa(q, k, v, is_causal=True)))

rule("16. 分块路径 trace：CAUSAL_BLOCK=2（一整块，2 行）")
C.CAUSAL_BLOCK = 2
out3 = np.empty((1, 1, Lq, Dv), dtype=np.float32)
i0, i1, k1 = 0, 2, 2
bs = np.matmul(q64[:, :, i0:i1, :], k64t[..., :k1])
show("block_scores（2x2，掩码前）", bs[0, 0])
rows = np.arange(i0, i1)[:, None]
cols = np.arange(k1)[None, :]
mask2 = cols > rows
print("   cols > rows =")
print("   ", mask2.astype(int))
np.copyto(bs, -np.inf, where=mask2)
show("block_scores（掩码后）", bs[0, 0])
C._finish(bs, v[:, :, :k1, :], out=out3[:, :, i0:i1, :])
show("out", out3[0, 0])
print("  第 0 行 [0.7071, 0]：对角线上方那个 0 被写成 -inf 了")
C.CAUSAL_BLOCK = 128

# --------------------------------------------------------------------------- #
rule("17. 加法 mask：正常值")
add = np.array([[[[0.5, 0.5, 0.5],
                  [0.5, 0.5, 0.5]]]], dtype=np.float32)
scores4 = np.matmul(q64, k64t)
print("  mask.max() =", add.max(), " mask.min() =", add.min())
C._additive_mask(scores4, add)
show("加法之后", scores4[0, 0])
print("  每个位置 +0.5；数学上 softmax 不变（整体平移），但题目要求照做")

rule("18. 加法 mask：全 -inf（真实 bug 的场景）")
allneg = np.full((1, 1, 2, 3), -np.inf, dtype=np.float32)
scores5 = np.matmul(q64, k64t)
print("  mask.max() =", allneg.max(), " isneginf(min) =", np.isneginf(allneg.min()))
C._additive_mask(scores5, allneg)
show("加法之后", scores5[0, 0])
print("  finite.any() = False -> 直接 copyto(-inf)，整张表变 -inf")
res = C._finish(scores5, v)
show("_finish 的输出（题目要求全 0）", res[0, 0])

print("\n  【如果按旧写法直接 return scores（不加 -inf）】")
scores6 = np.matmul(q64, k64t)
res_bug = C._finish(scores6, v)
show("旧写法的输出", res_bug[0, 0])
print("  分数表原封不动 -> softmax 正常 -> 输出不是全 0，错误")
print("  而题目要求：全屏蔽行必须输出精确的 0。")

rule("19. 用真实入口验证三种 mask 组合")
print("  bool mask      ->", C.sdpa(q, k, v, attn_mask=mask)[0, 0].ravel())
print("  bool + causal  ->", C.sdpa(q, k, v, attn_mask=mask, is_causal=True)[0, 0].ravel())
print("  加法全 -inf    ->", C.sdpa(q, k, v, attn_mask=allneg)[0, 0].ravel())
print("  纯 causal      ->", C.sdpa(q, k, v, is_causal=True)[0, 0].ravel())
