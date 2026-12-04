"""第一课：把 attention 拆开，一步一步看见数字。

用法：
    ..\\.venv\\Scripts\\python.exe experiments\\lesson1_attention.py

这个脚本不追求快，只追求"每一行都能对上纸上的公式"。
建议：先读代码，再跑，再改几个数重跑。
"""

import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=120)


def title(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


# --------------------------------------------------------------------------- #
# 第 1 部分：一个 3 个词的例子，手算能对上的那种
# --------------------------------------------------------------------------- #
# 想象 3 个 token，每个 token 用 2 维向量表示（真实模型里是 64 维）。
# q 是"我在找什么"，k 是"我是什么"，v 是"我携带的信息"。
q = np.array([[1.0, 0.0],
              [0.0, 1.0],
              [1.0, 1.0]])
k = np.array([[1.0, 0.0],
              [0.0, 1.0],
              [1.0, 1.0]])
v = np.array([[10.0, 0.0],
              [0.0, 20.0],
              [5.0, 5.0]])

title("第 1 部分：attention 就是'按相似度对 V 做加权平均'")

scores = q @ k.T                      # [3,3]：第 i 行第 j 列 = q_i 和 k_j 的点积
print("S = Q K^T =\n", scores)
print("\n解释：S[0,2] = q0·k2 = 1*1 + 0*1 = 1，说明 token0 和 token2 有点像。")

alpha = 1.0 / np.sqrt(q.shape[-1])    # 默认缩放 1/sqrt(D)
print(f"\nalpha = 1/sqrt(D) = 1/sqrt(2) = {alpha:.4f}")
print("为什么要除 sqrt(D)：D 越大点积越大，softmax 会变得越'尖'，除以 sqrt(D) 让方差回到 1 附近。")

scaled = alpha * scores
print("\nalpha * S =\n", scaled)

row_max = scaled.max(axis=-1, keepdims=True)
print("\n每行最大值 =\n", row_max)
print("softmax 前先减掉它：数学上等价，数值上防止 exp 溢出。")

shifted = scaled - row_max
print("\nS - rowmax =\n", shifted)
print("注意：最大值那一位变成 0，其余都是负数。")

exp = np.exp(shifted)
print("\nexp(S - rowmax) =\n", exp)

p = exp / exp.sum(axis=-1, keepdims=True)
print("\nP = softmax =\n", p)
print("每一行加起来 =", p.sum(axis=-1), "（应该是 1,1,1）")

out = p @ v
print("\nO = P V =\n", out)
print("解释：第 0 行 = 0.40*[10,0] + 0.20*[0,20] + 0.40*[5,5]，就是按权重把 V 混起来。")

# 手算验证第 0 行
manual = p[0, 0] * v[0] + p[0, 1] * v[1] + p[0, 2] * v[2]
print("\n手算第 0 行 =", manual, " 与 numpy =", out[0])

# --------------------------------------------------------------------------- #
# 第 2 部分：减 max 前后完全等价（不是近似）
# --------------------------------------------------------------------------- #
title("第 2 部分：减 max 不改变结果，只改变数值稳定性")
p2 = np.exp(scaled) / np.exp(scaled).sum(axis=-1, keepdims=True)
print("不减 max 的 softmax =\n", p2)
print("最大差异 =", np.abs(p - p2).max(), "（应该是 0 或 1e-16 量级）")

print("\n但如果 logit 很大：")
huge = np.array([[1000.0, 1001.0, 1002.0]])
print("exp(huge) =", np.exp(huge), " → 上溢成 inf，inf/inf = nan")
m = huge.max(axis=-1, keepdims=True)
print("先减 max 再 exp =", np.exp(huge - m), " → 正常")

# --------------------------------------------------------------------------- #
# 第 3 部分：float32 到底在哪一步坏掉
# --------------------------------------------------------------------------- #
title("第 3 部分：为什么全 float32 会错（两个独立原因）")

print("原因 A：float32 的'间距'。")
big = np.float32(12800.0)
print(f"  float32(12800.0) = {big!r}")
print(f"  它旁边能表示的下一个数 = {np.nextafter(big, np.float32(1e9))!r}")
print(f"  间距 = {np.nextafter(big, np.float32(1e9)) - big}")
print("  12800 附近的间距约 1e-3。如果两个 logit 只差 1e-4，")
print("  它们在 float32 里是同一个数 —— 信息在'存储'时就丢了。")

a = np.float32(12800.0)
b = np.float32(12800.0001)
print(f"  float32(12800.0) == float32(12800.0001) ? {a == b}")

print("\n  但减掉行最大值之后：")
x = np.float32(12800.0) - np.float32(12800.0)
y = np.float32(12800.0001) - np.float32(12800.0)
print(f"  两个差值：{x!r}, {y!r}（仍然分不开，因为减法发生在 float32 里）")
print("  所以必须：在 float64 里减完，再转 float32。")

print("\n原因 B：float32 累加误差。")
rng = np.random.default_rng(0)
qq = rng.uniform(-10, 10, 64).astype(np.float32)
kk = rng.uniform(-10, 10, 64).astype(np.float32)
dot32 = np.float32(0)
for i in range(64):
    dot32 = np.float32(dot32 + qq[i] * kk[i])
dot64 = np.dot(qq.astype(np.float64), kk.astype(np.float64))
print(f"  float32 累加 = {dot32!r}")
print(f"  float64 累加 = {dot64!r}")
print(f"  误差 = {abs(float(dot32) - dot64):.2e}")
print("  长度 64、值域 10 的点积，float32 误差约 1e-5~1e-4；")
print("  两个 key 的 logit 只差这么多时，softmax 的权重就会明显改变。")

# --------------------------------------------------------------------------- #
# 第 4 部分：causal 掩码在做什么
# --------------------------------------------------------------------------- #
title("第 4 部分：causal 掩码 = 第 i 行只能看 j <= i")
L = 4
tri = np.arange(L)[None, :] > np.arange(L)[:, None]
print("要屏蔽的位置 (j > i) =\n", tri.astype(int))
s = np.zeros((L, L))
s[tri] = -np.inf
print("\n加掩码后的 S =\n", s)
print("exp(-inf) = 0，所以被屏蔽的位置权重恰好是 0，不参与输出。")
print("既然贡献恰好是 0，那'根本不计算它'和'算了再屏蔽'结果完全一样——")
print("这就是 causal 分块能省一半工作的原理。")

print("\n第 5 部分预告：把上面的 L 换成 1024、把 3 个 token 换成 4 个头，")
print("就是 candidate.py 要处理的东西；区别只是它用 float64 算到'减 max'为止。")
