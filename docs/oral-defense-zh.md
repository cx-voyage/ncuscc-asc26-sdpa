# 答辩包：SDPA CPU 优化（中文）

> 用途：无 AI 答辩（30 分）。目标不是背稿，而是**能指着代码讲、能现场改、能被追问**。
> 用法：先读「一、五分钟总述」建立骨架 → 再逐段读「二、逐行讲解」→ 用「三、必答题」自测 →
> 「四、现场改题演练」亲手做一遍（这一步最重要）→ 「五、白板推导」练手写 → 「六、自检清单」打分。

---

## 一、五分钟总述（先把这个讲顺）

**一句话**：基线全程 float64；我把它改成"只在必要的地方用 float64"，其余全用 float32，速度 2.5 倍，且 1400 组对抗输入零失败。

**三段式**：

1. **问题**：`O = softmax(α·QKᵀ + mask)·V`，输入 float32，允许误差 `1e-4 + 1e-3·|O_ref|`，基线是 float64。
2. **发现**：全 float32 能到 3.9 倍，但会错。我做了 7 族对抗输入 ×200 组，全 float32 有 **38% 超容差，最差 490 倍**。定位到两个独立原因：
   - QKᵀ 用 float32 **累加**，点积误差传到 logit；
   - logit 量级到 1e4 时，float32 **存储**间距约 1e-3，近 ties 的差值直接被抹掉。
3. **方案**：float64 只保留到"减掉行最大值"为止（这一行 `np.subtract(scores64, row_max, out=scores32)` 是关键），之后 exp / sum / PV / 除法全 float32。结果 2.53 倍，最差误差只用掉容差的 0.89%（111 倍余量）。

**为什么不是 3.9 倍**：那 1.4 倍是"正确性的价格"，我把 3.9 倍的版本留在 `variants/v2_inplace.py` 里做对照，随时可以现场演示它错在哪。

---

## 二、逐行讲解 `candidate.py`

> 讲的时候按"这块解决什么问题 → 代码怎么写 → 代价是什么"三段讲，不要逐字念代码。

### 2.1 文件头与常量（第 27–36 行）

```python
VALIDATE_INPUTS = True
CAUSAL_BLOCK = 128
```

- `VALIDATE_INPUTS`：和 baseline 保持同样的输入契约（类型、维度、有限性、scale 范围）。消融实验测过，关掉只快 3%，在噪声内，所以保留。
- `CAUSAL_BLOCK = 128`：causal 快速路径的行块大小。**这是扫出来的**：16/32/64/128/256/512/1024 都试过（`experiments/scratch_causal_block.py`），64–256 在噪声内等价，128 是"对角线块浪费"和"BLAS 效率"的折中。0 表示关闭快速路径。

### 2.2 `_validate`（42–57 行）

逐项检查，和 baseline 的报错规则一致：

- 必须是 `np.ndarray` 且 `dtype == float32`（不接受 float64 输入）；
- 4 维、每维 > 0；
- 全部有限（`np.isfinite(x).all()`）；
- `q.shape[:2] == k.shape[:2] == v.shape[:2]`（B、H 一致）；
- `q.shape[-1] == k.shape[-1]`（D 一致），`k.shape[-2] == v.shape[-2]`（Lk 一致）；
- `scale` 有限且 `|scale| <= 10`。

**会被问**："为什么限制 scale 到 10？"——题目输入域这么定义的，基线也这么拒绝；不是我加的限制。

**注意**：`np.isfinite(x).all()` 对 1e7 个元素是一整遍扫描，这是校验的成本，已量化（3%）。

### 2.3 `_additive_mask`（63–91 行）

```python
maximum = mask.max()
minimum = mask.min()
if np.isnan(maximum) or np.isnan(minimum) or maximum > 1e4:
    raise ValueError(...)
if minimum < -1e4:
    if not np.isneginf(minimum):
        raise ValueError(...)
    finite = np.isfinite(mask)
    if not finite.any():
        return scores          # 整个 mask 都是 -inf：所有行全掩码
    if np.where(finite, mask, 0.0).min() < -1e4:
        raise ValueError(...)
np.add(scores, mask, out=scores, casting="unsafe")
```

**这块在解决什么**：baseline 校验 additive mask 时这样写：

```python
finite = np.isfinite(mask)        # 一个全尺寸 bool 数组
vals = mask[finite]               # 又一次压缩拷贝
if not np.all((vals <= 1e4) & (vals >= -1e4)): raise ...
```

对 `[1,1,1024,1024]` 的 mask，这些临时数组各有几 MB，比它要保护的加法还贵。

**我的做法**：用两次归约（max/min）回答同样的问题：
- `max > 1e4` 或 NaN → 拒绝（`+inf` 也会落进 `> 1e4`，正好符合规格）；
- `min < -1e4` 且不是 `-inf` → 拒绝；
- 只有"确实含有 -inf"时才走慢路径，且慢路径里把 -inf 换成 0 再查一次，避免掩盖有限值越界。

**为什么加法用 `casting="unsafe"` 且结果仍是 float64**：`scores` 是 float64，`mask` 可能是 float32/float64，`out=scores` 让结果留在 float64 缓冲里；`unsafe` 只是允许 dtype 不同，不改变精度（float32 mask 加到 float64 上会被提升）。

**为什么 mask 必须在 float64 上相加**：如果 scores 已经是 float32，加一个 1e4 的偏移会再次落入"间距 1e-3"的坑。所以顺序是：**先加 mask（float64）→ 再减行最大值 → 再转 float32**。

**边界：整个 mask 全是 `-inf` 时怎么办？（这是答辩的一个好故事）**

准备答辩时我逐行核对，发现这里原本写的是 `return scores`——注释说"所有行保持全掩码"，但 `scores` 根本没被加 `-inf`！后果是：全 `-inf` 的 additive mask 会输出**正常 softmax**，而基线和规格要求全 0。我当场构造输入验证：参考输出全 0，我的输出是 `[0.36, 0.96, -0.22, 1.08]`，确实是 bug。

修法很简单：不是"返回原值"，而是**把缓冲区整体写成 `-inf`**：

```python
if not finite.any():
    np.copyto(scores, -np.inf)   # 全 -inf → 后面自然得到全 0 行
    return scores
```

并且给 check 补了两个用例：`mask_all_neginf`（additive 全 -inf）和 `bool_all_false`（布尔全 False）。现在 35/35 全过。

**这个故事要主动讲**：它说明我不是背代码，而是真的逐行推过边界；也说明"全掩码行输出 0"这条路径有两个入口（bool 全 False、additive 全 -inf），只测一个不够。

### 2.4 `_apply_bool_mask`（94–108 行）

```python
blocked = ~np.broadcast_to(mask, scores.shape)   # 视图 + 一次取反
if is_causal:
    tri = np.arange(Lk)[None, :] > np.arange(Lq)[:, None]
    blocked = tri if blocked is None else (blocked | tri)
np.copyto(scores, -np.inf, where=blocked)
```

- `broadcast_to` 是视图，0 拷贝；取反 `~` 产生一个 bool 数组（这是唯一分配）。
- causal 三角用广播比较生成，`(Lq, Lk)` 的 bool；和 bool mask 用 `|` 合并成**一次** `copyto`。
- 用 `copyto(..., -inf, where=...)` 而不是 `np.where`：`np.where` 会再分配一个全尺寸结果并拷贝，`copyto` 只写命中的位置。

**为什么用 -inf 而不是 -1e9**：`-inf` 在语义上就是"概率为 0"，并且能和"数值很小但合法"的 logit 区分开；基线和规格都用 `-inf`。减完行最大值后 `-inf - finite = -inf`，`exp(-inf) = 0`，行为确定。

### 2.5 `_finish`（114–136 行）——全文最关键的 20 行

```python
row_max = scores64.max(axis=-1, keepdims=True)
np.copyto(row_max, 0.0, where=~np.isfinite(row_max))

scores = np.empty(scores64.shape, dtype=np.float32)
np.subtract(scores64, row_max, out=scores, casting="unsafe")
np.exp(scores, out=scores)

denominator = scores.sum(axis=-1, keepdims=True, dtype=np.float32)
result = np.matmul(scores, v, out=out)
np.divide(result, denominator, out=result, where=denominator != 0)
```

逐句：

1. **`row_max` 在 float64 上取**：此时 scores 还是 float64，最大值精度足够。
2. **全掩码行的特判**：如果一行全被屏蔽，`row_max = -inf`；下一行 `-inf - (-inf) = NaN`，`exp(NaN) = NaN`，整行污染。把这种 `-inf` 改成 0：于是每个元素是 `-inf - 0 = -inf`，`exp(-inf) = 0`，分母 0，最后 `where=denominator != 0` 跳过除法，结果行保持 0（`np.empty` 后被 matmul 写成 0）。**这就是"全掩码行输出全 0"的实现**。
   - 为什么不用 `np.nan_to_num`？会多一遍全尺寸扫描；`copyto` 只改 `[B,H,Lq,1]`，极小。
3. **`np.empty` + `np.subtract(..., out=scores)`**：一次遍历同时完成"减最大值"和"float64→float32 转换"，且不分配中间数组。这是整个方案的核心：**永远不要把原始量级的 logit 存成 float32**。
4. **`exp` 原地**：`out=scores`，无分配。
5. **`sum(dtype=float32)`**：显式指定，避免 NumPy 的求和 dtype 提升规则带来意外（也表明我知道这里用 float32 是经过分析的）。
6. **`matmul(scores, v, out=out)`**：sgemm，直接写进预分配的输出块（causal 路径会传 `out=out[i0:i1]` 切片）。
7. **`divide(..., where=denominator != 0)`**：归一化后置。为什么不在 `P` 上除？`P` 是 `[.., Lq, Lk]`，结果是 `[.., Lq, Dv]`，后者元素少 `Lk/Dv = 16` 倍，而且少一遍全尺寸读写。

**同时讲清楚等价性**：`(P/s)·V == (P·V)/s`，因为 `s` 是每行的标量。

### 2.6 `_causal_attention`（142–169 行）

```python
for i0 in range(0, Lq, block):
    i1 = min(i0 + block, Lq)
    k1 = min(i1, Lk)
    block_scores = np.matmul(q64[:, :, i0:i1, :], k64t[..., :k1])
    if k1 > i0 + 1:
        rows = np.arange(i0, i1)[:, None]
        cols = np.arange(k1)[None, :]
        np.copyto(block_scores, -np.inf, where=cols > rows)
    _finish(block_scores, v[:, :, :k1, :], out=out[:, :, i0:i1, :])
```

**几何**：第 i 行只能看 key j ≤ i（causal）。处理行块 `[i0, i1)` 时，最大的 i 是 `i1-1`，所以 key 只需要到 `i1-1`，即取前缀 `k1 = min(i1, Lk)` 个 key。

- **两个矩阵乘都变小**：QKᵀ 是 `block × k1 × D`，PV 是 `block × k1` 乘 `k1 × Dv`。不是只省 softmax。
- **只有跨对角线的块才需要建掩码**：如果 `k1 <= i0+1`，这个块的所有列都 ≤ i0 ≤ 该块每一行的行号，全部合法，跳过掩码。
- **`Lq < Lk` 时省得更多**：行号最大只到 `Lq-1`，所以 key 的 `j ≥ Lq` 那些列**永远不可能被任何一行看到**，根本不计算。512×1024 时只算了整张表的 31%（16.4 万 / 52.4 万），而基线把 100% 都算了——这就是它 5.46 倍的来源（512×512 causal 只有 3.24 倍，因为那张表只省掉 56%）。
- **注意别讲错**：512×1024 的每个块**仍然要建对角掩码**（`k1 = i1`，块内依然有 `j > i`）。省的是"永远看不到的列"，不是"掩码消失了"。
- **`k1 == 0` 的 continue**：理论上 `Lk >= 1`，`i1 >= 1`，所以 `k1 >= 1`；防御性写法。
- **`out` 预分配**：`np.empty((B,H,Lq,Dv), float32)`，`_finish(..., out=out[..., i0:i1, :])` 直接写切片，避免每块再分配、再拼接。

**为什么结果和全矩阵掩码一致（逐位相同）**：被跳过的项是 `exp(-inf) = 0`，在 `P·V` 里贡献恰好 0；分母里也恰好贡献 0。所以不是"近似省略"，是**精确省略**。

**为什么非 causal 不分块**：做了 A/B，512/1024/2048 上分别是 0.94×/0.86×/1.01×，更慢。原因：GEMM 的 M 变小，BLAS 效率下降的损失大于缓存局部性的收益；而且硬件预取本来就能顺序流式读取。

### 2.7 `sdpa` 主函数（175–208 行）

执行顺序（**这个顺序本身就是知识点**）：

1. 校验；
2. `alpha = 1/sqrt(D)`（或用户给的 `scale`）；
3. `q64 = q.astype(float64)`，`q64 *= alpha` —— **缩放折叠到 Q**：Q 有 `Lq·D` 个元素，scores 有 `Lq·Lk` 个，后者是前者的 16 倍；且乘在点积前不引入额外舍入。
4. `k64t = swapaxes(k.astype(float64), -1, -2)` —— 只转置视图，不拷贝。
5. **causal 且无 mask** → 走 `_causal_attention` 快速路径；
6. 否则 `scores = q64 @ k64t`（float64 dgemm）；
7. 掩码：bool → `_apply_bool_mask`；additive → 先 `_additive_mask`（float64 相加），若同时 causal 再叠加三角掩码；类型不对 → `TypeError`；
8. `_finish(scores, v)`。

**为什么 causal + mask 不走快速路径**：快速路径靠"只算前缀 key"跳过被屏蔽的部分，但 additive mask 可能在任意位置屏蔽，无法预先界定关键范围；强行合并会让代码复杂且容易错。此时的正确做法是"全矩阵 + 两个掩码"，仍然正确，只是少赚一点。

**非连续输入**：`astype` 一定产生连续的新数组；`swapaxes` 出来的是视图，但 `np.matmul` 接受非连续输入（必要时内部处理）。所以 `q` 是转置视图也能正确工作。

---

## 三、必答题（按被问概率排序）

### Q1：为什么不直接用 float32？不是能快 3.9 倍吗？

因为**错**。我用 7 族对抗输入各 200 组，共 1400 组，按 `1e-4 + 1e-3|ref|` 判：

| 实现 | 失败数 | 最差/容差 |
|---|---|---|
| 基线（全 f64） | 0/1400 | 0.0001 |
| 我的方案 | 0/1400 | 0.0089 |
| 全 f32（保留 baseline 结构） | 381/1400（27%） | 490× |
| 全 f32 + in-place | 534/1400（38%） | 490× |

而且不是只在极端输入错：普通均匀分布那族，f32 也失败 6–7/200。评委随便抽一组就可能中。

### Q2：为什么 float64 必须保持到"减掉行最大值"之后？

两个独立原因，缺一不可：

1. **累加误差**：`QKᵀ` 是长度 D 的点积，float32 单位舍入 `u = 2⁻²⁴ ≈ 6e-8`，误差约 `u·α·Σ|q_d k_d|`。在 `|q|,|k|≤10, D=64, α=0.125` 下约 `5e-5`。两个 logit 差 5e-5，概率就能明显移动。
2. **存储误差**：logit 到 1e4 量级时，float32 的间距是 `2¹³ × 2⁻²⁴ = 2⁻¹¹ ≈ 4.9e-4`。两个差 1e-4 的 logit 在 float32 里**根本存不成两个不同的数**。这不是算得准不准的问题，是表示不了。

减掉行最大值之后，剩下的数在 `[-∞, 0]`，量级 O(1)–O(30)，float32 的绝对误差约 `2e-6`，比容差小两个数量级。**所以"减 max"不只是数值稳定技巧，它是精度分界的充要条件。**

### Q3：为什么 exp 之后的 sum 和 PV 可以用 float32？

因为此时所有量都 ≤ 1：
- 概率在 [0,1]，行和是 Lk 个 [0,1] 数相加，相对误差 `O(u·log Lk) ≈ 1e-6`；
- `PV` 是 Lk 个"概率 × 值(|v|≤10)"相加，绝对误差 `O(u·Lk·10) ≈ 1e-5`，比容差下限 `1e-4` 还小一个量级。
- 实验验证：把尾部（sum、PV、除法）改成 float64，最终误差变化 < 1%。

### Q4：全掩码行为什么要 `copyto(row_max, 0.0, where=~isfinite(row_max))`？

一行全被屏蔽时 `row_max = -inf`。如果直接减：`-inf - (-inf) = NaN`，`exp(NaN) = NaN`，整行变 NaN，再乘 V 全是 NaN。
把这个 `-inf` 改成 0 后：`-inf - 0 = -inf`，`exp(-inf) = 0`，分母 0，`divide(..., where=denom != 0)` 跳过，结果保持 0。**一行代码同时处理了 -inf 和 NaN 两种情况**（`~isfinite` 也覆盖 +inf 和 NaN，虽然正常路径不会出现）。

### Q5：为什么用 `-inf` 而不是 `-1e9`？

`-1e9` 减掉行最大值后仍是 `-1e9` 量级，`exp(-1e9)` 下溢为 0，结果"碰巧"对；但它和"合法的极小 logit"无法区分，而且如果一行全是 `-1e9`，`row_max = -1e9`，减完是 0，`exp(0)=1`，分母 = Lk，输出是 V 的均值——**错**。`-inf` 不会被"减最大值"变成有限值，语义上是真正的"概率 0"。这也是基线用的表示。

### Q6：为什么非 causal 不做 cache blocking？明明 16 MB 放不进 8 MB L3。

做了，更慢。512/1024/2048 三个尺寸，块大小 64–512，最好也只有 0.94×/0.86×/1.01×。原因：把 GEMM 的 M 切小会损失 BLAS 效率，比缓存收益大；而且 NumPy 的逐元素操作是顺序流式访问，硬件预取已经够好。**这是一个"看起来应该有用、实测没用"的负结果，我把它写进报告，因为负结果也是结果。**

### Q7：为什么 64×64 只有 1.49 倍？

那个尺寸总计算量只有约 4 MFLOP，但一次调用要发起 8 次左右的 head-level NumPy/BLAS GEMM 调用（2 个 batched GEMM × 4 个 head），每次固定开销约 20 µs（Python 调度 + BLAS 初始化 + 参数检查）。固定开销占了大头，而基线和我付的是**同一份**固定开销，所以比值被拉低。要再快只能减少调用次数（融合 kernel）或用编译器，这在"NumPy only"的规则下不允许。**我没有为了好看把它从 benchmark 里删掉。**

### Q8：线程数怎么选的？为什么 1 线程和 4 线程差不多？

线程数在 `import numpy` **之前**通过环境变量设置（OpenBLAS 只在加载时读一次）。1/2/4/8 都测过，加速比基本持平（2.4–2.6×），因为两边调的是同一个 BLAS，线程数改变绝对时间、不改变比值。所以我不宣称"多线程优化"，收益来自算法和数据类型。

### Q9：会不会修改输入？会不会缓存结果？

不会。所有输入都先 `astype` 成新数组；checker 在每次调用后断言输入数组未被修改。没有任何按 shape/内容缓存的分支。基准测试每次用**新生成的输入**，且每次计时后都重新校验结果。

### Q10：为什么加法 mask 要在 float64 上加？

因为 mask 可以有 1e4 量级的偏移。如果 scores 已经是 float32，加 1e4 会立刻落进"间距 1e-3"的坑，把 mask 想表达的差异抹掉。所以顺序必须是：**float64 scores → 加 mask → 减行最大值 → 转 float32**。

### Q11：内存占用多少？L=4096 会不会爆？

峰值额外内存约 `B·H·Lq·Lk·(8 + 4)` 字节（float64 scores + float32 副本）。`B·H=4, L=1024` 时约 48 MB；`L=4096` 时约 768 MB，会紧张。基线是 float64 scores + 多个 float64 临时数组，更高。如果内存是硬约束，可以按行分块（牺牲速度换内存），我在报告里说明了这个权衡。

### Q12：这个方案有没有过拟合 benchmark？

12 个用例覆盖方/非方、causal/bool/additive、D=32/64、多 head；64×64 是最差的也放进去了。算法本身是按误差模型推出来的，不是按用例调参的；唯一的经验常数是 causal 块大小，做了 16–1024 的扫描，且 64–256 等价。

### Q13：如果评委把 `scale` 设成很大的值（比如 10）？

`α=10` 会把 logit 放大，正好是 `big_scale` 那一族，我的方案最差只用掉 0.32% 容差；全 float32 会失败 64–69/200。这题可以现场跑给他看。

### Q14：`np.matmul(..., out=...)` 在所有 NumPy 版本都支持吗？

`out=` 是 `np.matmul` 的正式参数（NumPy 1.13+）。我用的是 2.4.6。如果评委环境更老，可以去掉 `out=`，代价是多一次分配。

---

## 四、现场改题演练（必须亲手做过）

> 规则：每一步都先**说出要改哪一行、为什么**，再动手；改完立刻跑一个最小验证。

### 演练 1：新增形状 Lq=768, Lk=1024, D=48, Dv=32, causal

**预期**：直接能跑，因为代码里 Lk、Dv 都是动态读取的（`k64t.shape[-1]`、`v.shape[-1]`）。
**要讲**：`k1 = min(i1, Lk)`。`Lq < Lk` 时每个块都取 `k1 = i1`（只用前缀），所以 `j ≥ Lq` 的列从不计算；块内仍可能有 `j > i`，所以对角掩码照建。
**验证**：`python -m sdpa_bench check` 已有非方用例；再手工跑 `np.allclose(candidate, reference)`。

### 演练 2：把 CAUSAL_BLOCK 改成 64 / 256，观察差异

**预期**：512 和 1024 的 causal 用例在 ±5% 内。**要讲**：块越大，对角块浪费越多（块内一半被屏蔽）；块越小，BLAS 调用次数越多、每次 M 越小效率越低。128 是折中。

### 演练 3：让 causal 路径也接受 bool mask（当前直接走通用路径）

**要讲**：不是不能合并，而是合并后"前缀裁剪"不再成立（mask 可能在任意列），收益消失、复杂度上升。通用路径仍然正确。

### 演练 4：把输出改成 float64

**要改**：`result = np.matmul(...)` 的 `out=` 去掉，最后 `return result.astype(np.float64)`；或直接让 `out` 为 float64。**要讲**：内部仍可 float32，最后转一次；精度只会更好，速度略降。

### 演练 5：把 `_finish` 里的 `np.empty(..., float32)` 改成 float64

**预期**：正确性不变（误差更小），速度下降（后面 exp/sum/PV 都变 float64）。**这是现场证明"float32 尾部是性能选择、不是精度妥协"的最好实验**：跑一次 benchmark，看 2.5 倍掉到多少。

### 演练 6：构造全 -inf 的 additive mask

**要讲**：规格要求输出全 0。这里可以用"我发现并修了一个边界 bug"的故事：修复前 `_additive_mask` 在"全 -inf"时返回未修改的 scores，结果变成正常 softmax；现在改成 `np.copyto(scores, -np.inf)`，并补了 `mask_all_neginf`、`bool_all_false` 两个用例。现场可以 git 展示这次修复的 diff。

### 演练 7：非连续输入

```python
q = np.ascontiguousarray(rng.standard_normal((2,3,64,32), np.float32)).transpose(0,1,3,2)
```

**要讲**：`astype(float64)` 会生成连续副本；`swapaxes` 是视图但 matmul 接受。跑 check 验证。

### 演练 8：Lk=1

**要讲**：`k1 = min(i1, 1) = 1`；所有 `i0 ≥ 1` 的块 `k1=1 ≤ i0+1`，不建掩码；行 i 只能看 key 0，合法。softmax 退化为"只有一个 key"，输出就是 `v[...,0,:]`。

### 演练 9：把 `VALIDATE_INPUTS = False` 跑一遍

**要讲**：快 3%，但在噪声内；而且会失去和 baseline 一致的拒绝行为。**结论：不划算，保留。**

### 演练 10：把 `q64 *= alpha` 改成对 scores 乘

**要讲**：多 16 倍乘法，且每个 score 多一次舍入。跑 benchmark 看差异（会在噪声内，但代码更差）。

---

## 五、白板推导（手写练习）

### 5.1 softmax 为什么要减最大值

```
softmax(s)_i = exp(s_i) / Σ_j exp(s_j)
            = exp(s_i - m) / Σ_j exp(s_j - m)     对任意常数 m 成立
```
取 `m = max_j s_j`：所有指数 ≤ 0，`exp` 不会上溢；且差值小，float32 精度够。

### 5.2 误差模型

```
δs ≈ u · α · Σ_d |q_d k_d|,     u = 2^-24
```
代入 `|q|,|k| ≤ 10, D = 64, α = 0.125`：`δs ≈ 6e-8 × 0.125 × 64 × 100 ≈ 4.8e-5`。

### 5.3 float32 的间距

```
float32: 1 位符号 + 8 位指数 + 23 位尾数
数 x ∈ [2^13, 2^14) 时，间距 = 2^13 × 2^-23 = 2^-10 ≈ 9.8e-4
```
（严格说尾数是 23 位显式 + 1 位隐含，间距是 `2^13 · 2^-23`。）

### 5.4 复杂度

```
QKᵀ: B·H·Lq·Lk·D 次乘加  → 2·B·H·Lq·Lk·D FLOPs
PV : B·H·Lq·Lk·Dv 次乘加 → 2·B·H·Lq·Lk·Dv FLOPs
softmax: O(B·H·Lq·Lk)
causal: 约一半的 Lq·Lk 项被跳过
```

### 5.5 为什么 `(P/s)V = (PV)/s`

```
((P/s)V)[i,d] = Σ_j (P[i,j]/s_i) V[j,d] = (1/s_i) Σ_j P[i,j] V[j,d] = ((PV)/s)[i,d]
```

---

## 六、自检清单（每项 0/1/2 分，< 20 分就不要去答辩）

- [ ] 不看稿，3 分钟讲清"基线问题 → 两个数值原因 → 分界点 → 结果"。
- [ ] 能画出数据流：q/k/v → f64 → QKᵀ → +mask → max → 减+转 f32 → exp → sum → PV → 除。
- [ ] 能指出 `_finish` 里哪一行是"精度分界"，并解释为什么。
- [ ] 能解释全掩码行的 0 是怎么来的（三步：改 0、exp(-inf)、跳过除法）。
- [ ] 能解释为什么 f32 的失败率是 27%/38%，而不是"偶尔"。
- [ ] 能手写 causal 分块循环（不看代码，5 分钟内）。
- [ ] 能解释 `k1 = min(i1, Lk)` 的几何含义。
- [ ] 能说出至少 2 个负结果及其原因。
- [ ] 能解释 64×64 为什么只有 1.49 倍。
- [ ] 能现场改一个 shape / scale / dtype 并跑通。
- [ ] 能解释 checker 的容差公式和 `worst_tolerance_ratio` 的含义。
- [ ] 能说出 baseline 的 SHA256 校验方式，证明没改基线。
- [ ] 能解释为什么线程数不影响加速比。
- [ ] 能说出自己亲手做了什么（见 `docs/exercise-zh.md`），并能展示 git 记录。

---

## 七、可能被追问的"陷阱"

1. **"你说 2.5 倍，可我在我的机器上是 1.8 倍。"**
   → 正常。加速比依赖 dgemm/sgemm 的吞吐比、缓存大小和 BLAS 版本。我的数值论证（误差、失败率）与机器无关；性能数字只在报告写明的机器上有意义。可以现场跑 `reproduce.ps1` 复现。

2. **"把 float64 改成 float32 不就行了，为什么要讲这么多？"**
   → 现场跑 `numerical_margin.py`，让他看到 534/1400 失败、最差 490 倍。

3. **"你是不是只在大 shape 上快？"**
   → 12 个用例从 0.45 ms 到 72 ms，最小的 1.49×、最大的 5.46×，全部列出。

4. **"causal 分块和 cache blocking 有什么区别？"**
   → causal 分块**减少计算量**（跳过必为 0 的项）；cache blocking 只是**改变访问顺序**，不减少计算。前者有用，后者没用。

5. **"为什么不用 numba / Cython / torch？"**
   → 规则限定 NumPy only；且提交要求是在给定基线上做算法与工程优化，不是换框架。

6. **"全掩码行的输出为什么是 0 而不是 NaN？规格在哪写的？"**
   → 题目规格；baseline 的行为也是 0；checker 里有专门用例。

7. **"如果 mask 是 [B,H,Lq,Lk] 而不是 [1,1,Lq,Lk]？"**
   → `broadcast_to` 支持任意可广播形状；`_additive_mask` 的 `np.add(..., out=scores)` 也支持广播。

8. **"你的 `_additive_mask` 全 -inf 分支是不是有问题？"**
   → **主动讲这个故事**："原来返回未修改的 scores，会输出正常 softmax 而不是全 0；我准备答辩时逐行推边界发现的，已经改成 `np.copyto(scores, -np.inf)`，并补了 additive 全 -inf 和 bool 全 False 两个用例，现在 35/35 通过。"（可现场 `git log -p candidate.py` 展示这次修复。）
