# 自己动手的任务单（答辩前必须完成）

> 目的：把"看过"变成"改过、错过、修过"。答辩问的是**你能不能独立解释和修改**，
> 只有亲手做过才答得出来。预计总时长 4–5 小时，建议分两次做。
>
> 规则：每个任务一个 git commit；在 `docs/lab-notes-zh.md`（自己新建）里记一行：
> 做了什么、看到什么、结论是什么。这份笔记就是"独立验证"的证据。

---

## 任务 1（90 分钟）：不看代码，重写 causal 分支

**做什么**

1. 先把 `candidate.py` 的 `_causal_attention`（142–169 行）删掉，替换成：

   ```python
   def _causal_attention(q64, k64t, v):
       raise NotImplementedError
   ```

2. 不看原实现，只凭"第 i 行只能看 j ≤ i"这个规则，自己写分块循环。
3. 允许查 NumPy 文档，允许跑测试，但不许看 git 历史里的旧版本。

**验收**

```powershell
python -m sdpa_bench check --implementation candidate:sdpa
# 期望：causal_* 用例全过；全部 35 个用例通过
```

**自检问题**（能答出来才算会）

- `k1 = min(i1, Lk)` 里的 `i1` 为什么是开区间上界？
- 什么条件下可以完全跳过掩码？为什么 `k1 > i0 + 1` 是这个条件？
- 如果 `Lq > Lk`，最后几个块会发生什么？
- 为什么结果和"全矩阵 + 掩码"逐位相同？

**常见坑**

- 用 `i1` 而不是 `i1 - 1` 当 key 上界 → 多算一列，结果仍然对，但慢；
- 忘记 `out=` 切片 → 每块新建数组，最后拼错顺序；
- 把 `cols > rows` 写成 `cols >= rows` → 对角线被屏蔽，结果全错（但 check 会抓到）。

---

## 任务 2（40 分钟）：加一个自己的用例

**做什么**

在 `sdpa_bench/cases.py` 的 `correctness_cases()` 里加：

```python
C("my_nonsquare_768x1024", 1, 3, 768, 1024, 48, 32, causal=True, seed=77),
```

（B=1, H=3, Lq=768, Lk=1024, D=48, Dv=32，非方 causal。）

**验收**

```powershell
python -m sdpa_bench check --implementation candidate:sdpa
# 期望：36 cases，新用例 PASS，worst/limit 很小
```

**要能讲**：为什么这个形状值得测？（Lq < Lk 且非方，causal 掩码几乎不需要建；Dv ≠ D；H=3 不是 2 的幂。）

---

## 任务 3（30 分钟）：复现实验，感受噪声

**做什么**

```powershell
python experiments/numerical_margin.py --trials 200 --output results/mine_num.json
# 重复三次，分别存 mine_num1/2/3.json
```

**验收**：三次结果里 candidate 都是 0 失败，worst 在 0.008–0.009 之间；v1/v2 的失败数在 27%–38% 附近波动。

**要能讲**：为什么三次数字不完全一样？（随机种子固定，但输入生成顺序、BLAS 的分块/线程调度会让最后几位不同；失败数是统计量。）

**进阶**：把 `--trials` 改成 50，看 worst 是否变小，理解"样本量影响最坏值"。

---

## 任务 4（60 分钟）：亲手制造一次"更快但错"

**做什么**（**在副本上做，别改 candidate.py**）

```powershell
Copy-Item candidate.py variants/my_float32.py
```

把 `variants/my_float32.py` 里两处改掉：

1. `q64 = q.astype(np.float64)` → `q64 = q.astype(np.float32)`；
2. `k64t = ...astype(np.float64)` → `float32`；
3. `_finish` 里 `scores = np.empty(..., dtype=np.float32)` 保持不动，但 `np.subtract(scores64, ...)` 现在是 f32−f32。

然后：

```powershell
python -m sdpa_bench benchmark --implementation variants.my_float32:sdpa --threads 4
python experiments/numerical_margin.py --trials 100
```

**验收**：benchmark 显示 ~3.8×，numerical 显示大量失败（one_hot 族最惨）。

**要能讲**：这就是"3.9 倍 vs 2.5 倍"的全部差距；错误不是随机噪声，是两类系统性误差（累加 + 存储）。

**务必改回来**，并删掉副本（或保留在 `variants/` 并在 commit message 里说明是练习）。

---

## 任务 5（选做，30 分钟）：手算一个 2×2 例子

取

```
s = [[0, 1],
     [2, 2]]
```

手算 softmax(s)，再算 softmax(s − rowmax)，证明两者相同；然后把 s 换成 `[[12800, 12800.1], ...]`，
说明在 float32 里这两个数会变成同一个值，而减 max 后不会。

**验收**：纸上写完，拍照存 `docs/`（可选）。

---

## 任务 6（答辩前，30 分钟）：录一遍

用手机录 5 分钟，对着 `docs/oral-defense-zh.md` 的"一、五分钟总述"讲，然后回看：

- 有没有卡在"为什么 float64 要到减 max 之后"？
- 有没有说清"两个独立原因"？
- 能不能不看稿说出 3 个负结果？

---

## 提交与展示

```powershell
git add -A
git commit -m "exercise: rewrite causal branch from scratch; add 768x1024 case"
git log --oneline
```

答辩时展示 `git log`：每个 commit 对应一个任务，说明这些改动是你做的，不是 AI 一次性生成的。
把 `docs/lab-notes-zh.md` 一起提交。

---

## 评分自查（完成一项打勾）

- [ ] 任务 1：causal 分支独立重写并通过 35/35
- [ ] 任务 2：新增用例并跑通（36/36）
- [ ] 任务 3：三次数值实验，能解释波动
- [ ] 任务 4：亲手做出"3.9 倍但错"的版本，并解释两类误差
- [ ] 任务 5（选做）：手算完成
- [ ] 任务 6：5 分钟讲解录像，能过自检清单
- [ ] `docs/lab-notes-zh.md` 有 6 条以上记录
