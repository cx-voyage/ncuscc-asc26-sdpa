# 提交清单与评分对照

> 截止：2026-12-09 20:00。题目 Problem 1（SDPA CPU 优化）。本文件是提交前的最后检查表。

## 一、提交物

| 要求 | 位置 | 状态 |
|---|---|---|
| 原始 `baseline.py`（未修改） | `submission/baseline.py`，SHA256 = `E0CB177B…183F04` | ✅ |
| 优化实现 | `submission/candidate.py` | ✅ |
| 单命令复现 | `reproduce.ps1` / `reproduce.sh` | ✅ |
| 原始数据 | `submission/results/*.json`（含全部原始计时样本） | ✅ |
| 英文 PDF 报告（含 AI 使用章节） | `submission/report/report.pdf`（12 页） | ✅ |
| 报告源码 | `submission/report/report.html` | ✅ |
| git 仓库 | `submission/.git`（18+ 个 commit，作者 谢承轩） | ✅ |
| 远程仓库（公开） | https://github.com/cx-voyage/ncuscc-asc26-sdpa | ✅ |
| 技术说明 | `docs/optimizations.md` | ✅ |
| 中文答辩包 | `docs/oral-defense-zh.md` | ✅ |
| 自己动手的任务单 | `docs/exercise-zh.md` | ✅ |

## 二、评分点 → 证据（评委问什么，翻哪里）

| 评分项 | 分值 | 证据 | 一句话 |
|---|---|---|---|
| 正确性 | 40 | `results/check.json`（35/35）、`results/numerical_margin.json`（0/1400 失败，最差 0.0089×容差） | 不是"跑过测试"，是"对抗输入下仍有 111 倍余量" |
| 推理 | 30 | `report/report.pdf` §3–§7、`docs/optimizations.md` | 每个优化都有测量，5 个负结果也写了 |
| 无 AI 答辩 | 30 | `docs/oral-defense-zh.md` + `docs/exercise-zh.md` | 能讲、能改、能解释为什么 |

## 三、提交前 10 分钟检查

```powershell
cd D:\科研项目\ASC选拔\submission

# 1. 基线没被改
(Get-FileHash baseline.py -Algorithm SHA256).Hash
# 期望 E0CB177B7ADD1053A5B02A3769D6C2548D3C20C8BE3E83CA30956EE051183F04

# 2. 正确性
..\.venv\Scripts\python.exe -m sdpa_bench check --implementation candidate:sdpa

# 3. 数值余量（约 3 分钟）
..\.venv\Scripts\python.exe experiments\numerical_margin.py --trials 50

# 4. 仓库干净
..\.venv\Scripts\python.exe ..\.tools\make_repo.py --status  # 或任意 git 客户端 status
```

- [ ] 报告封面姓名、学院正确（谢承轩 / 南昌大学 际銮书院 26 级综合实验班）
- [ ] `report/report.pdf` 12 页，能打开，图表清晰
- [ ] 仓库里没有 `.venv`、`__pycache__`、临时截图
- [ ] `results/` 里的 JSON 都是最后一次代码跑出来的（改了 `candidate.py` 就重跑）
- [ ] 答辩材料打印或存到手机，能离线看

## 四、现场展示 git 记录

Git 已安装在 `C:\Program Files\Git\cmd\git.exe`，只是没有加入当前 shell 的 PATH。答辩时可以直接用完整路径：

```powershell
& "C:\Program Files\Git\cmd\git.exe" log --oneline
```

也可以用 VS Code 打开 `submission/`（自带 Git 面板）。`.git` 是标准格式，任何 Git 客户端都能读取。

## 五、时间安排（截止 2026-12-09 20:00）

| 日期 | 任务 |
|---|---|
| 12/4 晚 | 任务 1：独立重写 causal 分支（90 分钟） |
| 12/5 | 任务 2 + 3：加用例、复跑数值实验（70 分钟） |
| 12/6 | 任务 4：亲手做出"3.9 倍但错"的版本（60 分钟） |
| 12/7 | 把 `docs/oral-defense-zh.md` 从头讲一遍，录音 |
| 12/8 | 模拟答辩：随机抽 10 个问题，限时回答 |
| 12/9 上午 | 最终复跑 `reproduce.ps1`，提交 |
| 12/9 20:00 | 截止 |
