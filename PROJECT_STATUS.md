# 项目状态（PROJECT_STATUS）

截至 2026-12-21，Qwen-RLHF-Lab 已按开发指南 B00–B07 完成：B00 环境/模型、B01 数据与冻结测试、B02 反馈与 GPT 边界、B03 SFT/RM、B04 DPO 与冻结 RM 驱动在线 RL（真实 RLHF）、B05 独立测试集评估（人工盲评已完成 132 对、GPT pending）、B07 测试与文档整理。所有指标均来自实测落盘产物，无虚构数据。

## 1. 路径、版本控制与环境

- 工程绝对路径：`D:\projects\Qwen-RLHF-Lab`（独立新工程；`D:\pythonprojects\Qwen-Report-main` 与 `D:\YOLO_Project` 均未做任何修改）。
- 本地 git：已在工程内 `git init`（branch `main`，仅本地提交，**未 push**）。代码与实验报告主提交 commit：`32cb1577b2d8329b6970e39aa2e7bd0d5aee1c2b`（PROJECT_STATUS 本身为紧随其后的独立状态提交，`git rev-parse HEAD` 可查最新干净提交，当前 `git status` 干净）。
- 解释器与 venv：Python **3.11.6**（`D:\projects\Qwen-RLHF-Lab\.venv\Scripts\python.exe`）。
  - venv 内固定安装 `transformers==4.46.3`、`peft==0.13.2`、`accelerate==1.1.1`、`huggingface-hub==0.36.2`、`tokenizers==0.20.3`、`safetensors==0.8.0`、`pytest==9.2.0` 等。
  - `torch==2.14.1+cu126` 通过本 venv `Lib/site-packages/sitecustomize.py` **只读复用** `D:\YOLO_Project\.venv\Lib\site-packages`（追加到 `sys.path` 末尾，不改动 YOLO 环境）。
  - **未安装 TRL、datasets、pyarrow、vLLM、flash-attn**，未使用 torch.compile。
- GPU / CUDA：RTX 4060 Laptop GPU，显存 **8188 MiB（8GB）**，NVIDIA driver **566.24**，torch CUDA runtime **12.6**，`torch.cuda.is_available() == True`，SDPA + bf16 + TF32。实测完整版本列表见 `requirements-verified.txt` 与运行 `run.json` 中的 `environment` 字段。
- PowerShell 运行前缀（在 `D:\projects\Qwen-RLHF-Lab` 下）：

```powershell
cd D:\projects\Qwen-RLHF-Lab
$env:PYTHONPATH='src'
$env:PYTHONIOENCODING='utf-8'
$py = '.\.venv\Scripts\python.exe'
```

## 2. 基座模型固定信息

- 模型 ID：`Qwen/Qwen2.5-0.5B-Instruct`，revision：`7ae557604adf67be50417f59c2c2f167def9a775`，许可证：**Apache-2.0**。
- 本地目录：`D:\projects\Qwen-RLHF-Lab\models\Qwen2.5-0.5B-Instruct`（运行时全部 `local_files_only=True`）。
- `model.safetensors` SHA-256：`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`
- 权重集合 SHA-256：`e5995d3c3b29cbe8ed9b1115125ec1c6630e104bce41e1c77a6dc86e9f85e9ac`
- chat template SHA-256：`cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`

## 3. 数据规模、许可与 manifest 哈希

| 数据 | 规模与划分 | 许可 / 标签来源 | 关键文件哈希 |
|---|---|---|---|
| 公开人类偏好（HH-RLHF `helpful-base`） | 原始 43,835 行 → 清洗去重 42,639 对 → train **6,002 对**（2,172 group）/ val **600 对**（219 group）；group 交集 0 | MIT；`reviewer_type="human"`；固定 HF revision `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa` | `manifests/split.json`；`prompts.jsonl` SHA-256 `096d40c89efe912098f702c3460137d429df70278cc80efdd0a1e09406056cca`；`preferences-train` `e3d890c1...96c1`，`preferences-val` `2777b217...c88ea` |
| SFT / DPO 导出 | SFT 5,721 train / 572 val（剔除审计 281/28）；DPO 6,000 train（6,002 中 `max_train_samples=6000`）/ 600 val | 均带 `source/license/reviewer_type="human"/rubric_version/train_allowed`，导出二次校验权限 | `data/processed/sft-{train,val}.jsonl`、`dpo-{train,val}.jsonl`（data_dir `data/processed/`） |
| 独立自建测试集 | **56 题**（28 中 + 28 英；48 题 `rule_eval=true` + 8 题开放盲评），全部 `split="test"`、`train_allowed=false` | 自编 `self-authored-qwen-rlhf-lab`，rubric `test-if-helpful-v1` | `manifests/test-manifest.json`；文件 SHA-256 `a627fa8d5bf0503af95ddbd7477dfaf16df32f2180b1b5bcc2e0032d393b9a84`；与公开池精确/group 重叠 0、最大 char-4 Jaccard 0.2222（<0.35） |

## 4. 各阶段训练实测汇总（单 seed 42，正式产物均在 `runs/public-rlhf/`）

| 阶段 | run_id | 真实 optimizer steps | 首步 → 末步 loss | 验证指标 | 峰值 `max_memory_allocated` | 平均秒/步 | 纯训练循环墙钟 | checkpoint / 哈希 |
|---|---|---:|---|---|---:|---:|---:|---|
| B1 SFT | `public-b1-sft` | 250（micro 4×acc 4，有效 16） | 2.3328 → 2.0762 | val loss 1.9701 → 1.8980（n=200） | 5.90 GiB | 1.326 s | 331.4 s | `runs/public-rlhf/sft/final`；adapter hash `a507e8373f66a0f1ebbe7ea3510455e76affee737a149b186fc8a7c4c07dacb7` |
| RM（独立标量） | `public-rm` | 375（micro 2 对 × 梯度累积 8 = 有效 16 对） | 0.8288 → 0.6528 | **val pairwise accuracy 74.17%**（445/600 win，0 tie，容差 0.0，口径 `r_c > r_r`，wins/n） | 5.17 GiB | 2.201 s | 825.4 s | `runs/public-rlhf/rm/final`（`best` 同目录，均选中第 375 步）；RM 权重组合 SHA-256 `3a26b4404151f7604553fd776b38efe346414a200ef9ed16707880f647b8ec25`；清单 `manifests/rm-manifest.json` |
| DPO（人类偏好） | `public-dpo` | 300（有效 16 对，缓存 ref logp） | 0.6886 → 0.6590 | val DPO loss 0.6560、val 偏好准确率 65.33%（n=600）、ref logp 漂移 **0.0** | 4.62 GiB | 5.008 s（含系统争用段） | 1502.3 s | `runs/public-rlhf/dpo/final`；adapter hash `c625d04345998a8b3f1c7c205abfde0d8c7eaf91c20ef772b30615bd712f33dc` |
| RLHF（冻结 RM 驱动在线 RL） | `public-rlhf` | **200**（200 次 rollout 全更新，0 零优势组、0 跳过） | policy loss 前10均值 +0.000225 → 末10均值 -0.000113（ratio≈1 处正常） | 训练诊断：RM reward mean -3.455 → -3.132；KL sum mean 0.0496 → 3.0617；生成长度 41.05 → 68.61 tok | **5.89 GiB** | 10.549 s（含阶段性系统争用；正常段 6.2–6.8 s） | **2109.9 s（约 35.2 min）** | `runs/public-rlhf/rlhf/final`；adapter hash `30c9f60f0f080a06e05523afa6ec1b625316d738918897992927ae6ee55855fb` |

RLHF 明确配置与核验：`kl_beta = 0.1`（k3 估计、按序列 token KL 求和进总奖励 `rm_score - kl_beta * kl_sum`），`P=4` prompt × `G=4` = 16 序列/rollout，`max_new_tokens=96`，`max_length=512`，`temperature=0.9`、`top_p=0.95`，`clip_epsilon=0.2`，lr 1e-5，每轮 1 次 on-policy 更新。初始 adapter 与 DPO 完全相同（B1 SFT final）；RM 与参考权重哈希训练前后不变（`rm_unchanged=true`、`reference_unchanged=true`）。

## 4.1 多 seed 复核（2026-12-22，4 seeds：42 / 123 / 2024 / 999）

在完全相同配置下（仅 `seed` 不同）新增 3 个种子完整重跑（配置 `configs/seeds/`，产物 `runs/seed<seed>/`，未触碰 `runs/public-rlhf/`），流水线**整体 exit code 0**（`runs/seed-runs.log`，约 4.5 小时）。汇总：`reports/multi-seed-summary.json`。

| 指标（独立测试） | seed 42 | seed 123 | seed 2024 | seed 999 | mean ± std |
|---|---:|---:|---:|---:|---:|
| SFT 规则正确率（48 题） | 47.92% | 47.92% | 50.00% | 47.92% | 48.44% ± 1.04pp |
| DPO 规则正确率 | 50.00% | 47.92% | 52.08% | 52.08% | 50.52% ± 1.99pp |
| RLHF 规则正确率 | 56.25% | 50.00% | 50.00% | 47.92% | **51.04% ± 3.61pp** |
| RLHF 指令遵循率（56 题） | 53.57% | 51.79% | 50.00% | 46.43% | **50.45% ± 3.05pp** |
| RLHF − E0 规则差值（95% CI 均含 0） | +8.33pp | +2.08pp | +2.08pp | +0.00pp | **+3.13pp 均值** |
| RM val pairwise accuracy | 74.17% | 72.00% | 72.00% | 73.50% | 72.92% ± 1.09pp |
| DPO val 偏好准确率 | 65.33% | 65.17% | 65.17% | 65.17% | 65.21% ± 0.08pp |
| RLHF 末 10 步平均生成长度 | 68.6 | 68.3 | 65.4 | 68.0 | 67.6 ± 1.5 tok |
| RLHF 末 10 步 KL sum | 3.06 | 2.50 | 1.83 | 2.54 | 2.49 ± 0.50 |

多 seed 结论：单 seed 的 +8.33pp 收窄为 +3.13pp 均值且 4 个 CI 全部含 0（**弱正趋势未确证**）；RLHF 均值居首但方差最大；长度/KL 漂移跨 seed 稳健复现。盲评仍为 seed 42 单 seed（132/132 对）。多 seed 相关提交 commit：`50d95a8f2caed375a5919f3002717cb812ef72ad`。

## 5. 独立测试集指标对照表（56 题冻结测试，统一 greedy、`max_new_tokens=256`、seed 42）

| 模型 | 规则正确率（48 题） | 指令遵循率（56 题） | JSON 合法率（10 题） | 中文/英文规则正确率 | 人工盲评胜率（相对 E0） | GPT 盲评胜率 |
|---|---:|---:|---:|---|---|---|
| E0 Baseline | 47.92%（23/48） | 46.43%（26/56） | 0%（0/10） | 37.50% / 58.33% | N/A | N/A |
| B1 SFT | 47.92%（23/48） | 42.86%（24/56） | 40%（4/10） | 41.67% / 54.17% | **37.78%**（17/45；对称 55.56%） | **待测**（132 条 pending，未配 API） |
| DPO | 50.00%（24/48） | 46.43%（26/56） | 30%（3/10） | 45.83% / 54.17% | **23.26%**（10/43；对称 46.51%） | **待测**（132 条 pending） |
| RLHF | **56.25%（27/48）** | **53.57%（30/56）** | 30%（3/10） | 54.17% / 58.33% | **27.27%**（12/44；对称 50.00%） | **待测**（132 条 pending） |

- 结果解释：RLHF 点估计最高（规则正确率相对 E0 +8.33pp、指令遵循 +7.14pp），但 paired bootstrap 95% CI 分别为 **[-6.25pp, +20.83pp]**、**[-5.36pp, +19.64pp]**（均跨 0），属小样本、单种子探索性正趋势。RM 训练奖励涨幅很小，且训练中观察到生成长度与局部重复率上升信号，已在报告如实分析。
- **人工盲评实测完成 132/132 对**（真实网页点击标注，已完成导入）：SFT win=17/loss=12/tie=16/invalid=0（`win/(win+loss+tie)`=37.78%，非平局 58.62%）；DPO win=10/loss=13/tie=20/invalid=0（23.26%，非平局 43.48%）；RLHF win=12/loss=12/tie=20/invalid=0（27.27%，非平局 50.00%）。全部 `feedback-human-test.jsonl` 为 `train_allowed=False`、`reviewer_type="human"`；独立按 CSV 与映射重算与 `metrics-test.json` 一致。人工胜率排名与规则点估计排名**不一致**（分析见报告 6.1 节）。本轮人工评估导入提交 commit：`28bf1ed51566fc4717bc47c72d15da8d7584e609`。
- **人工盲评胜率 bootstrap 95% CI（按 pair 重抽样 2000 次，seed=42）**：主口径 SFT `[24.44%, 51.11%]`、DPO `[11.63%, 37.21%]`、RLHF `[13.64%, 40.91%]`；对称 tie=0.5 口径依次 `[43.33%, 66.67%]`、`[36.05%, 56.98%]`、`[38.64%, 61.36%]`，三者均包含 50%。完整结果与输入哈希见 `reports/human-win-rate-bootstrap.json`；复现命令 `python tools/bootstrap_human_win_rates.py --config configs/eval.yaml`，只读正式评估目录。
- 盲评工具与文件：`tools/review_server.py`（本地标准库网页，端口 8766，已关闭服务）；完成标注表 `runs/public-rlhf/eval/review-test-labeled.csv`、草稿状态 `review-human-state.json`（在 runs 下本地保存，不入 git）。GPT 记录 `runs/public-rlhf/eval/judge-test.jsonl` 全部 `status="pending"`、`train_allowed=false`。

## 6. 最近一次运行命令、退出码与测试报告

- 正式训练流水线（`train-sft` → `train-rm` → `select_rm.py` → `train-dpo` → `train-rlhf`）：**整体 exit code 0**（`runs/public-rlhf-pipeline.log`，19:06:32 → 20:36:57）。
- 正式评估链（`evaluate`、`compare` × 4、`human-export`、`judge`）：**整体 exit code 0**（`runs/public-rlhf-eval.log`）。
- 产物 reload 核验：`tools/verify_artifacts.py` **exit code 0**（`runs/public-rlhf/verify-artifacts.json`：adapter 重载重复 greedy 一致，RM 两次加载打分差 0.0）。
- GPU 冒烟续训一致性：SFT、RM、DPO（逐对 backward 版）、RLHF 连续 vs 停止续训 **loss 最大差均为 0.0**，RLHF 续训采样文本完全一致（`runs/smoke-opt-summary.json`、`runs/smoke-dpo-pp.log`）。
- 最终单元测试命令与退出码：

```powershell
cd D:\projects\Qwen-RLHF-Lab
$env:PYTHONPATH='src'; $env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe -m pytest -q
# 最近实测（T3 胜率 bootstrap CI）：17 passed，exit code = 0（2026-12-23）
```

## 7. 未完成项与下一条可执行命令

未完成（如实列出）：
- 真人盲评 132 对已填写并导入（人工胜率已实测）；**多 seed 训练/规则评估复核已完成（4 seeds，见 4.1 节）**；GPT 胜率仍为“待测”。
- GPT 独立盲评未调用（缺 `OPENAI_API_KEY` 与 `judge_model`），保持 `pending`。
- 多 seed（2–3 seeds）复核、第二人工标注者一致性（Cohen kappa）、E3（许可 AI 标签 DPO）、经典 PPO（带价值网络）均**未运行**。

下一条可执行命令：
1. 真人填写盲评后导入并更新胜率（不触碰训练）：

```powershell
& $py -m qalign.cli human-import --config configs/eval.yaml --input runs/public-rlhf/eval/review-test-labeled.csv
```

2. 配置 `OPENAI_API_KEY` 并在 `configs/eval.yaml` 设置 `judge_model` 后运行独立 GPT 盲评（结果只读，`train_allowed=false`）：

```powershell
& $py -m qalign.cli judge --config configs/eval.yaml
```

3. 若要重跑新实验（避免覆盖现有 `runs/public-rlhf` 产物），复制对应 `configs/*.yaml` 修改 `output` / `run_dir` 为新目录（如 `runs/seed123/...` 并设 `seed: 123`）后再执行 `train-sft` / `train-rm` / `train-dpo` / `train-rlhf`。
