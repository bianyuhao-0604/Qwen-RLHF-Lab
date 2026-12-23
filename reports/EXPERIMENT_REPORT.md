# Qwen-RLHF-Lab 实验报告：公开真实人类偏好驱动的 Qwen2.5-0.5B 完整 RLHF

日期：2026-12-21。工程根目录：`D:\projects\Qwen-RLHF-Lab`（完全独立新工程，未修改 `D:\pythonprojects\Qwen-Report-main` 或 `D:\YOLO_Project` 的任何文件）。
硬件与运行时：RTX 4060 Laptop GPU（8188 MiB），Windows，NVIDIA driver 566.24；Python 3.11.6、PyTorch 2.14.1+cu126（只读复用 `D:\YOLO_Project\.venv\Lib\site-packages` 中的 torch）、Transformers 4.46.3、PEFT 0.13.2、Accelerate 1.1.1、SDPA 注意力、bf16、TF32 开启。单种子 seed=42（探索性结论）。

> 本报告所有数字均取自 `runs/`、`manifests/` 落盘产物。**人工盲评已由真实用户在本地网页完成全部 132 对标注并导入**（`feedback-human-test.jsonl` 中 `reviewer_type="human"`、全部 `train_allowed=false`）；GPT 裁判未配置 `OPENAI_API_KEY` 和 `judge_model`，132 条记录全部 `status="pending"`（`train_allowed=false`），无模拟分数。

## 1. 模型、数据与哈希

- 基座模型：`Qwen/Qwen2.5-0.5B-Instruct`，固定 revision `7ae557604adf67be50417f59c2c2f167def9a775`，Apache-2.0（仓库 LICENSE 与模型卡核实）；本地路径 `models/Qwen2.5-0.5B-Instruct`。
  - `model.safetensors` SHA-256：`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`
  - 权重集合 SHA-256：`e5995d3c3b29cbe8ed9b1115125ec1c6630e104bce41e1c77a6dc86e9f85e9ac`
  - chat template hash：`cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`
- 人类偏好数据：`Anthropic/hh-rlhf` 的 `helpful-base/train.jsonl.gz`（固定 revision `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`，**MIT** 许可，众包真人标签；未使用 UltraFeedback 等 GPT-4 标签集）。原始文件 SHA-256 `518a5bf288456fc9f3b7c980c54116fba0c52f274d3f4d344675d83e4058f6f4`。
  - 原始 43,835 行 → 解析/边界/长度/去重清洗后 42,639 对（剔除 1,196 条，原因逐项计数于 `manifests/split.json`）。
  - 先按 `group_id`（根 user prompt 规范化哈希）划分后落盘：**train 6,002 对（2,172 组）/ val 600 对（219 组）**，train/val group 交集为 0。
  - `prompts.jsonl` SHA-256：`096d40c89efe912098f702c3460137d429df70278cc80efdd0a1e09406056cca`；`preferences-train.jsonl` SHA-256 `e3d890c1e31020bbefa90de97de31cad87152064bcd928901dd13d34627796c1`；`preferences-val.jsonl` SHA-256 `2777b21756e95a4cad784eaca4184a5ef0294bd11a609ca4706c7c9bc94c88ea`。
  - 导出：SFT 5,721 train / 572 val（质量筛选剔除 281/28 条并留审计）；DPO 6,000 训练抽样池（6,002 中）/ 600 val 评估。
- 独立自建测试集：**56 题**（28 中文 + 28 英文；48 题可规则核验 + 8 题开放有用性盲评题），冻结于 `data/test/prompts.jsonl` 与 `manifests/test-manifest.json`（文件 SHA-256 `a627fa8d5bf0503af95ddbd7477dfaf16df32f2180b1b5bcc2e0032d393b9a84`）。与公开 train/val 池规范化精确重叠 **0**、group 重叠 **0**、最大 char-4-gram Jaccard **0.2222**（阈值 <0.35）。测试集从未进入任何训练、RL prompt 采样或超参/早停选择。

## 2. 高吞吐与 8GB 显存控制

- **分块 `lm_head` 计算损失与 logp**：PEFT LoRA 下 `lm_head` 冻结，只取主干 `last_hidden_state`（数 MB），再对非 pad 目标 token 分片（默认 256 token/片）做 `lm_head` 线性映射与 float32 `log_softmax`。避免了 151,936 词表整批 `.float()` logits（一度使探测 micro=32 时申请 13GB+ logits 显存并触发 Windows WDDM 静默共享内存分页、nvidia-smi 顶到 7892 MiB 爬行的问题）。
- **长度分桶 + token 预算预筛自动 micro 标定**：`length_bucketed_batches` 减少 padding；标定前剔除 `micro × 最长序列 token 数 > 4200` 的候选，探测峰值写入 `batch-plan.json`；`--resume` 直接读取同一 batch plan 并校验 `identity`。
- **确定性 CUDA 运行时**：`CUBLAS_WORKSPACE_CONFIG=:4096:8` + `torch.use_deterministic_algorithms(True)` + cuDNN deterministic。
- **DPO 离线 ref logp 缓存 + 逐对 backward**：训练前对 6,000 train 对（配置 `max_train_samples: 6000`）+ 600 val 对一次性批量预计算冻结 B1 参考 logp 并落盘（耗时 445.8 秒），保存数据哈希、模型 manifest 哈希、B1 adapter 哈希与文件 SHA-256 强校验；训练只对 policy 前向，每对立即 scaled backward 释放计算图。
- **RLHF 多 prompt 批量 rollout**：每轮 `P=4` 个 train prompt（左填充 + `attention_mask` 显式传入 `generate`）× `G=4` 条 completion（16 条一次批量生成），统一显式 `position_ids` 做 policy `old_logp` / ref `ref_logp` 分块批量前向，一次批量调用冻结 RM；每个 prompt 组内 `(R-mean)/(std+eps)` 优势，合并非恒定组用 PPO clip（0.2）做**每轮 1 次纯 on-policy 更新**。

## 3. 冒烟验收汇总（`runs/smoke-opt/`，与正式产物完全分离）

| 模块 | 连续 N 步 vs `--stop-after` 再 `--resume` | 实际步数（连续/续训） | 第 k+1..N 步最大 loss 差 | 续训采样文本一致 | 峰值 `max_memory_allocated` |
|---|---|---:|---:|---|---:|
| B1 SFT | 20 步 vs 第 10 步停续 | 20 / 20 | **0.0** | N/A | **5.51 GiB** |
| RM | 24 步 vs 第 12 步停续 | 24 / 24 | **0.0** | N/A | **5.12 GiB** |
| DPO（逐对 backward 最终版） | 8 步 vs 第 4 步停续（缓存 ref logp） | 8 / 8 | **0.0** | N/A | 约 3.7 GiB 量级（ref 缓存常驻） |
| RLHF（P=4×G=4） | 16 步 vs 第 8 步停续 | 16 / 16 | **0.0** | **True** | **5.81 GiB** |

- RM 24 步冒烟在 300 对留出人工 val 上 pairwise accuracy **63.67%**；adapter reload 重复计算完全确定，RM reload 同输入打分误差在浮点容差内（正式 RM reload 实测差值为 0.0）。
- 冒烟期间 DPO 早期多对图累加版本曾测到 0.0104 bf16 图序差；改为逐对 backward 后重跑 GPU 续训验证最大差值为 **0.0**（退出码 0，日志 `runs/smoke-dpo-pp.log`）。
- 正式超参均从冒烟的 **train/val** 信号确定：RLHF `kl_beta` 在 0.02–0.1 内选 **0.1**（冒烟早期 token-sum KL≈0.06、RM 奖励 std≈1.0–1.5），`max_new_tokens=96`、`max_length=512`、`kl_beta` 全程固定不随测试调整。证据文件：`runs/smoke-opt-summary.json` 及各目录 `training.jsonl`。

## 4. 正式训练实测结果（`runs/public-rlhf/`，单 seed 42）

| 阶段 | run_id | 真实 optimizer steps | 首步 → 末步 loss | 验证指标（val，未用 test） | 峰值 `max_memory_allocated` | 平均秒/步 | 纯训练循环墙钟 | 配置与产物 |
|---|---|---:|---|---|---:|---:|---:|---|
| B1 SFT | `public-b1-sft` | **250** | 2.3328 → 2.0762 | val loss **1.9701 → 1.8980**（n=200） | **5.90 GiB** | **1.326** | **331.4 s** | `configs/sft.yaml` → `runs/public-rlhf/sft/final` |
| RM | `public-rm` | **375**（有效 16 对 ≈ 1 epoch） | 0.8288 → 0.6528 | **val pairwise accuracy = 74.17%**（445/600 wins，0 ties，另 155 losses；非平局 acc 同为 74.17%） | **5.17 GiB** | **2.201**（含 5 次全量 val） | **825.4 s** | `configs/rm.yaml` → `runs/public-rlhf/rm/final` |
| DPO（对照） | `public-dpo` | **300** | 0.6886 → 0.6590 | val DPO loss **0.6560**、val 偏好准确率 **65.33%**（n=600）、mean reward margin 0.0886 | **4.62 GiB** | **5.008**（含阶段性系统争用与全量 val） | **1502.3 s** | `configs/dpo.yaml` → `runs/public-rlhf/dpo/final` |
| RLHF | `public-rlhf` | **200**（200 次 rollout 全部更新，0 跳过） | policy loss 前 10 步均值 +0.000225 → 末 10 步均值 -0.000113（PPO ratio≈1 时围绕 0 波动，正常） | 训练诊断：末 10 步 RM reward mean **-3.1319**、KL sum mean **3.0617**（非验证泛化指标） | **5.89 GiB** | **10.549**（部分区间系统争用约 14 秒/步，正常段约 6.2–6.8 秒/步） | **2109.9 s**（约 35.2 分钟） | `configs/rlhf.yaml` → `runs/public-rlhf/rlhf/final` |

补充训练证据：

- **RM 训练曲线（600 对留出人工 val）**：step 75 **68.00%** → 150 **68.17%** → 225 **72.33%** → 300 **72.17%** → 375 **74.17%**（chosen 平均得分、rejected 平均得分及方差记录于 `runs/public-rlhf/rm/training.jsonl`；375 步 margin 均值 0.6312，val loss 0.5401）。`best` 与 `final` 均在第 375 步达最高，按 val 选定 `final` 冻结。
  - 冻结 RM 权重文件组合哈希 `rm_weights_sha256`：**`3a26b4404151f7604553fd776b38efe346414a200ef9ed16707880f647b8ec25`**（`adapter_model.safetensors` + `rm_head.safetensors` 组合哈希）。
- **RM 冻结与参考冻结核验（RLHF 全程）**：训练前后 RM 参数张量哈希 `947329ebb7e815a20f735c9385356ba8df4ef14aac90515448a897d38758c72a` 不变、RM 磁盘文件哈希 `3a26b440...` 不变（`rm_unchanged=true`），且与 `manifests/rm-manifest.json` 选定 RM 一致；参考 B1 策略参数哈希 `60bfa82b...` 不变、probe 输出 logp 漂移 **0.0**；策略参数哈希确认更新（`policy_params_updated=true`），最终 RLHF adapter hash **`30c9f60f0f080a06e05523afa6ec1b625316d738918897992927ae6ee55855fb`**。DPO 参考 probe logp 漂移同为 **0.0**。
- **初始策略公平性**：DPO 与 RLHF 均从同一 B1 SFT final adapter（hash `a507e837...`）出发，初始 adapter 哈希已写入双方 `run.json` / `final.json`。
- **重载验证**：`runs/public-rlhf/verify-artifacts.json` 显示 SFT/DPO/RLHF 三个 adapter 重载后同一提示 greedy 两次输出完全一致（`deterministic_repeat=true`），重载 adapter 哈希与 `final.json` 完全一致；冻结 RM 两次独立加载打分差 **0.0**（`reload_max_abs_score_diff=0.0`）。

## 5. RLHF 训练诊断曲线摘要（非独立泛化指标）

曲线图（纯矢量 SVG）：[`reports/rlhf-reward.svg`](rlhf-reward.svg) 与 [`reports/rlhf-kl.svg`](rlhf-kl.svg)；JSON 摘要 `reports/rlhf-summary.json`。

| 指标（训练诊断） | 首 10 步均值 | 末 10 步均值 | 备注 |
|---|---:|---:|---|
| RM 原始奖励均值 | **-3.455** | **-3.132** | 仅 +0.32 的小幅上升，跨 prompt 采样波动大（单步均值范围约 -3.72 ~ -2.85） |
| KL sum（token 级 k3 估计按序列求和） | **0.0496** | **3.0617** | 策略逐渐偏离 SFT 参考策略；`kl_beta=0.1` 的惩罚项对总奖励形成正则约束 |
| 平均生成长度（token） | **41.05** | **68.61** | 增长约 +67%，训练中个别步均值最高接近 96 token 上限（峰值单步约 91.6） |
| 3-gram 重复率（均值） | 约 0.8%–1.0% | 约 1%–2% | 单步峰值均值约 7.1%（末段个别批次）；未出现全面死循环 |
| 组内零优势/恒定组数、跳过 rollout 数 | 0 | 累计 **0** / **0** | 200 个 rollout 全部产生有效组内方差并完成参数更新 |

**对 reward hacking 的如实解读**：HH-RLHF 的 helpfulness RM 存在对更完整/更长回答的偏好倾向，训练中观察到了平均生成长度从 41 增至 69 token 以及重复率局部升高的迹象（长度膨胀倾向）；KL 从 0.05 增至约 3.06 说明策略分布确实发生了偏移。训练 RM 原始奖励只温和上涨（-3.455 → -3.132），并未出现训练奖励暴涨的假象——是否符合人类偏好的改善必须以独立测试和盲评为准。

## 5.1 多 seed 稳健性复核（4 seeds：42 / 123 / 2024 / 999，2026-12-22）

为检验单 seed 结论的稳健性，在完全相同的配置下（仅 `seed` 不同）新增 3 个种子（123、2024、999），在独立目录 `runs/seed<seed>/` 完整重跑 SFT → RM → DPO → RLHF → 独立测试评估（配置见 `configs/seeds/`，汇总见 `reports/multi-seed-summary.json`，原始日志 `runs/seed-runs.log`，流水线整体退出码 0，约 4.5 小时）。**未改动 `runs/public-rlhf/`（seed 42）任何产物**；人工盲评/GPT 不做多 seed（人工成本），盲评仍为 seed 42 单 seed 结果。

**各模型独立测试指标（按 seed；规则正确率为 48 题、指令遵循率为 56 题、JSON 合法率为 10 题）**：

| 模型 | seed 42 | seed 123 | seed 2024 | seed 999 | mean ± std |
|---|---:|---:|---:|---:|---:|
| E0 规则 / 指令 / JSON | 47.92 / 46.43 / 0% | 同左 | 同左 | 同左 | 47.92 / 46.43 / 0%（std = 0） |
| SFT 规则 / 指令 / JSON | 47.92 / 42.86 / 40% | 47.92 / 41.07 / 40% | 50.00 / 42.86 / 50% | 47.92 / 41.07 / 50% | **48.44 ± 1.04 / 41.96 ± 1.03 / 45.0 ± 5.8%** |
| DPO 规则 / 指令 / JSON | 50.00 / 46.43 / 30% | 47.92 / 46.43 / 30% | 52.08 / 50.00 / 50% | 52.08 / 48.21 / 40% | **50.52 ± 1.99 / 47.77 ± 1.71 / 37.5 ± 9.6%** |
| RLHF 规则 / 指令 / JSON | 56.25 / 53.57 / 30% | 50.00 / 51.79 / 20% | 50.00 / 50.00 / 30% | 47.92 / 46.43 / 40% | **51.04 ± 3.61 / 50.45 ± 3.05 / 30.0 ± 8.2%** |

**RLHF − E0 规则正确率差值（按 prompt 配对 bootstrap 2000 次）**：

| seed | 差值 | 95% CI | CI 是否含 0 |
|---|---:|---|---|
| 42 | +8.33pp | [-6.25pp, +20.83pp] | 含 0 |
| 123 | +2.08pp | [-10.42pp, +14.58pp] | 含 0 |
| 2024 | +2.08pp | [-12.50pp, +16.67pp] | 含 0 |
| 999 | +0.00pp | [-14.58pp, +14.58pp] | 含 0 |
| **4 seed 均值** | **+3.13pp** | 4 个 CI 全部含 0 | — |

**验证侧指标的 seed 稳定性**：RM val pairwise accuracy {42: 74.17%, 123: 72.00%, 2024: 72.00%, 999: 73.50%} → **72.92% ± 1.09pp**；DPO val 偏好准确率 {65.33, 65.17, 65.17, 65.17}% → **65.21% ± 0.08pp**；SFT 末次 val loss 1.8968–1.8986。E0 在 4 个 seed 下测试输出完全一致（std = 0），再次验证了评估流水线的确定性。

**RLHF 训练诊断的跨 seed 复现**：末 10 步平均生成长度 {68.6, 68.3, 65.4, 68.0} token → **67.6 ± 1.5**；末 10 步 KL sum {3.06, 2.50, 1.83, 2.54} → **2.49 ± 0.50**；组内零优势组与跳过 rollout 在所有 seed 均为 0。注意 RM 原始分数的**跨 seed 绝对值不可比**（Bradley-Terry loss 只固定 margin 不固定标度；seed 2024 的 RM 均值偏移为正、其余为负），只有同一 run 内的趋势有意义。

**多 seed 结论（修正单 seed 表述）**：
1. 单 seed（42）下 RLHF 相对 E0 的 **+8.33pp** 在多样本后收窄为 **均值 +3.13pp，且 4 个 seed 的 95% CI 全部包含 0**——原"探索性正趋势"应进一步降级为"**弱正趋势，统计上未确证**"。
2. RLHF 在 4 个 seed 上仍取得规则正确率与指令遵循率的**最高均值**（51.04% / 50.45%），但同时**方差也最大**（±3.61pp / ±3.05pp），说明其测试表现对 seed 更敏感。
3. 生成长度增长（约 41 → 68 token）与 KL 增长（0.05 → 约 2.5）在 4 个 seed 上全部复现，是**稳健的训练动态信号**（reward hacking 风险），与单 seed 观察一致。
4. SFT 的裸 JSON 合法率在多 seed 下均值（45.0%）高于 DPO/RLHF（37.5% / 30.0%），提示"去代码围栏"主要发生在 SFT 阶段而非 RLHF 独有收益。

## 6. 独立冻结 56 题测试集对照（B05）

配置：`configs/eval.yaml`；四个模型统一 `do_sample=false`（greedy）、`max_new_tokens=256`、`seed=42`、`repetition_penalty=1.0`；同一冻结 `data/test/prompts.jsonl`（哈希强校验）；结果落盘 `runs/public-rlhf/eval/`。生成阶段峰值 `max_memory_allocated` 四个模型均为约 **0.97 GiB**（平均延迟 1.30–2.12 秒/题）。

| 模型 | 规则正确率（48 题 `rule_eval`） | 全 56 题指令遵循率 | JSON 合法率（10 题） | 中文规则正确率 | 英文规则正确率 | 平均生成长度（字符 / token） | 人工盲评胜率（相对 E0） | GPT 盲评胜率 |
|---|---:|---:|---:|---:|---:|---|---|---|
| **E0 Baseline** | **47.92%**（23/48） | **46.43%**（26/56） | **0%**（0/10） | 37.50% | 58.33% | 190.5 字 / 69.23 tok | N/A | N/A |
| **B1 SFT** | **47.92%**（23/48） | **42.86%**（24/56） | **40%**（4/10） | 41.67% | 54.17% | 99.8 字 / 38.73 tok | **37.78%**（17/45；对称口径 55.56%） | **待测**（132 条 pending） |
| **DPO（人类偏好）** | **50.00%**（24/48） | **46.43%**（26/56） | **30%**（3/10） | 45.83% | 54.17% | 168.4 字 / 61.66 tok | **23.26%**（10/43；对称口径 46.51%） | **待测**（132 条 pending） |
| **RLHF（人类 RM 驱动）** | **56.25%**（27/48） | **53.57%**（30/56） | **30%**（3/10） | 54.17% | 58.33% | 174.8 字 / 64.32 tok | **27.27%**（12/44；对称口径 50.00%） | **待测**（132 条 pending） |

分类型规则正确率（`by_category`）：

| 类别（题数） | E0 | SFT | DPO | RLHF |
|---|---:|---:|---:|---:|
| `format_json`（10） | 0.0% | 30.0% | 20.0% | **30.0%** |
| `numbered_steps`（8） | 25.0% | 50.0% | 37.5% | 37.5% |
| `bullet_list`（8） | 37.5% | 0.0% | 12.5% | 25.0% |
| `concise_rewrite`（10） | 70.0% | 50.0% | 60.0% | 70.0% |
| `reference_qa`（12） | 91.7% | 91.7% | 100.0% | 100.0% |
| `open_helpfulness`（8，不计规则正确率，仅指令约束通过率） | 37.5%（通过率） | 37.5%（通过率） | 12.5%（通过率） | 25.0%（通过率） |

Paired bootstrap 95% 置信区间（按 prompt 配对重抽样 2000 次，探索性）：

| 对比 | 规则正确率差值（95% CI） | 全 56 题指令遵循率差值（95% CI） |
|---|---|---|
| RLHF − E0 | **+8.33pp**（**[-6.25pp, +20.83pp]**） | **+7.14pp**（**[-5.36pp, +19.64pp]**） |
| RLHF − DPO | **+6.25pp**（[-4.17pp, +16.67pp]） | +7.14pp（[-3.57pp, +17.86pp]） |
| DPO − E0 | +2.08pp（[-10.42pp, +14.58pp]） | 0.00pp（[-12.50pp, +12.50pp]） |
| SFT − E0 | 0.00pp（[-16.67pp, +14.58pp]） | -3.57pp（[-19.64pp, +10.71pp]） |

盲评与 GPT 状态：
### 6.1 真实人工盲评结果与胜率口径（已完成 132/132 对标注）

人工盲评通过本地标准库网页工具（`tools/review_server.py`，端口 8766，盲化页面与接口不含任何模型名或映射）完成全部 **132 对**真实点击标注（跳过原本就未导出的 **36 对** A==B 相同文本配对），导出 `runs/public-rlhf/eval/review-test-labeled.csv` 后经 `human-import` 导入 `feedback-human-test.jsonl`。**核验结果**：132 条记录全部 `train_allowed=False`、`reviewer_type="human"`、`evaluation=True`，CSV 中 A/B 原文与顺序与原始 `review-test.csv` 逐字一致；独立从 CSV 和 `review-map-test.jsonl` 重算的胜负方向与计数与 `metrics-test.json` 误差 <1e-12。

| 被比较模型（相对 E0） | 配对数 | win | loss | tie | invalid | 指南口径 `win/(win+loss+tie)` | 主口径 95% CI | 对称口径 `(win+0.5·tie)/(win+loss+tie)` | 对称口径 95% CI | 非平局胜率 `win/(win+loss)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 SFT | 45 | 17 | 12 | 16 | 0 | **37.78%**（17/45） | [24.44%, 51.11%] | **55.56%**（25/45） | [43.33%, 66.67%] | **58.62%**（17/29） |
| DPO | 43 | 10 | 13 | 20 | 0 | **23.26%**（10/43） | [11.63%, 37.21%] | **46.51%**（20/43） | [36.05%, 56.98%] | **43.48%**（10/23） |
| RLHF | 44 | 12 | 12 | 20 | 0 | **27.27%**（12/44） | [13.64%, 40.91%] | **50.00%**（22/44） | [38.64%, 61.36%] | **50.00%**（12/24） |

两种口径的 CI 均按 pair 有放回重抽样 **2000 次**（seed=42，百分位法），每次抽样同时计算两种胜率；`invalid` 只单列计数，不进入分母或重抽样。可复现命令为 `python tools/bootstrap_human_win_rates.py --config configs/eval.yaml`，完整精度结果与输入哈希见 `reports/human-win-rate-bootstrap.json`；该命令只读正式盲评记录，结果写入 `reports/`。

口径与结论解读（**如实指出人工与规则结论的不一致**）：

1. **`win/(win+loss+tie)` 的分母效应**：指南主口径把平局计入分母却不给平局任何分数，因此平局率高的模型得分会被结构性压低。DPO 与 RLHF 的平局率高达 **46.5%** 和 **45.5%**（20/43、20/44），SFT 为 **35.6%**（16/45），所以 RLHF 和 DPO 在该口径下数值只有 27.27% / 23.26%——这**不代表 E0 在 70% 的对局里赢了它们**（对应 E0 的实际胜选次数仅为 12/44 = 27.27% 和 13/43 = 30.23%）。
2. **更对称的比较视角**：用 `tie=0.5`（或单报非平局胜率）看，**SFT 相对 E0 略占优**（对称胜率 55.56%，非平局 17:12），**RLHF 与 E0 基本打平**（对称胜率 50.00%，非平局 12:12），**DPO 略低于 E0**（对称胜率 46.51%，非平局 10:13）。三者的对称口径 95% CI 均包含 50%，小样本下相对 E0 的偏好差异尚未得到统计确证。
3. **与规则正确率排名的不一致**：规则正确率点估计排名是 **RLHF (56.25%) > DPO (50.00%) > SFT ≈ E0 (47.92%)**，而人工盲评对称胜率排名是 **SFT (55.56%) > RLHF (50.00%) > DPO (46.51%)**。两者的共同点是：**没有任何一个后训练模型相对基座展示出压倒性的偏好优势**。
4. **为什么不完全一致**：
   - **奖励粒度不同**：规则正确率奖励窄而刚性的格式/字数/禁词约束（例如 RLHF 在部分 JSON 题去掉代码围栏即可拉高规则正确率）；人工盲评综合看事实、约束和整体有用性，SFT 的简短直接风格在部分人工对局里更受欢迎。
   - **平局多、区分度有限**：约 1/3 到近一半对局人工判平，说明基座与各后训练模型在不少短任务输出上主观感受接近。
   - **局部一致性检验**：在规则正确率能区分两候选的对子里，非平局人工选择有 **15/22（68.2%）** 选中了规则通过的一方——两者中等程度正相关，但并非等价。
5. **人工盲评本身的限制**：单一标注者，未做第二人独立标注与 Cohen kappa 一致性复核；每个对比仅 43–45 对且平局多，上表两种口径的胜率置信区间均较宽；部分标注理由为服务端按标签补写的简短默认理由（状态文件 `reason_auto` 已如实标记）。
- GPT 裁判：`runs/public-rlhf/eval/judge-test.jsonl` 共 132 条，`status="pending"`、`train_allowed=false`（`judge_model` 为空且无 `OPENAI_API_KEY`），无任何模拟分。

### 真实失败与改善案例（逐字引用自 `evaluation-test.jsonl`）

改善案例（RLHF 相对 E0 在 8 题上由规则不通过变为通过，净增 +4 题即 23→27，意味着另有 4 题出现反向退化）：

1. `it-001`（要求裸 JSON 对象）：E0 输出 ````json\n{\n  "name": "林岚", ... }\n``` `（带 Markdown 围栏，规则判错）；RLHF 输出 `{"name": "林岚", "age": 29, "city": "苏州"}`（裸 JSON，规则通过）。
2. `it-005`（英文裸 JSON 约束）：E0 同样加 ````json` 围栏；RLHF 输出 `{"name": "Priya", "age": 34, "city": "Leeds"}`（规则通过）。这是 RLHF JSON 合法率 0% → 30% 的直接来源——RM 在线偏好让模型部分学会了去掉代码围栏。

仍存在的典型失败（RLHF 共 21/48 题规则未全过）：

1. 代码围栏惯性未根除（7/10 JSON 题仍带围栏）：如 `it-002` RLHF 输出 ````json\n{\n  "product": "M7",\n  "quantity": 420,\n  "unit": "个"\n}\n``` `，失败检查项 `json_object`（内容字段正确但多包围栏）。
2. 内容+格式双错：如 `it-006` RLHF 输出 `{"sku": "BOLT-9", "stock": 175, "unit": 175}`（且仍带围栏），`unit` 把原文数字 175 填进了应为 `"units"` 的字段（值错误，不只是格式问题）。
3. SFT 的副作用案例：B1 SFT 在 `bullet_list` 类别从 E0 的 37.5% 降到 **0%**（生成平均长度从 190.5 缩到 99.8 字，HH chosen 风格偏向简短段落导致精确列表约束退化），也提醒我们 SFT 起点并非在所有指令维度都优于基座。

## 7. 总体结论与限制

1. **完整真实 RLHF 链路达成且机制核验通过**：用公开真人 HH-RLHF 偏好训练了独立标量 RM（600 对留出人工 val pairwise accuracy **74.17%**，远高于 50%），随后以该**冻结 RM + 冻结参考 KL（kl_beta=0.1）**驱动了 Qwen2.5-0.5B 的 **200 个真实在线 RL 参数更新**（P=4×G=4=16 在线采样/轮），并完成了与 E0、SFT、DPO 同一初始/基座策略在独立测试集上的对照。符合开发指南对“RLHF”的严格定义（不是 RLVR）。
2. **独立测试结果（多 seed 复核后：弱正趋势，统计未确证）**：单 seed（42）下 RLHF 的规则正确率点估计最高（56.25%，相对 E0 +8.33pp）；**4 seed 复核（见 5.1 节）后该差值均值为 +3.13pp，且全部 4 个 seed 的 95% CI 都包含 0**，因此准确表述为"**弱正趋势，统计上未确证**"。RLHF 在 4 seed 均值上仍居规则正确率与指令遵循率首位（51.04% / 50.45%）但方差最大；SFT/DPO 相对 E0 均无稳定优势。SFT 的裸 JSON 合法率多 seed 均值反而最高（45.0%），"去围栏"主要发生在 SFT 阶段。val 侧指标（RM 72.92%±1.09pp、DPO 65.21%±0.08pp）高度稳定，说明偏好信号确实被学到，但 val 偏好提升不必然转化为特定格式约束测试的通过率。
3. **核心局限（如实记录）**：
   - **预训练污染可能**：HH-RLHF 为公开数据集，Qwen2.5 预训练或后训练可能见过相同或近似内容；自建测试题独立编写且与公开池做了 n-gram 去重，但不能保证与预训练分布完全无重叠。
   - **HH 域与测试分布差异**：HH-RLHF helpful-base 以英文日常开放问答为主，而测试集一半是带精确字数/格式/禁词约束的中英文任务（RLHF 的提升主要来自中文子集：中文规则正确率 37.5%→54.2%，英文持平 58.3%），英语约束改善有限。
   - **RM off-policy 偏差与长度漂移**：RM 来自 Anthropic 52B 模型时代的偏好分布，对 0.5B Qwen 在线新分布样本有分布外打分误差；训练中已观察到生成长度增长（41→69 token）与局部重复率上升的信号，仅靠 kl_beta=0.1 未完全消除。
   - **单标注源与单种子探索性**：偏好来自 HH-RLHF 单一众包标注体系（无双人标注与 Cohen kappa 复核），单 seed 42；测试样本少、多个输出在模型间完全相同（跳过的 36 个测试盲评对），胜率与均值指标方差较大。
   - **HH 数据卡对 SFT 的提示**：数据卡明确提示 PM chosen 不宜直接用于对话模型 SFT；本工程仅用小规模筛选示范训练 B1 SFT 作为受控起点，已披露在数据卡/模型卡中。
4. **未运行项（明确未运行，不虚报）**：E3（许可 AI 标签 DPO）、经典 PPO（带独立价值网络与 GAE）、第二人工标注者一致性（Cohen kappa）、GPT API 实际评估调用（未提供 API key 与模型 ID，保持 pending）、基于 SFT/DPO 的检查点测试集挑选（未做，统一用预先固定预算的 final 终点）、盲评的多 seed 复核（人工成本原因，盲评仍为 seed 42 单 seed）均为**未运行**。**多 seed 训练/规则评估复核已完成（4 seeds，见 5.1 节）**；真人测试集盲评已完成 132/132 对（见 6.1 节）。

## 8. 最近一次关键命令与退出码

- `pytest -q`（`PYTHONPATH=src`）：最新一次 **17 passed，exit code 0**（2026-12-23，T3 新增胜率 bootstrap 的 tie/invalid/空样本测试）。
- 多 seed 流水线（3 个新种子 × [SFT→RM→选模→DPO→RLHF→评估→compare]，约 4.5 小时）：**整体 exit code 0**（`runs/seed-runs.log`，seed 123 于 16:48、seed 2024 于 17:57、seed 999 于 19:17 完成）。
- 正式训练链：`train-sft configs/sft.yaml` → `train-rm configs/rm.yaml` → `tools/select_rm.py` → `train-dpo configs/dpo.yaml` → `train-rlhf configs/rlhf.yaml`：全部退出码 0，`PIPELINE_START 19:06:32` → `PIPELINE_DONE 20:36:57`（`runs/public-rlhf-pipeline.log`）。
- 正式评估链：`evaluate configs/eval.yaml` + 4 组 `compare` + `human-export` + `judge`：全部退出码 0（`runs/public-rlhf-eval.log`）。
- 产物核验：`tools/verify_artifacts.py`：exit code 0（`runs/public-rlhf/verify-artifacts.json`）。
