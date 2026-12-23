# Qwen-RLHF-Lab：基于公开真实人类偏好的 Qwen 小模型完整 RLHF

工程根目录：`D:\projects\Qwen-RLHF-Lab`（完全独立的全新工程，不依赖也不修改 `D:\pythonprojects\Qwen-Report-main`）。

在单张 RTX 4060 Laptop（8GB）上，用公开真人偏好数据 **Anthropic HH-RLHF (`helpful-base`)** 训练独立标量奖励模型（RM），并用该**冻结 RM + 参考策略 KL 正则**驱动 Qwen2.5-0.5B-Instruct 在线 RL 更新，与基座 E0、小规模 SFT (B1)、人类偏好 DPO 在同一套自建冻结测试集上对照。所有指标来自真实运行产物，未实测项一律写“待测”。

## 1. 方法与命名边界

- **E0 / B0**：原始 `Qwen/Qwen2.5-0.5B-Instruct`（Apache-2.0，固定 commit）。
- **B1 / SFT**：用公开偏好中筛选的 chosen 文本做 LoRA 监督微调（仅计算目标 completion token 损失）。HH-RLHF 卡片对 chosen SFT 有保留意见，仅作小规模受控起点并在数据卡/模型卡披露。
- **独立 RM**：标量 Bradley-Terry 奖励模型 `-log sigmoid(r_c - r_r)`，在留出真人 val 偏好对上计算 pairwise accuracy。
- **DPO（对照）**：同一公开人类 train 偏好对，LoRA DPO（从 B1 出发，冻结 B1 参考策略）。
- **RLHF**：RM 来自真人偏好训练，在线 RL 全程由冻结 RM 打分并加 reference KL 惩罚更新策略——满足此条件才称“人类反馈强化学习（RLHF）”。规则奖励实验若有只能称 RLVR（本工程主链路不用规则奖励训练 RL）。
- **GPT 角色**：GPT 裁判适配器只用于冻结测试集独立盲评，校验结构化输出、超时/错误状态与两次 A/B 交换一致性；`train_allowed=false`，不回流训练/RM/奖励/选模。未配置 API key 和模型 ID 时保持 `pending`，严禁模拟分数。

## 2. 架构与数据流

```mermaid
flowchart TD
  A[Anthropic HH-RLHF helpful-base MIT真人偏好] --> B[多轮解析+边界校验+长度过滤+去重]
  B --> C[按根prompt group划分 train/val 冻结 manifests/split.json]
  T[自建54题独立指令遵循测试集] --> TM[冻结 manifests/test-manifest.json 与训练池零重叠校验]
  C --> RM[train-rm: LoRA + 标量头 BT损失 保存/续训/reload]
  C --> E1[export-data: SFT/DPO 权限与split强校验]
  E1 --> SFT[train-sft: B1 LoRA SFT]
  E1 --> DPO[train-dpo: 人类偏好 LoRA DPO]
  RM --> F[冻结RM权重+参数哈希校验]
  SFT --> RL[train-rlhf: 在线G=4采样 + RM奖励 - kl_beta*KL + group advantage + clip]
  F --> RL
  SFT --> EV[E0 / SFT / DPO / RLHF 同题 greedy 测试生成]
  DPO --> EV
  RL --> EV
  EV --> R[规则约束通过率/长度/错误案例/paired bootstrap]
  EV --> H[人工盲评CSV 与 GPT pending 独立评估]
```

## 3. 代码结构（指南第 7 节）

```text
src/qalign/
  config.py            # 配置加载(支持 extends YAML/JSON)、SHA-256/digest、原子落盘
  schemas.py           # messages/prompt 校验、group 隔离校验、偏好权限校验
  model.py             # 本地模型/tokenizer 加载、chat template completion mask、LoRA 构建
  cli.py               # 全部 subcommand
  data/
    prepare.py         # HH gzip 下载固定 revision、多轮解析清洗、group 划分与冻结 manifest
    split.py           # 规范化、64-bit SimHash 近似去重、group 级 train/val 切分
    export.py          # SFT/DPO 导出与训练加载权限强校验、RL train prompt 加载
    test_set.py        # 54 题自建测试集、确定性约束配置、重叠检查与 test manifest 冻结
  generation.py        # 冻结测试集统一参数生成、adapter hash/显存/延迟记录
  feedback/
    human.py           # 盲化 A/B CSV 导出、映射还原导入、win_rate 统计(tie 单列)
    rules.py           # JSON/编号/列表/字数/必含/禁词/单段/无markdown 确定性检查
    judge.py           # GPT 结构化输出 schema 校验、超时/异常/交换一致性、缓存与预算、pending
  training/
    common.py          # 长度分桶组 batch、按 token 预算自动标定 micro batch、分块 lm_head SFT loss、checkpoint/RNG 保存恢复
    sft.py             # LoRA SFT（SDPA + bf16 + TF32、显式 position_ids、有效 batch 16、--stop-after/--resume）
    rm.py              # ScalarRewardModel（LoRA backbone + rm_head.safetensors）+ BT 训练 + 全量 val 评估与 best/final 保存
    dpo.py             # 离线大批量预计算冻结 ref logp 落盘缓存（数据/参考哈希强校验）+ 逐对 backward LoRA DPO
    rlhf.py            # 多 prompt 批量 rollout（P=4×G=4）、冻结 RM + 冻结 ref KL(k3)、组内优势、PPO clip、每 rollout 1 次更新
  evaluation/
    metrics.py         # 规则/指令/JSON/长度/延迟/按类别与语言细分、bootstrap CI、盲评胜率汇总
    compare.py         # 配对 bootstrap 置信区间比较
```

## 4. 环境与依赖（Windows，Python 3.11.6）

- 独立虚拟环境：`D:\projects\Qwen-RLHF-Lab\.venv`（未改动 `D:\YOLO_Project` 的任何文件）。
- GPU PyTorch 只读复用方式：在新 venv 的 `Lib/site-packages/sitecustomize.py` 中将 `D:\YOLO_Project\.venv\Lib\site-packages` **追加到 `sys.path` 末尾**。因此新 venv 内固定安装的 `transformers==4.46.3`、`peft==0.13.2`、`accelerate==1.1.1` 优先生效，只有 venv 中没有的 `torch==2.14.1+cu126` 从 YOLO 路径加载。
- **不要安装 TRL 或 datasets**：训练循环为 PyTorch + PEFT 自研；数据用标准库 `gzip`/`json` 解析。
- 运行 PowerShell 命令时只需设置 `$env:PYTHONPATH='src'`（`sitecustomize` 已处理 torch 路径；也兼容用户约定的 `$env:PYTHONPATH='src;D:\YOLO_Project\.venv\Lib\site-packages'`），解释器用 `.\.venv\Scripts\python.exe`。
- 精确实测版本见 `requirements-verified.txt`；本地模型固定在 `models/Qwen2.5-0.5B-Instruct`（运行时 `local_files_only=True`）。

## 5. 一键/分步复现命令（PowerShell，在工程根目录执行）

```powershell
cd D:\projects\Qwen-RLHF-Lab
$env:PYTHONPATH='src'
$env:PYTHONIOENCODING='utf-8'
$py = '.\.venv\Scripts\python.exe'

# B00 环境与测试
& $py -m qalign.cli environment
& $py -m pytest -q

# B01 数据准备（HH-RLHF 已固定 revision 与 manifest；prepare 幂等校验哈希，不会重写冻结数据）
& $py -m qalign.cli prepare --config configs/base.yaml
& $py -m qalign.cli prepare-test --config configs/base.yaml
& $py -m qalign.cli export-data --config configs/base.yaml --kind all --split train
& $py -m qalign.cli export-data --config configs/base.yaml --kind all --split val

# B0 基线测试生成（正式完整评估见下方 evaluate）
# 正式训练：B1 SFT → RM → DPO 对照 → 冻结 RM 驱动 RLHF
& $py -m qalign.cli train-sft --config configs/sft.yaml
& $py -m qalign.cli train-rm --config configs/rm.yaml
& $py -m qalign.cli train-dpo --config configs/dpo.yaml
& $py -m qalign.cli train-rlhf --config configs/rlhf.yaml

# 断点续训示例（停止后加 --resume；不指定新 output 时已完成目录会拒绝误覆盖）
# & $py -m qalign.cli train-rm --config configs/rm.yaml --stop-after 500
# & $py -m qalign.cli train-rm --config configs/rm.yaml --resume

# B05 独立测试评估与盲评入口
& $py -m qalign.cli evaluate --config configs/eval.yaml
& $py -m qalign.cli compare --config configs/eval.yaml --baseline E0 --other RLHF
& $py -m qalign.cli human-export --config configs/eval.yaml --pairs E0:SFT,E0:DPO,E0:RLHF
# 真人填写 runs/evaluation/review-test.csv 后另存为 review-test-labeled.csv：
# & $py -m qalign.cli human-import --config configs/eval.yaml --input runs/evaluation/review-test-labeled.csv
# GPT 独立评估（需先在环境变量设置 OPENAI_API_KEY 并在 configs/eval.yaml 填 judge_model）：
# & $py -m qalign.cli judge --config configs/eval.yaml
```

## 6. 评估口径

- 同一冻结 `data/test/prompts.jsonl`（56 题：28 中 + 28 英，48 题可规则核验 + 8 题开放盲评）同一 `generation_config`（greedy，`max_new_tokens=256`，seed 42）。
- 高吞吐显存控制：`sdpa` + bf16 + TF32；SFT/RM/RLHF 取主干 `last_hidden_state` 后按目标 token 分片过冻结 `lm_head`（避免 151k 词表全批 float32 logits 撑爆 8GB）；标定前按 token 预算剔除超大候选，实测峰值 `max_memory_allocated` 控制在约 5.1–5.9 GiB。DPO 离线缓存 ref logp 并逐对 backward。
- `rule_correct_rate`：在 48 个 `rule_eval=true` 题上通过全部确定性约束的比例；`instruction_pass_rate`：全 56 题显式约束通过率；`json_valid_rate`：JSON 题合法对象率。
- 人工盲评：A/B 随机交换、不显示模型名、映射单独存 `review-map-test.jsonl`；胜率 `win/(win+loss+tie)` 同时报告 tie 数与 tie=0.5 口径；`invalid` 单列。未填时保持“待测”。两种口径均提供按 pair 重抽样 2000 次的 95% CI（`tools/bootstrap_human_win_rates.py`，结果见 `reports/human-win-rate-bootstrap.json`）。
- GPT 评估：两次顺序交换一致才计为 `complete`；不一致记 `disagreement`，超时/非法 JSON/越界分数记 `error`，均不计入胜负分母。
- 训练 loss 和 RL 训练中的 RM 奖励/KL 只是训练诊断；结论以独立冻结测试集指标与盲评为准。

## 7. 实测结果摘要

正式产物均在 `runs/public-rlhf/`，独立测试在 56 题（48 题可规则核验）上以统一 greedy（max_new_tokens=256）实测：

| 模型 | 规则正确率（48 题） | 指令遵循率（56 题） | JSON 合法率（10 题） | 人工盲评胜率（相对 E0） |
|---|---:|---:|---:|---|
| E0 Baseline | 47.92% | 46.43% | 0% | N/A |
| B1 SFT（250 步） | 48.44% ± 1.04pp | 41.96% ± 1.04pp | 45.0% ± 5.8pp | 37.78%（17/45；tie=0.5 口径 55.56%，seed 42 单 seed 盲评） |
| DPO（300 步） | 50.52% ± 1.99pp | 47.77% ± 1.71pp | 37.5% ± 9.6pp | 23.26%（10/43；tie=0.5 口径 46.51%，seed 42 单 seed 盲评） |
| RLHF（冻结人类 RM 驱动，200 步，kl_beta=0.1） | **51.04% ± 3.61pp** | **50.45% ± 3.05pp** | 30.0% ± 8.2pp | 27.27%（12/44；tie=0.5 口径 50.00%，seed 42 单 seed 盲评） |

- RM 全量 600 对人工 val pairwise accuracy：**74.17%**（`r_c > r_r` 计 win，tie 容差 0.0 计入分母）。
- **真实人工盲评已完成 132/132 对**（`reviewer_type=human`、`train_allowed=false`）。人工胜率与规则结论**不完全一致**：主口径 `win/(win+loss+tie)` 因平局计入分母不给分而偏向平局少的模型；对称 `tie=0.5` 口径下 SFT 相对 E0 略占优（55.56%），RLHF 与 E0 打平（50.00%），DPO 略低（46.51%）。按 pair bootstrap 2000 次的主口径 95% CI 为 SFT `[24.44%, 51.11%]`、DPO `[11.63%, 37.21%]`、RLHF `[13.64%, 40.91%]`；对称口径依次 `[43.33%, 66.67%]`、`[36.05%, 56.98%]`、`[38.64%, 61.36%]`，均包含 50%。GPT 保持 pending。
- **多 seed 复核（4 seeds：42/123/2024/999）**：RLHF 相对 E0 规则正确率差值均值 **+3.13pp**，4 个 seed 的 95% CI 全部包含 0——准确结论是**弱正趋势、统计未确证**（单 seed 42 的 +8.33pp 属种子偏乐观）。RLHF 4-seed 均值仍居首但方差最大；生成长度约 41→68 token 与 KL 0.05→约 2.5 的漂移在 4 个 seed 全部复现（reward hacking 风险信号）。人工盲评为 seed 42 单 seed（132/132 对已完成）；GPT 未配 API 保持 pending（132 条）。详见 `reports/EXPERIMENT_REPORT.md` 5.1 节与 `reports/multi-seed-summary.json`。
- 完整曲线、典型案例和限制见 `reports/EXPERIMENT_REPORT.md`（含 `rlhf-reward.svg` / `rlhf-kl.svg`）、`MODEL_CARD.md` 与 `PROJECT_STATUS.md`。
