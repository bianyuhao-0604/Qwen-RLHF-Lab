# 模型卡（MODEL_CARD）

## 1. 模型概览

本工程在 **Qwen2.5-0.5B-Instruct** 上构建 LoRA 参数高效训练链路，比较以下策略模型与一个独立奖励模型：

| 名称 | 类型 | 初始化与数据来源 | 方法说明 | 产物路径 |
|---|---|---|---|---|
| E0 (B0) | 原始指令基座 | `Qwen/Qwen2.5-0.5B-Instruct` | 不做微调 | `models/Qwen2.5-0.5B-Instruct` |
| B1 / SFT | 策略模型（LoRA） | 从 E0 基座出发 | 对筛选后的公开人类偏好 chosen 示范做 LoRA 监督微调（completion token 损失） | `runs/public-rlhf/sft/final` |
| RM（奖励模型） | 独立标量价值模型 | Qwen2.5-0.5B 主干 + LoRA + 标量 Linear head | 用真人 HH-RLHF chosen/rejected 计算 Bradley-Terry `-log sigmoid(r_c-r_r)` | `runs/public-rlhf/rm/final` |
| DPO（公开人类偏好对照） | 策略模型（LoRA） | 从 B1 SFT adapter 出发，参考策略为 B1 冻结副本 | 同一公开人类 train 偏好对 LoRA DPO | `runs/public-rlhf/dpo/final` |
| RLHF（人类反馈强化学习） | 策略模型（LoRA） | 从 B1 SFT adapter 出发，冻结参考为 B1 副本 | 在线采样 G=4 候选 → **冻结人类 RM** 打分 − `kl_beta` × 参考 KL → 组内 advantage + clip 更新 | `runs/public-rlhf/rlhf/final` |

**命名纪律说明**：本工程只有 B3/正式阶段的 RLHF 符合“RM 由真实人类偏好训练 + 冻结 RM 实际驱动在线 RL 参数更新”的严格 RLHF 定义。早期旧工程中的规则奖励 R3 仅称 RLVR（本工程不包含规则 GRPO 主实验）。

## 2. 基座模型与许可证

- 模型 ID：`Qwen/Qwen2.5-0.5B-Instruct`
- 固定 Hugging Face commit revision：`7ae557604adf67be50417f59c2c2f167def9a775`
- 许可：**Apache-2.0**（模型卡与 LICENSE 文件核实）
- 本地路径：`D:\projects\Qwen-RLHF-Lab\models\Qwen2.5-0.5B-Instruct`
- `model.safetensors` SHA-256：`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`
- 权重集合 SHA-256：`e5995d3c3b29cbe8ed9b1115125ec1c6630e104bce41e1c77a6dc86e9f85e9ac`
- tokenizer chat template SHA-256：`cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`
- 参数量：494,032,768（0.5B）；实际结构投影层 `down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj`；LoRA `target_modules` 选定并核实 `["q_proj", "k_proj", "v_proj", "o_proj"]`，rank=8、alpha=16。

## 3. 训练配置与实测训练成本

统一超参起点（非最优宣称，未使用测试集调参）：

- SFT：LoRA rank 8 / alpha 16 / dropout 0.05，lr 1e-4，max_length 768，micro_batch 2 × 梯度累积 2（有效 batch 4 序列），只计算目标 completion token 交叉熵。
- RM：LoRA rank 8 / alpha 16 / dropout 0，标量 Linear(896, 1, bias=False) 在最后一个非 pad token 上取值（head 以 float32 保存为 `rm_head.safetensors`，与 LoRA adapter 一起保存/恢复）；lr 1e-4，375 步（有效 batch 16 对 ≈ 1 epoch），`rm_max_length=768`；primary pairwise accuracy 口径 `r_c > r_r` 为 win、`r_c == r_r`（容差 0.0）为 tie 计入分母 `wins / n`，另报非平局准确率 `wins/(wins+losses)`；按 val pairwise accuracy 在 best 与 final 中选定冻结 RM（仅看 val）。
- DPO：`beta=0.1`，lr 1e-5，300 步（有效 batch 16 对），初始策略与冻结参考均为 B1 SFT adapter；冻结参考 logp 在训练前大批量离线预计算并落盘缓存（记录数据哈希 + 参考 adapter/模型哈希 + 缓存文件 SHA-256 强校验），训练阶段仅 policy 带梯度前向并逐对 backward；训练前后 probe reference logp 偏差实测核对。
- RLHF：从 B1 SFT adapter 出发（与 DPO 完全同一初始策略，另存冻结 B1 参考模型副本），每轮 rollout 采样 `P=4` 个 train prompt × `G=4` 条 completion（16 条序列一次 batched 生成，`max_new_tokens=96`、`max_length=512`，温度 0.9、top_p 0.95），每轮 1 次纯 on-policy 更新；RM 全程 `eval()` + `torch.no_grad()` 且 `requires_grad=False`，训练前后同时核对 RM 文件哈希与参数张量哈希不变。奖励公式 `total_reward = rm_score - kl_beta * sum_token_k3_KL`，`kl_beta=0.1`，每个 prompt 组内优势 `A_i = (R_i - mean(R)) / (std(R) + 1e-8)`，合并非恒定组做 PPO clip（epsilon=0.2），梯度裁剪 1.0。

实测训练成本与 RM 指标（正式运行完成后回填，未实测项保持“待测”）：

| 模型 | 数据规模（train/val） | 实际 optimizer steps | 首步 → 末步 loss | 验证指标（val） | 峰值显存 GiB | 平均秒/步 | 配置与 checkpoint |
|---|---|---:|---|---|---:|---:|---|
| B1 SFT | SFT 抽样池 4,500（5,721 中），val 200 | 250 | 2.333 → 2.076 | val loss 1.970 → 1.898（n=200） | 5.90 | 1.33 | `configs/sft.yaml` → `runs/public-rlhf/sft/final` |
| RM | 偏好对 6,002 / 600（有效 batch 16 对） | 375 | 0.8288 → 0.6528 | val pairwise accuracy **74.17%**（n=600，best 与 final 同在此步最高） | 5.17 | 2.20（含 5 次全量 val） | `configs/rm.yaml` → `runs/public-rlhf/rm/final`（按 val 选定） |
| DPO | 偏好对 6,000 / 600（有效 batch 16 对） | 300 | 0.6886 → 0.6590 | val DPO loss 0.6560、val 偏好准确率 **65.33%**（n=600） | 4.62 | 5.01（含阶段性系统争用） | `configs/dpo.yaml` → `runs/public-rlhf/dpo/final` |
| RLHF | 公开 train prompt 抽自 6,002 对（P=4×G=4） | 200 | policy loss 围绕 0 小幅波动（首10均值 +0.00023，末10均值 -0.00011） | 训练诊断：RM reward -3.455→-3.132、KL sum 0.050→3.062（非独立指标） | 5.89 | 10.55（含系统争用段） | `configs/rlhf.yaml` → `runs/public-rlhf/rlhf/final` |

## 4. 独立冻结测试集实测结果

同一冻结 56 题、`greedy`（`do_sample=false`）、`max_new_tokens=256`、`seed=42` 生成：

| 模型 | 规则正确率（48 题 rule_eval） | 全 56 题指令遵循率 | JSON 合法率（10 题） | 中文/英文规则正确率 | 人工盲评胜率（相对 E0） | GPT 盲评胜率 | 训练成本 |
|---|---|---|---|---|---|---|---|
| E0 Baseline | 47.92%（23/48） | 46.43%（26/56） | 0%（0/10） | 中 37.50% / 英 58.33% | N/A | N/A | 基座无训练成本 |
| B1 SFT | 48.44% ± 1.04pp（4 seeds） | 41.96% ± 1.04pp | 45.0% ± 5.8pp | seed42 单 seed：中 41.67% / 英 54.17% | **37.78%**（17/45；tie=0.5 口径 55.56%，seed 42 单 seed 盲评） | 待测（132 条 pending） | 250 步，5.90 GiB |
| DPO（人类偏好） | 50.52% ± 1.99pp（4 seeds） | 47.77% ± 1.71pp | 37.5% ± 9.6pp | seed42 单 seed：中 45.83% / 英 54.17% | **23.26%**（10/43；tie=0.5 口径 46.51%，seed 42 单 seed 盲评） | 待测（132 条 pending） | 300 步，4.62 GiB |
| RLHF（人类 RM 驱动） | **51.04% ± 3.61pp（4 seeds，均值居首、方差最大）** | **50.45% ± 3.05pp** | 30.0% ± 8.2pp | seed42 单 seed：中 54.17% / 英 58.33% | **27.27%**（12/44；tie=0.5 口径 50.00%，seed 42 单 seed 盲评） | 待测（132 条 pending） | 200 步，5.89 GiB |

> 注：RLHF 训练中的 RM 平均奖励、KL 属于**训练诊断**，RM 奖励上涨不等于泛化提升；上表只看未参与训练的独立测试集。人工盲评已完成全部 132/132 对（`reviewer_type=human`、`train_allowed=false`；主列指南口径 `win/(win+loss+tie)` 平局计入分母不给分，括号内补充对称 `tie=0.5` 口径）。按 pair bootstrap 2000 次的主口径 95% CI：SFT `[24.44%, 51.11%]`、DPO `[11.63%, 37.21%]`、RLHF `[13.64%, 40.91%]`；对称口径依次 `[43.33%, 66.67%]`、`[36.05%, 56.98%]`、`[38.64%, 61.36%]`，均包含 50%。人工胜率与规则排名不一致（规则点估计 RLHF 最高，人工盲评对称口径 SFT 略偏好、RLHF 与 E0 打平），详见 `reports/EXPERIMENT_REPORT.md` 6.1 节与 `reports/human-win-rate-bootstrap.json`。**多 seed 复核（4 seeds）**：RLHF−E0 规则正确率差值均值 +3.13pp、4 个 seed 的 95% CI 全部含 0（弱正趋势未确证）；训练侧长度/KL 漂移在 4 seeds 全部复现（5.1 节）。

## 5. 预期用途、限制与风险

- **适用边界**：本模型/适配器为单卡、小规模（0.5B、数百至上千步）教学与研究对照实验产物，仅用于展示“公开人类偏好 → RM → 在线 RL”完整链路及与 SFT/DPO 的对照，不代表通用能力提升，不可作为生产级助手直接部署。
- **公开数据预训练污染可能**：HH-RLHF 为公开数据，基座模型可能在预训练/后训练阶段见过相同或近似文本；自建测试题是独立编写的显式约束指令，也不能排除与预训练指令模式的重叠。
- **任务与语言域差异**：HH-RLHF helpful-base 以英文日常开放问答为主，与测试集带严格字数/格式/禁词约束的中英双语任务存在分布偏移；RM 在 val 上的 pairwise accuracy 只衡量 HH-RLHF 留出偏好一致性，不保证外推到中文格式约束任务。
- **RM off-policy 偏差与 reward hacking 风险**：RM 训练数据来自 Anthropic 52B 时代模型分布（off-policy），对 0.5B Qwen 在线生成的新分布回复打分存在分布外误差；在线 RL 可能利用 RM 打分偏差（长度膨胀、套话增多、重复或格式退化）。训练中已记录生成长度、3-gram 重复率、KL 和组内恒定奖励组计数供审查，但小规模步数下的结果仍需结合人工盲评判断。
- **单标注源 / 单种子局限**：偏好来自 HH-RLHF 原始众包标签（单一标注体系，未做双人一致性复核），实验只跑 seed 42，所有结论均属**探索性**；测试集仅 56 题，置信区间与胜率样本量有限。
- **SFT 数据卡提醒**：B1 SFT 使用 HH chosen 回复，HH-RLHF 卡片本身建议不要直接对 chosen 做对话 SFT；本工程仅做小步数 LoRA 作为受控对照起点，不能据此推荐通用 SFT 数据配方。
