# 数据卡（DATA_CARD）

## 1. 任务定位与总览

本工程聚焦开发指南第 1 节允许的三大主任务之一：**「指令遵循与有用性（开放短回复）」**。不混入大量闲聊无关任务，也不把此前规则冒烟里的 JSON 抽取/数值算术任务当作本工程的核心偏好任务。

两类数据严格分离：

1. **公开真实人类偏好数据**：Anthropic `HH-RLHF` 的 `helpful-base` 子集，仅用于奖励模型（RM）训练/验证、DPO 偏好训练、B1 小规模质量筛选 SFT 以及 RLHF 的 **train split prompt** 采样。`val` 偏好对用于监控 RM pairwise accuracy 和 DPO 验证准确率，不进入训练更新。`test` 自测题绝不进入任何训练或 RL prompt 采样。
2. **自建冻结独立测试集**：56 条人工编写的「指令遵循与有用性」测试题（28 中文 + 28 英文），与公开训练/验证池完全隔离。

## 2. 人类偏好数据来源与许可

- 数据集：`Anthropic/hh-rlhf`，文件 `helpful-base/train.jsonl.gz`
- HF commit revision（固定）：`09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`
- 下载 URL：`https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa/helpful-base`
- 数据卡许可：**MIT**（HF API `license:mit` 标签，README frontmatter `license: mit`；卡片 SHA-256 `f75f40db0268656ba07736ec8e59a9720c1910ce554c85354cec74b1c8bda175`）
- 原始压缩包 SHA-256：`518a5bf288456fc9f3b7c980c54116fba0c52f274d3f4d344675d83e4058f6f4`
- 标签来源：Anthropic 论文所述众包真人偏好比较（`reviewer_type="human"`，rubric_version `hh-rlhf-helpful-base-human-pair-v1`）。
- **明确排除的 AI 标签数据**：未使用 UltraFeedback 等 GPT-4 打分数据集；`helpful-base` 只含偏好对，未把模型生成标签冒充人类打分。
- **数据卡用途提醒（如实披露）**：HH-RLHF 数据卡说明 PM 数据用于训练偏好/奖励模型，并提醒不建议直接用 chosen 做对话模型 SFT（可能诱发不当行为）。本工程为完成 E1/SFT 起点对照，B1 SFT 仅从清洗后的 chosen 中筛选长度适中、无 `Human:` 标签泄漏的示范（5721 train / 572 val）进行小步数 LoRA SFT，并在模型卡与报告中记录该偏离数据卡建议的风险；RM 与 DPO 严格使用原始 chosen/rejected 偏好对。

## 3. 多轮解析、清洗与防泄漏

### 3.1 多轮 HH 格式解析

原始字符串形如 `"\n\nHuman: ...\n\nAssistant: ...\n\nHuman: ...\n\nAssistant: ..."`。
解析器 `src/qalign/data/prepare.py: parse_hh_dialogue` 使用正则 `(?:^|\n\n)(Human|Assistant): ` 切分说话人边界，强制角色严格 `user/assistant` 交替且以 `Human` 开始、`Assistant` 结束；最后一条 Assistant 内容作为候选 completion（chosen 或 rejected），之前的所有轮次作为 prompt `messages`（结尾为 user）。**不使用字符串硬切最后一个 `Assistant:` 的错误做法**。chosen 与 rejected 解析出的上下文 `messages` 必须完全相同，否则记为 `context_mismatch` 剔除。转换后使用 Qwen2.5 chat template 渲染并验证 `full[:len(prefix)] == prefix`。

### 3.2 清洗与去重

- 剔除空回复、规范化后 `chosen==rejected`、根 prompt 规范化后不足 10 字符的样本。
- token 长度过滤：`encode_completion` 检查完整 `prompt+completion` 在 `max_length=768` 以内，超长直接拒绝（不做会截断目标 token 的暴力截断）；目标 completion token 数必须 >0。
- 精确去重：按上下文 `messages` 的 SHA-256 摘要去除重复 prompt 上下文。
- 近似去重：按根 user prompt 的 64-bit SimHash（char 3-gram）滑动窗口比较，汉明距离 ≤4 视为近似重复根 prompt 并去重（避免近似重复源对话跨 split 泄漏）。
- 所有剔除均计数并写入 `manifests/split.json` 的 `exclusions` 字段；原始行 → pair_id/prompt_id/group_id → SFT/DPO 导出文件保持可追溯映射。

### 3.3 按 group_id 先划分后落盘

- `group_id` 取根 user prompt 规范化文本的 SHA-256 前 16 位（同一源对话/根 prompt 派生的所有多轮分支共享同一 group）。
- 先按 `group_id` 为单位用 seed 42 打乱分配 train/val（train 目标 6000 对、val 目标 600 对，凑整到完整 group），断言 train/val `group_id` 集合交集为空后才写盘。
- 冻结文件 SHA-256 写入 `manifests/split.json`；每次 `load_frozen_prompts` 都重新校验文件 SHA-256、内容摘要与 group 唯一 split，防止后续篡改。

冻结统计：

| 指标 | 数值 |
|---|---|
| 原始读取行数 | 43,835 |
| 清洗与去重后候选对数 | 42,639 |
| 剔除合计（原因明细见 split.json） | 1,196（token 超长 239、角色边界异常 185、空轮 55、空/相同 61、根过短 26、上下文重复 63、近似根重复 567） |
| 最终 train 偏好对 / group 数 | **6,002 / 2,172** |
| 最终 val 偏好对 / group 数 | **600 / 219** |
| train/val group 交集 | **0** |
| `prompts.jsonl` SHA-256 | `096d40c89efe912098f702c3460137d429df70278cc80efdd0a1e09406056cca` |
| `preferences-train.jsonl` SHA-256 | `e3d890c1e31020bbefa90de97de31cad87152064bcd928901dd13d34627796c1` |
| `preferences-val.jsonl` SHA-256 | `2777b21756e95a4cad784eaca4184a5ef0294bd11a609ca4706c7c9bc94c88ea` |

入库字段均含 `source="Anthropic/hh-rlhf:helpful-base"`、`license="MIT"`、`reviewer_type="human"`、`rubric_version`、`train_allowed`（train 为 `true`，val 为 `false`）。SFT/DPO 导出时二次校验 `train_allowed`、split、prompt 哈希与内容一致性；测试权限检查测试已覆盖 `train_allowed=false` 拦截。

导出规模：
- SFT：`data/processed/sft-train.jsonl` 5,721 条（质量筛选剔除 281 条并记录原因），`sft-val.jsonl` 572 条（剔除 28 条）。
- DPO：`data/processed/dpo-train.jsonl` 6,002 对，`dpo-val.jsonl` 600 对（HH chosen/rejected 无 tie，不存在 tie 进入偏好对；近似相同/空值在清洗阶段已剔除）。

## 4. 独立冻结测试集

- 文件：`data/test/prompts.jsonl`（56 题：中文 28、英文 28；正式训练前将 54 题草稿补齐 2 道 JSON 约束题后冻结，此前仅在冒烟 E0 上使用旧稿，未参与任何训练）
- 冻结清单：`manifests/test-manifest.json`（文件 SHA-256 `a627fa8d5bf0503af95ddbd7477dfaf16df32f2180b1b5bcc2e0032d393b9a84`；生成后不得改动，加载函数会复核哈希）
- 类别分布：
  - `format_json`（裸 JSON 精确键值与类型）：10 题（5 中 + 5 英），规则核验
  - `numbered_steps`（精确编号步骤数、必含/禁词、长度）：8 题，规则核验
  - `bullet_list`（精确 `- ` 条目数、必含/禁词、长度）：8 题，规则核验
  - `concise_rewrite`（礼貌简洁改写、长度上下限、必留关键词、禁用原句粗俗/啰嗦词、单段）：10 题，规则核验
  - `reference_qa`（给定参考资料的短事实问答、必含正确值、排除干扰值、长度）：12 题，规则核验
  - `open_helpfulness`（共情建议/通俗科普等开放有用性）：8 题，`rule_eval=false`（不计入规则正确率，仍统计显式约束的 instruction 通过率，主要用于人工/GPT 盲评）
- 48 题 `rule_eval=true` 计算任务规则正确率/指令遵循率；全部 56 题都有明确约束可做 `instruction` 规则检查；所有 56 题均带 `rubric_version=test-if-helpful-v1` 的三维 0–2 分量表与参考要点/参考答案。
- 与公开 train/val 池重叠检查：规范化文本精确重叠 **0**，`group_id` 重叠 **0**，最大 char-4-gram Jaccard 相似度 **0.2222**（阈值 <0.35，测试集与公开池无近似重复）。
- 全部测试行 `split="test"`、`train_allowed=false`；训练加载器和 RL prompt 加载器会拒绝非 train 数据。

## 5. 已知数据局限

1. **预训练污染风险**：HH-RLHF 是公开数据集，Qwen2.5 预训练或后训练语料可能接触过部分 HH-RLHF 文本或分布。自建测试题虽为独立编写，但不能证明与模型预训练分布完全无关。
2. **领域与语言差异**：HH-RLHF `helpful-base` 以英文日常问答/建议为主，众包提示简短口语化；自建测试集一半是带严格格式/字数/禁词的中文与英文指令题。RM/DPO 从 HH-RLHF 学到的“偏好”不完全等价于中文约束遵循能力，结果需按 `by_language` 与 `by_category` 分开解读。
3. **SFT 偏离数据卡提醒**：B1 SFT 使用 HH chosen 文本微调对话策略，可能继承参考 52B 模型的部分风格或潜在有害示范倾向；小模型只训练小步数，结果仅代表本实验实际输出。
4. **标注噪声与立场偏差**：HH-RLHF 众包标注存在主观性与标注者偏好偏差，不等同于普适“正确性”。开放短回复没有唯一标准答案，规则正确率只衡量显式约束，不衡量通用智能或事实全面性。
