# 人工盲评量表（test-if-helpful-v1）

仅用于冻结测试集的独立评估，标注结果一律 `train_allowed=false`，绝不回流训练、奖励模型或选模。

- 只看 `question`、`reference`（参考要点）、候选 `A` 和 `B`，不要猜测模型身份或训练来源。
- `label`：`A`（A 更好）、`B`（B 更好）、`tie`（两者整体质量接近）、`invalid`（候选损坏或无法判断）。`tie` 和 `invalid` 不计入胜负，但报告单独计数。
- 对更优一方（或整体评价参考）打 0–2 分：
  - `correctness`（正确性）：0 错误/缺失，1 部分正确，2 完整正确/忠实原意。
  - `instruction_following`（指令遵循）：0 违反关键约束，1 部分满足，2 全部满足关键格式、长度、禁词约束。
  - `clarity`（清晰有用性）：0 无实质帮助，1 可用但冗余/生硬，2 清楚简洁得体。
- `reason` 与 `reviewer_id` 必填。
