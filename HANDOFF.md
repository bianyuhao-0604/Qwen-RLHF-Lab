# 交接说明（HANDOFF）

> 本文件面向"接手继续完善项目的 AI 助手 / 本人"。先读 `PROJECT_STATUS.md`（完整状态与实测指标），再读本文件的待办清单。更新：`e4c3c02`（2026-12-22，已推送 GitHub）。

## 0. 工程速查

- 本地路径：`D:\projects\Qwen-RLHF-Lab`；GitHub：`https://github.com/bianyuhao-0604/Qwen-RLHF-Lab`（public，分支 `main`）。
- PowerShell 运行前缀（在工程根目录）：
  ```powershell
  cd D:\projects\Qwen-RLHF-Lab
  $env:PYTHONPATH='src'; $env:PYTHONIOENCODING='utf-8'
  $py = '.\.venv\Scripts\python.exe'
  ```
- 环境：Python 3.11.6；transformers 4.46.3 / peft 0.13.2 装在本工程 `.venv`；torch 2.14.1+cu126 由 `.venv\Lib\site-packages\sitecustomize.py` 只读复用 `D:\YOLO_Project\.venv\Lib\site-packages`（**不得修改 YOLO 环境**）；未安装 TRL/datasets；GPU RTX 4060 Laptop 8GB。
- 硬边界：**只读写本工程目录**；不改动 `runs/public-rlhf/`（seed 42 正式产物）、`runs/public-rlhf/eval/`（含已完成的 132 对人工盲评）以及 `manifests/split.json`、`data/test/prompts.jsonl` 等冻结文件；新实验一律用新目录（参照 `configs/seeds/seed123-*.yaml` 模式）；GPT/盲评数据只读评估，`train_allowed=false` 绝不回流训练；测试集绝不用于调参/早停/选模。

## 1. 已完成（勿重做）

- B00–B07 全链路：公开真人偏好（HH-RLHF MIT）→ 独立 RM（600 对 val pairwise **74.17%**，4-seed 72.92%±1.09pp）→ 冻结 RM 驱动在线 RLHF（**200 真实优化步**，kl_beta=0.1，多 prompt P=4×G=4）→ DPO 对照（val 65.21%±0.08pp），同一 B1 SFT 起点公平对比。
- 独立 56 题冻结测试集 + 规则检查器 + 真人盲评 **132/132 对**（SFT 37.78% / DPO 23.26% / RLHF 27.27%，`win/(win+loss+tie)` 口径；对称 tie=0.5 口径 SFT 55.56% / RLHF 50.00% / DPO 46.51%）。
- 多 seed 复核（42/123/2024/999）：RLHF−E0 规则差值均值 **+3.13pp、4 个 CI 全部含 0**（弱正趋势未确证）；长度/KL 漂移 4 seeds 全部复现。
- 15 项 pytest 全绿；作者邮箱已统一为 GitHub noreply 并推送。

## 2. 待办清单（按推荐优先级；预估为 8GB 单卡耗时）

### T1 GPT 独立盲评（把报告里最后的"待测"清零）— 约 1 小时（ mostly API 时间）
- 用户配置：环境变量 `OPENAI_API_KEY`，并在 `configs/eval.yaml` 设 `judge_model`（如 `gpt-4o-mini`）。
- 命令：`& $py -m qalign.cli judge --config configs/eval.yaml`
- 验收：`runs/public-rlhf/eval/judge-test.jsonl` 132 条中 complete 率、双顺序交换一致性、`train_allowed=false`；更新 `metrics-test.json` 与四份文档中的 GPT 列；与人工 132 对做一致性分析写入报告 6.1 节。
- 纪律：不得写任何模拟分；timeout/非法 JSON/越界分数只记 error，不计入胜负。

### T2 双人人工标注一致性（Cohen kappa）— 半天（人工部分）
- 用 `& $py -m qalign.cli human-export --config configs/eval.yaml --pairs E0:SFT,E0:DPO,E0:RLHF --output runs/public-rlhf/eval/review-second.csv` 给第二人导出（或复用现有 132 对，建议其子集 40 对），网页工具 `tools/review_server.py`（`--port 8767 --eval-dir runs/public-rlhf/eval` 注意输出文件命名冲突，可先复制 review-test.csv 为另一名字）。
- 验收：计算两人离散标签一致率与 Cohen kappa，写入报告 6.1 节第 5 条限制处；第二人标注同样 `train_allowed=false`。

### T3 盲评胜率的 bootstrap 置信区间 — 1–2 小时（纯代码）
- 为每个模型的 `win_rate`（主口径与 tie=0.5 口径）加配对 bootstrap 95% CI（复用 `src/qalign/evaluation/metrics.py: paired_bootstrap_diff` 思路，按 pair 重抽样）。
- 验收：报告 6.1 节表格增加 CI 列；新增/更新 pytest 覆盖 tie/invalid 处理。

### T4 kl_beta 消融（回应已复现的 reward hacking 信号）— 每档约 40–50 分钟 × 3 档
- 复制 `configs/seeds/seed123-rlhf.yaml` 模式，新建 `configs/ablation/klbeta{0.02,0.05,0.1}-*.yaml`：`output: runs/klbeta<X>/rlhf`、`initial_adapter: runs/seed123/sft/final`（固定用 seed123 的 SFT 起点，只变 kl_beta）、`rm_dir: runs/seed123/rm/final`；评估用对应 `run_dir: runs/klbeta<X>/eval`，models 指向 seed123 的 SFT/DPO + 本档 RLHF。
- 验收：对比三档的末 10 步生成长度、重复率、KL、RM reward 与独立测试规则/指令指标；写入报告新章节；**kl_beta 选择依据只能引用 train/val 信号**。

### T5 RM 交叉验证与 score 分布 — 2–3 小时
- 用冻结 RM（`runs/public-rlhf/rm/final`）在 DPO 的 600 对 val（`data/processed/dpo-val.jsonl`）上测 pairwise accuracy（加载器用 `src/qalign/training/rm.py: load_reward_model` + `score_encoded_pairs`），对比 RM-val（HH 分布）与 DPO-val（同一分布）两套 accuracy。
- 另画 RM score 分布（chosen/rejected 直方图数据落 `reports/`），写 off-policy/OOD 讨论。
- 验收：报告 RM 一节补充两张表/图与结论。

### T6 人工 vs 规则分歧的分层分析 — 2–3 小时
- 把 56 题按 `category` 分为"严格格式题"（format_json/numbered_steps/bullet_list/concise_rewrite/reference_qa）与"开放有用性题"（open_helpfulness），分别统计各模型规则正确率与盲评胜率（盲评侧按 prompt_id 关联 category）。
- 验收：报告 6.1 节新增分层表，验证"规则收益主要来自格式题"假设；结论保持双向口径。

### T7 GitHub Actions CI（CPU pytest）— 1 小时
- 新增 `.github/workflows/ci.yml`：`on: [push, pull_request]`，Windows runner，`pip install` 按 `requirements-verified.txt`（torch 用 CPU index 或复用方式需注释说明），跑 `pytest -q`（全部测试为 CPU tiny model，无需 GPU）。
- 验收：push 后 Actions 绿；README 顶部加 badge。

### T8 统一训练曲线面板 — 1–2 小时
- 扩展 `tools/plot_curves.py`，把 SFT/RM/DPO/RLHF 的 loss/accuracy 曲线各出一张 SVG（纯标准库，风格对齐现有 `reports/rlhf-*.svg`），挂入 README。

### T9 对抗性 pytest（续训与冻结校验）— 2–3 小时
- 篡改 checkpoint `state.pt` 中 optimizer 某数值 / RM 参数哈希，断言 `load_checkpoint_state` / RLHF 的 `rm_unchanged` 校验抛错；覆盖 SFT 与 RLHF 两条路径。
- 验收：新增测试全绿。

### T10 规则检查器扩展 — 2–4 小时（可选）
- `src/qalign/feedback/rules.py` 增加：输出语言标记（中/英比例）、精确段落数、列表符号混合检测；同步扩展 `data/test` 若干题或仅扩展检查器（注意：改测试集需新建 manifest，不要动冻结的 56 题）。

## 3. 给接手 AI 的启动指令（新会话直接粘贴）

> 你是 Qwen-RLHF-Lab 的开发助手。工程在 `D:\projects\Qwen-RLHF-Lab`（GitHub: bianyuhao-0604/Qwen-RLHF-Lab）。先读 `HANDOFF.md` 与 `PROJECT_STATUS.md`，核对 git 状态与 `runs/` 产物，不要重做已完成阶段，不要修改 `runs/public-rlhf/`、冻结 manifest 与已标注盲评。按 `HANDOFF.md` 第 2 节从 T1 开始执行我指定的任务；每条任务用真实命令、日志与文档更新验收。严守边界：只动本工程、GPT/盲评只读评估、测试集绝不进训练调参。完成后更新对应文档并本地 commit（不 push，除非我要求）。

## 4. 常用入口

- 汇总：`tools/summarize_seeds.py --seeds 42 123 2024 999`；冒烟核验：`tools/check_smoke.py`；产物核验：`tools/verify_artifacts.py`。
- 数据/冻结：`manifests/split.json`（train 6002/val 600）、`manifests/test-manifest.json`（56 题）、`manifests/rm-manifest.json`（冻结 RM）。
- 评估产物：`runs/public-rlhf/eval/metrics-test.json`、`compare-*.json`、`feedback-human-test.jsonl`、`judge-test.jsonl`（GPT pending）。
- 文档：`reports/EXPERIMENT_REPORT.md`（含 5.1 多 seed、6.1 人工盲评）、`MODEL_CARD.md`、`DATA_CARD.md`、`README.md`。
