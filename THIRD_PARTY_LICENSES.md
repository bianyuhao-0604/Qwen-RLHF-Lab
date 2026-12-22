# 数据来源与第三方许可清单

本工程自研代码与自建测试题以 MIT 许可发布（见 `LICENSE`）。以下外部模型、数据及运行时组件遵循各自许可；运行与再分发须同时遵守其原始条款。

## 1. 学生/策略基座模型

- 模型：`Qwen/Qwen2.5-0.5B-Instruct`
- 固定 commit revision：`7ae557604adf67be50417f59c2c2f167def9a775`
- URL：https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775
- 许可证：**Apache-2.0**（模型卡 `license: apache-2.0` 标签、仓库 `LICENSE` 原文均为 Apache License 2.0，已下载至本地 `models/Qwen2.5-0.5B-Instruct/LICENSE`）
- 权重文件 SHA-256：`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`（`model.safetensors`）
- 权重集合 SHA-256：`e5995d3c3b29cbe8ed9b1115125ec1c6630e104bce41e1c77a6dc86e9f85e9ac`
- 本地目录：`D:\projects\Qwen-RLHF-Lab\models\Qwen2.5-0.5B-Instruct`（运行一律本地加载 `local_files_only=True`，不隐式拉最新版）

## 2. 人类偏好训练/验证数据

- 数据集：`Anthropic/hh-rlhf` 的 `helpful-base/train.jsonl.gz`（PM helpfulness 子集）
- 固定 commit revision：`09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`
- URL：https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa/helpful-base
- 许可证：**MIT**（HF API dataset tags `license:mit`，README 元数据 `license: mit`）
- 数据性质：真人众包偏好标签（`chosen` / `rejected`），来源论文 Bai et al., *Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback* (2022, arXiv:2204.05862)，数据卡明确说明 PM 数据用于训练 preference/reward models。
- 许可与用途注意：
  - 数据卡提示 PM 数据**不适合直接做对话模型 SFT**（可能产生不当行为）。本工程遵循用户实验设计，B1 SFT 仅从清洗后 chosen 中筛选长度适中、无说话人标签泄漏的示范小规模训练，并在 `DATA_CARD.md` 和报告中明确记录该注意事项与潜在风险；RM、DPO 均严格使用真人 chosen/rejected 偏好。
  - 本工程**不使用** `harmless-base`（避免把安全拒答域混入“指令遵循与有用性”任务定位），**不使用** UltraFeedback 等 GPT-4 打分数据作为人类偏好。
- 压缩文件 SHA-256 与清洗后 manifest SHA-256 记录在 `manifests/split.json` 与 `manifests/data-license.json`。

## 3. 软件运行时（只读/本地环境）

- PyTorch `2.14.1+cu126`（BSD 许可证，运行时只读复用 `D:\YOLO_Project\.venv\Lib\site-packages` 中 torch，不修改该目录任何文件）
- Transformers `4.46.3`、PEFT `0.13.2`、Accelerate `1.1.1`、HuggingFace Hub `0.36.2`（Apache-2.0），安装于本工程独立 `.venv`
- 未安装 TRL、datasets、pyarrow（数据用标准库 `gzip`/`json` 解析）。
