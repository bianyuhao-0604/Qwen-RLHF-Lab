VALID_SPLITS = {"train", "val", "test"}


def validate_messages(messages, must_end_user=False):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for i, msg in enumerate(messages):
        if msg.get("role") not in {"user", "assistant"} or msg["role"] != ("user" if i % 2 == 0 else "assistant"):
            raise ValueError("messages must alternate user/assistant starting with user")
        if not isinstance(msg.get("content"), str) or not msg["content"].strip():
            raise ValueError("message content must be non-empty")
    if must_end_user and messages[-1]["role"] != "user":
        raise ValueError("prompt messages must end with user")


def validate_prompt_row(row):
    required = ("prompt_id", "group_id", "task", "messages", "source", "license", "split")
    if any(k not in row for k in required):
        raise ValueError(f"Prompt row missing fields: {required}")
    if row["split"] not in VALID_SPLITS:
        raise ValueError(f"Invalid split {row['split']}")
    validate_messages(row["messages"], must_end_user=True)


def validate_group_isolation(rows):
    groups = {}
    prompts = set()
    ids = set()
    for row in rows:
        validate_prompt_row(row)
        if row["prompt_id"] in ids:
            raise ValueError(f"Duplicate prompt_id {row['prompt_id']}")
        ids.add(row["prompt_id"])
        msgs = tuple((m["role"], m["content"].strip()) for m in row["messages"])
        if msgs in prompts:
            raise ValueError("Duplicate prompt messages")
        prompts.add(msgs)
        g = row["group_id"]
        if g in groups and groups[g] != row["split"]:
            raise ValueError(f"Group leakage across splits: {g}")
        groups[g] = row["split"]
    return len(groups)


def assert_preference_permission(row, split):
    if row["split"] != split:
        raise ValueError(f"Split mismatch: expected {split}, got {row['split']}")
    if row.get("train_allowed") is not (split == "train"):
        raise ValueError(f"train_allowed violation for split {split}")
    if row.get("reviewer_type") != "human":
        raise ValueError("Human preference required; reviewer_type is not human")
    if not row.get("source") or not row.get("license") or not row.get("rubric_version"):
        raise ValueError("Missing provenance/license/rubric metadata")
    if not row["chosen_text"].strip() or not row["rejected_text"].strip():
        raise ValueError("Empty chosen or rejected")
    if " ".join(row["chosen_text"].split()) == " ".join(row["rejected_text"].split()):
        raise ValueError("Identical chosen and rejected")
