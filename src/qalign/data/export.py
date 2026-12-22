from ..config import digest, resolve_path, read_jsonl, write_jsonl
from ..model import encode_completion, load_tokenizer
from ..schemas import assert_preference_permission, validate_messages
from .prepare import load_frozen_prompts


def export_sft(config, split, max_samples=None):
    if split not in {"train", "val"}:
        raise ValueError("SFT export forbidden on test split")
    prefs = read_jsonl(resolve_path(config["data_dir"]) / f"preferences-{split}.jsonl")
    rows, audit = [], []
    min_chars = config.get("sft_min_chars", 20)
    max_chars = config.get("sft_max_chars", 1200)
    max_target_tokens = config.get("sft_max_target_tokens", 256)
    tok = load_tokenizer(config)
    for p in prefs:
        try:
            assert_preference_permission(p, split)
        except ValueError as exc:
            audit.append({"pair_id": p.get("pair_id"), "reason": str(exc)})
            continue
        ch = p["chosen_text"]
        import re
        if len(ch) < min_chars or len(ch) > max_chars or re.search(r"(?:^|\n)Human:", ch):
            audit.append({"pair_id": p["pair_id"], "reason": "sft_quality_filter"})
            continue
        try:
            ids, labels = encode_completion(tok, p["messages"], ch, config["max_length"])
        except ValueError:
            audit.append({"pair_id": p["pair_id"], "reason": "sft_token_length"})
            continue
        target_tokens = sum(1 for x in labels if x != -100)
        if target_tokens < 8 or target_tokens > max_target_tokens:
            audit.append({"pair_id": p["pair_id"], "reason": "sft_target_token_bounds"})
            continue
        rows.append({"pair_id": p["pair_id"], "prompt_id": p["prompt_id"], "group_id": p["group_id"],
                     "prompt": p["messages"], "completion": [{"role": "assistant", "content": ch}],
                     "source": p["source"], "license": p["license"], "reviewer_type": "human",
                     "rubric_version": p["rubric_version"], "split": split, "train_allowed": p["train_allowed"]})
        if max_samples and len(rows) >= max_samples:
            break
    out = resolve_path(config["data_dir"]) / f"sft-{split}.jsonl"
    write_jsonl(out, rows)
    write_jsonl(resolve_path(config["data_dir"]) / f"sft-excluded-{split}.jsonl", audit)
    return len(rows)


def export_dpo(config, split, max_samples=None):
    if split not in {"train", "val"}:
        raise ValueError("DPO export forbidden on test split")
    prefs = read_jsonl(resolve_path(config["data_dir"]) / f"preferences-{split}.jsonl")
    rows, audit = [], []
    for p in prefs:
        try:
            assert_preference_permission(p, split)
        except ValueError as exc:
            audit.append({"pair_id": p.get("pair_id"), "reason": str(exc)})
            continue
        rows.append({"pair_id": p["pair_id"], "prompt_id": p["prompt_id"], "group_id": p["group_id"],
                     "prompt": p["messages"], "chosen": [{"role": "assistant", "content": p["chosen_text"]}],
                     "rejected": [{"role": "assistant", "content": p["rejected_text"]}],
                     "source": p["source"], "license": p["license"], "reviewer_type": "human",
                     "rubric_version": p["rubric_version"], "split": split, "train_allowed": p["train_allowed"]})
        if max_samples and len(rows) >= max_samples:
            break
    write_jsonl(resolve_path(config["data_dir"]) / f"dpo-{split}.jsonl", rows)
    write_jsonl(resolve_path(config["data_dir"]) / f"dpo-excluded-{split}.jsonl", audit)
    return len(rows)


def load_training_rows(config, kind, split, limit=None):
    if split not in {"train", "val"}:
        raise ValueError(f"{kind} training loader refuses split {split}")
    data_dir = resolve_path(config["data_dir"])
    rows = read_jsonl(data_dir / f"{kind}-{split}.jsonl")
    allowed_prompts = {r["prompt_id"]: r for r in load_frozen_prompts(config, split)}
    for r in rows:
        if (r["split"] != split or r.get("train_allowed") is not (split == "train")
                or r.get("reviewer_type") != "human" or not r.get("source") or not r.get("license")
                or not r.get("rubric_version")):
            raise ValueError(f"Unauthorized or invalid {kind} training row")
        texts = [r["completion"][0]["content"]] if kind == "sft" else [r["chosen"][0]["content"], r["rejected"][0]["content"]]
        if any(not t.strip() for t in texts):
            raise ValueError(f"Empty target text in {kind} row")
        if kind == "dpo" and " ".join(texts[0].split()) == " ".join(texts[1].split()):
            raise ValueError("Identical DPO chosen and rejected")
        pid = r["prompt_id"]
        if pid not in allowed_prompts or r["prompt"] != allowed_prompts[pid]["messages"]:
            raise ValueError(f"Training row prompt not in frozen {split} prompt manifest: {pid}")
        for field in ("completion", "chosen", "rejected"):
            if field in r:
                validate_messages(r["prompt"] + r[field])
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No valid {kind} rows for {split}")
    return rows


def load_rl_prompts(config):
    prompts = load_frozen_prompts(config, "train")
    prefs = {r["prompt_id"]: r for r in read_jsonl(resolve_path(config["data_dir"]) / "preferences-train.jsonl")}
    out = []
    for p in prompts:
        if p["split"] != "train" or p.get("train_allowed") is not True:
            raise ValueError("RL prompt without train_allowed=true")
        if p["prompt_id"] not in prefs or prefs[p["prompt_id"]].get("train_allowed") is not True:
            raise ValueError("RL prompt lacks matching authorized human preference record")
        out.append(p)
    if not out:
        raise ValueError("No RL train prompts")
    return out
