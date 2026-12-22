import gzip
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from ..config import ROOT, digest, resolve_path, sha256_file, read_jsonl, write_jsonl, write_json
from ..model import encode_completion, load_tokenizer
from ..schemas import validate_group_isolation
from .split import norm_text, near_duplicate_filter, group_aware_split

TURN_RE = re.compile(r"(?:^|\n\n)(Human|Assistant): ")


def parse_hh_dialogue(text):
    """Parse Anthropic HH 'Human: ...\n\nAssistant: ...' into alternating messages and final completion."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty transcript")
    body = text.lstrip("\n")
    matches = list(TURN_RE.finditer(body))
    if not matches or matches[0].start() != 0:
        raise ValueError("Transcript does not start with Human: marker")
    roles = ["user" if m.group(1) == "Human" else "assistant" for m in matches]
    expected = ["user" if i % 2 == 0 else "assistant" for i in range(len(matches))]
    if roles != expected or len(matches) < 2 or roles[-1] != "assistant":
        raise ValueError(f"Invalid HH role alternation: {roles}")
    turns = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        content = body[m.end():end].strip()
        if not content:
            raise ValueError("Empty turn content in transcript")
        turns.append({"role": roles[i], "content": content})
    return turns[:-1], turns[-1]["content"]


def parse_hh_pair(chosen, rejected):
    msgs_c, comp_c = parse_hh_dialogue(chosen)
    msgs_r, comp_r = parse_hh_dialogue(rejected)
    if msgs_c != msgs_r:
        raise ValueError("Chosen and rejected context messages differ")
    return msgs_c, comp_c, comp_r


def load_frozen_prompts(config, split=None):
    data_dir = resolve_path(config["data_dir"])
    path = data_dir / "prompts.jsonl"
    manifest = read_json_manifest(config)
    rows = read_jsonl(path)
    if sha256_file(path) != manifest["files"]["prompts.jsonl"] or digest(rows) != manifest["prompts_digest"]:
        raise ValueError("Frozen prompts file hash mismatch")
    validate_group_isolation(rows)
    return [r for r in rows if split is None or r["split"] == split]


def read_json_manifest(config):
    return json.loads(resolve_path(config["manifest"]).read_text(encoding="utf-8"))


def prepare_public(config):
    from huggingface_hub import hf_hub_download
    data_dir = resolve_path(config["data_dir"])
    manifest_path = resolve_path(config["manifest"])
    prompts_path = data_dir / "prompts.jsonl"
    pref_train_path = data_dir / "preferences-train.jsonl"
    pref_val_path = data_dir / "preferences-val.jsonl"
    if prompts_path.exists() and manifest_path.exists() and pref_train_path.exists() and pref_val_path.exists():
        load_frozen_prompts(config)
        manifest = read_json_manifest(config)
        for name, p in (("preferences-train.jsonl", pref_train_path), ("preferences-val.jsonl", pref_val_path)):
            if sha256_file(p) != manifest["files"][name]:
                raise ValueError(f"Frozen preference file hash mismatch: {name}")
        return manifest

    revision = config["hh_revision"]
    if len(revision) != 40:
        raise ValueError("HH dataset revision must be a 40-char commit hash")
    local_gz = hf_hub_download("Anthropic/hh-rlhf", config.get("hh_filename", "helpful-base/train.jsonl.gz"),
                               repo_type="dataset", revision=revision)
    card_local = hf_hub_download("Anthropic/hh-rlhf", "README.md", repo_type="dataset", revision=revision)
    card_text = Path(card_local).read_text(encoding="utf-8")
    if "license: mit" not in card_text.lower() or "human" not in card_text.lower():
        raise ValueError("HH dataset card MIT license or human provenance check failed")

    tokenizer = load_tokenizer(config)
    max_length = config["max_length"]
    raw_count = 0
    exclusions = {}
    candidates = []

    def exclude(reason):
        exclusions[reason] = exclusions.get(reason, 0) + 1

    with gzip.open(local_gz, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            raw_count += 1
            row = json.loads(line)
            try:
                messages, chosen, rejected = parse_hh_pair(row["chosen"], row["rejected"])
            except ValueError as exc:
                msg = str(exc)
                reason = ("context_mismatch" if "context messages differ" in msg
                          else "alternation_or_marker" if "alternation" in msg or "Human:" in msg else "malformed_turn")
                exclude(reason)
                continue
            if not chosen.strip() or not rejected.strip() or norm_text(chosen) == norm_text(rejected):
                exclude("empty_or_identical")
                continue
            root = messages[0]["content"]
            if len(norm_text(root)) < 10:
                exclude("too_short_root_prompt")
                continue
            try:
                encode_completion(tokenizer, messages, chosen, max_length)
                encode_completion(tokenizer, messages, rejected, max_length)
            except ValueError:
                exclude("token_length_or_boundary")
                continue
            ctx_digest = digest(messages)
            candidates.append({"context_digest": ctx_digest, "messages": messages,
                               "chosen_text": chosen, "rejected_text": rejected,
                               "root_norm": norm_text(root)})

    # Exact context deduplication.
    seen_ctx = set()
    unique_ctx = []
    for c in candidates:
        if c["context_digest"] in seen_ctx:
            exclude("duplicate_context")
            continue
        seen_ctx.add(c["context_digest"])
        unique_ctx.append(c)

    # Near-duplicate root prompt removal before grouping and splitting.
    root_items = []
    root_groups = {}
    for c in unique_ctx:
        root_id = norm_text(c["root_norm"])
        if root_id not in root_groups:
            root_groups[root_id] = c
            root_items.append(c)
    kept_roots = near_duplicate_filter(root_items, "root_norm",
                                       threshold=config.get("near_dup_hamming", 4), window=40)
    kept_norms = {norm_text(c["root_norm"]) for c in kept_roots}
    near_deduped = []
    for c in unique_ctx:
        if norm_text(c["root_norm"]) not in kept_norms:
            exclude("near_duplicate_root")
            continue
        near_deduped.append(c)

    for c in near_deduped:
        c["group_id"] = "g-" + hashlib_sha256_text(c["root_norm"])[:16]
        c["prompt_id"] = "pp-" + c["context_digest"][:16]

    selected, counts, group_counts = group_aware_split(
        near_deduped, config["train_pairs"], config["val_pairs"], config["seed"])

    prompts, prefs = [], {"train": [], "val": []}
    for row in selected:
        sp = row["split"]
        prompt_row = {"prompt_id": row["prompt_id"], "group_id": row["group_id"],
                      "task": "open_instruction", "messages": row["messages"],
                      "reference": row["chosen_text"], "source": "Anthropic/hh-rlhf:helpful-base",
                      "license": "MIT", "split": sp, "train_allowed": sp == "train"}
        pair_id = "pair-" + digest([row["prompt_id"], row["chosen_text"], row["rejected_text"]])[:20]
        pref = {"pair_id": pair_id, "prompt_id": row["prompt_id"], "group_id": row["group_id"],
                "messages": row["messages"], "chosen_text": row["chosen_text"], "rejected_text": row["rejected_text"],
                "source": "Anthropic/hh-rlhf:helpful-base", "license": "MIT", "reviewer_type": "human",
                "reviewer_id": "anthropic-crowdworker-hh-helpful-base",
                "rubric_version": "hh-rlhf-helpful-base-human-pair-v1",
                "split": sp, "train_allowed": sp == "train"}
        prompts.append(prompt_row)
        prefs[sp].append(pref)

    validate_group_isolation(prompts)
    data_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(prompts_path, prompts)
    write_jsonl(pref_train_path, prefs["train"])
    write_jsonl(pref_val_path, prefs["val"])

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(), "seed": config["seed"],
        "source": {"dataset": "Anthropic/hh-rlhf", "subset": config.get("hh_filename", "helpful-base/train.jsonl.gz"),
                   "url": f"https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/{revision}/helpful-base",
                   "revision": revision, "license": "MIT", "reviewer_type": "human",
                   "raw_file_sha256": sha256_file(local_gz), "card_sha256": sha256_file(card_local),
                   "license_note": "Dataset card declares license: mit and describes crowdworker human preference data meant for preference/reward model training. Card discourages SFT on PM chosen for dialogue agents; documented in DATA_CARD.md.",
                   "rubric_version": "hh-rlhf-helpful-base-human-pair-v1"},
        "max_length": max_length, "near_dup_hamming": config.get("near_dup_hamming", 4),
        "raw_rows_read": raw_count, "cleaned_candidates": len(near_deduped), "exclusions": exclusions,
        "prompts_digest": digest(prompts), "counts": dict(counts), "group_counts": group_counts,
        "files": {p.name: sha256_file(p) for p in (prompts_path, pref_train_path, pref_val_path)},
        "group_splits": {r["group_id"]: r["split"] for r in prompts},
    }
    train_groups = {g for g, s in manifest["group_splits"].items() if s == "train"}
    val_groups = {g for g, s in manifest["group_splits"].items() if s == "val"}
    assert not (train_groups & val_groups)
    write_json(manifest_path, manifest)
    write_json(ROOT / "manifests" / "data-license.json", {
        "records": [manifest["source"]], "verified_at": datetime.now(timezone.utc).isoformat(),
        "excluded_ai_labeled_datasets": ["UltraFeedback (GPT-4 labels) not used as human preference"],
        "model_license": {"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "license": "Apache-2.0"}})
    return manifest


def hashlib_sha256_text(text):
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
