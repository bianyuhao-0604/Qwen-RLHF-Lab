import csv
import random
from datetime import datetime, timezone
from pathlib import Path
from ..config import digest, resolve_path, read_jsonl, write_jsonl, write_json

CSV_FIELDS = ["pair_id", "prompt_id", "question", "reference", "A", "B",
              "label", "correctness", "instruction_following", "clarity", "reason", "reviewer_id"]
SCORE_KEYS = ("correctness", "instruction_following", "clarity")


def export_blind_review(config, predictions_path, pairs, output_csv, seed=42, limit_per_pair=None):
    rows = read_jsonl(predictions_path)
    by_key = {(r["model"], r["prompt_id"]): r for r in rows}
    tasks = {}
    for r in rows:
        tasks.setdefault(r["prompt_id"], r["question"])
    rng = random.Random(seed)
    mapping, csv_rows = [], []
    identical_skipped = 0
    per_pair_exported = {}
    for m_a, m_b in pairs:
        count = 0
        common_ids = sorted(pid for pid in tasks if (m_a, pid) in by_key and (m_b, pid) in by_key)
        for pid in common_ids:
            a = by_key[(m_a, pid)]
            b = by_key[(m_b, pid)]
            if a["completion"].strip() == b["completion"].strip():
                identical_skipped += 1
                continue
            first, second = a, b
            model_first, model_second = m_a, m_b
            if rng.randrange(2):
                first, second = second, first
                model_first, model_second = model_second, model_first
            pair_id = digest([pid, m_a, m_b, first["candidate_id"], second["candidate_id"]])[:24]
            mapping.append({"pair_id": pair_id, "prompt_id": pid, "split": "test", "evaluation": True,
                            "model_a": model_first, "model_b": model_second,
                            "candidate_a": first["candidate_id"], "candidate_b": second["candidate_id"],
                            "a": first["completion"], "b": second["completion"],
                            "pair_models": [model_first, model_second], "train_allowed": False})
            csv_rows.append({"pair_id": pair_id, "prompt_id": pid, "question": tasks[pid],
                             "reference": b.get("reference") or "", "A": first["completion"], "B": second["completion"],
                             "label": "", "correctness": "", "instruction_following": "",
                             "clarity": "", "reason": "", "reviewer_id": ""})
            count += 1
            if limit_per_pair and count >= limit_per_pair:
                break
        per_pair_exported[f"{m_a}_vs_{m_b}"] = count
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)
    map_path = output_csv.with_name("review-map-test.jsonl")
    write_jsonl(map_path, mapping)
    meta = {"csv": str(output_csv), "map": str(map_path), "exported": len(mapping),
            "identical_pairs_skipped": identical_skipped, "per_pair_exported": per_pair_exported,
            "seed": seed, "train_allowed": False}
    write_json(output_csv.with_name("review-export-meta.json"), meta)
    return meta


def _validate_label_row(row):
    label = row["label"].strip()
    if label not in {"A", "B", "tie", "invalid"}:
        raise ValueError(f"Invalid label {label}")
    if not row["reviewer_id"].strip() or not row["reason"].strip():
        raise ValueError("reviewer_id and reason are required")
    scores = {k: int(row[k]) for k in SCORE_KEYS}
    if any(v not in (0, 1, 2) for v in scores.values()):
        raise ValueError("Scores must be integers in 0..2")
    return label, scores


def import_human_review(mapping_path, csv_path, output_jsonl):
    mapping = {r["pair_id"]: r for r in read_jsonl(mapping_path)}
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    existing = read_jsonl(output_jsonl) if Path(output_jsonl).exists() else []
    merged = {(r["pair_id"], r["reviewer_id"]): r for r in existing}
    imported = 0
    for row in rows:
        if not row["label"].strip():
            continue
        label, scores = _validate_label_row(row)
        m = mapping.get(row["pair_id"])
        if m is None or m["evaluation"] is not True or m["split"] != "test":
            raise ValueError("Pair is not a frozen test evaluation pair")
        if (row["prompt_id"], row["A"], row["B"]) != (m["prompt_id"], m["a"], m["b"]):
            raise ValueError("Review content or A/B order changed")
        rec = {"pair_id": m["pair_id"], "prompt_id": m["prompt_id"], "split": "test", "evaluation": True,
               "pair_models": m["pair_models"], "candidate_a": m["candidate_a"], "candidate_b": m["candidate_b"],
               "model_a": m["model_a"], "model_b": m["model_b"],
               "label": label, "scores": scores, "reason": row["reason"].strip(),
               "reviewer_type": "human", "reviewer_id": row["reviewer_id"].strip(),
               "rubric_version": "test-if-helpful-v1", "train_allowed": False,
               "timestamp": datetime.now(timezone.utc).isoformat()}
        merged[(rec["pair_id"], rec["reviewer_id"])] = rec
        imported += 1
    write_jsonl(output_jsonl, list(merged.values()))
    return imported


def win_rate_from_labels(labels):
    w = sum(1 for x in labels if x == "win")
    l = sum(1 for x in labels if x == "loss")
    t = sum(1 for x in labels if x == "tie")
    inv = sum(1 for x in labels if x == "invalid")
    decided = w + l + t
    return {"win": w, "loss": l, "tie": t, "invalid": inv, "n_decided": decided,
            "win_rate": (w / decided) if decided else "待测",
            "win_rate_tie_half": ((w + 0.5 * t) / decided) if decided else "待测"}


def _bootstrap_win_rate_cis(labels, iterations, seed):
    if not iterations:
        return {}
    valid = [x for x in labels if x != "invalid"]
    if not valid:
        return {"win_rate_ci95": [None, None], "win_rate_tie_half_ci95": [None, None]}
    primary = [1.0 if x == "win" else 0.0 for x in valid]
    tie_half = [1.0 if x == "win" else 0.5 if x == "tie" else 0.0 for x in valid]
    rng = random.Random(seed)
    n = len(valid)
    primary_boots, tie_half_boots = [], []
    for _ in range(iterations):
        indices = [rng.randrange(n) for _ in range(n)]
        primary_boots.append(sum(primary[i] for i in indices) / n)
        tie_half_boots.append(sum(tie_half[i] for i in indices) / n)
    primary_boots.sort()
    tie_half_boots.sort()
    lo = int(0.025 * (iterations - 1))
    hi = int(0.975 * (iterations - 1))
    return {"win_rate_ci95": [primary_boots[lo], primary_boots[hi]],
            "win_rate_tie_half_ci95": [tie_half_boots[lo], tie_half_boots[hi]]}


def compute_relative_win_rates(predictions, reviews, baseline="E0", source="human",
                               bootstrap_iterations=0, seed=42):
    """Win rates of each compared model relative to `baseline`.

    Label convention for stored records: label 'A' means model_a (pair_models[0]) is preferred,
    'B' means model_b (pair_models[1]), 'tie'/'invalid' do not select a winner. For GPT records label
    is already mapped back from the swapped order to original model_a/model_b.
    """
    by_other = {}
    for rev in reviews:
        if rev.get("evaluation") is not True:
            continue
        models = rev.get("pair_models") or [rev.get("model_a"), rev.get("model_b")]
        m_a, m_b = models
        if m_a == m_b or baseline not in (m_a, m_b):
            continue
        other = m_b if m_a == baseline else m_a
        label = rev.get("label")
        if source == "human":
            if rev.get("reviewer_type") != "human" or label not in {"A", "B", "tie", "invalid"}:
                continue
        else:
            if rev.get("status") != "complete" or label not in {"A", "B", "tie"}:
                continue
        if label == "tie":
            outcome = "tie"
        elif label == "invalid":
            outcome = "invalid"
        else:
            winner_model = m_a if label == "A" else m_b
            outcome = "win" if winner_model == other else "loss"
        by_other.setdefault(other, []).append(outcome)
    return {other: {"baseline": baseline, "model": other, **win_rate_from_labels(labels),
                    **_bootstrap_win_rate_cis(labels, bootstrap_iterations, seed)}
            for other, labels in sorted(by_other.items())}
