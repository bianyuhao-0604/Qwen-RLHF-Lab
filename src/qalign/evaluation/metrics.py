from collections import defaultdict
from pathlib import Path
from ..config import resolve_path, read_jsonl, write_json
from ..data.test_set import load_test_tasks
from ..feedback.human import compute_relative_win_rates
from ..feedback.rules import check_task


def paired_bootstrap_diff(a_scores, b_scores, iterations=2000, seed=42):
    """Paired bootstrap CI of mean(a)-mean(b); returns None CI endpoints when n==0."""
    import random
    n = len(a_scores)
    if n == 0 or n != len(b_scores):
        return {"n": n, "mean_diff": None, "ci95_low": None, "ci95_high": None}
    diffs = [a - b for a, b in zip(a_scores, b_scores)]
    rng = random.Random(seed)
    boots = []
    for _ in range(iterations):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo = boots[int(0.025 * (iterations - 1))]
    hi = boots[int(0.975 * (iterations - 1))]
    return {"n": n, "mean_diff": sum(diffs) / n, "ci95_low": lo, "ci95_high": hi}


def summarize_predictions(config, run_dir=None):
    out_dir = resolve_path(run_dir or config["run_dir"])
    tasks = {t["prompt_id"]: t for t in load_test_tasks(config)}
    preds = read_jsonl(out_dir / "evaluation-test.jsonl")
    grouped = defaultdict(list)
    seen = set()
    for row in preds:
        pid = row["prompt_id"]
        if pid not in tasks or row["split"] != "test" or row.get("train_allowed") is not False:
            raise ValueError(f"Invalid evaluation prediction split/permission for {pid}")
        key = (row["model"], pid)
        if key in seen:
            raise ValueError(f"Duplicate prediction {key}")
        seen.add(key)
        recomputed = check_task(tasks[pid], row["completion"])
        if recomputed["correct"] != row["rule_scores"]["correct"] or recomputed["instruction"] != row["rule_scores"]["instruction"]:
            raise ValueError(f"Stored rule score differs from recomputed score on {key}")
        grouped[row["model"]].append(row)
    result = {}
    for model, rows in sorted(grouped.items()):
        if len(rows) != len(tasks):
            raise ValueError(f"Model {model} missing test predictions: {len(rows)}/{len(tasks)}")
        rule_rows = [r for r in rows if r["rule_scores"]["correct"] is not None]
        json_rows = [r for r in rows if r["rule_scores"]["json_valid"] is not None]
        by_cat = defaultdict(list)
        for r in rows:
            by_cat[tasks[r["prompt_id"]]["category"]].append(r)
        cats = {}
        for cat, cr in sorted(by_cat.items()):
            cr_rule = [x for x in cr if x["rule_scores"]["correct"] is not None]
            cats[cat] = {"n": len(cr),
                         "rule_correct_rate": sum(bool(x["rule_scores"]["correct"]) for x in cr_rule) / len(cr_rule) if cr_rule else None,
                         "instruction_pass_rate": sum(bool(x["rule_scores"]["instruction"]) for x in cr) / len(cr)}
        result[model] = {
            "n_test": len(rows), "rule_n": len(rule_rows),
            "rule_correct_rate": sum(bool(r["rule_scores"]["correct"]) for r in rule_rows) / len(rule_rows),
            "instruction_pass_rate": sum(bool(r["rule_scores"]["instruction"]) for r in rows) / len(rows),
            "json_valid_rate": sum(bool(r["rule_scores"]["json_valid"]) for r in json_rows) / len(json_rows) if json_rows else None,
            "mean_chars": sum(len(r["completion"]) for r in rows) / len(rows),
            "mean_tokens": sum(r["generated_tokens"] for r in rows) / len(rows),
            "mean_latency_seconds": sum(r["latency_seconds"] for r in rows) / len(rows),
            "failed_rule_prompt_ids": [r["prompt_id"] for r in rule_rows if not r["rule_scores"]["correct"]],
            "instruction_failed_prompt_ids": [r["prompt_id"] for r in rows if not r["rule_scores"]["instruction"]],
            "by_category": cats,
            "by_language": {
                lang: {
                    "n": len([r for r in rows if tasks[r["prompt_id"]]["language"] == lang]),
                    "rule_correct_rate": (
                        sum(bool(r["rule_scores"]["correct"]) for r in rows
                            if tasks[r["prompt_id"]]["language"] == lang and r["rule_scores"]["correct"] is not None)
                        / max(1, sum(1 for r in rows if tasks[r["prompt_id"]]["language"] == lang and r["rule_scores"]["correct"] is not None))),
                    "instruction_pass_rate": (
                        sum(bool(r["rule_scores"]["instruction"]) for r in rows
                            if tasks[r["prompt_id"]]["language"] == lang)
                        / max(1, sum(1 for r in rows if tasks[r["prompt_id"]]["language"] == lang))),
                }
                for lang in ("zh", "en")
            },
        }

    human_path = out_dir / "feedback-human-test.jsonl"
    human_reviews = read_jsonl(human_path) if human_path.exists() else []
    judge_path = out_dir / "judge-test.jsonl"
    judge_reviews = read_jsonl(judge_path) if judge_path.exists() else []
    bootstrap_iterations = config.get("bootstrap_iterations", 0)
    seed = config.get("seed", 42)
    human_rel = compute_relative_win_rates(
        preds, human_reviews, baseline="E0", source="human",
        bootstrap_iterations=bootstrap_iterations, seed=seed) if human_reviews else {}
    gpt_rel = compute_relative_win_rates(
        preds, judge_reviews, baseline="E0", source="gpt",
        bootstrap_iterations=bootstrap_iterations, seed=seed) if judge_reviews else {}
    gpt_pending = sum(1 for r in judge_reviews if r.get("status") != "complete") if judge_reviews else 0

    for m in result:
        if m == "E0":
            result[m]["human_win_rate_vs_E0"] = "N/A"
            result[m]["gpt_win_rate_vs_E0"] = "N/A"
        else:
            result[m]["human_win_rate_vs_E0"] = human_rel.get(
                m, {"win_rate": "待测", "n_decided": 0, "win": 0, "loss": 0, "tie": 0, "invalid": 0})
            g = gpt_rel.get(m, {"win_rate": "待测", "n_decided": 0, "win": 0, "loss": 0, "tie": 0, "invalid": 0})
            if isinstance(g, dict) and g.get("n_decided", 0) == 0 and gpt_pending:
                g = {**g, "pending": gpt_pending}
            result[m]["gpt_win_rate_vs_E0"] = g
    summary = {"models": result,
               "human_vs_E0": human_rel, "gpt_vs_E0": gpt_rel,
               "gpt_noncomplete_count": gpt_pending,
               "note": f"Rule correctness computed over rule_eval=true prompts ({result[next(iter(result))]['rule_n']}); instruction pass over all {len(tasks)}. Untested human/GPT win rates remain 待测."}
    write_json(out_dir / "metrics-test.json", summary)
    return summary
