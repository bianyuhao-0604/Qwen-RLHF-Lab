from ..config import resolve_path, read_jsonl, write_json
from ..data.test_set import load_test_tasks
from .metrics import paired_bootstrap_diff


def compare_models(config, baseline, other, run_dir=None):
    out_dir = resolve_path(run_dir or config["run_dir"])
    preds = read_jsonl(out_dir / "evaluation-test.jsonl")
    tasks = {t["prompt_id"]: t for t in load_test_tasks(config)}
    a = {r["prompt_id"]: r for r in preds if r["model"] == other}
    b = {r["prompt_id"]: r for r in preds if r["model"] == baseline}
    rule_pids = sorted(pid for pid in a if pid in b and tasks[pid]["rule_eval"])
    all_pids = sorted(pid for pid in a if pid in b)
    ra = [int(bool(a[pid]["rule_scores"]["correct"])) for pid in rule_pids]
    rb = [int(bool(b[pid]["rule_scores"]["correct"])) for pid in rule_pids]
    ia = [int(bool(a[pid]["rule_scores"]["instruction"])) for pid in all_pids]
    ib = [int(bool(b[pid]["rule_scores"]["instruction"])) for pid in all_pids]
    it = int(config.get("bootstrap_iterations", 2000))
    result = {
        "pair": [baseline, other],
        f"{other}_minus_{baseline}_rule_correct_bootstrap": paired_bootstrap_diff(ra, rb, iterations=it, seed=config["seed"]),
        f"{other}_minus_{baseline}_instruction_pass_bootstrap": paired_bootstrap_diff(ia, ib, iterations=it, seed=config["seed"]),
        "note": "Paired by prompt_id on frozen test set; small-sample exploratory intervals, never used for hyperparameter selection.",
    }
    write_json(out_dir / f"compare-{other}-vs-{baseline}.json", result)
    return result
