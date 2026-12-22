import argparse
import json
from pathlib import Path


def load_json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", help="name:cont_dir:res_dir:stop_step")
    args = ap.parse_args()
    out = {}
    for spec in args.pairs:
        parts = spec.split(":")
        name, cont, res, stop = parts[0], Path(parts[1]), Path(parts[2]), int(parts[3])
        a = [json.loads(l) for l in (cont / "training.jsonl").read_text(encoding="utf-8").splitlines()]
        b = [json.loads(l) for l in (res / "training.jsonl").read_text(encoding="utf-8").splitlines()]
        tail_a = [x for x in a if x["step"] > stop]
        tail_b = [x for x in b if x["step"] > stop]
        fin_a, fin_b = load_json(cont / "final.json"), load_json(res / "final.json")
        key = "policy_loss" if a and "policy_loss" in a[0] else "loss"
        rec = {
            "steps_cont_res": [len(a), len(b)],
            "max_tail_loss_diff_after_stop": max((abs(x[key] - y[key]) for x, y in zip(tail_a, tail_b)), default=None),
            "cont_final": {k: fin_a.get(k) for k in ("optimizer_steps", "first_loss", "last_loss", "last_validation_loss",
                                                     "peak_allocated_gib", "mean_seconds_per_step", "total_train_wall_seconds",
                                                     "effective_batch", "effective_batch_pairs", "first_update_max_logp_diff_cur_vs_old",
                                                     "reference_logp_max_abs_drift", "rm_unchanged", "policy_params_updated")},
            "res_final": {k: fin_b.get(k) for k in ("optimizer_steps", "peak_allocated_gib", "rm_unchanged", "policy_params_updated")},
        }
        if fin_a.get("val_pairwise"):
            rec["rm_val"] = fin_a["val_pairwise"]
        if fin_a.get("val_preference"):
            rec["dpo_val"] = fin_a["val_preference"]
        if (cont / "rollouts.jsonl").exists() and (res / "rollouts.jsonl").exists():
            ra = [json.loads(l) for l in (cont / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()]
            rb = [json.loads(l) for l in (res / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()]
            rec["rollouts_len"] = [len(ra), len(rb)]
            rec["rollout_texts_identical"] = len(ra) == len(rb) and [r["completions"] for r in ra] == [r["completions"] for r in rb]
        out[name] = rec
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
