import argparse
import json
import statistics as stats
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def jload(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def seed_dirs(seed):
    return ROOT / ("runs/public-rlhf" if seed == 42 else f"runs/seed{seed}")


def collect(seeds):
    out = {"seeds": seeds, "models": {}, "rlhf": {}, "rm_val_acc": {}, "dpo_val_acc": {}, "sft_val_loss": {}, "bootstrap": {}}
    metrics_per_seed = {}
    for seed in seeds:
        d = seed_dirs(seed)
        m = jload(d / "eval" / "metrics-test.json")
        metrics_per_seed[seed] = m
        out["rm_val_acc"][seed] = jload(d / "rm" / "final.json")["val_pairwise"]["accuracy"]
        out["dpo_val_acc"][seed] = jload(d / "dpo" / "final.json")["val_preference"]["val_preference_accuracy"]
        out["sft_val_loss"][seed] = jload(d / "sft" / "final.json")["last_validation_loss"]
        rl = jload(d / "rlhf" / "final.json")
        logs = [json.loads(l) for l in (d / "rlhf" / "training.jsonl").read_text(encoding="utf-8").splitlines()]
        f10, l10 = logs[:10], logs[-10:]
        out["rlhf"][seed] = {
            "rm_reward_first10": sum(x["rm_reward_mean"] for x in f10) / len(f10),
            "rm_reward_last10": sum(x["rm_reward_mean"] for x in l10) / len(l10),
            "kl_sum_last10": sum(x["kl_sum_mean"] for x in l10) / len(l10),
            "gen_tokens_last10": sum(x["mean_generated_tokens"] for x in l10) / len(l10),
            "optimizer_steps": rl["optimizer_steps"], "peak_gib": rl["peak_allocated_gib"],
        }
        cmp_e0 = jload(d / "eval" / "compare-RLHF-vs-E0.json")
        if cmp_e0:
            out["bootstrap"][seed] = {
                "rule_mean_diff": cmp_e0["RLHF_minus_E0_rule_correct_bootstrap"]["mean_diff"],
                "rule_ci": [cmp_e0["RLHF_minus_E0_rule_correct_bootstrap"]["ci95_low"],
                            cmp_e0["RLHF_minus_E0_rule_correct_bootstrap"]["ci95_high"]],
                "instr_mean_diff": cmp_e0["RLHF_minus_E0_instruction_pass_bootstrap"]["mean_diff"],
                "instr_ci": [cmp_e0["RLHF_minus_E0_instruction_pass_bootstrap"]["ci95_low"],
                             cmp_e0["RLHF_minus_E0_instruction_pass_bootstrap"]["ci95_high"]],
            }
    for model in ("E0", "SFT", "DPO", "RLHF"):
        per = {}
        for seed in seeds:
            mm = metrics_per_seed[seed]["models"][model]
            per[seed] = {"rule": mm["rule_correct_rate"], "instr": mm["instruction_pass_rate"],
                         "json": mm["json_valid_rate"]}
        out["models"][model] = per
    def mean_std(vals):
        return {"mean": stats.mean(vals), "std": stats.stdev(vals) if len(vals) > 1 else 0.0}
    agg = {"rule_correct_rate": {}, "instruction_pass_rate": {}, "json_valid_rate": {}}
    for model in ("E0", "SFT", "DPO", "RLHF"):
        for key in agg:
            agg[key][model] = mean_std([metrics_per_seed[s]["models"][model][key] for s in seeds])
    out["aggregate"] = agg
    out["rlhf_aggregate"] = {
        k: mean_std([out["rlhf"][s][k] for s in seeds])
        for k in ("rm_reward_first10", "rm_reward_last10", "kl_sum_last10", "gen_tokens_last10")
    }
    out["rm_val_acc_agg"] = mean_std(list(out["rm_val_acc"].values()))
    out["dpo_val_acc_agg"] = mean_std(list(out["dpo_val_acc"].values()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024, 999])
    ap.add_argument("--out", default="reports/multi-seed-summary.json")
    args = ap.parse_args()
    summary = collect(args.seeds)
    (ROOT / args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    a = summary["aggregate"]
    print("=== Multi-seed summary (seeds: {}) ===".format(args.seeds))
    for model in ("E0", "SFT", "DPO", "RLHF"):
        r = a["rule_correct_rate"][model]
        i = a["instruction_pass_rate"][model]
        j = a["json_valid_rate"][model]
        print(f"{model:5s} rule {r['mean']*100:.2f}% ± {r['std']*100:.2f}pp | instr {i['mean']*100:.2f}% ± {i['std']*100:.2f}pp | json {j['mean']*100:.1f}% ± {j['std']*100:.1f}pp")
    ra = summary["rlhf_aggregate"]
    print(f"RLHF rm_reward first10 {ra['rm_reward_first10']['mean']:.4f}±{ra['rm_reward_first10']['std']:.4f} -> last10 {ra['rm_reward_last10']['mean']:.4f}±{ra['rm_reward_last10']['std']:.4f} | kl_last10 {ra['kl_sum_last10']['mean']:.3f}±{ra['kl_sum_last10']['std']:.3f} | gen_tok_last10 {ra['gen_tokens_last10']['mean']:.1f}±{ra['gen_tokens_last10']['std']:.1f}")
    print("RM val acc per seed:", {s: round(v, 4) for s, v in summary["rm_val_acc"].items()},
          f"agg {summary['rm_val_acc_agg']['mean']:.4f}±{summary['rm_val_acc_agg']['std']:.4f}")
    print("DPO val acc per seed:", {s: round(v, 4) for s, v in summary["dpo_val_acc"].items()},
          f"agg {summary['dpo_val_acc_agg']['mean']:.4f}±{summary['dpo_val_acc_agg']['std']:.4f}")
    for s, b in summary["bootstrap"].items():
        print(f"seed {s}: RLHF-E0 rule diff {b['rule_mean_diff']*100:+.2f}pp CI [{b['rule_ci'][0]*100:+.2f}, {b['rule_ci'][1]*100:+.2f}]")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
