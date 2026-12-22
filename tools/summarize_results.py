import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "public-rlhf"


def jload(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    out = {}
    for stage in ("sft", "rm", "dpo", "rlhf"):
        f = jload(RUN / stage / "final.json")
        logs_p = RUN / stage / "training.jsonl"
        logs = [json.loads(l) for l in logs_p.read_text(encoding="utf-8").splitlines()] if logs_p.exists() else []
        out[stage] = {"final": f, "n_log_steps": len(logs)}
    out["rm_manifest"] = jload(ROOT / "manifests" / "rm-manifest.json")
    out["eval_summary"] = jload(RUN / "generation-summary.json")
    metrics = jload(RUN / "eval" / "metrics-test.json")
    out["metrics"] = metrics
    out["comparisons"] = {p.stem: jload(p) for p in sorted((RUN / "eval").glob("compare-*.json"))} if (RUN / "eval").exists() else {}
    rl = out["rlhf"]["final"]
    if rl:
        logs = [json.loads(l) for l in (RUN / "rlhf" / "training.jsonl").read_text(encoding="utf-8").splitlines()]
        first10, last10 = logs[:10], logs[-10:]
        out["rlhf_window_summary"] = {
            "steps": len(logs),
            "rm_reward_first10": sum(x["rm_reward_mean"] for x in first10) / len(first10),
            "rm_reward_last10": sum(x["rm_reward_mean"] for x in last10) / len(last10),
            "rm_reward_min_max": [min(x["rm_reward_mean"] for x in logs), max(x["rm_reward_mean"] for x in logs)],
            "kl_sum_first10": sum(x["kl_sum_mean"] for x in first10) / len(first10),
            "kl_sum_last10": sum(x["kl_sum_mean"] for x in last10) / len(last10),
            "kl_token_mean_first10": sum(x["kl_token_mean"] for x in first10) / len(first10),
            "kl_token_mean_last10": sum(x["kl_token_mean"] for x in last10) / len(last10),
            "gen_tokens_first10": sum(x["mean_generated_tokens"] for x in first10) / len(first10),
            "gen_tokens_last10": sum(x["mean_generated_tokens"] for x in last10) / len(last10),
            "rep3gram_mean_max": [sum(x["mean_repetition_3gram"] for x in logs) / len(logs),
                                  max(x["mean_repetition_3gram"] for x in logs)],
            "constant_groups_total": logs[-1]["cumulative_constant_groups"],
            "skipped_rollouts_total": logs[-1]["skipped_rollouts_so_far"],
            "rollouts_total": logs[-1]["rollout_index"],
            "policy_loss_first10": sum(x["policy_loss"] for x in first10) / len(first10),
            "policy_loss_last10": sum(x["policy_loss"] for x in last10) / len(last10),
        }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
