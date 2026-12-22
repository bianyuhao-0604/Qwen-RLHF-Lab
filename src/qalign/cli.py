import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from .config import load_config, resolve_path
from .model import environment


def _gpu_driver():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"], timeout=10)
        return out.decode("utf-8").strip()
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(prog="qalign")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("environment", "prepare", "prepare-test", "export-data", "train-sft", "train-rm",
                 "train-dpo", "train-rlhf", "evaluate", "metrics", "compare", "human-export",
                 "human-import", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/base.yaml")
        if name in ("train-sft", "train-rm", "train-dpo", "train-rlhf"):
            p.add_argument("--resume", action="store_true")
            p.add_argument("--stop-after", type=int)
        if name == "export-data":
            p.add_argument("--kind", choices=("sft", "dpo", "all"), default="all")
            p.add_argument("--split", choices=("train", "val"), default="train")
            p.add_argument("--max-samples", type=int)
        if name in ("evaluate", "metrics"):
            p.add_argument("--split", default="test")
        if name == "evaluate":
            p.add_argument("--overwrite", action="store_true")
        if name == "compare":
            p.add_argument("--baseline", default="E0")
            p.add_argument("--other", required=True)
        if name == "human-export":
            p.add_argument("--pairs", default="E0:SFT,E0:DPO,E0:RLHF")
            p.add_argument("--limit", type=int)
            p.add_argument("--output", default=None)
        if name == "human-import":
            p.add_argument("--input", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    cmd = args.command

    if cmd == "environment":
        env = {**environment(), "nvidia_driver_and_mem": _gpu_driver()}
        print(json.dumps(env, indent=2))
    elif cmd == "prepare":
        from .data.prepare import prepare_public
        m = prepare_public(config)
        print(json.dumps({"counts": m["counts"], "group_counts": m["group_counts"],
                          "sha256": m["files"]["prompts.jsonl"]}, indent=2))
    elif cmd == "prepare-test":
        from .data.test_set import prepare_test_set
        m = prepare_test_set(config)
        print(json.dumps({"count": m["count"], "rule_eval_count": m["rule_eval_count"],
                          "overlap": m["overlap_with_public_train_val"]}, indent=2))
    elif cmd == "export-data":
        from .data.export import export_sft, export_dpo
        kinds = ("sft", "dpo") if args.kind == "all" else (args.kind,)
        out = {}
        for kind in kinds:
            n = (export_sft if kind == "sft" else export_dpo)(config, args.split, args.max_samples)
            out[f"{kind}-{args.split}"] = n
        print(json.dumps(out))
    elif cmd == "train-sft":
        from .training.sft import train_sft
        print(json.dumps(train_sft(config, args.resume, args.stop_after), indent=2, default=str))
    elif cmd == "train-rm":
        from .training.rm import train_rm
        print(json.dumps(train_rm(config, args.resume, args.stop_after), indent=2, default=str))
    elif cmd == "train-dpo":
        from .training.dpo import train_dpo
        print(json.dumps(train_dpo(config, args.resume, args.stop_after), indent=2, default=str))
    elif cmd == "train-rlhf":
        from .training.rlhf import train_rlhf
        print(json.dumps(train_rlhf(config, args.resume, args.stop_after), indent=2, default=str))
    elif cmd in ("evaluate", "metrics"):
        if args.split != "test":
            raise ValueError("Independent evaluation restricted to frozen test split")
        from .evaluation.metrics import summarize_predictions
        if cmd == "evaluate":
            from .generation import generate_test_predictions
            rows = generate_test_predictions(config, overwrite=args.overwrite)
            print(f"Generated {len(rows)} test predictions")
        summary = summarize_predictions(config)
        print(json.dumps(summary["models"], indent=2, ensure_ascii=False))
    elif cmd == "compare":
        from .evaluation.compare import compare_models
        print(json.dumps(compare_models(config, args.baseline, args.other), indent=2))
    elif cmd == "human-export":
        from .feedback.human import export_blind_review
        run_dir = resolve_path(config["run_dir"])
        preds = run_dir / "evaluation-test.jsonl"
        pairs = [tuple(x.split(":")) for x in args.pairs.split(",") if x]
        out = args.output or str(run_dir / "review-test.csv")
        meta = export_blind_review(config, preds, pairs, out, seed=config["seed"], limit_per_pair=args.limit)
        print(json.dumps(meta, indent=2))
    elif cmd == "human-import":
        from .feedback.human import import_human_review
        from .evaluation.metrics import summarize_predictions
        run_dir = resolve_path(config["run_dir"])
        n = import_human_review(run_dir / "review-map-test.jsonl", args.input, run_dir / "feedback-human-test.jsonl")
        print(f"Imported {n} test human reviews (train_allowed=False)")
        if (run_dir / "evaluation-test.jsonl").exists():
            summarize_predictions(config)
    elif cmd == "judge":
        from .feedback.judge import run_judge
        from .data.test_set import load_test_tasks
        from .evaluation.metrics import summarize_predictions
        recs = run_judge(config, load_test_tasks(config))
        print(json.dumps(Counter(r["status"] for r in recs)))
        if (resolve_path(config["run_dir"]) / "evaluation-test.jsonl").exists():
            summarize_predictions(config)


if __name__ == "__main__":
    main()
