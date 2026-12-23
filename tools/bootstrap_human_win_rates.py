import argparse
from pathlib import Path

from qalign.config import load_config, read_jsonl, resolve_path, sha256_file, write_json
from qalign.feedback.human import compute_relative_win_rates

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--out", default="reports/human-win-rate-bootstrap.json")
    args = parser.parse_args()
    config = load_config(ROOT / args.config)
    source = resolve_path(config["run_dir"]) / "feedback-human-test.jsonl"
    reviews = read_jsonl(source)
    if any(row.get("train_allowed") is not False for row in reviews):
        raise ValueError("Human reviews must remain evaluation-only")
    iterations = config.get("bootstrap_iterations", 2000)
    seed = config.get("seed", 42)
    models = compute_relative_win_rates([], reviews, baseline="E0", source="human",
                                        bootstrap_iterations=iterations, seed=seed)
    result = {
        "source": str(source.relative_to(ROOT)),
        "source_sha256": sha256_file(source),
        "review_count": len(reviews),
        "train_allowed": False,
        "baseline": "E0",
        "bootstrap": {
            "iterations": iterations,
            "seed": seed,
            "unit": "pair",
            "confidence_level": 0.95,
            "invalid": "excluded from resampling and both denominators",
        },
        "models": models,
    }
    output = resolve_path(args.out)
    write_json(output, result)
    for model, row in models.items():
        primary_ci = [100 * x for x in row["win_rate_ci95"]]
        tie_half_ci = [100 * x for x in row["win_rate_tie_half_ci95"]]
        print(f"{model:5s} primary {100 * row['win_rate']:.2f}% "
              f"CI [{primary_ci[0]:.2f}, {primary_ci[1]:.2f}] | "
              f"tie=0.5 {100 * row['win_rate_tie_half']:.2f}% "
              f"CI [{tie_half_ci[0]:.2f}, {tie_half_ci[1]:.2f}]")
    print(f"written: {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
