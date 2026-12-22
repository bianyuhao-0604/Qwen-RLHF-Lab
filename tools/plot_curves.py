import argparse
import json
from pathlib import Path


def svg_line_chart(title, series, xlabel, ylabel, width=880, height=340):
    colors = ["#2563eb", "#dc2626", "#059669", "#9333ea"]
    all_x = [x for s in series for x in s["x"]]
    all_y = [y for s in series for y in s["y"]]
    xmin, xmax = (min(all_x), max(all_x)) if all_x else (0, 1)
    ymin, ymax = (min(all_y), max(all_y)) if all_y else (0, 1)
    if ymax - ymin < 1e-9:
        ymax = ymin + 1.0
    left, right, top, bottom = 70, width - 40, 45, height - 50
    pw, ph = right - left, bottom - top

    def sx(x):
        return left + (x - xmin) / max(1e-9, xmax - xmin) * pw

    def sy(y):
        return bottom - (y - ymin) / (ymax - ymin) * ph

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="24" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold">{title}</text>',
             f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#333"/>',
             f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333"/>',
             f'<text x="{width/2}" y="{height-12}" text-anchor="middle" font-family="sans-serif" font-size="12">{xlabel}</text>',
             f'<text x="18" y="{height/2}" transform="rotate(-90 18 {height/2})" text-anchor="middle" font-family="sans-serif" font-size="12">{ylabel}</text>',
             f'<text x="{left}" y="{bottom+18}" font-size="11" font-family="sans-serif">{xmin:.0f}</text>',
             f'<text x="{right-20}" y="{bottom+18}" font-size="11" font-family="sans-serif">{xmax:.0f}</text>',
             f'<text x="{left-55}" y="{top+8}" font-size="11" font-family="sans-serif">{ymax:.3g}</text>',
             f'<text x="{left-55}" y="{bottom}" font-size="11" font-family="sans-serif">{ymin:.3g}</text>']
    for i, s in enumerate(series):
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(s["x"], s["y"]))
        c = colors[i % len(colors)]
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2"/>')
        parts.append(f'<text x="{left + 90 + i*210}" y="{top - 12}" font-family="sans-serif" font-size="12" fill="{c}">{s["label"]}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for l in Path(args.log).read_text(encoding="utf-8").splitlines() if l.strip()]
    xs = [r["step"] for r in rows]
    Path(args.out_prefix + "-reward.svg").write_text(svg_line_chart(
        "RLHF training RM reward and total reward", [
            {"x": xs, "y": [r["rm_reward_mean"] for r in rows], "label": "RM reward mean"},
            {"x": xs, "y": [r["total_reward_mean"] for r in rows], "label": "Total reward mean"},
        ], "optimizer step", "reward"), encoding="utf-8")
    Path(args.out_prefix + "-kl.svg").write_text(svg_line_chart(
        "RLHF training KL and length", [
            {"x": xs, "y": [r["kl_sum_mean"] for r in rows], "label": "KL token sum mean"},
            {"x": xs, "y": [r["kl_token_mean"] for r in rows], "label": "KL per token mean"},
        ], "optimizer step", "KL"), encoding="utf-8")
    summary = {
        "steps": len(rows), "x_first_last": [xs[0], xs[-1]] if xs else [],
        "rm_reward_first10_mean": sum(r["rm_reward_mean"] for r in rows[:10]) / max(1, len(rows[:10])),
        "rm_reward_last10_mean": sum(r["rm_reward_mean"] for r in rows[-10:]) / max(1, len(rows[-10:])),
        "kl_sum_first10_mean": sum(r["kl_sum_mean"] for r in rows[:10]) / max(1, len(rows[:10])),
        "kl_sum_last10_mean": sum(r["kl_sum_mean"] for r in rows[-10:]) / max(1, len(rows[-10:])),
        "gen_tokens_first10_mean": sum(r["mean_generated_tokens"] for r in rows[:10]) / max(1, len(rows[:10])),
        "gen_tokens_last10_mean": sum(r["mean_generated_tokens"] for r in rows[-10:]) / max(1, len(rows[-10:])),
        "rep3gram_max": max((r["mean_repetition_3gram"] for r in rows), default=None),
        "cumulative_constant_groups_last": rows[-1]["cumulative_constant_groups"] if rows else None,
        "skipped_rollouts_last": rows[-1]["skipped_rollouts_so_far"] if rows else None,
        "policy_loss_first10_mean": sum(r["policy_loss"] for r in rows[:10]) / max(1, len(rows[:10])),
        "policy_loss_last10_mean": sum(r["policy_loss"] for r in rows[-10:]) / max(1, len(rows[-10:])),
    }
    Path(args.out_prefix + "-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
