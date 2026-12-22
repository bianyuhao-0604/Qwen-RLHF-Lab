import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "seeds"

STAGE_TEMPLATES = {
    "sft": ("../sft.yaml", lambda s: {"seed": s, "output": f"runs/seed{s}/sft", "run_id": f"seed{s}-sft"}),
    "rm": ("../rm.yaml", lambda s: {"seed": s, "output": f"runs/seed{s}/rm", "run_id": f"seed{s}-rm",
                                    "rm_manifest": f"manifests/seed{s}-rm-manifest.json"}),
    "dpo": ("../dpo.yaml", lambda s: {"seed": s, "output": f"runs/seed{s}/dpo", "run_id": f"seed{s}-dpo",
                                      "initial_adapter": f"runs/seed{s}/sft/final"}),
    "rlhf": ("../rlhf.yaml", lambda s: {"seed": s, "output": f"runs/seed{s}/rlhf", "run_id": f"seed{s}-rlhf",
                                        "initial_adapter": f"runs/seed{s}/sft/final", "rm_dir": f"runs/seed{s}/rm/final"}),
    "eval": ("../eval.yaml", lambda s: {"seed": s, "run_dir": f"runs/seed{s}/eval", "run_id": f"seed{s}-eval",
                                        "models": {"E0": None, "SFT": f"runs/seed{s}/sft/final",
                                                   "DPO": f"runs/seed{s}/dpo/final", "RLHF": f"runs/seed{s}/rlhf/final"}}),
}


def yaml_lines(extends, overrides):
    lines = [f"extends: {extends}"]
    for k, v in overrides.items():
        if isinstance(v, dict):
            lines.append(f"{k}:")
            for kk, vv in v.items():
                lines.append(f"  {kk}: {'null' if vv is None else vv}")
        else:
            lines.append(f"{k}: {v}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[123, 2024, 999])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        if (ROOT / f"runs/seed{seed}").exists():
            raise SystemExit(f"Refusing to overwrite existing runs/seed{seed}; move it aside first.")
        for stage, (extends, mk) in STAGE_TEMPLATES.items():
            (OUT / f"seed{seed}-{stage}.yaml").write_text(yaml_lines(extends, mk(seed)), encoding="utf-8")
    print(f"wrote {len(args.seeds) * len(STAGE_TEMPLATES)} seed configs to {OUT}")


if __name__ == "__main__":
    main()
