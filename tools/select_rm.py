import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qalign.training.rm import rm_weights_hash


def select(run_dir, manifest_out, rlhf_config=None):
    run_dir = Path(run_dir)
    fin = json.loads((run_dir / "final.json").read_text(encoding="utf-8"))
    best_p = run_dir / "best.json"
    best = json.loads(best_p.read_text(encoding="utf-8")) if best_p.exists() else {}
    final_acc = fin["val_pairwise"]["accuracy"]
    best_acc = best.get("val_pairwise_accuracy", -1.0)
    choice = "best" if best_acc > final_acc else "final"
    chosen_dir = (run_dir / choice).resolve()
    chosen_hash = rm_weights_hash(chosen_dir)
    manifest = {
        "frozen": True,
        "selected_rm_dir": str(chosen_dir),
        "selected_variant": choice,
        "selection_basis": "highest pairwise accuracy on frozen human val split only (test set never consulted)",
        "best_val_pairwise_accuracy": best_acc,
        "final_val_pairwise_accuracy": final_acc,
        "val_pairs_n": fin["val_pairs"],
        "tie_tolerance": fin["identity"].get("tie_tolerance", 0.0),
        "best_weights_sha256": rm_weights_hash(run_dir / "best") if (run_dir / "best").exists() else None,
        "final_weights_sha256": rm_weights_hash(run_dir / "final"),
        "selected_weights_sha256": chosen_hash,
        "training_data_sha256": fin["identity"]["train_data_sha256"],
        "source": "Anthropic/hh-rlhf helpful-base (human preferences, MIT)",
    }
    Path(manifest_out).parent.mkdir(parents=True, exist_ok=True)
    Path(manifest_out).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if rlhf_config:
        cfg_p = Path(rlhf_config)
        lines = cfg_p.read_text(encoding="utf-8").splitlines()
        run_dir_rel = str(run_dir).replace("\\", "/")
        lines = [f"rm_dir: {run_dir_rel}/{choice}" if l.startswith("rm_dir:") else l for l in lines]
        cfg_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rm-run-dir", default=str(ROOT / "runs" / "public-rlhf" / "rm"))
    ap.add_argument("--manifest-out", default=str(ROOT / "manifests" / "rm-manifest.json"))
    ap.add_argument("--rlhf-config", default=str(ROOT / "configs" / "rlhf.yaml"),
                    help="Config whose rm_dir line is updated; pass empty string to skip")
    args = ap.parse_args()
    manifest = select(args.rm_run_dir, args.manifest_out, args.rlhf_config or None)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
