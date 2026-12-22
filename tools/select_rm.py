import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qalign.training.rm import rm_weights_hash


def main():
    run_dir = ROOT / "runs" / "public-rlhf" / "rm"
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
    (ROOT / "manifests" / "rm-manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cfg_p = ROOT / "configs" / "rlhf.yaml"
    lines = cfg_p.read_text(encoding="utf-8").splitlines()
    rel_dir = f"runs/public-rlhf/rm/{choice}"
    lines = [f"rm_dir: {rel_dir}" if l.startswith("rm_dir:") else l for l in lines]
    cfg_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
