import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qalign.config import load_config, read_jsonl, sha256_file
from qalign.model import load_tokenizer, build_policy, artifact_hash
from qalign.training.rm import load_reward_model, hash_module_params, rm_weights_hash


def compare_resume(continuous_log, resumed_log, start_step):
    a = read_jsonl(continuous_log)
    b = read_jsonl(resumed_log)
    tail_a = [x for x in a if x["step"] > start_step]
    tail_b = [x for x in b if x["step"] > start_step]
    key = "policy_loss" if a and "policy_loss" in a[0] else "loss"
    diffs = [abs(x[key] - y[key]) for x, y in zip(tail_a, tail_b)]
    return {"compared_steps": [x["step"] for x in tail_b], "loss_key": key,
            "max_abs_loss_diff": max(diffs) if diffs else None,
            "pass": len(tail_a) == len(tail_b) and bool(tail_b) and max(diffs) < 1e-3}


def reload_greedy_check(config, adapter_dir, prompt_text="Give me three short tips for drinking enough water."):
    import torch
    tok = load_tokenizer(config)
    model, identity = build_policy(config, adapter_dir, train=False)
    ids = tok.apply_chat_template([{"role": "user", "content": prompt_text}], tokenize=True,
                                  add_generation_prompt=True, return_tensors="pt").to(config["device"])
    texts = []
    for _ in range(2):
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                 temperature=None, top_p=None, top_k=None, max_new_tokens=48,
                                 pad_token_id=tok.eos_token_id)
        texts.append(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip())
    del model
    torch.cuda.empty_cache()
    return {"deterministic_repeat": texts[0] == texts[1], "sample_output": texts[0],
            "adapter_hash": identity["adapter_hash"], "artifact_hash": artifact_hash(adapter_dir)}


def rm_reload_check(config, rm_dir):
    import torch
    tok = load_tokenizer(config)
    rm1 = load_reward_model(config, rm_dir, train=False)
    rm2 = load_reward_model(config, rm_dir, train=False)
    msgs = [{"role": "user", "content": "Explain how rain forms in two sentences."}]
    ids = tok.apply_chat_template(msgs + [{"role": "assistant", "content": "Water vapor condenses into droplets that fall when heavy enough."}],
                                  tokenize=True, add_generation_prompt=False)
    x = torch.tensor([ids], device=config["device"])
    with torch.no_grad():
        s1 = rm1(input_ids=x, attention_mask=torch.ones_like(x))
        s2 = rm2(input_ids=x, attention_mask=torch.ones_like(x))
    assert_rm = all(not p.requires_grad for p in rm1.parameters()) and not rm1.training
    return {"reload_max_abs_score_diff": float((s1 - s2).abs().max().item()),
            "rm_frozen_eval_no_grad": assert_rm, "rm_weights_file_sha256": rm_weights_hash(rm_dir),
            "rm_param_sha256": hash_module_params(rm1), "score": float(s1.item())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rm-dir")
    ap.add_argument("--adapter-dirs", nargs="*", default=[])
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--resume-pair", nargs=3, action="append", default=[],
                    help="continuous training.jsonl, resumed training.jsonl, stop_after_step")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = {"resume_comparisons": [], "adapter_reload": [], "rm_reload": None}
    for c, r, s in args.resume_pair:
        out["resume_comparisons"].append(compare_resume(c, r, int(s)))
    for d in args.adapter_dirs:
        out["adapter_reload"].append({"dir": d, **reload_greedy_check(cfg, d)})
    if args.rm_dir:
        out["rm_reload"] = rm_reload_check(cfg, args.rm_dir)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
