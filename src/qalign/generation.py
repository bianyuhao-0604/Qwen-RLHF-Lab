import time
from pathlib import Path
from .config import resolve_path, write_json, write_jsonl
from .data.test_set import load_test_tasks
from .feedback.rules import check_task
from .model import build_policy, load_tokenizer, environment, artifact_hash


def count_generated_tokens(gen_row, eos_id):
    ids = list(gen_row)
    for i, t in enumerate(ids):
        if t == eos_id:
            return i + 1
    return len(ids)


def generate_test_predictions(config, run_dir=None, overwrite=False):
    import torch
    models = config["models"]
    if config.get("split", "test") != "test":
        raise ValueError("Independent evaluation only allowed on frozen test split")
    tasks = load_test_tasks(config)
    out_dir = resolve_path(run_dir or config["run_dir"])
    out_path = out_dir / "evaluation-test.jsonl"
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} exists; choose another run_dir or pass overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(config)
    max_new_tokens = config["max_new_tokens"]
    do_sample = config.get("do_sample", False)
    gen_cfg = {"do_sample": do_sample, "max_new_tokens": max_new_tokens,
               "repetition_penalty": config.get("repetition_penalty", 1.0),
               "pad_token_id": tok.eos_token_id, "seed": config["seed"]}
    if do_sample:
        gen_cfg.update(temperature=config.get("temperature", 0.8), top_p=config.get("top_p", 0.95), top_k=0)
    else:
        gen_cfg.update(temperature=None, top_p=None, top_k=None)
    call_cfg = {k: v for k, v in gen_cfg.items() if k != "seed"}
    rows = []
    summary = {}
    for label, adapter in models.items():
        if adapter and not Path(resolve_path(adapter)).exists():
            raise FileNotFoundError(f"Adapter for {label} missing: {adapter}")
        model, identity = build_policy(config, initial_adapter=adapter, train=False)
        adapter_hash = artifact_hash(resolve_path(adapter)) if adapter else None
        if config["device"] == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model.eval()
        with torch.no_grad():
            for task in tasks:
                torch.manual_seed(config["seed"])
                prefix = tok.apply_chat_template(task["messages"], tokenize=True, add_generation_prompt=True,
                                                 return_tensors="pt").to(config["device"])
                attn = torch.ones_like(prefix)
                if config["device"] == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model.generate(input_ids=prefix, attention_mask=attn, **call_cfg)
                if config["device"] == "cuda":
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                gen_part = out[0, prefix.shape[1]:].tolist()
                n_tok = count_generated_tokens(gen_part, tok.eos_token_id)
                text = tok.decode(gen_part[:n_tok], skip_special_tokens=True).strip()
                scores = check_task(task, text)
                rows.append({"prompt_id": task["prompt_id"], "split": "test", "train_allowed": False,
                             "candidate_id": f"{task['prompt_id']}-{label}", "model": label,
                             "model_id": config["model_id"], "revision": config.get("revision"),
                             "adapter_path": str(resolve_path(adapter)) if adapter else None,
                             "adapter_hash": adapter_hash, "question": task["messages"][-1]["content"],
                             "reference": task["reference"], "completion": text,
                             "prompt_tokens": int(prefix.shape[1]), "generated_tokens": n_tok,
                             "latency_seconds": dt, "generation_config": gen_cfg, "rule_scores": scores})
        peak_bytes = torch.cuda.max_memory_allocated() if config["device"] == "cuda" else 0
        summary[label] = {"predictions": len(tasks), "peak_allocated_gib": peak_bytes / (1024 ** 3),
                          "adapter_hash": adapter_hash, "identity": identity}
        del model
        if config["device"] == "cuda":
            torch.cuda.empty_cache()
        write_jsonl(out_path, rows)
    write_json(out_dir / "generation-summary.json", {"environment": environment(), "generation_config": gen_cfg, "models": summary})
    return rows
