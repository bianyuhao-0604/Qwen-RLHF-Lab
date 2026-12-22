import json
import math
import time
from pathlib import Path
from ..config import digest, resolve_path, sha256_file, write_json, write_jsonl
from ..data.export import load_training_rows
from ..model import build_policy, load_tokenizer, environment, artifact_hash, set_seed, configure_runtime
from .common import (resolve_resume_dir, make_optimizer_scheduler, save_checkpoint, load_checkpoint_state,
                     restore_training_runtime, length_bucketed_batches, encode_prompt_completion_rows,
                     seq_logp_value, batched_logp_sum, resolve_batch_plan, sft_loss)


def dpo_loss_from_logps(pc, pr, rc, rr, beta):
    import torch.nn.functional as F
    logits = beta * ((pc - pr) - (rc - rr))
    return -F.logsigmoid(logits), logits


def _reference_identity(config, initial_adapter):
    model_manifest = resolve_path(config["model_manifest"]) if config.get("model_manifest") else None
    return {"model_path": str(resolve_path(config["model_path"])) if config.get("model_path") else None,
            "model_manifest_sha256": sha256_file(model_manifest) if model_manifest and Path(model_manifest).exists() else None,
            "initial_adapter": str(initial_adapter) if initial_adapter else None,
            "initial_adapter_hash": artifact_hash(resolve_path(initial_adapter)) if initial_adapter else None}


def prepare_ref_cache(output, enc_train, enc_val, train_rows, val_rows, ref, pad_id, device, config, initial_adapter):
    import torch
    cache_pt = Path(output) / "ref-logp-cache.pt"
    cache_meta_path = Path(output) / "ref-logp-cache.json"
    meta = {"train_data_sha256": digest(train_rows), "val_data_sha256": digest(val_rows),
            "reference": _reference_identity(config, initial_adapter),
            "n_train": len(enc_train), "n_val": len(enc_val)}
    if cache_pt.exists() and cache_meta_path.exists():
        meta_saved = json.loads(cache_meta_path.read_text(encoding="utf-8"))
        if meta_saved["meta"] != meta or meta_saved["file_sha256"] != sha256_file(cache_pt):
            raise ValueError("DPO reference logp cache hash/metadata mismatch; refusing cross-data/reference reuse")
        cached = torch.load(cache_pt, map_location="cpu", weights_only=False)
        return cached["train_c"], cached["train_r"], cached["val_c"], cached["val_r"], {"loaded_from_disk": True, **meta_saved["meta"]}

    t0 = time.perf_counter()
    chunk_seqs = int(config.get("ref_precompute_chunk_seqs", 32))
    ref.eval()
    with torch.no_grad():
        train_c = batched_logp_sum(ref, [e["c_ids"] for e in enc_train], [e["c_labels"] for e in enc_train], pad_id, device, chunk_seqs)
        train_r = batched_logp_sum(ref, [e["r_ids"] for e in enc_train], [e["r_labels"] for e in enc_train], pad_id, device, chunk_seqs)
        val_c = batched_logp_sum(ref, [e["c_ids"] for e in enc_val], [e["c_labels"] for e in enc_val], pad_id, device, chunk_seqs)
        val_r = batched_logp_sum(ref, [e["r_ids"] for e in enc_val], [e["r_labels"] for e in enc_val], pad_id, device, chunk_seqs)
    with torch.no_grad():
        single_checks = []
        for i in range(min(4, len(enc_train))):
            sc = float(seq_logp_value(ref, enc_train[i]["c_ids"], enc_train[i]["c_labels"], device)[0].item())
            sr = float(seq_logp_value(ref, enc_train[i]["r_ids"], enc_train[i]["r_labels"], device)[0].item())
            single_checks.extend([abs(sc - train_c[i]), abs(sr - train_r[i])])
    payload = {"train_c": torch.tensor(train_c, dtype=torch.float32), "train_r": torch.tensor(train_r, dtype=torch.float32),
               "val_c": torch.tensor(val_c, dtype=torch.float32), "val_r": torch.tensor(val_r, dtype=torch.float32)}
    tmp = cache_pt.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(cache_pt)
    meta_rec = {"meta": meta, "file_sha256": sha256_file(cache_pt), "seconds": time.perf_counter() - t0,
                "batch_vs_single_logp_max_abs_diff": max(single_checks) if single_checks else 0.0}
    write_json(cache_meta_path, meta_rec)
    return payload["train_c"], payload["train_r"], payload["val_c"], payload["val_r"], {"loaded_from_disk": False, **meta_rec}


def train_dpo(config, resume=False, stop_after=None, _bundle=None):
    import torch
    import gc
    configure_runtime(config)
    steps = config["steps"]
    if stop_after is not None and not 1 <= stop_after <= steps:
        raise ValueError("stop_after must be within 1..steps")
    beta = float(config["beta"])
    output = resolve_path(config["output"])
    ckpt = resolve_resume_dir(output, resume)
    output.mkdir(parents=True, exist_ok=True)

    rows_train = load_training_rows(config, "dpo", "train", config.get("max_train_samples"))
    rows_val = load_training_rows(config, "dpo", "val", config.get("max_val_samples"))
    initial_adapter = str(resolve_path(config["initial_adapter"])) if config.get("initial_adapter") else None

    set_seed(config["seed"])
    tokenizer = _bundle["tokenizer"] if _bundle else load_tokenizer(config)
    enc_train = encode_prompt_completion_rows(tokenizer, rows_train, "dpo", config["max_length"])
    enc_val = encode_prompt_completion_rows(tokenizer, rows_val, "dpo", config["max_length"])

    if _bundle:
        ref = _bundle["ref_model"]
        ref.to(config.get("device", "cpu"))
    else:
        ref, _ = build_policy(config, initial_adapter, train=False)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    for m in ref.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    pad_id = tokenizer.pad_token_id
    device = config.get("device", "cpu")
    if _bundle:
        device = next(ref.parameters()).device
    train_rc, train_rr, val_rc, val_rr, cache_info = prepare_ref_cache(
        output, enc_train, enc_val, rows_train, rows_val, ref, pad_id, device, config, initial_adapter)
    if device == "cuda":
        train_rc, train_rr, val_rc, val_rr = train_rc.to(device), train_rr.to(device), val_rc.to(device), val_rr.to(device)
    ref_param_hash_start = None
    from .rm import hash_module_params
    ref_param_hash_start = hash_module_params(ref)

    def probe_dpo(m):
        with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):
            torch.manual_seed(34567)
            pm, _ = build_policy(config, initial_adapter, train=True)
            for mod in pm.modules():
                if isinstance(mod, torch.nn.Dropout):
                    mod.p = 0.0
            longest = sorted(range(len(enc_train)), key=lambda i: -enc_train[i]["length"])[:m]
            for _ in range(1):
                pm.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats()
                for i in longest:
                    it = enc_train[i]
                    pc, _ = seq_logp_value(pm, it["c_ids"], it["c_labels"], device)
                    pr, _ = seq_logp_value(pm, it["r_ids"], it["r_labels"], device)
                    loss = (-torch.nn.functional.logsigmoid(torch.tensor(0.0, device=device) + beta * (pc - pr))).mean()
                    (loss / m).backward()
                peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
                pm.zero_grad(set_to_none=True)
            del pm
            gc.collect()
            torch.cuda.empty_cache()
        return peak

    micro, acc, plan = resolve_batch_plan(
        config, output, resume, _bundle, [e["length"] for e in enc_train],
        config.get("micro_batch_pairs", 4), config.get("gradient_accumulation", 4), probe_dpo)
    identity = {"method": "dpo", "train_data_sha256": digest(rows_train), "val_data_sha256": digest(rows_val),
                "steps": steps, "lr": config["learning_rate"], "acc": acc, "micro": micro, "beta": beta,
                "max_length": config["max_length"], "rank": config["rank"], "alpha": config["alpha"],
                "initial_adapter": initial_adapter, "reference": "frozen initial policy cached log-probs",
                "ref_cache_sha256": cache_info.get("file_sha256") or sha256_file(Path(output) / "ref-logp-cache.pt")}

    set_seed(config["seed"])
    if _bundle:
        policy = _bundle["load_checkpoint_model"](ckpt / "model") if resume else _bundle["model"]
    elif resume:
        policy, _ = build_policy(config, str(ckpt / "model"), train=True)
    else:
        policy, _ = build_policy(config, initial_adapter, train=True)
    for m in policy.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    device = next(policy.parameters()).device

    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer, scheduler = make_optimizer_scheduler(
        trainable, config["learning_rate"], steps, config.get("weight_decay", 0.0), config.get("final_lr_ratio", 0.1))
    start_step, logs = 0, []
    if resume:
        state = load_checkpoint_state(ckpt, identity)
        logs = restore_training_runtime(state, optimizer, scheduler, policy, state["step"])
        start_step = state["step"]
        if start_step == steps and (output / "final.json").exists():
            return {"already_complete": True, "steps": start_step}

    probe = enc_val[:min(4, len(enc_val))]
    with torch.no_grad():
        ref_probe_before = [float(seq_logp_value(ref, it["c_ids"], it["c_labels"], device)[0].item()) for it in probe]
    batches = length_bucketed_batches([e["length"] for e in enc_train], micro, steps * acc, config["seed"])
    if config["device"] == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    write_json(output / "run.json", {"identity": identity, "config": config, "environment": environment(),
                                    "train_pairs": len(rows_train), "val_pairs": len(rows_val),
                                    "batch_plan": plan, "ref_cache_info": cache_info,
                                    "trainable_parameters": sum(p.numel() for p in trainable)})

    eval_steps = config.get("eval_steps", 25)
    save_steps = config.get("save_steps", 50)
    end_step = stop_after or steps

    def run_val():
        policy.eval()
        with torch.no_grad():
            pc = batched_logp_sum(policy, [e["c_ids"] for e in enc_val], [e["c_labels"] for e in enc_val], pad_id, device, max(1, micro))
            pr = batched_logp_sum(policy, [e["r_ids"] for e in enc_val], [e["r_labels"] for e in enc_val], pad_id, device, max(1, micro))
        pc_t, pr_t = torch.tensor(pc, device=device), torch.tensor(pr, device=device)
        vloss, logits = dpo_loss_from_logps(pc_t, pr_t, val_rc, val_rr, beta)
        stats = torch.stack([vloss.mean(), logits.mean(), (logits > 0).float().mean()]).tolist()
        policy.train()
        return {"val_loss": stats[0], "val_mean_reward_margin": stats[1], "val_preference_accuracy": stats[2],
                "val_pairs_n": len(enc_val)}

    total_time = 0.0
    for step in range(start_step + 1, end_step + 1):
        t0 = time.perf_counter()
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        stat_tensors = []
        scale = 1.0 / (acc * micro)
        for micro_batch in batches[(step - 1) * acc:step * acc]:
            p_loss_sum, p_margin_sum, rew_margin_sum, win_cnt = 0, 0, 0, 0
            for idx in micro_batch:
                it = enc_train[idx]
                pc, _ = seq_logp_value(policy, it["c_ids"], it["c_labels"], device)
                pr, _ = seq_logp_value(policy, it["r_ids"], it["r_labels"], device)
                rc = train_rc[idx]
                rr = train_rr[idx]
                loss, logit = dpo_loss_from_logps(pc, pr, rc, rr, beta)
                (loss * scale).backward()
                p_loss_sum = p_loss_sum + loss.detach()
                p_margin_sum = p_margin_sum + (pc - pr).detach()
                rew_margin_sum = rew_margin_sum + logit.detach()
                win_cnt = win_cnt + (logit.detach() > 0).float()
            stat_tensors.append(torch.stack([p_loss_sum, rew_margin_sum, p_margin_sum, win_cnt]) * scale)
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        agg = torch.stack(stat_tensors).sum(0).tolist()
        norm_val = float(norm.item())
        if not all(math.isfinite(v) for v in agg) or norm_val == 0 or not math.isfinite(norm_val):
            raise RuntimeError("Nonfinite DPO loss or zero gradient")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        entry = {"step": step, "loss": agg[0], "mean_reward_margin": agg[1], "mean_policy_logp_margin": agg[2],
                 "batch_preference_accuracy": agg[3],
                 "gradient_norm": norm_val, "lr": optimizer.param_groups[0]["lr"], "seconds": 0.0,
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated() if config["device"] == "cuda" else None}
        if step % eval_steps == 0 or step == steps or step == end_step:
            vs = run_val()
            entry.update(vs)
        entry["seconds"] = time.perf_counter() - t0
        total_time += entry["seconds"]
        logs.append(entry)
        write_jsonl(output / "training.jsonl", logs)
        print(entry, flush=True)
        if step % save_steps == 0 or step == steps or step == end_step:
            save_checkpoint(output, step, policy, tokenizer, optimizer, scheduler, logs, identity)

    with torch.no_grad():
        ref_probe_after = [float(seq_logp_value(ref, it["c_ids"], it["c_labels"], device)[0].item()) for it in probe]
    ref_drift = max(abs(a - b) for a, b in zip(ref_probe_before, ref_probe_after)) if probe else 0.0
    ref_param_hash_end = hash_module_params(ref)
    if ref_drift > 1e-4 or ref_param_hash_end != ref_param_hash_start:
        raise RuntimeError(f"Reference policy changed during DPO: drift={ref_drift}")

    if end_step < steps:
        write_json(output / "incomplete.json", {"optimizer_steps": end_step, "target_steps": steps,
                                                "reason": f"Stopped after {end_step} (--stop-after)"})
        return {"stopped_after": end_step, "last_log": logs[-1]}

    if (output / "incomplete.json").exists():
        (output / "incomplete.json").unlink()
    policy.save_pretrained(output / "final")
    tokenizer.save_pretrained(output / "final")
    full_val = run_val()
    final_info = {"adapter_hash": artifact_hash(output / "final"), "optimizer_steps": steps, "identity": identity,
                  "first_loss": logs[0]["loss"], "last_loss": logs[-1]["loss"],
                  "last_train_reward_margin": logs[-1]["mean_reward_margin"],
                  "reference_logp_max_abs_drift": ref_drift, "reference_params_unchanged": True,
                  "ref_cache_info": cache_info, "val_preference": full_val,
                  "peak_allocated_gib": (torch.cuda.max_memory_allocated() / (1024 ** 3)) if config["device"] == "cuda" else None,
                  "mean_seconds_per_step": sum(x["seconds"] for x in logs) / len(logs),
                  "total_train_wall_seconds": total_time, "effective_batch_pairs": micro * acc}
    write_json(output / "final.json", final_info)
    return final_info
