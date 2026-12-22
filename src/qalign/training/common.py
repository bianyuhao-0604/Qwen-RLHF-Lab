import math
import random
import shutil
from pathlib import Path
from ..config import write_jsonl
from ..model import encode_completion, rng_state, restore_rng_state, position_ids_from_mask


def checkpoint_dirs(output):
    output = Path(output)
    return sorted([p for p in output.glob("step-*") if p.is_dir() and (p / "state.pt").exists()]) if output.exists() else []


def resolve_resume_dir(output, resume):
    ckpts = checkpoint_dirs(output)
    if ckpts and not resume:
        raise FileExistsError(f"Checkpoints exist in {output}; use --resume or a fresh output dir")
    if resume and not ckpts:
        raise FileNotFoundError(f"No completed checkpoint in {output} to resume from")
    return ckpts[-1] if resume else None


def make_optimizer_scheduler(params, lr, total_steps, weight_decay=0.0, final_lr_ratio=0.1):
    import torch
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    ratio = final_lr_ratio
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 1.0 - (1.0 - ratio) * min(s, total_steps) / max(1, total_steps))
    return optimizer, scheduler


def save_checkpoint(output, step, model, tokenizer, optimizer, scheduler, logs, identity, extra_state=None):
    output = Path(output)
    tmp = output / f".ckpt-tmp-{step:06d}"
    target = output / f"step-{step:06d}"
    if target.exists():
        raise FileExistsError(f"Checkpoint step already exists: {target}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    mdir = tmp / "model"
    model.save_pretrained(mdir)
    if tokenizer is not None:
        tokenizer.save_pretrained(mdir)
    payload = {"step": step, "logs": logs, "identity": identity,
               "optimizer": optimizer.state_dict() if optimizer is not None else None,
               "scheduler": scheduler.state_dict() if scheduler is not None else None,
               "rng": rng_state(), "extra": extra_state or {}}
    import torch
    torch.save(payload, tmp / "state.pt")
    tmp.rename(target)


def load_checkpoint_state(checkpoint, identity):
    import torch
    state = torch.load(Path(checkpoint) / "state.pt", map_location="cpu", weights_only=False)
    if state["identity"] != identity:
        raise ValueError("Checkpoint identity/config/data/RM hash differs from current run")
    return state


def restore_training_runtime(state, optimizer, scheduler, model, resume_step):
    import torch
    if state["optimizer"] is not None:
        optimizer.load_state_dict(state["optimizer"])
        device = next(iter(model.parameters())).device
        for group_state in optimizer.state.values():
            for k, v in group_state.items():
                if torch.is_tensor(v):
                    group_state[k] = v.to(device, non_blocking=True)
    if state["scheduler"] is not None:
        scheduler.load_state_dict(state["scheduler"])
    restore_rng_state(state["rng"])
    return list(state["logs"])


def precompute_batches(rows, micro_batch_size, total_micro_batches, seed):
    n = len(rows)
    order = []
    rng = random.Random(seed)
    while len(order) < total_micro_batches * micro_batch_size:
        chunk = list(range(n))
        rng.shuffle(chunk)
        order.extend(chunk)
    return [order[i * micro_batch_size:(i + 1) * micro_batch_size] for i in range(total_micro_batches)]


def length_bucketed_batches(lengths, micro_batch_size, total_micro_batches, seed, bucket_size=None):
    """Deterministic length-grouped micro-batches shuffled across batches to reduce padding."""
    n = len(lengths)
    if n == 0:
        raise ValueError("Empty lengths")
    micro_batch_size = max(1, int(micro_batch_size))
    bucket_size = max(micro_batch_size * 8, int(bucket_size or 128))
    sorted_idx = sorted(range(n), key=lambda i: (lengths[i], i))
    rng = random.Random(seed)
    micros = []
    for start in range(0, n, bucket_size):
        group = sorted_idx[start:start + bucket_size]
        rng.shuffle(group)
        for i in range(0, len(group), micro_batch_size):
            chunk = group[i:i + micro_batch_size]
            if len(chunk) == micro_batch_size:
                micros.append(chunk)
            elif micros or i > 0:
                # Pad last partial chunk deterministically with indices from bucket start.
                need = micro_batch_size - len(chunk)
                chunk = chunk + group[:need] if len(group) >= need else (chunk * micro_batch_size)[:micro_batch_size]
                micros.append(chunk[:micro_batch_size])
    if not micros:
        micros = precompute_batches(list(range(n)), micro_batch_size, 1, seed)
    order = list(range(len(micros)))
    out = []
    while len(out) < total_micro_batches:
        rng.shuffle(order)
        for idx in order:
            if len(out) >= total_micro_batches:
                break
            out.append(list(micros[idx]))
    return out


def resolve_effective_batch(config, kind):
    target = config.get("target_effective_batch")
    if not target:
        return config["micro_batch_size"] if kind == "sft" else config.get("micro_batch_pairs", 1), config.get("gradient_accumulation", 1), {}
    candidates = config.get("micro_candidates") or [64, 48, 32, 24, 16, 12, 8, 4, 2, 1]
    return None, None, {"target_effective": int(target), "candidates": [int(c) for c in candidates],
                        "target_gib": float(config.get("calibrate_target_gib", 6.6)),
                        "hard_cap_gib": float(config.get("calibrate_hard_cap_gib", 7.1))}


def calibrate_and_choose(spec, probe_fn):
    """probe_fn(micro) returns peak GiB; pre-filters candidates by token budget to avoid WDDM paging."""
    import torch
    target_eff = spec["target_effective"]
    results = []
    max_safe = 1
    max_micro_tokens = float(spec.get("max_probe_tokens", 4200))
    seq_mult = int(spec.get("seq_per_micro_unit", 1))
    sorted_lengths = spec.get("probe_lengths_desc") or []
    for m in sorted(set(spec["candidates"]), reverse=True):
        longest_need = seq_mult * m * (sorted_lengths[min(m - 1, len(sorted_lengths) - 1)] if sorted_lengths else 768)
        if longest_need > max_micro_tokens:
            results.append({"micro": m, "skipped_by_token_budget": True, "est_tokens": longest_need, "within_budget": False})
            continue
        try:
            peak = float(probe_fn(m))
            ok = peak <= spec["target_gib"] and peak <= spec["hard_cap_gib"]
            results.append({"micro": m, "peak_gib": round(peak, 4), "est_tokens": longest_need, "within_budget": ok})
            if peak <= spec["hard_cap_gib"]:
                max_safe = max(max_safe, m)
        except torch.cuda.OutOfMemoryError:
            results.append({"micro": m, "oom": True, "within_budget": False})
            torch.cuda.empty_cache()
            continue
    # Exact effective batch via divisor of target_eff not exceeding max_safe, else acc-corrected micro.
    exact_divs = [m for m in range(1, min(target_eff, max_safe) + 1) if target_eff % m == 0]
    if exact_divs:
        micro = max(exact_divs)
        acc = target_eff // micro
    else:
        acc = max(1, math.ceil(target_eff / max_safe))
        micro = max(1, math.ceil(target_eff / acc))
    eff = micro * acc
    return micro, acc, {"chosen_micro": micro, "chosen_acc": acc, "effective_batch": eff,
                        "probes": results}


def encode_prompt_completion_rows(tokenizer, rows, kind, max_length):
    encoded = []
    for r in rows:
        if kind == "sft":
            text = r["completion"][0]["content"]
            ids, labels = encode_completion(tokenizer, r["prompt"], text, max_length)
            if all(v == -100 for v in labels):
                raise ValueError("No completion tokens supervised")
            encoded.append({"ids": ids, "labels": labels, "length": len(ids)})
        else:
            cid, clab = encode_completion(tokenizer, r["prompt"], r["chosen"][0]["content"], max_length)
            rid, rlab = encode_completion(tokenizer, r["prompt"], r["rejected"][0]["content"], max_length)
            if all(v == -100 for v in clab) or all(v == -100 for v in rlab):
                raise ValueError("Empty target tokens in DPO pair")
            if clab == rlab:
                raise ValueError("chosen and rejected token labels identical")
            encoded.append({"c_ids": cid, "c_labels": clab, "r_ids": rid, "r_labels": rlab,
                            "length": max(len(cid), len(rid))})
    return encoded


def collate(ids_list, pad_id, device, labels_list=None):
    import torch
    non_blocking = device != "cpu"
    width = max(len(x) for x in ids_list)
    input_ids = torch.full((len(ids_list), width), pad_id, dtype=torch.long, pin_memory=non_blocking)
    attn = torch.zeros((len(ids_list), width), dtype=torch.long, pin_memory=non_blocking)
    for i, ids in enumerate(ids_list):
        input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn[i, :len(ids)] = 1
    input_ids = input_ids.to(device, non_blocking=non_blocking)
    attn = attn.to(device, non_blocking=non_blocking)
    if labels_list is None:
        return input_ids, attn
    lab = torch.full((len(labels_list), width), -100, dtype=torch.long, pin_memory=non_blocking)
    for i, lb in enumerate(labels_list):
        lab[i, :len(lb)] = torch.tensor(lb, dtype=torch.long)
    return input_ids, attn, lab.to(device, non_blocking=non_blocking)


def _target_mask_from_labels(labels_list):
    import torch
    width = max(len(lb) for lb in labels_list)
    tm = torch.zeros((len(labels_list), width), dtype=torch.float32)
    for i, lb in enumerate(labels_list):
        for j, v in enumerate(lb):
            if v != -100:
                tm[i, j] = 1.0
    return tm


def sft_loss(model, ids_list, labels_list, pad_id, device):
    import torch
    from ..model import token_logps_per_seq, position_ids_from_mask
    x, attn = collate(ids_list, pad_id, device)
    tm = _target_mask_from_labels(labels_list).to(device)
    lps = token_logps_per_seq(model, x, attn, tm, position_ids=position_ids_from_mask(attn))
    per_seq = []
    for i, lp in enumerate(lps):
        ntok = sum(1 for v in labels_list[i] if v != -100)
        per_seq.append(-lp.sum() / max(1, ntok))
    loss = torch.stack(per_seq).mean() if per_seq else torch.tensor(0.0, device=device)
    n_target = sum(sum(1 for v in lb if v != -100) for lb in labels_list)
    return loss, n_target


def seq_logp_value(model, ids, labels, device):
    import torch
    from ..model import token_logps_per_seq
    x = torch.tensor([ids], dtype=torch.long, device=device)
    tm = torch.tensor([[0.0 if v == -100 else 1.0 for v in labels]], dtype=torch.float32, device=device)
    att = torch.ones_like(x)
    lp = token_logps_per_seq(model, x, att, tm)[0]
    ntok = sum(1 for v in labels if v != -100)
    return lp.sum(), ntok


def resolve_batch_plan(config, output, resume, _bundle, lengths, default_micro, default_acc, probe_fn):
    from ..config import write_json, read_jsonl as _r
    import json
    output = Path(output)
    target = config.get("target_effective_batch")
    if not target or config.get("device") != "cuda" or _bundle is not None:
        return default_micro, default_acc, None
    plan_path = output / "batch-plan.json"
    if resume and plan_path.exists():
        saved = json.loads(plan_path.read_text(encoding="utf-8"))
        return saved["chosen_micro"], saved["chosen_acc"], saved
    spec = resolve_effective_batch(config, "sft")[2]
    spec["max_probe_tokens"] = float(config.get("calibrate_max_probe_tokens", 4200))
    spec["seq_per_micro_unit"] = int(config.get("probe_seq_per_unit", 1))
    spec["probe_lengths_desc"] = sorted(lengths, reverse=True)
    micro, acc, info = calibrate_and_choose(spec, probe_fn)
    plan = {**info, "target_effective_batch": int(target)}
    write_json(plan_path, plan)
    return micro, acc, plan


def batched_logp_sum(model, ids_list, labels_list, pad_id, device, chunk_size=16):
    """Batched sum logp via chunked lm_head over hidden states (no full-vocab batch logits materialization)."""
    import torch
    from ..model import token_logps_per_seq, position_ids_from_mask
    out_vals = []
    for start in range(0, len(ids_list), chunk_size):
        chunk_ids = ids_list[start:start + chunk_size]
        chunk_lab = labels_list[start:start + chunk_size]
        x, attn = collate(chunk_ids, pad_id, device)
        tm = _target_mask_from_labels(chunk_lab).to(device)
        lps = token_logps_per_seq(model, x, attn, tm, position_ids=position_ids_from_mask(attn))
        vals = torch.stack([lp.sum() for lp in lps]).detach().float().cpu()
        out_vals.extend(vals.tolist())
    return out_vals
