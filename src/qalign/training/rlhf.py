import math
import time
from pathlib import Path
from ..config import digest, resolve_path, write_json, write_jsonl
from ..data.export import load_rl_prompts
from ..model import build_policy, load_tokenizer, environment, artifact_hash, token_logps_per_seq, set_seed, configure_runtime, position_ids_from_mask
from .common import (resolve_resume_dir, make_optimizer_scheduler, save_checkpoint, load_checkpoint_state,
                     restore_training_runtime, collate)
from .rm import load_reward_model, hash_module_params, rm_weights_hash


def kl_estimator_k3(logp, ref_logp, mask=None, clamp=20.0):
    import torch
    if mask is None:
        mask = torch.ones_like(logp)
    d = (ref_logp - logp).clamp(-clamp, clamp)
    k = torch.exp(d) - d - 1.0
    return k * mask.float()


def total_reward(rm_scores, kl_sum, kl_beta):
    return rm_scores - kl_beta * kl_sum


def group_advantage(total_r, min_std=1e-8):
    import torch
    min_std = float(min_std)
    std = float(total_r.std(unbiased=False).item()) if total_r.numel() > 1 else 0.0
    if std < min_std:
        return None, True
    return (total_r - total_r.mean()) / (std + 1e-8), False


def completion_mask_from_eos(gen_ids, eos_id):
    import torch
    cm = torch.ones_like(gen_ids, dtype=torch.float32)
    for row in range(gen_ids.size(0)):
        seen = False
        for col in range(gen_ids.size(1)):
            if seen:
                cm[row, col] = 0.0
            elif int(gen_ids[row, col]) == eos_id:
                seen = True
    return cm


def repetition_ratio(texts, n=3):
    vals = []
    for text in texts:
        toks = text.split()
        if len(toks) < n:
            continue
        grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        vals.append(1.0 - len(set(grams)) / len(grams))
    return sum(vals) / len(vals) if vals else 0.0


def assert_rm_frozen(rm):
    if rm.training:
        raise ValueError("Reward model must be in eval() mode during RLHF")
    for p in rm.parameters():
        if p.requires_grad:
            raise ValueError("Reward model has requires_grad=True parameters during RLHF")


def validate_rl_prompt_rows(rows):
    out = []
    for p in rows:
        if p.get("split") != "train" or p.get("train_allowed") is not True:
            raise ValueError(f"RL prompt not authorized for training: {p.get('prompt_id')}")
        if not p["messages"] or p["messages"][-1]["role"] != "user":
            raise ValueError("RL prompt messages must end with user")
        out.append(p)
    if not out:
        raise ValueError("Empty RL prompt set")
    return out


def group_clipped_policy_loss(cur_lps, old_lps, adv_list, clip_epsilon):
    import torch
    losses = []
    for cur_lp, old_lp, adv in zip(cur_lps, old_lps, adv_list):
        log_ratio = (cur_lp - old_lp).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        s1 = ratio * adv
        s2 = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * adv
        tok_loss = -torch.minimum(s1, s2)
        losses.append(tok_loss.sum() / max(1, cur_lp.numel()))
    return torch.stack(losses).mean()


def _masked_logp_per_seq(model, x, full_attn, comp_full, chunk_size):
    outs = []
    for start in range(0, x.size(0), chunk_size):
        xs = x[start:start + chunk_size]
        at = full_attn[start:start + chunk_size]
        cm = comp_full[start:start + chunk_size]
        lps = token_logps_per_seq(model, xs, at, cm, position_ids=position_ids_from_mask(at))
        outs.extend([lp.detach() for lp in lps])
    return outs


def train_rlhf(config, resume=False, stop_after=None, _bundle=None):
    import torch
    configure_runtime(config)
    steps = config["steps"]
    if stop_after is not None and not 1 <= stop_after <= steps:
        raise ValueError("stop_after must be within 1..steps")
    end_step = stop_after or steps
    P = int(config.get("prompts_per_rollout", 1))
    G = config["num_generations"]
    S = P * G
    if G < 2:
        raise ValueError("num_generations must be >= 2 for group relative advantages")
    kl_beta = float(config["kl_beta"])
    output = resolve_path(config["output"])
    ckpt = resolve_resume_dir(output, resume)
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = _bundle["tokenizer"] if _bundle else load_tokenizer(config)
    raw_prompts = _bundle["prompts"] if _bundle else load_rl_prompts(config)
    validate_rl_prompt_rows(raw_prompts)
    max_len = config["max_length"]
    rm_max_len = config.get("rm_max_length", 768)
    max_new_tokens = config["max_new_tokens"]
    eligible = []
    for p in raw_prompts:
        plen = len(tokenizer.apply_chat_template(p["messages"], tokenize=True, add_generation_prompt=True))
        if plen + max_new_tokens <= max_len and plen + max_new_tokens + 24 <= rm_max_len:
            eligible.append(p)
    if len(eligible) < P:
        raise ValueError(f"Only {len(eligible)} eligible prompts for prompts_per_rollout={P}")
    eligible_plen = {p["prompt_id"]: len(tokenizer.apply_chat_template(p["messages"], tokenize=True, add_generation_prompt=True))
                     for p in eligible}

    initial_adapter = str(resolve_path(config["initial_adapter"])) if config.get("initial_adapter") else None
    set_seed(config["seed"])
    if _bundle:
        rm = _bundle["rm_model"]
        rm_hash_file = None
        rm_dir_path = None
    else:
        rm_dir_path = resolve_path(config["rm_dir"])
        rm = load_reward_model(config, rm_dir_path, train=False)
        rm_hash_file = rm_weights_hash(rm_dir_path)
    rm.eval()
    for p in rm.parameters():
        p.requires_grad_(False)
    assert_rm_frozen(rm)
    rm_param_hash_start = hash_module_params(rm)

    if _bundle:
        policy = _bundle["load_checkpoint_model"](ckpt / "model") if resume else _bundle["model"]
        ref = _bundle["ref_model"]
    else:
        policy, _ = build_policy(config, str(ckpt / "model") if resume else initial_adapter, train=True)
        ref, _ = build_policy(config, initial_adapter, train=False)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    for model in (policy, ref):
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
    ref_param_hash_start = hash_module_params(ref)

    identity = {"method": "rlhf_online_rm_multi_prompt", "algorithm": "batched_rollout_P_x_G_group_advantage_frozen_RM_ref_KL",
                "prompts_sha256": digest(eligible), "eligible_prompt_count": len(eligible),
                "steps": steps, "lr": config["learning_rate"], "kl_beta": kl_beta, "num_generations": G,
                "prompts_per_rollout": P, "gradient_accumulation": config.get("update_micro_batch", 4),
                "clip_epsilon": float(config["clip_epsilon"]),
                "temperature": config["temperature"], "top_p": config["top_p"],
                "max_new_tokens": max_new_tokens, "max_length": max_len, "rm_max_length": rm_max_len,
                "initial_adapter": initial_adapter, "rm_param_sha256": rm_param_hash_start,
                "ref_param_sha256": ref_param_hash_start, "update_rule": "1 optimizer update per non-skipped rollout (on-policy)",
                "reward_formula": "rm_score - kl_beta * sum_token_k3_KL; advantage=(total-mean)/(std+eps) per prompt group"}

    device = next(iter(policy.parameters())).device
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer, scheduler = make_optimizer_scheduler(
        trainable, config["learning_rate"], steps, config.get("weight_decay", 0.0), config.get("final_lr_ratio", 0.3))
    policy_param_hash_start = hash_module_params(policy)

    start_step, rollout_index, prompt_cursor, constant_groups, skipped_rollouts, logs, rollouts = 0, 0, 0, 0, 0, [], []
    if resume:
        state = load_checkpoint_state(ckpt, identity)
        logs = restore_training_runtime(state, optimizer, scheduler, policy, state["step"])
        start_step = state["step"]
        rollout_index = state["extra"]["rollout_index"]
        prompt_cursor = state["extra"]["prompt_cursor"]
        constant_groups = state["extra"]["constant_groups"]
        skipped_rollouts = state["extra"].get("skipped_rollouts", 0)
        rollouts = state["extra"]["rollouts"]
        if start_step == steps and (output / "final.json").exists():
            return {"already_complete": True, "steps": start_step}

    import random
    order = list(range(len(eligible)))
    random.Random(config["seed"]).shuffle(order)
    if config["device"] == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    write_json(output / "run.json", {"identity": identity, "config": config, "environment": environment(),
                                    "rm_weights_file_sha256": rm_hash_file, "rm_param_sha256": rm_param_hash_start,
                                    "trainable_parameters": sum(p.numel() for p in trainable)})

    probe_prompt = eligible[0]["messages"]
    probe_ids = tokenizer.apply_chat_template(probe_prompt + [{"role": "assistant", "content": "A concise test reply."}],
                                              tokenize=True, add_generation_prompt=False, return_tensors="pt").to(device)
    with torch.no_grad():
        ref_probe_before = float(ref(input_ids=probe_ids, attention_mask=torch.ones_like(probe_ids)).logits.float().sum().item())

    max_rollouts = int(config.get("max_rollouts", steps * 20))
    min_std = float(config.get("min_reward_std", 1e-8))
    clip_eps = float(config["clip_epsilon"])
    update_micro = int(config.get("update_micro_batch", 4))
    logp_chunk = int(config.get("logp_chunk_seqs", 8))
    rm_chunk = int(config.get("rm_chunk_seqs", 16))
    first_ratio_dev = None
    save_steps = config.get("save_steps", 10)
    total_time = 0.0

    def rollout_batch(ridx, cursor):
        prompt_indices = [order[(cursor + i) % len(order)] for i in range(P)]
        prompt_rows = [eligible[i] for i in prompt_indices]
        plens = [eligible_plen[p["prompt_id"]] for p in prompt_rows]
        W = max(plens)
        px = [[pad_id] * (W - pl) + list(tokenizer.apply_chat_template(p["messages"], tokenize=True, add_generation_prompt=True))
              for p, pl in zip(prompt_rows, plens)]
        pa = [[0] * (W - pl) + [1] * pl for pl in plens]
        bx = torch.tensor([row for row in px for _ in range(G)], dtype=torch.long, device=device)
        ba = torch.tensor([row for row in pa for _ in range(G)], dtype=torch.long, device=device)

        set_seed(config["seed"] + ridx * 1009)
        policy.eval()
        policy.config.use_cache = True
        with torch.no_grad():
            out = policy.generate(input_ids=bx, attention_mask=ba, do_sample=True,
                                  temperature=config["temperature"], top_p=config["top_p"], top_k=config.get("top_k", 0),
                                  max_new_tokens=max_new_tokens, pad_token_id=pad_id,
                                  repetition_penalty=config.get("repetition_penalty", 1.0), use_cache=True)
        policy.config.use_cache = False
        gen_part = out[:, W:]
        cm = completion_mask_from_eos(gen_part, eos_id).to(device)
        full_attn = torch.cat([ba, cm.long()], dim=1)
        comp_full = torch.cat([torch.zeros_like(bx, dtype=torch.float32), cm], dim=1)

        with torch.no_grad():
            old_lps = _masked_logp_per_seq(policy, out, full_attn, comp_full, logp_chunk)
            ref_lps = _masked_logp_per_seq(ref, out, full_attn, comp_full, logp_chunk)
        kl_sums = torch.stack([kl_estimator_k3(o, r).sum() for o, r in zip(old_lps, ref_lps)]).to(device)
        kl_means = torch.stack([kl_estimator_k3(o, r).mean() if o.numel() else torch.tensor(0.0)
                                for o, r in zip(old_lps, ref_lps)]).to(device)

        texts, rm_lists, gen_toks = [], [], []
        prompt_msg_per_seq = []
        for j in range(S):
            p_row = prompt_rows[j // G]
            prompt_msg_per_seq.append(p_row)
            vlen = int(cm[j].sum().item())
            gen_toks.append(vlen)
            txt = tokenizer.decode(out[j, W:W + vlen].tolist(), skip_special_tokens=True).strip()
            texts.append(txt)
            rm_ids = tokenizer.apply_chat_template(
                p_row["messages"] + [{"role": "assistant", "content": txt}],
                tokenize=True, add_generation_prompt=False)
            if len(rm_ids) > rm_max_len:
                raise RuntimeError(f"RM scoring sequence exceeds rm_max_length ({len(rm_ids)} > {rm_max_len})")
            rm_lists.append(rm_ids)
        rm_scores_list = [0.0] * S
        with torch.no_grad():
            rm.eval()
            assert_rm_frozen(rm)
            for start in range(0, S, rm_chunk):
                sub = rm_lists[start:start + rm_chunk]
                x_rm, attn_rm = collate(sub, pad_id, device)
                sc = rm(input_ids=x_rm, attention_mask=attn_rm).detach().float().cpu().tolist()
                for k, val in enumerate(sc):
                    rm_scores_list[start + k] = float(val)
        rm_scores = torch.tensor(rm_scores_list, dtype=torch.float32, device=device)
        kl_sum = kl_sums
        kl_mean = kl_means
        t_reward = total_reward(rm_scores, kl_sum, kl_beta)
        if not torch.isfinite(rm_scores).all() or not torch.isfinite(t_reward).all() or not torch.isfinite(kl_sum).all():
            raise RuntimeError("Nonfinite RM reward, KL or total reward")

        t_r_mat = t_reward.view(P, G)
        adv_full = torch.zeros(S, dtype=torch.float32, device=device)
        const_flags = []
        valid_idx = []
        for g in range(P):
            adv_g, is_const = group_advantage(t_r_mat[g], min_std)
            const_flags.append(is_const)
            if not is_const:
                for k in range(G):
                    adv_full[g * G + k] = float(adv_g[k].item())
                valid_idx.extend(range(g * G, (g + 1) * G))
        n_const = sum(1 for f in const_flags if f)
        rm_std_list = [float(rm_mat_col.std(unbiased=False).item()) for rm_mat_col in rm_scores.view(P, G)]
        rm_constant_count = sum(1 for s in rm_std_list if s < min_std)
        return {
            "prompt_ids": [p["prompt_id"] for p in prompt_rows], "texts": texts, "gen_toks": gen_toks,
            "rm_scores": rm_scores, "kl_sum": kl_sum, "kl_mean": kl_mean, "t_reward": t_reward,
            "t_r_mat": t_r_mat, "adv_full": adv_full, "valid_idx": valid_idx, "n_const_groups": n_const,
            "rm_constant_groups": rm_constant_count, "mean_rep": repetition_ratio(texts, n=3),
            "out": out, "full_attn": full_attn, "comp_full": comp_full, "old_lps": old_lps,
        }

    opt_step = start_step
    while opt_step < end_step and rollout_index < max_rollouts:
        t0 = time.perf_counter()
        rinfo = rollout_batch(rollout_index, prompt_cursor)
        rollout_index += 1
        prompt_cursor = (prompt_cursor + P) % len(order)
        n_const_this = rinfo["n_const_groups"]
        constant_groups += n_const_this

        t_r_list = rinfo["t_reward"].cpu().tolist()
        rm_list = rinfo["rm_scores"].cpu().tolist()
        kl_sum_list = rinfo["kl_sum"].cpu().tolist()
        kl_mean_list = rinfo["kl_mean"].cpu().tolist()
        event = {"rollout": rollout_index, "prompt_ids": rinfo["prompt_ids"], "completions": rinfo["texts"],
                 "generated_tokens": rinfo["gen_toks"], "rm_scores": [round(v, 5) for v in rm_list],
                 "kl_sum": [round(v, 5) for v in kl_sum_list], "kl_mean": [round(v, 6) for v in kl_mean_list],
                 "total_rewards": [round(v, 5) for v in t_r_list],
                 "rm_reward_mean": sum(rm_list) / len(rm_list), "rm_reward_std": float(rinfo["rm_scores"].std(unbiased=False).item()),
                 "constant_groups": n_const_this, "rm_constant_groups": rinfo["rm_constant_groups"],
                 "skipped_rollout": n_const_this == P, "mean_repetition_3gram": rinfo["mean_rep"],
                 "mean_generated_tokens": sum(rinfo["gen_toks"]) / len(rinfo["gen_toks"])}

        if not rinfo["valid_idx"]:
            skipped_rollouts += 1
            event["optimizer_step"] = None
            event["policy_loss"] = None
            rollouts.append(event)
            write_jsonl(output / "rollouts.jsonl", rollouts)
            if rollout_index >= max_rollouts:
                break
            continue

        policy.train()
        optimizer.zero_grad(set_to_none=True)
        vidx = torch.tensor(rinfo["valid_idx"], dtype=torch.long, device=device)
        n_valid = len(rinfo["valid_idx"])
        loss_sum_tensor = torch.zeros((), device=device)
        max_dev_tensor = torch.zeros((), device=device)
        first_chunk = True
        old_lps = rinfo["old_lps"]
        for start in range(0, n_valid, update_micro):
            idx_list = rinfo["valid_idx"][start:start + update_micro]
            sub = torch.tensor(idx_list, dtype=torch.long, device=device)
            x_sub = rinfo["out"][sub]
            a_sub = rinfo["full_attn"][sub]
            c_sub = rinfo["comp_full"][sub]
            cur_lps = token_logps_per_seq(policy, x_sub, a_sub, c_sub,
                                         position_ids=position_ids_from_mask(a_sub))
            old_sub = [old_lps[j] for j in idx_list]
            adv_sub = [rinfo["adv_full"][j] for j in idx_list]
            loss = group_clipped_policy_loss(cur_lps, old_sub, adv_sub, clip_eps)
            weight = (sub.numel() / n_valid)
            (loss * weight).backward()
            loss_sum_tensor = loss_sum_tensor + loss.detach() * weight
            if first_chunk:
                max_dev_tensor = torch.stack([(c - o).abs().max() for c, o in zip(cur_lps, old_sub) if c.numel()]).max().detach()
                first_chunk = False
        if first_ratio_dev is None:
            first_ratio_dev = float(max_dev_tensor.item())
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        loss_val = float(loss_sum_tensor.item())
        norm_val = float(norm.item())
        if not math.isfinite(loss_val) or not math.isfinite(norm_val) or norm_val == 0:
            raise RuntimeError(f"Invalid RLHF loss or grad norm: loss={loss_val}, norm={norm_val}")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1
        dt = time.perf_counter() - t0
        total_time += dt
        event["optimizer_step"] = opt_step
        event["policy_loss"] = loss_val
        rollouts.append(event)

        entry = {"step": opt_step, "rollout_index": rollout_index, "prompt_cursor": prompt_cursor,
                 "policy_loss": loss_val, "rm_reward_mean": sum(rm_list) / len(rm_list),
                 "rm_reward_std": float(rinfo["rm_scores"].std(unbiased=False).item()),
                 "kl_sum_mean": sum(kl_sum_list) / len(kl_sum_list),
                 "kl_token_mean": sum(kl_mean_list) / len(kl_mean_list),
                 "total_reward_mean": sum(t_r_list) / len(t_r_list),
                 "mean_generated_tokens": event["mean_generated_tokens"], "mean_repetition_3gram": event["mean_repetition_3gram"],
                 "constant_groups_this_rollout": n_const_this, "cumulative_constant_groups": constant_groups,
                 "skipped_rollouts_so_far": skipped_rollouts, "valid_sequences": n_valid,
                 "gradient_norm": norm_val, "lr": optimizer.param_groups[0]["lr"], "seconds": dt,
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated() if config["device"] == "cuda" else None}
        logs.append(entry)
        write_jsonl(output / "training.jsonl", logs)
        write_jsonl(output / "rollouts.jsonl", rollouts)
        print(entry, flush=True)
        if opt_step % save_steps == 0 or opt_step == end_step or opt_step == steps:
            save_checkpoint(output, opt_step, policy, tokenizer, optimizer, scheduler, logs, identity,
                            extra_state={"rollout_index": rollout_index, "prompt_cursor": prompt_cursor,
                                         "constant_groups": constant_groups, "skipped_rollouts": skipped_rollouts,
                                         "rollouts": rollouts, "first_ratio_dev": first_ratio_dev})

    assert_rm_frozen(rm)
    rm_param_hash_end = hash_module_params(rm)
    ref_param_hash_end = hash_module_params(ref)
    if rm_param_hash_end != rm_param_hash_start or (rm_hash_file is not None and rm_weights_hash(rm_dir_path) != rm_hash_file):
        raise RuntimeError("Frozen reward model weights changed during RLHF")
    if ref_param_hash_end != ref_param_hash_start:
        raise RuntimeError("Frozen reference policy weights changed during RLHF")
    with torch.no_grad():
        ref_probe_after = float(ref(input_ids=probe_ids, attention_mask=torch.ones_like(probe_ids)).logits.float().sum().item())
    ref_logp_drift = abs(ref_probe_after - ref_probe_before)

    if opt_step < steps:
        write_json(output / "incomplete.json", {"optimizer_steps": opt_step, "target_steps": steps,
                                                "rollouts": rollout_index,
                                                "reason": "max_rollouts exhausted or --stop-after"})
        if stop_after is not None and opt_step == end_step:
            return {"stopped_after": opt_step, "last_log": logs[-1] if logs else None}
        raise RuntimeError(f"Only completed {opt_step}/{steps} RLHF optimizer steps after {rollout_index} rollouts")

    if (output / "incomplete.json").exists():
        (output / "incomplete.json").unlink()
    policy.save_pretrained(output / "final")
    tokenizer.save_pretrained(output / "final")
    policy_hash_changed = hash_module_params(policy) != policy_param_hash_start
    last10, first10 = logs[-10:], logs[:10]
    final_info = {"adapter_hash": artifact_hash(output / "final"), "optimizer_steps": opt_step,
                  "rollouts": rollout_index, "skipped_constant_groups": constant_groups,
                  "skipped_rollouts": skipped_rollouts, "identity": identity,
                  "rm_weights_file_sha256": rm_hash_file, "rm_param_sha256": rm_param_hash_start,
                  "rm_unchanged": True, "reference_unchanged": True,
                  "reference_logp_probe_drift": ref_logp_drift,
                  "first_update_max_logp_diff_cur_vs_old": first_ratio_dev,
                  "policy_params_updated": policy_hash_changed,
                  "first10_rm_reward_mean": sum(x["rm_reward_mean"] for x in first10) / len(first10),
                  "last10_rm_reward_mean": sum(x["rm_reward_mean"] for x in last10) / len(last10),
                  "last10_kl_sum_mean": sum(x["kl_sum_mean"] for x in last10) / len(last10),
                  "last10_gen_tokens_mean": sum(x["mean_generated_tokens"] for x in last10) / len(last10),
                  "peak_allocated_gib": (torch.cuda.max_memory_allocated() / (1024 ** 3)) if config["device"] == "cuda" else None,
                  "mean_seconds_per_step": sum(x["seconds"] for x in logs) / len(logs),
                  "total_train_wall_seconds": total_time}
    write_json(output / "final.json", final_info)
    return final_info
