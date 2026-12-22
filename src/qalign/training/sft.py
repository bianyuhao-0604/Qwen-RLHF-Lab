import math
import time
from ..config import digest, resolve_path, write_json, write_jsonl
from ..data.export import load_training_rows
from ..model import build_policy, load_tokenizer, environment, artifact_hash, set_seed, configure_runtime
from .common import (resolve_resume_dir, make_optimizer_scheduler, save_checkpoint, load_checkpoint_state,
                     restore_training_runtime, length_bucketed_batches, encode_prompt_completion_rows, sft_loss,
                     resolve_batch_plan)


def train_sft(config, resume=False, stop_after=None, _bundle=None):
    import torch
    import gc
    configure_runtime(config)
    steps = config["steps"]
    if stop_after is not None and not 1 <= stop_after <= steps:
        raise ValueError("stop_after must be within 1..steps")
    output = resolve_path(config["output"])
    ckpt = resolve_resume_dir(output, resume)
    output.mkdir(parents=True, exist_ok=True)

    rows_train = load_training_rows(config, "sft", "train", config.get("max_train_samples"))
    rows_val = load_training_rows(config, "sft", "val", config.get("max_val_samples"))
    tokenizer = _bundle["tokenizer"] if _bundle else load_tokenizer(config)
    enc_train = encode_prompt_completion_rows(tokenizer, rows_train, "sft", config["max_length"])
    enc_val = encode_prompt_completion_rows(tokenizer, rows_val, "sft", config["max_length"])

    def probe_sft(m):
        with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):
            torch.manual_seed(12345)
            pm, _ = build_policy(config, config.get("initial_adapter"), train=True)
            longest = sorted(range(len(enc_train)), key=lambda i: -enc_train[i]["length"])[:m]
            for _ in range(1):
                items = [enc_train[i] for i in longest]
                torch.cuda.reset_peak_memory_stats()
                loss, _ = sft_loss(pm, [it["ids"] for it in items], [it["labels"] for it in items],
                                   tokenizer.pad_token_id, config["device"])
                loss.backward()
                peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
                pm.zero_grad(set_to_none=True)
            del pm
            gc.collect()
            torch.cuda.empty_cache()
        return peak

    micro, acc, plan = resolve_batch_plan(config, output, resume, _bundle,
                                          [e["length"] for e in enc_train],
                                          config.get("micro_batch_size", 1), config.get("gradient_accumulation", 1),
                                          probe_sft)
    identity = {"method": "sft", "train_data_sha256": digest(rows_train), "val_data_sha256": digest(rows_val),
                "steps": steps, "lr": config["learning_rate"], "acc": acc, "micro": micro,
                "max_length": config["max_length"], "rank": config["rank"], "alpha": config["alpha"],
                "initial_adapter": str(resolve_path(config["initial_adapter"])) if config.get("initial_adapter") else None}

    set_seed(config["seed"])
    if _bundle:
        model = _bundle["load_checkpoint_model"](ckpt / "model") if resume else _bundle["model"]
    elif resume:
        model, _ = build_policy(config, str(ckpt / "model"), train=True)
    else:
        model, _ = build_policy(config, config.get("initial_adapter"), train=True)
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters")
    optimizer, scheduler = make_optimizer_scheduler(
        trainable, config["learning_rate"], steps, config.get("weight_decay", 0.0), config.get("final_lr_ratio", 0.1))
    start_step, logs = 0, []
    if resume:
        state = load_checkpoint_state(ckpt, identity)
        logs = restore_training_runtime(state, optimizer, scheduler, model, state["step"])
        start_step = state["step"]
        if start_step == steps and (output / "final.json").exists():
            return {"already_complete": True, "steps": start_step, "last_log": logs[-1] if logs else None}

    batches = length_bucketed_batches([e["length"] for e in enc_train], micro, steps * acc, config["seed"])
    if config["device"] == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    write_json(output / "run.json", {"identity": identity, "config": config, "environment": environment(),
                                    "train_samples": len(rows_train), "val_samples": len(rows_val),
                                    "batch_plan": plan,
                                    "trainable_parameters": sum(p.numel() for p in trainable),
                                    "run_id": config.get("run_id") or output.name})

    eval_steps = config.get("eval_steps", 10)
    save_steps = config.get("save_steps", 25)
    end_step = stop_after or steps
    total_time = 0.0
    for step in range(start_step + 1, end_step + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_tensors = []
        for micro_idx in batches[(step - 1) * acc:step * acc]:
            items = [enc_train[i] for i in micro_idx]
            loss, _ = sft_loss(model, [it["ids"] for it in items], [it["labels"] for it in items], pad_id, device)
            (loss / acc).backward()
            loss_tensors.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        loss_mean = torch.stack(loss_tensors).mean().item()
        grad_norm_val = float(norm.item())
        if not math.isfinite(loss_mean) or grad_norm_val == 0 or not math.isfinite(grad_norm_val):
            raise RuntimeError("Nonfinite loss or zero gradient in SFT")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        val_loss = None
        if step % eval_steps == 0 or step == steps or step == end_step:
            model.eval()
            vloss_tensors = []
            with torch.no_grad():
                for i in range(0, len(enc_val), max(1, micro)):
                    chunk = enc_val[i:i + max(1, micro)]
                    vl, _ = sft_loss(model, [it["ids"] for it in chunk], [it["labels"] for it in chunk], pad_id, device)
                    vloss_tensors.append(vl.detach())
            val_loss = float(torch.stack(vloss_tensors).mean().item()) if vloss_tensors else None
            model.train()
        dt = time.perf_counter() - t0
        total_time += dt
        entry = {"step": step, "loss": loss_mean, "validation_loss": val_loss,
                 "gradient_norm": grad_norm_val, "lr": optimizer.param_groups[0]["lr"],
                 "seconds": dt, "peak_allocated_bytes": torch.cuda.max_memory_allocated() if config["device"] == "cuda" else None}
        logs.append(entry)
        write_jsonl(output / "training.jsonl", logs)
        write_json(output / "trainer_state.json", {"step": step, "optimizer_steps": step, "logs": logs[-50:]})
        print(entry, flush=True)
        if step % save_steps == 0 or step == steps or step == end_step:
            save_checkpoint(output, step, model, tokenizer, optimizer, scheduler, logs, identity)

    if end_step < steps:
        write_json(output / "incomplete.json", {"optimizer_steps": end_step, "target_steps": steps,
                                                "reason": f"Stopped after {end_step} as requested by --stop-after"})
        return {"stopped_after": end_step, "last_log": logs[-1]}

    if (output / "incomplete.json").exists():
        (output / "incomplete.json").unlink()
    model.save_pretrained(output / "final")
    tokenizer.save_pretrained(output / "final")
    val_logs = [x["validation_loss"] for x in logs if x.get("validation_loss") is not None]
    final_info = {"adapter_hash": artifact_hash(output / "final"), "optimizer_steps": steps, "identity": identity,
                  "first_loss": logs[0]["loss"], "last_loss": logs[-1]["loss"],
                  "first_validation_loss": val_logs[0] if val_logs else None,
                  "last_validation_loss": val_logs[-1] if val_logs else None,
                  "peak_allocated_gib": (torch.cuda.max_memory_allocated() / (1024 ** 3)) if config["device"] == "cuda" else None,
                  "mean_seconds_per_step": sum(x["seconds"] for x in logs) / len(logs),
                  "total_train_wall_seconds": total_time,
                  "effective_batch": micro * acc}
    write_json(output / "final.json", final_info)
    return final_info
