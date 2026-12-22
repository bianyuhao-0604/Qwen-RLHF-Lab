import time
from pathlib import Path
from safetensors.torch import save_file, load_file
from ..config import digest, resolve_path, sha256_file, read_jsonl, write_json, write_jsonl
from ..data.prepare import load_frozen_prompts
from ..model import encode_completion, load_tokenizer, environment, set_seed, configure_runtime, position_ids_from_mask
from .common import (resolve_resume_dir, make_optimizer_scheduler, save_checkpoint, load_checkpoint_state,
                     restore_training_runtime, length_bucketed_batches, collate, resolve_batch_plan)


def pairwise_loss(r_c, r_r):
    import torch.nn.functional as F
    return (-F.logsigmoid(r_c - r_r)).mean()


def pairwise_accuracy(r_c, r_r, tie_tolerance=0.0):
    tie_tolerance = float(tie_tolerance)
    diff = (r_c - r_r).float()
    ties_mask = diff.abs() <= tie_tolerance
    wins = int((diff > tie_tolerance).sum().item())
    n = int(diff.numel())
    ties = int(ties_mask.sum().item())
    losses = n - wins - ties
    return {"n": n, "wins": wins, "losses": losses, "ties": ties,
            "accuracy": wins / n if n else 0.0,
            "non_tie_accuracy": wins / (wins + losses) if (wins + losses) else None,
            "mean_margin": float(diff.mean().item()) if n else 0.0,
            "tie_tolerance": tie_tolerance}


class ScalarRewardModel:
    def __init__(self, backbone, hidden_size, device="cpu"):
        import torch.nn as nn
        self.backbone = backbone
        self.head = nn.Linear(hidden_size, 1, bias=False)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        self.head.float()
        self.head.to(device)
        self.backbone.to(device)

    @property
    def device(self):
        return next(self.head.parameters()).device

    def parameters(self):
        return list(self.backbone.parameters()) + list(self.head.parameters())

    def named_parameters(self):
        return [(f"backbone.{k}", v) for k, v in self.backbone.named_parameters()] + [("head.weight", self.head.weight)]

    def train(self):
        self.backbone.train()
        self.head.train()

    def eval(self):
        self.backbone.eval()
        self.head.eval()

    @property
    def training(self):
        return self.head.training

    def to(self, device):
        self.backbone.to(device)
        self.head.to(device)
        return self

    def __call__(self, input_ids, attention_mask):
        pos = position_ids_from_mask(attention_mask)
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, position_ids=pos, use_cache=False)
        hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        last_idx = attention_mask.long().sum(1).clamp(min=1) - 1
        pooled = hs[list(range(hs.size(0))), last_idx]
        return self.head(pooled.float()).squeeze(-1)

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(path)
        save_file({"weight": self.head.weight.detach().to("cpu").contiguous()}, str(path / "rm_head.safetensors"))
        write_json(path / "rm_model.json", {"type": "ScalarRewardModel", "hidden_size": self.head.in_features,
                                           "head_dtype": "float32", "pooling": "last_non_pad_token_right_padded",
                                           "head_file": "rm_head.safetensors"})


def create_reward_model(config, _base_model=None):
    import torch
    from transformers import AutoModel
    from peft import LoraConfig, get_peft_model
    device = config.get("device", "cpu")
    if _base_model is not None:
        base = _base_model
    else:
        dtype = getattr(torch, config.get("dtype", "bfloat16"))
        base = AutoModel.from_pretrained(str(resolve_path(config["model_path"])), torch_dtype=dtype,
                                         local_files_only=True, attn_implementation="sdpa")
    backbone = get_peft_model(base, LoraConfig(
        r=config["rank"], lora_alpha=config["alpha"], lora_dropout=config.get("lora_dropout", 0.0),
        target_modules=config["target_modules"], task_type=None))
    for m in backbone.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    return ScalarRewardModel(backbone, base.config.hidden_size, device)


def load_reward_model(config, rm_dir, train=False, _base_model=None):
    import torch
    from transformers import AutoModel
    from peft import PeftModel
    device = config.get("device", "cpu")
    if _base_model is not None:
        base = _base_model
    else:
        dtype = getattr(torch, config.get("dtype", "bfloat16"))
        base = AutoModel.from_pretrained(str(resolve_path(config["model_path"])), torch_dtype=dtype,
                                         local_files_only=True, attn_implementation="sdpa")
    backbone = PeftModel.from_pretrained(base, str(rm_dir), is_trainable=train).to(device)
    rm = ScalarRewardModel(backbone, base.config.hidden_size, device)
    saved_head = load_file(str(Path(rm_dir) / "rm_head.safetensors"))["weight"]
    with torch.no_grad():
        rm.head.weight.copy_(saved_head.to(device=device, dtype=torch.float32))
    rm.head.float()
    if train:
        rm.train()
        for name, p in rm.named_parameters():
            p.requires_grad_(name == "head.weight" or "lora_" in name)
    else:
        rm.eval()
        for p in rm.parameters():
            p.requires_grad_(False)
    return rm


def rm_weights_hash(rm_dir):
    rm_dir = Path(rm_dir)
    return digest({name: sha256_file(rm_dir / name) for name in ("adapter_model.safetensors", "rm_head.safetensors")})


def hash_module_params(module):
    import hashlib
    import torch
    h = hashlib.sha256()
    for name, p in sorted(module.named_parameters(), key=lambda kv: kv[0]):
        t = p.detach().to(dtype=torch.float32).cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def load_pref_rows(config, split, limit=None):
    from ..schemas import assert_preference_permission
    prefs = read_jsonl(resolve_path(config["data_dir"]) / f"preferences-{split}.jsonl")
    allowed = {r["prompt_id"]: r for r in load_frozen_prompts(config, split)}
    out = []
    for p in prefs:
        assert_preference_permission(p, split)
        if p["prompt_id"] not in allowed or p["messages"] != allowed[p["prompt_id"]]["messages"]:
            raise ValueError("Preference prompt not in frozen split")
        out.append(p)
        if limit and len(out) >= limit:
            break
    if not out:
        raise ValueError(f"No RM pairs for {split}")
    return out


def encode_rm_pairs(tokenizer, rows, max_length):
    out = []
    for p in rows:
        ids_c, _ = encode_completion(tokenizer, p["messages"], p["chosen_text"], max_length)
        ids_r, _ = encode_completion(tokenizer, p["messages"], p["rejected_text"], max_length)
        out.append((ids_c, ids_r, max(len(ids_c), len(ids_r))))
    return out


def score_encoded_pairs(rm, encoded_pairs, pad_id, device, chunk_pairs=8):
    import torch
    scores_c, scores_r = [], []
    rm.eval()
    with torch.no_grad():
        for i in range(0, len(encoded_pairs), chunk_pairs):
            chunk = encoded_pairs[i:i + chunk_pairs]
            flat = []
            for item in chunk:
                flat.extend([item[0], item[1]])
            x, attn = collate(flat, pad_id, device)
            sc = rm(input_ids=x, attention_mask=attn).detach().float()
            scores_c.append(sc[0::2].cpu())
            scores_r.append(sc[1::2].cpu())
    return torch.cat(scores_c), torch.cat(scores_r)


def train_rm(config, resume=False, stop_after=None, _bundle=None):
    import torch
    import gc
    configure_runtime(config)
    steps = config["steps"]
    if stop_after is not None and not 1 <= stop_after <= steps:
        raise ValueError("stop_after must be within 1..steps")
    rm_max_len = config.get("rm_max_length", config["max_length"])
    output = resolve_path(config["output"])
    ckpt = resolve_resume_dir(output, resume)
    output.mkdir(parents=True, exist_ok=True)

    rows_train = load_pref_rows(config, "train", config.get("max_train_samples"))
    rows_val = load_pref_rows(config, "val", config.get("max_val_samples"))
    tokenizer = _bundle["tokenizer"] if _bundle else load_tokenizer(config)
    enc_train = encode_rm_pairs(tokenizer, rows_train, rm_max_len)
    enc_val = encode_rm_pairs(tokenizer, rows_val, rm_max_len)
    default_mp = config.get("micro_batch_pairs", 2)
    default_acc = config.get("gradient_accumulation", 1)

    def probe_rm(m):
        with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):
            torch.manual_seed(23456)
            prm = create_reward_model(config)
            longest = sorted(range(len(enc_train)), key=lambda i: -enc_train[i][2])[:m]
            for _ in range(1):
                flat = []
                for i in longest:
                    flat.extend([enc_train[i][0], enc_train[i][1]])
                x, attn = collate(flat, tokenizer.pad_token_id, config["device"])
                torch.cuda.reset_peak_memory_stats()
                sc = prm(input_ids=x, attention_mask=attn)
                loss = pairwise_loss(sc[0::2], sc[1::2])
                loss.backward()
                peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
                prm.backbone.zero_grad(set_to_none=True)
                prm.head.weight.grad = None
            del prm
            gc.collect()
            torch.cuda.empty_cache()
        return peak

    rm_cfg = dict(config)
    rm_cfg.setdefault("probe_seq_per_unit", 2)
    micro_pairs, acc, plan = resolve_batch_plan(
        rm_cfg, output, resume, _bundle, [e[2] for e in enc_train], default_mp, default_acc, probe_rm)
    identity = {"method": "reward_model", "train_data_sha256": digest(rows_train), "val_data_sha256": digest(rows_val),
                "steps": steps, "lr": config["learning_rate"], "acc": acc, "micro_pairs": micro_pairs,
                "max_length": rm_max_len, "rank": config["rank"], "alpha": config["alpha"],
                "loss": "pairwise_Bradley_Terry_-log_sigmoid(r_c-r_r)"}

    set_seed(config["seed"])
    if _bundle:
        rm = load_reward_model(config, ckpt / "model", train=True, _base_model=_bundle["fresh_base"]()) if resume else _bundle["fresh_rm"]()
    elif resume:
        rm = load_reward_model(config, ckpt / "model", train=True)
    else:
        rm = create_reward_model(config)
    device = rm.device
    pad_id = tokenizer.pad_token_id

    trainable = [p for p in rm.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable RM parameters")
    optimizer, scheduler = make_optimizer_scheduler(
        trainable, config["learning_rate"], steps, config.get("weight_decay", 0.0), config.get("final_lr_ratio", 0.1))
    start_step, logs, best_val_acc = 0, [], -1.0
    if resume:
        state = load_checkpoint_state(ckpt, identity)
        logs = restore_training_runtime(state, optimizer, scheduler, rm, state["step"])
        start_step = state["step"]
        best_val_acc = state["extra"].get("best_val_acc", -1.0)
        if start_step == steps and (output / "final.json").exists():
            return {"already_complete": True, "steps": start_step}

    batches = length_bucketed_batches([e[2] for e in enc_train], micro_pairs, steps * acc, config["seed"])
    if config["device"] == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    write_json(output / "run.json", {"identity": identity, "config": config, "environment": environment(),
                                    "train_pairs": len(rows_train), "val_pairs": len(rows_val),
                                    "batch_plan": plan,
                                    "trainable_parameters": sum(p.numel() for p in trainable)})

    tie_tol = float(config.get("tie_tolerance", 0.0))
    eval_steps = config.get("eval_steps", 50)
    save_steps = config.get("save_steps", 50)
    end_step = stop_after or steps

    eval_chunk = int(config.get("eval_chunk_pairs") or micro_pairs)
    if config["device"] == "cuda":
        torch.cuda.empty_cache()

    def run_val():
        rc, rr = score_encoded_pairs(rm, enc_val, pad_id, device, chunk_pairs=eval_chunk)
        st = pairwise_accuracy(rc, rr, tie_tol)
        with torch.no_grad():
            vl = float(pairwise_loss(rc, rr).item())
        st.update({"val_loss": vl, "r_chosen_mean": float(rc.mean()), "r_rejected_mean": float(rr.mean()),
                   "r_chosen_std": float(rc.std(unbiased=False)), "r_rejected_std": float(rr.std(unbiased=False))})
        return st

    total_time = 0.0
    for step in range(start_step + 1, end_step + 1):
        t0 = time.perf_counter()
        rm.train()
        optimizer.zero_grad(set_to_none=True)
        loss_tensors = []
        for micro_batch in batches[(step - 1) * acc:step * acc]:
            flat = []
            for i in micro_batch:
                c, r, _ = enc_train[i]
                flat.extend([c, r])
            x, attn = collate(flat, pad_id, device)
            sc = rm(input_ids=x, attention_mask=attn)
            loss = pairwise_loss(sc[0::2], sc[1::2])
            (loss / acc).backward()
            loss_tensors.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        loss_mean = float(torch.stack(loss_tensors).mean().item())
        norm_val = float(norm.item())
        if not torch.isfinite(torch.tensor(loss_mean)) or norm_val == 0 or not (norm_val < float("inf")):
            raise RuntimeError("Nonfinite RM loss or zero gradient")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        entry = {"step": step, "loss": loss_mean, "gradient_norm": norm_val,
                 "lr": optimizer.param_groups[0]["lr"], "seconds": 0.0,
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated() if config["device"] == "cuda" else None}
        if step % eval_steps == 0 or step == steps or step == end_step:
            st = run_val()
            entry.update({"val_pairwise_accuracy": st["accuracy"], "val_non_tie_accuracy": st["non_tie_accuracy"],
                          "val_loss": st["val_loss"], "val_pairs_n": st["n"], "val_mean_margin": st["mean_margin"]})
            if st["accuracy"] > best_val_acc:
                best_val_acc = st["accuracy"]
                rm.save_pretrained(output / "best")
                tokenizer.save_pretrained(output / "best")
                write_json(output / "best.json", {"val_pairwise_accuracy": st["accuracy"], "step": step, **st})
        entry["seconds"] = time.perf_counter() - t0
        total_time += entry["seconds"]
        logs.append(entry)
        write_jsonl(output / "training.jsonl", logs)
        print(entry, flush=True)
        if step % save_steps == 0 or step == steps or step == end_step:
            save_checkpoint(output, step, rm, tokenizer, optimizer, scheduler, logs, identity,
                            extra_state={"best_val_acc": best_val_acc})

    if end_step < steps:
        write_json(output / "incomplete.json", {"optimizer_steps": end_step, "target_steps": steps,
                                                "reason": f"Stopped after {end_step} (--stop-after)"})
        return {"stopped_after": end_step, "last_log": logs[-1]}

    if (output / "incomplete.json").exists():
        (output / "incomplete.json").unlink()
    rm.save_pretrained(output / "final")
    tokenizer.save_pretrained(output / "final")
    rc, rr = score_encoded_pairs(rm, enc_val, pad_id, device, chunk_pairs=eval_chunk)
    final_val = pairwise_accuracy(rc, rr, tie_tol)
    final_val["r_chosen_mean"] = float(rc.mean())
    final_val["r_rejected_mean"] = float(rr.mean())
    final_val["r_chosen_std"] = float(rc.std(unbiased=False))
    final_val["r_rejected_std"] = float(rr.std(unbiased=False))
    best_info = {}
    import json
    if (output / "best.json").exists():
        best_info = json.loads((output / "best.json").read_text(encoding="utf-8"))
    final_info = {"adapter_hash": artifact_hash_dir(output / "final"), "rm_weights_sha256": rm_weights_hash(output / "final"),
                  "optimizer_steps": steps, "identity": identity, "val_pairwise": final_val,
                  "val_pairs": len(rows_val), "tie_rule": f"abs(r_c - r_r) <= {tie_tol} counted as tie; primary accuracy = wins/n",
                  "first_loss": logs[0]["loss"], "last_loss": logs[-1]["loss"],
                  "best_step": best_info.get("step"), "best_val_pairwise_accuracy": best_info.get("val_pairwise_accuracy"),
                  "best_rm_weights_sha256": rm_weights_hash(output / "best") if (output / "best").exists() else None,
                  "peak_allocated_gib": (torch.cuda.max_memory_allocated() / (1024 ** 3)) if config["device"] == "cuda" else None,
                  "mean_seconds_per_step": sum(x["seconds"] for x in logs) / len(logs),
                  "total_train_wall_seconds": total_time,
                  "effective_batch_pairs": micro_pairs * acc}
    write_json(output / "final.json", final_info)
    rm_manifest = resolve_path(config.get("rm_manifest", "manifests/rm-manifest.json"))
    write_json(rm_manifest, {"frozen": True, "final_rm_dir": str((output / "final").resolve()),
                             "best_rm_dir": str((output / "best").resolve()) if (output / "best").exists() else None,
                             "best_val_pairwise_accuracy": best_info.get("val_pairwise_accuracy"),
                             "final_val_pairwise_accuracy": final_val["accuracy"], "val_pairs_n": final_val["n"],
                             "rm_weights_sha256_final": final_info["rm_weights_sha256"],
                             "training_data_sha256": identity["train_data_sha256"],
                             "source": "Anthropic/hh-rlhf helpful-base (human preferences, MIT)"})
    return final_info


def artifact_hash_dir(path):
    from ..model import artifact_hash
    return artifact_hash(path)
