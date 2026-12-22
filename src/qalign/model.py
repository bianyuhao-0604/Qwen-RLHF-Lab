import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib
import platform
from pathlib import Path
from .config import digest, resolve_path, sha256_file


def configure_runtime(config):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if config.get("deterministic", True):
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.use_deterministic_algorithms(False)


def environment():
    import torch
    import transformers
    import peft
    gpu = None
    driver = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    return {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "peft": peft.__version__,
            "cuda_runtime": torch.version.cuda, "gpu": gpu, "gpu_count": torch.cuda.device_count()}


def artifact_hash(path):
    path = Path(path)
    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix in {".json", ".safetensors", ".bin", ".txt", ".jinja"})
    if not files:
        raise ValueError(f"No model artifacts in {path}")
    return digest({p.name: sha256_file(p) for p in files})


def load_tokenizer(config):
    from transformers import AutoTokenizer
    model_path = str(resolve_path(config["model_path"]))
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if not tok.chat_template:
        raise ValueError("Tokenizer has no chat template")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def encode_completion(tokenizer, prompt_messages, completion_text, max_length):
    if not completion_text or not completion_text.strip():
        raise ValueError("Empty completion")
    prefix = tokenizer.apply_chat_template(prompt_messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        prompt_messages + [{"role": "assistant", "content": completion_text}],
        tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix:
        raise ValueError("Chat template does not preserve prompt prefix boundary")
    labels = [-100] * len(prefix) + full[len(prefix):]
    target_len = len(full) - len(prefix)
    if target_len <= 0:
        raise ValueError("Empty target tokens after chat template")
    if len(full) > max_length:
        raise ValueError(f"Sequence length {len(full)} exceeds max_length {max_length}; refusing target truncation")
    return full, labels


def build_policy(config, initial_adapter=None, train=True):
    import torch
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, PeftModel, get_peft_model
    model_path = str(resolve_path(config["model_path"]))
    dtype = getattr(torch, config.get("dtype", "bfloat16"))
    base = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, local_files_only=True, attn_implementation="sdpa")
    targets = config["target_modules"]
    names = {n.rsplit(".", 1)[-1] for n, _ in base.named_modules()}
    if not set(targets) <= names:
        raise ValueError(f"target_modules not in model: {targets} vs {sorted(names)}")
    device = config.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if initial_adapter:
        model = PeftModel.from_pretrained(base, str(resolve_path(initial_adapter)), is_trainable=train)
        adapter_hash = artifact_hash(resolve_path(initial_adapter))
    elif train:
        model = get_peft_model(base, LoraConfig(
            r=config["rank"], lora_alpha=config["alpha"], lora_dropout=config.get("lora_dropout", config.get("dropout", 0.0)),
            target_modules=targets, task_type="CAUSAL_LM"))
        adapter_hash = None
    else:
        model = base
        adapter_hash = None
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout) and config.get("disable_dropout"):
            mod.p = 0.0
    model = model.to(device)
    model.config.use_cache = not train
    if train:
        model.train()
    else:
        model.eval()
    identity = {"model_path": str(model_path),
                "model_manifest_sha256": sha256_file(resolve_path(config["model_manifest"]))
                if config.get("model_manifest") else None,
                "adapter_path": str(resolve_path(initial_adapter)) if initial_adapter else None,
                "adapter_hash": adapter_hash}
    return model, identity


def position_ids_from_mask(attention_mask):
    return (attention_mask.long().cumsum(-1) - 1).clamp(min=0)


def backbone_and_lm_head(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "model") and hasattr(base, "lm_head"):
        return base.model, base.lm_head
    return None, None


def token_logps_per_seq(model, input_ids, attention_mask, completion_mask, position_ids=None, chunk_tokens=256):
    """Per-sequence 1D log-prob tensors over non-zero completion_mask target positions.

    Uses backbone hidden states + chunked lm_head so full-vocab float32 logits are never
    materialized for the whole batch (vocab 151k makes naive .float() logits explode).
    `completion_mask` has 1 at target token sequence positions; hidden index j predicts token j+1.
    """
    import torch
    if position_ids is None:
        position_ids = position_ids_from_mask(attention_mask)
    backbone, lm_head = backbone_and_lm_head(model)
    if backbone is not None:
        hidden = backbone(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                          use_cache=False).last_hidden_state
        lweight = lm_head
        forward_lm = lambda h: lm_head(h)
    else:
        out = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
        hidden = out.logits
        forward_lm = None
    batch_lps = []
    bsz, seq_len = input_ids.shape
    for b in range(bsz):
        tmask = completion_mask[b, 1:].bool()
        cols = torch.nonzero(tmask, as_tuple=False).squeeze(-1)
        if cols.numel() == 0:
            batch_lps.append(hidden.new_zeros((0,)).float())
            continue
        targets = input_ids[b, cols + 1]
        if forward_lm is not None:
            h_sel = hidden[b, cols]
            parts = []
            for s in range(0, h_sel.size(0), chunk_tokens):
                lg = forward_lm(h_sel[s:s + chunk_tokens]).float()
                lp_c = torch.log_softmax(lg, dim=-1).gather(-1, targets[s:s + chunk_tokens, None]).squeeze(-1)
                parts.append(lp_c)
            batch_lps.append(torch.cat(parts))
        else:
            lg = hidden[b, :, :][cols].float()
            batch_lps.append(torch.log_softmax(lg, dim=-1).gather(-1, targets[:, None]).squeeze(-1))
    return batch_lps


def sequence_logp_sum(model, tokenizer, prompt_messages, completion_text, max_length, device):
    import torch
    ids, labels = encode_completion(tokenizer, prompt_messages, completion_text, max_length)
    x = torch.tensor([ids], device=device)
    lab = torch.tensor([labels], device=device)
    out = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
    logits = out.logits[:, :-1, :].float()
    targets = lab[:, 1:]
    mask = (targets != -100)
    token_lp = torch.log_softmax(logits, dim=-1).gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (token_lp * mask).sum(), int(mask.sum())


def set_seed(seed):
    import random
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    import random
    import torch
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng_state(state):
    import random
    import torch
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
