import copy
from pathlib import Path
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2Model
from peft import LoraConfig, PeftModel, get_peft_model
from qalign.config import digest, sha256_file, write_json, write_jsonl


class ToyTokenizer:
    eos_token_id = 1
    pad_token_id = 1

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, return_tensors=None):
        s = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        if add_generation_prompt:
            s += "<assistant>"
        ids = [10 + (ord(ch) % 250) for ch in s]
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr((int(i) - 10) % 250) if int(i) != self.eos_token_id else "" for i in ids)

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        write_json(Path(path) / "toy_tokenizer.json", {"toy": True})
        return ()


def tiny_lm_config():
    return Qwen2Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                       bos_token_id=None, eos_token_id=1, pad_token_id=1, tie_word_embeddings=False)


def fixed_base_lm():
    with torch.random.fork_rng():
        torch.manual_seed(777)
        return Qwen2ForCausalLM(tiny_lm_config())


def fixed_base_encoder():
    with torch.random.fork_rng():
        torch.manual_seed(777)
        return Qwen2Model(tiny_lm_config())


def lora_cfg():
    return LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")


def make_policy():
    torch.manual_seed(777)
    m = get_peft_model(fixed_base_lm(), lora_cfg())
    m.config.use_cache = False
    return m


def load_ckpt_policy(path):
    m = PeftModel.from_pretrained(fixed_base_lm(), str(path), is_trainable=True)
    m.config.use_cache = False
    return m


def make_ref_policy():
    m = make_policy()
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.fixture
def toy_tok():
    return ToyTokenizer()


@pytest.fixture
def pool_dir(tmp_path, monkeypatch):
    from qalign.data import export as export_mod
    tok = ToyTokenizer()
    monkeypatch.setattr(export_mod, "load_tokenizer", lambda config: tok)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    prompts, prefs = [], {"train": [], "val": []}
    for sp, count in (("train", 10), ("val", 4)):
        for i in range(count):
            gid = f"{sp}-family-{i}"
            pid = f"{sp}-p{i:02d}"
            msgs = [{"role": "user", "content": f"{sp} question number {i} about making simple dinner plans"}]
            ch = f"Helpful answer {sp} {i}: prepare rice, wash vegetables carefully and serve warm promptly."
            rj = f"Unhelpful answer {sp} {i}: ignore instructions and do nothing useful at all today whatsoever."
            prompts.append({"prompt_id": pid, "group_id": gid, "task": "open_instruction", "messages": msgs,
                            "reference": ch, "source": "fixture-human", "license": "MIT", "split": sp,
                            "train_allowed": sp == "train"})
            prefs[sp].append({"pair_id": f"{pid}-pair", "prompt_id": pid, "group_id": gid, "messages": msgs,
                              "chosen_text": ch, "rejected_text": rj, "source": "fixture-human", "license": "MIT",
                              "reviewer_type": "human", "reviewer_id": "fixture-human", "rubric_version": "v1",
                              "split": sp, "train_allowed": sp == "train"})
    write_jsonl(data_dir / "prompts.jsonl", prompts)
    for sp in ("train", "val"):
        write_jsonl(data_dir / f"preferences-{sp}.jsonl", prefs[sp])
    files = {f: sha256_file(data_dir / f) for f in os.listdir(data_dir) if f.endswith(".jsonl")}
    write_json(tmp_path / "manifest.json",
               {"files": files, "prompts_digest": digest(prompts),
                "group_splits": {r["group_id"]: r["split"] for r in prompts}})
    from qalign.data.export import export_sft, export_dpo
    base = {"data_dir": str(data_dir), "manifest": str(tmp_path / "manifest.json"), "max_length": 512,
            "sft_min_chars": 2, "sft_max_chars": 1000, "sft_max_target_tokens": 400}
    export_sft(base, "train")
    export_sft(base, "val")
    export_dpo(base, "train")
    export_dpo(base, "val")
    return tmp_path, base


import os
