from pathlib import Path
import pytest
import torch
from peft import get_peft_model
from qalign.config import read_jsonl
from qalign.training.common import resolve_resume_dir
from qalign.training.rm import (ScalarRewardModel, pairwise_loss, pairwise_accuracy, create_reward_model,
                                load_reward_model, train_rm, rm_weights_hash, hash_module_params)
from qalign.training.sft import train_sft
from qalign.training.dpo import train_dpo
from qalign.training.rlhf import (train_rlhf, kl_estimator_k3, total_reward, group_advantage,
                                  completion_mask_from_eos, repetition_ratio, assert_rm_frozen)
from conftest import ToyTokenizer, fixed_base_lm, fixed_base_encoder, lora_cfg, make_policy, make_ref_policy, load_ckpt_policy
from peft import LoraConfig


def test_rm_pairwise_loss_and_accuracy():
    r_c = torch.tensor([3.0, 1.0, 0.5, 2.0])
    r_r = torch.tensor([1.0, 2.0, 0.5, -1.0])
    loss = pairwise_loss(r_c, r_r)
    assert torch.isfinite(loss) and loss > 0
    st = pairwise_accuracy(r_c, r_r, tie_tolerance=0.0)
    assert st["n"] == 4 and st["wins"] == 2 and st["ties"] == 1 and st["losses"] == 1
    assert st["accuracy"] == 0.5 and st["non_tie_accuracy"] == pytest.approx(2 / 3)


def _rm_config(tmp_path, steps=4):
    return {"device": "cpu", "dtype": "float32", "rank": 4, "alpha": 8, "lora_dropout": 0.0,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"], "seed": 42,
            "max_length": 512, "rm_max_length": 512, "steps": steps, "learning_rate": 0.003,
            "gradient_accumulation": 1, "micro_batch_pairs": 2, "eval_steps": 2, "save_steps": 1,
            "tie_tolerance": 0.0, "rm_manifest": str(tmp_path / "rm-manifest.json")}


def test_rm_save_reload_and_resume(pool_dir):
    root, base = pool_dir
    tok = ToyTokenizer()
    tmp_path = root

    def fresh_rm():
        return create_reward_model(_rm_config(tmp_path), _base_model=fixed_base_encoder())

    cfg_a = {**base, **_rm_config(tmp_path, steps=4), "output": str(tmp_path / "rm-a"),
             "max_train_samples": 8, "max_val_samples": 4, "rm_manifest": str(tmp_path / "m-a.json")}
    bundle = {"tokenizer": tok, "fresh_rm": fresh_rm, "fresh_base": fixed_base_encoder}
    train_rm(cfg_a, resume=False, _bundle=bundle)
    ck_a = read_jsonl(Path(cfg_a["output"]) / "training.jsonl")

    cfg_b = {**cfg_a, "output": str(tmp_path / "rm-b"), "rm_manifest": str(tmp_path / "m-b.json")}
    train_rm(cfg_b, resume=False, stop_after=2, _bundle=bundle)
    train_rm(cfg_b, resume=True, _bundle=bundle)
    ck_b = read_jsonl(Path(cfg_b["output"]) / "training.jsonl")
    assert len(ck_b) == 4 and len(ck_a) == 4
    for s in (2, 3):
        assert ck_b[s]["loss"] == pytest.approx(ck_a[s]["loss"], abs=1e-5)

    final_dir = Path(cfg_a["output"]) / "final"
    rm1 = load_reward_model(_rm_config(tmp_path), final_dir, train=False, _base_model=fixed_base_encoder())
    rm2 = load_reward_model(_rm_config(tmp_path), final_dir, train=False, _base_model=fixed_base_encoder())
    enc_x = tok.apply_chat_template([{"role": "user", "content": "ping"}], tokenize=True, add_generation_prompt=False)
    x = torch.tensor([enc_x + [2, 3]], dtype=torch.long)
    with torch.no_grad():
        s1 = rm1(input_ids=x, attention_mask=torch.ones_like(x))
        s2 = rm2(input_ids=x, attention_mask=torch.ones_like(x))
    assert float((s1 - s2).abs().max()) < 1e-6
    assert rm_weights_hash(final_dir) == rm_weights_hash(final_dir)


def test_sft_and_dpo_resume_consistency(pool_dir):
    root, base = pool_dir
    tok = ToyTokenizer()
    tmp_path = root

    sft_base = {**base, "device": "cpu", "dtype": "float32", "rank": 4, "alpha": 8, "lora_dropout": 0.0,
                "seed": 42, "max_length": 512, "steps": 4, "learning_rate": 0.004, "gradient_accumulation": 1,
                "micro_batch_size": 2, "eval_steps": 2, "save_steps": 1, "max_val_samples": 4}
    b_sft_cont = {"model": make_policy(), "tokenizer": tok, "load_checkpoint_model": load_ckpt_policy}
    train_sft({**sft_base, "output": str(tmp_path / "sft-cont")}, _bundle=b_sft_cont)
    b_sft_res = {"model": make_policy(), "tokenizer": tok, "load_checkpoint_model": load_ckpt_policy}
    train_sft({**sft_base, "output": str(tmp_path / "sft-res")}, stop_after=2, _bundle=b_sft_res)
    train_sft({**sft_base, "output": str(tmp_path / "sft-res")}, resume=True, _bundle=b_sft_res)
    a = read_jsonl(tmp_path / "sft-cont" / "training.jsonl")
    b = read_jsonl(tmp_path / "sft-res" / "training.jsonl")
    assert len(b) == 4
    for i in range(4):
        assert b[i]["loss"] == pytest.approx(a[i]["loss"], abs=1e-5)
        assert b[i]["validation_loss"] == pytest.approx(a[i]["validation_loss"], abs=1e-5)

    dpo_base = {**sft_base, "micro_batch_pairs": 1, "gradient_accumulation": 1, "beta": 0.1, "learning_rate": 0.004}
    for name, resume_flag, stop in (("dpo-cont", False, None), ("dpo-res", False, 2)):
        bundle = {"model": make_policy(), "ref_model": make_ref_policy(), "tokenizer": tok,
                  "load_checkpoint_model": load_ckpt_policy}
        train_dpo({**dpo_base, "output": str(tmp_path / name)}, resume=resume_flag, stop_after=stop, _bundle=bundle)
    train_dpo({**dpo_base, "output": str(tmp_path / "dpo-res")}, resume=True,
              _bundle={"model": make_policy(), "ref_model": make_ref_policy(), "tokenizer": tok,
                       "load_checkpoint_model": load_ckpt_policy})
    da = read_jsonl(tmp_path / "dpo-cont" / "training.jsonl")
    db = read_jsonl(tmp_path / "dpo-res" / "training.jsonl")
    assert len(db) == 4
    for i in range(4):
        assert db[i]["loss"] == pytest.approx(da[i]["loss"], abs=1e-5)
    fin = read_json(tmp_path / "dpo-res" / "final.json") if False else None
    import json
    fin = json.loads((tmp_path / "dpo-res" / "final.json").read_text(encoding="utf-8"))
    assert fin["reference_logp_max_abs_drift"] <= 1e-5


def test_rlhf_rm_frozen_kl_finite_and_resume(pool_dir):
    root, base = pool_dir
    tok = ToyTokenizer()
    tmp_path = root
    prompts = [{"prompt_id": f"tr-p{i}", "group_id": f"tr-f{i}", "split": "train", "train_allowed": True,
                "messages": [{"role": "user", "content": f"Give a short cooking tip number {i} please"}]}
               for i in range(8)]

    def make_rm():
        torch.manual_seed(99)
        base_m = fixed_base_encoder()
        lora = get_peft_model(base_m, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                                                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type=None))
        rm = ScalarRewardModel(lora, 32, device="cpu")
        rm.eval()
        for p in rm.parameters():
            p.requires_grad_(False)
        return rm

    rl_cfg = {"device": "cpu", "dtype": "float32", "seed": 42, "rank": 4, "alpha": 8, "lora_dropout": 0.0,
              "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"], "steps": 3, "learning_rate": 0.003,
              "kl_beta": 0.05, "num_generations": 4, "prompts_per_rollout": 2, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
              "max_new_tokens": 6, "max_length": 512, "rm_max_length": 512, "gradient_accumulation": 1,
              "clip_epsilon": 0.2, "save_steps": 1, "max_rollouts": 60}

    rm_cont = make_rm()
    bundle_cont = {"model": make_policy(), "ref_model": make_ref_policy(), "rm_model": rm_cont,
                   "tokenizer": tok, "prompts": prompts, "load_checkpoint_model": load_ckpt_policy}
    train_rlhf({**rl_cfg, "output": str(tmp_path / "rl-cont")}, _bundle=bundle_cont)
    rm_res = make_rm()
    bundle_res = {"model": make_policy(), "ref_model": make_ref_policy(), "rm_model": rm_res,
                  "tokenizer": tok, "prompts": prompts, "load_checkpoint_model": load_ckpt_policy}
    train_rlhf({**rl_cfg, "output": str(tmp_path / "rl-res")}, stop_after=1, _bundle=bundle_res)
    rm_res_hash_before = hash_module_params(rm_res)
    train_rlhf({**rl_cfg, "output": str(tmp_path / "rl-res")}, resume=True, _bundle=bundle_res)

    a = read_jsonl(tmp_path / "rl-cont" / "training.jsonl")
    b = read_jsonl(tmp_path / "rl-res" / "training.jsonl")
    assert len(a) == len(b) == 3
    for i in range(3):
        assert b[i]["policy_loss"] == pytest.approx(a[i]["policy_loss"], abs=1e-5)
        assert b[i]["rm_reward_mean"] == pytest.approx(a[i]["rm_reward_mean"], abs=1e-5)
        assert b[i]["kl_sum_mean"] == pytest.approx(a[i]["kl_sum_mean"], abs=1e-5)
    import json
    ra = read_jsonl(tmp_path / "rl-cont" / "rollouts.jsonl")
    rb = read_jsonl(tmp_path / "rl-res" / "rollouts.jsonl")
    assert len(ra) == len(rb) and [r["completions"] for r in ra] == [r["completions"] for r in rb]
    fin = json.loads((tmp_path / "rl-res" / "final.json").read_text(encoding="utf-8"))
    assert fin["rm_unchanged"] and fin["reference_unchanged"] and fin["policy_params_updated"]
    assert hash_module_params(rm_res) == rm_res_hash_before
    assert assert_rm_frozen(rm_res) is None
    rm_res.train()
    with pytest.raises(ValueError, match="eval"):
        assert_rm_frozen(rm_res)

    # Pure helper finiteness and constant-group behavior.
    lp = torch.tensor([[-1000.0, -1.0, -2.0]])
    rlp = torch.tensor([[1000.0, -1.0, -2.0]])
    mask = torch.ones_like(lp)
    k = kl_estimator_k3(lp, rlp, mask)
    assert torch.isfinite(k).all() and (k >= 0).all()
    assert torch.isfinite(total_reward(torch.tensor([1.0, 2.0]), torch.tensor([float("1.0"), 2.0]), 0.05)).all()
    adv, is_const = group_advantage(torch.tensor([3.0, 3.0, 3.0, 3.0]))
    assert is_const and adv is None
    cm = completion_mask_from_eos(torch.tensor([[5, 1, 7, 8], [5, 6, 7, 8]]), 1)
    assert cm.tolist() == [[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]
    assert repetition_ratio(["a b a b a b a b"], n=2) == pytest.approx(5 / 7)
