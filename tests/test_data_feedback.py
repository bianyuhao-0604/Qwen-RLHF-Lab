import csv
import json
from pathlib import Path
import pytest
import torch
from qalign.config import load_config, read_jsonl, write_jsonl
from qalign.data.prepare import parse_hh_dialogue, parse_hh_pair, load_frozen_prompts
from qalign.data.split import group_aware_split, near_duplicate_filter
from qalign.data.test_set import check_test_no_overlap, build_test_tasks, load_test_tasks
from qalign.data.export import load_training_rows, load_rl_prompts
from qalign.schemas import validate_group_isolation
from qalign.model import encode_completion, load_tokenizer
from qalign.feedback.rules import check_task
from qalign.feedback.human import export_blind_review, import_human_review, compute_relative_win_rates
from qalign.feedback.judge import validate_judgement, run_judge
from qalign.evaluation.metrics import paired_bootstrap_diff


FIXTURE_HH = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "hh-format-samples.jsonl"


def test_hh_multiturn_parse_boundaries():
    rows = [json.loads(l) for l in FIXTURE_HH.read_text(encoding="utf-8").splitlines()]
    msgs, c, r = parse_hh_pair(rows[0]["chosen"], rows[0]["rejected"])
    assert len(msgs) == 3 and [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[-1]["content"] == "For how long?"
    assert c == "About three minutes." and r == "Tea needs seven hours of boiling."
    with pytest.raises(ValueError, match="context messages differ"):
        parse_hh_pair("Human: A?\n\nAssistant: Good answer.", "Human: B?\n\nAssistant: Bad answer.")
    for bad in ["Assistant: wrong start\n\nHuman: no", "Human: q\n\nHuman: twice\n\nAssistant: x",
                "Human: q\n\nAssistant:   ", "no markers at all"]:
        with pytest.raises(ValueError):
            parse_hh_dialogue(bad)


def test_group_split_isolation_and_near_dup():
    rows = []
    for g in range(12):
        for k in range(2):
            rows.append({"group_id": f"g{g}", "root_norm": f"root question {g}", "messages": [{"role": "user", "content": f"q{g}"}]})
    selected, counts, gc = group_aware_split(rows, train_target=10, val_target=5, seed=42)
    tr = {r["group_id"] for r in selected if r["split"] == "train"}
    va = {r["group_id"] for r in selected if r["split"] == "val"}
    assert tr and va and not (tr & va)
    assert all(r["train_allowed"] == (r["split"] == "train") for r in selected)
    assert len(near_duplicate_filter([{"t": "same root question here"}, {"t": "same root question here!"}], "t", threshold=6)) == 1
    leaked = [
        {"prompt_id": "a", "group_id": "shared", "task": "t", "messages": [{"role": "user", "content": "q1"}],
         "source": "s", "license": "l", "split": "train"},
        {"prompt_id": "b", "group_id": "shared", "task": "t", "messages": [{"role": "user", "content": "q2"}],
         "source": "s", "license": "l", "split": "val"}]
    with pytest.raises(ValueError, match="Group leakage"):
        validate_group_isolation(leaked)


def test_test_set_overlap_and_real_manifest():
    rows = build_test_tasks()
    assert 50 <= len(rows) <= 60
    public = [{"group_id": r["group_id"], "messages": r["messages"]} for r in rows[:20]]
    with pytest.raises((ValueError, AssertionError)):
        check_test_no_overlap(rows, public, threshold=0.3)
    cfg = load_config("configs/base.yaml")
    pub = load_frozen_prompts(cfg)
    test_rows = load_test_tasks(cfg)
    tg = {r["group_id"] for r in test_rows}
    pg = {r["group_id"] for r in pub}
    assert not (tg & pg)
    assert all(r["train_allowed"] is False for r in test_rows)
    manifest = json.loads(Path("manifests/test-manifest.json").read_text(encoding="utf-8"))
    assert manifest["overlap_with_public_train_val"]["pass"] is True


def test_permission_interception(pool_dir):
    root, base = pool_dir
    for kind in ("sft", "dpo"):
        rows = load_training_rows(base, kind, "train")
        assert len(rows) == 10
        p = root / "data" / f"{kind}-train.jsonl"
        tampered = [dict(rows[0], train_allowed=False)]
        write_jsonl(p, tampered)
        with pytest.raises(ValueError, match="Unauthorized"):
            load_training_rows(base, kind, "train")
        write_jsonl(p, rows)
    with pytest.raises(ValueError, match="refuses split"):
        load_training_rows(base, "dpo", "test")
    rl = load_rl_prompts(base)
    assert len(rl) == 10 and all(p["train_allowed"] for p in rl)
    from qalign.training.rlhf import validate_rl_prompt_rows
    with pytest.raises(ValueError):
        validate_rl_prompt_rows([{"prompt_id": "x", "split": "val", "train_allowed": False, "messages": [{"role": "user", "content": "hi"}]}])


def test_chat_template_mask_and_truncation_real_tokenizer():
    cfg = load_config("configs/base.yaml")
    tok = load_tokenizer(cfg)
    prompt = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好，需要什么帮助？"},
              {"role": "user", "content": "给我一句简短问候"}]
    ids, labels = encode_completion(tok, prompt, "祝你今天顺利。", 512)
    n_prompt = sum(1 for x in labels if x == -100)
    assert ids[n_prompt:] == [l for l in labels if l != -100]
    assert len(labels) == len(ids) and 0 < n_prompt < len(ids)
    with pytest.raises(ValueError, match="max_length"):
        encode_completion(tok, prompt, "祝你今天顺利。", n_prompt + 2)
    with pytest.raises(ValueError, match="Empty completion"):
        encode_completion(tok, prompt, "   ", 512)


def test_rule_checker_constraints():
    task = {"task": "instruction_following", "rule_eval": True,
            "constraints": {"format": "numbered_list", "item_count": 2, "must_include": ["水"], "must_exclude": ["酒"], "max_chars": 50}}
    good = check_task(task, "1. 准备清水并烧开\n2. 倒入杯中晾温")
    assert good["correct"] is True and good["instruction"] is True
    bad = check_task(task, "1. 倒入酒\n2. 喝掉")
    assert bad["correct"] is False and len(bad["failed_checks"]) >= 2
    open_task = {"task": "instruction_following", "rule_eval": False, "constraints": {"max_chars": 100}}
    assert check_task(open_task, "一段自然建议")["correct"] is None


def test_blind_review_mapping_restore_and_tie_invalid(tmp_path):
    preds = []
    questions = {"p1": "q1", "p2": "q2", "p3": "q3"}
    for pid, comp_e0, comp_m in (("p1", "good baseline answer", "better model answer"),
                                 ("p2", "baseline two answer", "baseline two answer"),
                                 ("p3", "base third answer", "weak model answer")):
        preds.append({"model": "E0", "prompt_id": pid, "candidate_id": f"{pid}-e0", "completion": comp_e0, "question": questions[pid], "reference": "ref"})
        preds.append({"model": "M1", "prompt_id": pid, "candidate_id": f"{pid}-m1", "completion": comp_m, "question": questions[pid], "reference": "ref"})
    write_jsonl(tmp_path / "preds.jsonl", preds)
    meta = export_blind_review({"seed": 7}, tmp_path / "preds.jsonl", [("E0", "M1")], tmp_path / "review.csv", seed=7)
    assert meta["exported"] == 2 and meta["identical_pairs_skipped"] == 1
    mapping = read_jsonl(tmp_path / "review-map-test.jsonl")
    assert all("model_a" not in row for row in csv.DictReader((tmp_path / "review.csv").open(encoding="utf-8-sig")))
    with (tmp_path / "review.csv").open("r", encoding="utf-8-sig", newline="") as f:
        fields = next(csv.reader(f))
    rows_out = []
    labels = ["M1_wins", "tie"]
    for m, lab in zip(mapping, labels):
        is_model_a = (m["model_a"] == "M1")
        if lab == "M1_wins":
            lab_a = "A" if is_model_a else "B"
            row_label = lab_a
        else:
            row_label = "tie"
        rows_out.append({"pair_id": m["pair_id"], "prompt_id": m["prompt_id"], "A": m["a"], "B": m["b"],
                         "label": row_label, "correctness": "2", "instruction_following": "2", "clarity": "2",
                         "reason": "unit test", "reviewer_id": "r1"})
    with (tmp_path / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)
    out_jsonl = tmp_path / "human.jsonl"
    assert import_human_review(tmp_path / "review-map-test.jsonl", tmp_path / "review.csv", out_jsonl) == 2
    recs = read_jsonl(out_jsonl)
    assert all(r["train_allowed"] is False for r in recs)
    summary = compute_relative_win_rates(preds, recs, baseline="E0", source="human")
    entry = summary["M1"]
    assert entry["win"] == 1 and entry["loss"] == 0 and entry["tie"] == 1
    assert entry["win_rate"] == 0.5
    bad_rows = list(rows_out)
    bad_rows[0] = {**bad_rows[0], "A": "tampered candidate"}
    with (tmp_path / "review-bad.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(bad_rows)
    with pytest.raises(ValueError, match="order changed"):
        import_human_review(tmp_path / "review-map-test.jsonl", tmp_path / "review-bad.csv", tmp_path / "other.jsonl")


def test_blind_win_rate_bootstrap_tie_invalid_and_deterministic():
    labels = ["A", "tie", "B", "invalid"]
    reviews = [{"evaluation": True, "pair_models": ["E0", "M1"], "label": label,
                "reviewer_type": "human", "train_allowed": False} for label in labels]
    first = compute_relative_win_rates([], reviews, baseline="E0", source="human",
                                       bootstrap_iterations=200, seed=7)["M1"]
    second = compute_relative_win_rates([], reviews, baseline="E0", source="human",
                                        bootstrap_iterations=200, seed=7)["M1"]
    assert first == second
    assert (first["win"], first["loss"], first["tie"], first["invalid"]) == (1, 1, 1, 1)
    assert first["n_decided"] == 3
    assert first["win_rate"] == pytest.approx(1 / 3)
    assert first["win_rate_tie_half"] == pytest.approx(0.5)
    for key in ("win_rate_ci95", "win_rate_tie_half_ci95"):
        low, high = first[key]
        assert 0.0 <= low <= high <= 1.0


def test_blind_win_rate_bootstrap_without_valid_pairs():
    reviews = [{"evaluation": True, "pair_models": ["E0", "M1"], "label": "invalid",
                "reviewer_type": "human", "train_allowed": False}]
    entry = compute_relative_win_rates([], reviews, baseline="E0", source="human",
                                       bootstrap_iterations=200, seed=7)["M1"]
    assert entry["n_decided"] == 0 and entry["invalid"] == 1
    assert entry["win_rate"] == "待测" and entry["win_rate_tie_half"] == "待测"
    assert entry["win_rate_ci95"] == [None, None]
    assert entry["win_rate_tie_half_ci95"] == [None, None]


def _mock_resp(obj):
    from types import SimpleNamespace
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(obj) if isinstance(obj, dict) else obj))],
                           model="mock-judge", id="req-1")


def test_gpt_judge_pending_timeout_invalid_and_swap(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    run_dir = tmp_path / "runs"
    tasks = [{"prompt_id": "p1", "messages": [{"role": "user", "content": "Say hello briefly"}], "reference": "hello", "rubric": {}}]
    mapping = [{"pair_id": "pr1", "prompt_id": "p1", "split": "test", "evaluation": True,
                "model_a": "E0", "model_b": "M1", "pair_models": ["E0", "M1"],
                "candidate_a": "p1-E0", "candidate_b": "p1-M1", "a": "GOOD short answer", "b": "bad long rambling", "train_allowed": False}]
    write_jsonl(run_dir / "review-map-test.jsonl", mapping)
    cfg = {"run_dir": str(run_dir), "judge_model": "", "judge_budget": 10, "judge_timeout": 1}
    recs = run_judge(cfg, tasks)
    assert recs[0]["status"] == "pending" and recs[0]["train_allowed"] is False
    assert compute_relative_win_rates([], recs, baseline="E0", source="gpt") == {}

    class TimeoutClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise TimeoutError("API timeout")
    cfg_to = {**cfg, "judge_model": "mock-timeout"}
    recs_to = run_judge(cfg_to, tasks, client=TimeoutClient())
    assert recs_to[0]["status"] == "error" and recs_to[0]["label"] == "error"
    assert all(r["train_allowed"] is False for r in recs_to)

    class BadScoreClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    return _mock_resp({"winner": "A", "a_scores": {"correctness": 5, "instruction_following": 2, "clarity": 2},
                                       "b_scores": {"correctness": 1, "instruction_following": 1, "clarity": 1},
                                       "reason": "bad score", "confidence": "high"})
    recs_bad = run_judge({**cfg, "judge_model": "mock-bad"}, tasks, client=BadScoreClient())
    assert recs_bad[0]["status"] == "error"

    class AlwaysAClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    return _mock_resp({"winner": "A", "a_scores": {"correctness": 2, "instruction_following": 2, "clarity": 2},
                                       "b_scores": {"correctness": 1, "instruction_following": 1, "clarity": 1},
                                       "reason": "prefer A position", "confidence": "high"})
    recs_flip = run_judge({**cfg, "judge_model": "mock-biased"}, tasks, client=AlwaysAClient())
    assert recs_flip[0]["status"] == "disagreement" and recs_flip[0]["label"] == "disagreement"
    assert compute_relative_win_rates([], recs_flip, baseline="E0", source="gpt") == {}

    class ContentAwareClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    payload = json.loads(kwargs["messages"][1]["content"])
                    w = "A" if "GOOD" in payload["A"] else "B"
                    return _mock_resp({"winner": w, "a_scores": {"correctness": 2, "instruction_following": 2, "clarity": 2},
                                       "b_scores": {"correctness": 1, "instruction_following": 1, "clarity": 1},
                                       "reason": "consistent", "confidence": "medium"})
    recs_ok = run_judge({**cfg, "judge_model": "mock-good"}, tasks, client=ContentAwareClient())
    assert recs_ok[0]["status"] == "complete" and recs_ok[0]["label"] == "A"
    with pytest.raises(ValueError):
        validate_judgement({"winner": "Z", "a_scores": {}, "b_scores": {}})


def test_paired_bootstrap_deterministic():
    a = [1, 1, 0, 1, 0, 1]
    b = [0, 0, 0, 1, 0, 0]
    r1 = paired_bootstrap_diff(a, b, iterations=200, seed=42)
    r2 = paired_bootstrap_diff(a, b, iterations=200, seed=42)
    assert r1 == r2 and r1["ci95_low"] <= r1["mean_diff"] <= r1["ci95_high"]
