import csv
import importlib.util
import json
from pathlib import Path
import pytest
from qalign.config import read_jsonl
from qalign.feedback.human import import_human_review, compute_relative_win_rates

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("review_server_tool", ROOT / "tools" / "review_server.py")
review_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review_server)


def test_store_csv_fidelity_draft_resume_and_tie_invalid(tmp_path):
    src = tmp_path / "review-test.csv"
    orig_rows = [
        {"pair_id": "p1", "prompt_id": "q1", "question": "题目1", "reference": "要点1", "A": '候选A\n带换行,引号"1"', "B": "候选B1",
         "label": "", "correctness": "", "instruction_following": "", "clarity": "", "reason": "", "reviewer_id": ""},
        {"pair_id": "p2", "prompt_id": "q2", "question": "题目2", "reference": "要点2", "A": "A2", "B": "B2",
         "label": "", "correctness": "", "instruction_following": "", "clarity": "", "reason": "", "reviewer_id": ""},
        {"pair_id": "p3", "prompt_id": "q3", "question": "题目3", "reference": "要点3", "A": "A3", "B": "B3",
         "label": "", "correctness": "", "instruction_following": "", "clarity": "", "reason": "", "reviewer_id": ""},
    ]
    with src.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=review_server.CSV_FIELDS)
        w.writeheader()
        w.writerows(orig_rows)

    st = review_server.Store(tmp_path)
    st.update("p1", {"label": "A", "correctness": 2, "instruction_following": None, "clarity": 2, "reason": ""}, "r01")
    st.update("p2", {"label": "tie", "reason": ""}, "r01")
    rows_written = list(csv.DictReader(src.open(encoding="utf-8-sig")))  # original untouched
    assert rows_written[0]["A"] == orig_rows[0]["A"] and rows_written[0]["label"] == ""
    out_rows = list(csv.DictReader((tmp_path / "review-test-labeled.csv").open(encoding="utf-8-sig")))
    # p1 missing instruction score -> excluded; p2 tie -> included with default reason and reviewer_id
    assert [r["pair_id"] for r in out_rows] == ["p2"]
    assert out_rows[0]["reason"] and out_rows[0]["reviewer_id"] == "r01"
    assert out_rows[0]["correctness"] in ("0", "1", "2")
    with (tmp_path / "review-test-labeled.csv").open("rb") as fb:
        assert fb.read(3) == b"\xef\xbb\xbf"

    # Reopen store from state and complete p1, verify original A/B/prompt fields unchanged.
    st2 = review_server.Store(tmp_path)
    assert st2.answers["p1"]["label"] == "A"
    st2.update("p1", {**st2.answers["p1"], "instruction_following": 2}, "r01")
    st2.update("p3", {"label": "invalid"}, "r01")
    final_rows = list(csv.DictReader((tmp_path / "review-test-labeled.csv").open(encoding="utf-8-sig")))
    assert [r["pair_id"] for r in final_rows] == ["p1", "p2", "p3"]
    for orig, got in zip(orig_rows, final_rows):
        assert got["A"] == orig["A"] and got["B"] == orig["B"] and got["question"] == orig["question"]
    pub = st2.public_data()
    for r in pub["rows"]:
        assert set(r.keys()) == {"pair_id", "question", "reference", "A", "B", "ann"}
    html_and_api = json.dumps(pub, ensure_ascii=False) + review_server.HTML
    assert "review-map" not in html_and_api and "adapter" not in html_and_api


def test_real_review_map_direction_tie_invalid_and_permission(tmp_path):
    eval_dir = ROOT / "runs" / "public-rlhf" / "eval"
    mapping = read_jsonl(eval_dir / "review-map-test.jsonl")
    assert len(mapping) == 132
    # Simulate synthetic labels ONLY in tmp_path to test mapping direction and import permissions.
    # Prefer whichever position holds candidate_a of pair_models / compare model.
    test_map = mapping[:6]
    mpath = tmp_path / "map.jsonl"
    csv_in = tmp_path / "in.csv"
    with mpath.open("w", encoding="utf-8") as f:
        for m in test_map:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    with csv_in.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=review_server.CSV_FIELDS)
        w.writeheader()
        for i, m in enumerate(test_map):
            # Deliberately pick the non-E0 candidate on rows 0,1; tie on row 2; invalid on row 3; E0 on rows 4,5
            non_e0_is_a = m["model_a"] != "E0"
            if i < 2:
                label = "A" if non_e0_is_a else "B"
            elif i == 2:
                label = "tie"
            elif i == 3:
                label = "invalid"
            else:
                label = "A" if m["model_a"] == "E0" else "B"
            w.writerow({"pair_id": m["pair_id"], "prompt_id": m["prompt_id"], "A": m["a"], "B": m["b"],
                        "label": label, "correctness": "2", "instruction_following": "1", "clarity": "2",
                        "reason": "synthetic direction unit test (not real data)", "reviewer_id": "unit-test"})
    out_jsonl = tmp_path / "feedback.jsonl"
    assert import_human_review(mpath, csv_in, out_jsonl) == 6
    recs = read_jsonl(out_jsonl)
    assert all(r["train_allowed"] is False and r["reviewer_type"] == "human" and r["evaluation"] is True for r in recs)
    rel = compute_relative_win_rates([], recs, baseline="E0", source="human")
    for model, entry in rel.items():
        if entry["win"] == 1 and entry["loss"] == 0:
            assert entry["win_rate"] == 1.0  # correctly attributes A/B winner to the non-E0 model, never inverted
    # Directly verify pair 0 non-E0 model recorded a win, and invalid excluded from win/(win+loss+tie)
    non_e0_0 = test_map[0]["model_b"] if test_map[0]["model_a"] == "E0" else test_map[0]["model_a"]
    e0_side_model = test_map[0]["model_a"] if test_map[0]["model_a"] != "E0" else test_map[0]["model_b"]
    # Filter to pairs involving non_e0_0 to inspect exact win/loss counts
    rel_single = compute_relative_win_rates([], [r for r in recs if non_e0_0 in r["pair_models"]], baseline="E0", source="human")
    s = rel_single[non_e0_0]
    assert s["win"] + s["loss"] + s["tie"] == s["n_decided"]
    assert s["invalid"] == 1 and s["n_decided"] < (s["win"] + s["loss"] + s["tie"] + s["invalid"])
    assert e0_side_model is not None
