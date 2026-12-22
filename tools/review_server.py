"""Stdlib-only local blind human review server for frozen test evaluation pairs.

Blind-by-design: reads ONLY review-test.csv (never reads review-map-test.jsonl), so
model identities and A/B source mappings cannot appear in HTML or API responses.
All exported review rows are evaluation-only (train_allowed=False enforced downstream).
"""
import argparse
import csv
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CSV_FIELDS = ["pair_id", "prompt_id", "question", "reference", "A", "B",
              "label", "correctness", "instruction_following", "clarity", "reason", "reviewer_id"]
SCORE_KEYS = ("correctness", "instruction_following", "clarity")
VALID_LABELS = ("A", "B", "tie", "invalid")

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>独立测试集人工盲评</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: "Microsoft YaHei", system-ui, -apple-system, sans-serif; margin: 0; background: #f4f6fa; color: #1f2937; }
  header { position: sticky; top: 0; z-index: 20; background: #fff; border-bottom: 1px solid #e5e7eb; padding: 11px 22px; }
  .bar { max-width: 1320px; margin: 0 auto; display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
  .progress { flex: 1; min-width: 160px; height: 10px; background: #e5e7eb; border-radius: 6px; overflow: hidden; }
  .progress > div { height: 100%; background: #2563eb; width: 0%; transition: width .15s; }
  button { cursor: pointer; border: 1px solid #d1d5db; background: #fff; border-radius: 8px; padding: 8px 14px; font-size: 14px; }
  button:hover { background: #f3f4f6; }
  button.primary { background: #2563eb; color: #fff; border-color: #2563eb; font-weight: 600; }
  button.primary:hover { background: #1d4ed8; }
  main { max-width: 1320px; margin: 18px auto 0; padding: 0 22px 96px; }
  .card { background: #fff; border-radius: 12px; padding: 16px 20px; box-shadow: 0 1px 3px rgba(0,0,0,.06); margin-bottom: 14px; }
  .meta { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; color: #6b7280; font-size: 13px; }
  .tag { background: #e0e7ff; color: #3730a3; border-radius: 10px; padding: 2px 10px; font-size: 12px; }
  .q { font-size: 17px; font-weight: 600; line-height: 1.6; white-space: pre-wrap; margin-top: 10px; }
  .ref { background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; padding: 10px 14px; margin-top: 10px; white-space: pre-wrap; font-family: Consolas, "Microsoft YaHei", monospace; font-size: 13px; line-height: 1.5; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .cand { border: 2px solid #e5e7eb; border-radius: 12px; padding: 16px; background: #fff; transition: border-color .1s, background .1s; display: flex; flex-direction: column; }
  .cand:hover { border-color: #93c5fd; }
  .cand.selA, .cand.selB { border-color: #2563eb; background: #eff6ff; }
  .cand h3 { margin: 0 0 12px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .cand pre { white-space: pre-wrap; word-break: break-word; font-family: Consolas, "Microsoft YaHei", monospace; font-size: 14px; line-height: 1.6; background: #f9fafb; border-radius: 8px; padding: 12px; margin: 0; flex: 1; max-height: 380px; overflow: auto; }
  .choice-btn { padding: 11px 20px; font-size: 15px; font-weight: 600; }
  .choice-btn.active { background: #2563eb; color: #fff; border-color: #2563eb; }
  .choice-btn.tie.active { background: #4b5563; border-color: #4b5563; }
  .choice-btn.invalid.active { background: #b91c1c; border-color: #b91c1c; }
  .row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 10px; }
  .score-group { display: inline-flex; gap: 5px; margin-left: 4px; padding: 3px; border-radius: 10px; }
  .score-group button { min-width: 68px; padding: 6px 10px; }
  .score-group button.active { background: #2563eb; color: #fff; border-color: #2563eb; }
  .missing { outline: 2px solid #ef4444; }
  input[type=text] { border: 1px solid #d1d5db; border-radius: 7px; padding: 8px 11px; font-size: 14px; }
  #reason { width: 100%; padding: 11px 12px; margin-top: 6px; }
  .chip { font-size: 12px; padding: 5px 10px; }
  .muted { color: #6b7280; font-size: 13px; }
  .ok { color: #059669; font-weight: 600; font-size: 13px; }
  .nav { position: fixed; bottom: 0; left: 0; right: 0; z-index: 20; background: #fff; border-top: 1px solid #e5e7eb; padding: 11px 22px; }
  .inner { max-width: 1320px; margin: 0 auto; display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
</style>
</head>
<body>
<header>
  <div class="bar">
    <strong>人工盲评（仅独立测试评估，不回流训练）</strong>
    <span id="progressText" class="muted">加载中…</span>
    <div class="progress"><div id="progressBar"></div></div>
    <label>评审 ID <input type="text" id="reviewer" size="11"></label>
    <label>筛选 <select id="filter" onchange="applyFilter()">
      <option value="todo">未完整作答优先</option>
      <option value="all">全部对子</option>
      <option value="done">已完整作答</option>
    </select></label>
    <span id="saveStatus" class="ok"></span>
  </div>
</header>
<main>
  <div class="card">
    <div class="meta"><span class="tag" id="posTag"></span><span id="stateBadge"></span><span>本页不显示任何模型名称、来源或路径，请只依据题目、参考要点与 A/B 原文判断。</span></div>
    <div class="q" id="questionText"></div>
    <div class="ref" id="refText"></div>
  </div>

  <div class="grid">
    <div class="cand" id="cardA">
      <h3><span>候选 A</span><button class="choice-btn" id="btnA" onclick="pick('A')">A 更好（按 1）</button></h3>
      <pre id="textA"></pre>
    </div>
    <div class="cand" id="cardB">
      <h3><span>候选 B</span><button class="choice-btn" id="btnB" onclick="pick('B')">B 更好（按 2）</button></h3>
      <pre id="textB"></pre>
    </div>
  </div>

  <div class="card">
    <div class="row" style="margin-top:0">
      <button class="choice-btn tie" id="btnTie" onclick="pick('tie')">平局 tie（按 3）</button>
      <button class="choice-btn invalid" id="btnInvalid" onclick="pick('invalid')">无效 / 无法判断（按 4）</button>
      <span class="muted">点选偏好后<strong>不会自动跳题</strong>，也不会预填分数；确认分数后按 Enter 或点下方「保存并下一题」。</span>
    </div>
    <div class="row" style="margin-top:16px">
      <strong>评分（0–2 整数）：</strong>
      <span>正确性</span><span class="score-group" id="sg-correctness"></span>
      <span style="margin-left:12px">指令遵循</span><span class="score-group" id="sg-instruction_following"></span>
      <span style="margin-left:12px">清晰有用</span><span class="score-group" id="sg-clarity"></span>
      <button class="chip" style="margin-left:12px;padding:7px 12px" onclick="preset222()">手动确认 2 / 2 / 2</button>
    </div>
    <div class="row muted">
      评分标准：2 = 完整正确 / 满足全部关键约束（字数、格式、必含/禁词等）/ 清楚得体；1 = 部分正确 / 部分满足约束（如多包一层格式、轻微超字）/ 可用但冗余；0 = 关键事实或约束错误 / 无帮助。平局与无效会自动记录 1 分占位以便导出，也可手动改分。
    </div>
    <div class="row" style="margin-top:14px">
      <span class="muted">快捷理由：</span>
      <button class="chip" onclick="quickReason('满足题目与参考要点，约束遵守更好')">更符合约束与要点</button>
      <button class="chip" onclick="quickReason('关键事实正确，另一候选有错误或遗漏')">另一候选有错误</button>
      <button class="chip" onclick="quickReason('格式或字数更规范简洁')">格式更规范</button>
      <button class="chip" onclick="quickReason('两者整体接近，难分明显优劣')">整体接近</button>
      <button class="chip" onclick="quickReason('候选存在明显格式损坏或无效内容')">格式损坏</button>
    </div>
    <div style="margin-top:10px">
      <label class="muted" for="reason">理由 reason（可手填；若留空，服务端按所选标签与分数补一条简短默认理由并如实保存）：</label>
      <input type="text" id="reason" oninput="onReasonInput()" placeholder="建议写一句简短理由">
    </div>
  </div>
</main>

<div class="nav">
  <div class="inner">
    <div class="row" style="margin:0">
      <button onclick="step(-1)">← 上一对</button>
      <button onclick="step(1)">下一对 →</button>
      <span class="muted" id="posText"></span>
    </div>
    <div class="row" style="margin:0">
      <button class="primary" style="font-size:15px;padding:10px 22px" onclick="saveAndNext()">保存并下一题（Enter）</button>
      <button onclick="finish()">导出当前已完成 CSV</button>
    </div>
  </div>
</div>

<script>
let rows = [];
let idx = 0;
let reviewer = 'human-01';
const DIMS = ['correctness', 'instruction_following', 'clarity'];
const SCORE_TEXT = {
  correctness: ['0 错/缺失', '1 部分', '2 正确'],
  instruction_following: ['0 违反', '1 部分', '2 全满足'],
  clarity: ['0 无帮助', '1 一般', '2 清晰']
};

async function init() {
  const res = await fetch('/api/data');
  const data = await res.json();
  rows = data.rows;
  reviewer = data.reviewer_id || 'human-01';
  const reviewerEl = document.getElementById('reviewer');
  reviewerEl.value = reviewer;
  reviewerEl.onchange = (e) => {
    reviewer = e.target.value.trim() || 'human-01';
    reviewerEl.value = reviewer;
    saveDraft();
  };
  DIMS.forEach(d => {
    const el = document.getElementById('sg-' + d);
    [0, 1, 2].forEach(v => {
      const b = document.createElement('button');
      b.textContent = SCORE_TEXT[d][v];
      b.dataset.val = v;
      b.onclick = () => setScore(d, v);
      el.appendChild(b);
    });
  });
  idx = typeof data.first_incomplete === 'number' ? data.first_incomplete : 0;
  render();
}

function isComplete(a) {
  if (!a || !a.label) return false;
  if (!a.reason || !a.reason.trim()) return false;
  return DIMS.every(d => Number.isInteger(a[d]) && a[d] >= 0 && a[d] <= 2);
}

function filteredList() {
  const f = document.getElementById('filter').value;
  return rows.map((r, i) => ({r, i})).filter(({r}) => {
    if (f === 'todo') return !isComplete(r.ann);
    if (f === 'done') return isComplete(r.ann);
    return true;
  }).map(x => x.i);
}

function applyFilter() {
  const list = filteredList();
  if (list.length && !list.includes(idx)) idx = list[0];
  render();
}

function current() { return rows[idx].ann; }

function render() {
  if (!rows.length) return;
  const r = rows[idx];
  const a = r.ann || {};
  document.getElementById('posTag').textContent = `第 ${idx + 1} / ${rows.length} 对`;
  document.getElementById('stateBadge').textContent = isComplete(a) ? '✅ 已完整作答' : '⏳ 未完整作答';
  document.getElementById('stateBadge').style.color = isComplete(a) ? '#059669' : '#d97706';
  document.getElementById('questionText').textContent = '【题目】' + r.question;
  document.getElementById('refText').textContent = '【参考要点 / 答案】' + (r.reference || '（无固定参考答案，按量表与通用质量判断）');
  document.getElementById('textA').textContent = r.A;
  document.getElementById('textB').textContent = r.B;
  document.getElementById('cardA').className = 'cand' + (a.label === 'A' ? ' selA' : '');
  document.getElementById('cardB').className = 'cand' + (a.label === 'B' ? ' selB' : '');
  document.getElementById('btnA').className = 'choice-btn' + (a.label === 'A' ? ' active' : '');
  document.getElementById('btnB').className = 'choice-btn' + (a.label === 'B' ? ' active' : '');
  document.getElementById('btnTie').className = 'choice-btn tie' + (a.label === 'tie' ? ' active' : '');
  document.getElementById('btnInvalid').className = 'choice-btn invalid' + (a.label === 'invalid' ? ' active' : '');
  DIMS.forEach(d => {
    const g = document.getElementById('sg-' + d);
    g.classList.toggle('missing', (a.label === 'A' || a.label === 'B') && !Number.isInteger(a[d]));
    g.querySelectorAll('button').forEach(b => {
      b.className = Number(b.dataset.val) === a[d] ? 'active' : '';
    });
  });
  const reasonEl = document.getElementById('reason');
  if (document.activeElement !== reasonEl && reasonEl.value !== (a.reason || '')) reasonEl.value = a.reason || '';
  const done = rows.filter(x => isComplete(x.ann)).length;
  document.getElementById('progressText').textContent = `已完成 ${done}/${rows.length}`;
  document.getElementById('progressBar').style.width = (100 * done / rows.length) + '%';
  document.getElementById('posText').textContent = `第 ${idx + 1} / ${rows.length} 对`;
}

async function post(url, body) {
  const res = await fetch(url, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {}) });
  return res.json();
}

async function saveDraft() {
  const r = rows[idx];
  r.ann.reviewer_id = reviewer;
  const out = await post('/api/save', { pair_id: r.pair_id, ann: r.ann, reviewer_id: reviewer });
  if (out.ok) {
    r.ann = out.ann;  // server-side default reason / tie default scores echoed back faithfully
    document.getElementById('saveStatus').textContent = `✓ 草稿已保存（已完成 ${out.done}/${out.total}）`;
  } else {
    document.getElementById('saveStatus').textContent = '保存失败: ' + (out.error || '');
  }
  return out;
}

async function pick(label) {
  const a = current();
  a.label = label;
  a.reviewer_id = reviewer;
  if (label === 'tie' || label === 'invalid') {
    if (!Number.isInteger(a.correctness)) a.correctness = 1;
    if (!Number.isInteger(a.instruction_following)) a.instruction_following = 1;
    if (!Number.isInteger(a.clarity)) a.clarity = 1;
  }
  await saveDraft();
  render();
}

async function preset222() {
  const a = current();
  a.correctness = 2; a.instruction_following = 2; a.clarity = 2;
  await saveDraft();
  render();
}

async function setScore(d, v) {
  current()[d] = v;
  await saveDraft();
  render();
}

function quickReason(text) {
  const a = current();
  a.reason = text;
  document.getElementById('reason').value = text;
  saveDraft();
}

function onReasonInput() {
  current().reason = document.getElementById('reason').value;
  saveDraft();
}

function step(delta) {
  idx = Math.min(Math.max(idx + delta, 0), rows.length - 1);
  render();
}

async function saveAndNext() {
  const a = current();
  if (!a.label) { alert('请先选择 A 更好、B 更好、平局或无效'); return; }
  if ((a.label === 'A' || a.label === 'B') && DIMS.some(d => !Number.isInteger(a[d]))) {
    alert('请给更优候选点选三项 0–2 分数（或手动点「2 / 2 / 2」按钮），不会默认预填满分');
    return;
  }
  const out = await saveDraft();
  if (!out.ok) return;
  render();
  // Move to next not-complete pair first if any after current, else next sequential pair.
  let nextIdx = -1;
  for (let i = idx + 1; i < rows.length; i++) {
    if (!isComplete(rows[i].ann)) { nextIdx = i; break; }
  }
  if (nextIdx < 0) nextIdx = Math.min(idx + 1, rows.length - 1);
  idx = nextIdx;
  render();
}

async function finish() {
  await saveDraft();
  const out = await post('/api/finish');
  if (out.ok) {
    alert(`已写出完整作答 CSV：\n${out.csv}\n\n完整对数：${out.done} / ${out.total}。\n剩余未完整对不会写入 CSV。完成后请回到对话告诉我「标完了」。`);
  }
}

document.addEventListener('keydown', (e) => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) {
    if (e.key === 'Enter' && e.target.id === 'reason') { e.preventDefault(); e.target.blur(); saveAndNext(); }
    return;
  }
  if (e.key === '1') pick('A');
  else if (e.key === '2') pick('B');
  else if (e.key === '3') pick('tie');
  else if (e.key === '4') pick('invalid');
  else if (e.key === 'Enter') { e.preventDefault(); saveAndNext(); }
  else if (e.key === 'ArrowLeft') step(-1);
  else if (e.key === 'ArrowRight') step(1);
});

init();
</script>
</body>
</html>
"""


def default_reason(label, scores):
    c, ins = scores.get("correctness"), scores.get("instruction_following")
    if label == "tie":
        return "两个候选整体质量接近（默认理由）"
    if label == "invalid":
        return "候选格式损坏或无法判断优劣（默认理由）"
    if label in ("A", "B"):
        if c == 2 and ins == 2:
            return f"候选 {label} 整体更符合题目要求与参考要点（默认理由）"
        return f"候选 {label} 相对更符合要求，但部分维度仍有不足（默认理由）"
    return ""


class Store:
    def __init__(self, eval_dir):
        self.eval_dir = Path(eval_dir)
        self.src_csv = self.eval_dir / "review-test.csv"
        self.out_csv = self.eval_dir / "review-test-labeled.csv"
        self.state_path = self.eval_dir / "review-human-state.json"
        with self.src_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            self.fieldnames = list(reader.fieldnames or CSV_FIELDS)
            self.orig_rows = list(reader)
        if list(self.fieldnames) != CSV_FIELDS:
            raise ValueError(f"Unexpected review-test.csv columns: {self.fieldnames}")
        self.orig_by_id = {r["pair_id"]: r for r in self.orig_rows}
        if len(self.orig_by_id) != len(self.orig_rows):
            raise ValueError("Duplicate pair_id in review-test.csv")
        self.answers = {}
        self.reviewer_id = "human-01"
        if self.state_path.exists():
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.reviewer_id = st.get("reviewer_id") or self.reviewer_id
            for pid, ann in st.get("answers", {}).items():
                if pid in self.orig_by_id:
                    self.answers[pid] = self._normalize(ann, self.reviewer_id)
        self.write_csv()

    def _normalize(self, ann, reviewer_id):
        label = (ann.get("label") or "").strip()
        if label and label not in VALID_LABELS:
            raise ValueError(f"Invalid label {label}")
        scores = {}
        for k in SCORE_KEYS:
            v = ann.get(k)
            if v is None or v == "":
                scores[k] = None
            else:
                iv = int(v)
                if iv not in (0, 1, 2):
                    raise ValueError(f"Score must be 0-2 for {k}")
                scores[k] = iv
        if label in ("tie", "invalid"):
            scores = {k: (v if v is not None else 1) for k, v in scores.items()}
        rev = (ann.get("reviewer_id") or reviewer_id or "").strip()
        reason = (ann.get("reason") or "").strip()
        reason_auto = bool(label and not reason)
        if reason_auto:
            reason = default_reason(label, scores)
        clean = {"label": label, **scores, "reason": reason, "reviewer_id": rev,
                 "reason_auto": reason_auto, "updated_at": datetime.now(timezone.utc).isoformat()}
        return clean

    def is_complete(self, ann):
        if not ann or ann.get("label") not in VALID_LABELS:
            return False
        if not (ann.get("reason") or "").strip() or not (ann.get("reviewer_id") or "").strip():
            return False
        return all(isinstance(ann.get(k), int) and 0 <= ann[k] <= 2 for k in SCORE_KEYS)

    def update(self, pair_id, ann, reviewer_id=None):
        if pair_id not in self.orig_by_id:
            raise ValueError("Unknown pair_id")
        rev = (reviewer_id or ann.get("reviewer_id") or self.reviewer_id or "human-01").strip() or "human-01"
        self.reviewer_id = rev
        clean = self._normalize({**ann, "reviewer_id": ann.get("reviewer_id") or rev}, rev)
        self.answers[pair_id] = clean
        tmp_state = self.state_path.with_suffix(".json.tmp")
        tmp_state.write_text(json.dumps({"reviewer_id": self.reviewer_id, "answers": self.answers},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_state.replace(self.state_path)
        done = self.write_csv()
        return {"done": done, "ann": clean}

    def write_csv(self):
        tmp_csv = self.out_csv.with_suffix(".csv.tmp")
        done = 0
        with tmp_csv.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            for orig in self.orig_rows:
                pid = orig["pair_id"]
                ann = self.answers.get(pid)
                if not self.is_complete(ann):
                    continue
                done += 1
                row = dict(orig)
                row.update({"label": ann["label"], "correctness": str(ann["correctness"]),
                            "instruction_following": str(ann["instruction_following"]),
                            "clarity": str(ann["clarity"]), "reason": ann["reason"],
                            "reviewer_id": ann["reviewer_id"]})
                w.writerow(row)
        tmp_csv.replace(self.out_csv)
        return done

    def summary(self):
        done = sum(1 for a in self.answers.values() if self.is_complete(a))
        return done, len(self.orig_rows)

    def public_data(self):
        done = self.write_csv()
        first_incomplete = 0
        for i, orig in enumerate(self.orig_rows):
            if not self.is_complete(self.answers.get(orig["pair_id"])):
                first_incomplete = i
                break
        else:
            first_incomplete = max(0, len(self.orig_rows) - 1)
        safe_rows = []
        for orig in self.orig_rows:
            safe_rows.append({"pair_id": orig["pair_id"], "question": orig["question"],
                              "reference": orig["reference"], "A": orig["A"], "B": orig["B"],
                              "ann": self.answers.get(orig["pair_id"]) or {
                                  "label": "", "correctness": None, "instruction_following": None,
                                  "clarity": None, "reason": "", "reviewer_id": self.reviewer_id}})
        return {"total": len(self.orig_rows), "done": done, "first_incomplete": first_incomplete,
                "reviewer_id": self.reviewer_id, "rows": safe_rows}


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, HTML, "text/html; charset=utf-8")
            elif self.path == "/api/data":
                self._send(200, json.dumps(store.public_data(), ensure_ascii=False))
            else:
                self._send(404, json.dumps({"ok": False, "error": "not found"}))

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/api/save":
                    out = store.update(body["pair_id"], body.get("ann") or {}, body.get("reviewer_id"))
                    done, total = store.summary()
                    self._send(200, json.dumps({"ok": True, "done": done, "total": total, "ann": out["ann"]}, ensure_ascii=False))
                elif self.path == "/api/finish":
                    done, total = store.summary()
                    self._send(200, json.dumps({"ok": True, "done": done, "total": total,
                                               "csv": str(store.out_csv)}, ensure_ascii=False))
                else:
                    self._send(404, json.dumps({"ok": False, "error": "not found"}))
            except Exception as exc:
                self._send(400, json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))

        def log_message(self, *args):
            pass
    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--eval-dir", default="runs/public-rlhf/eval")
    args = ap.parse_args()
    store = Store(args.eval_dir)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store))
    print(f"Blind review UI on http://127.0.0.1:{args.port} (pairs={len(store.orig_rows)})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
