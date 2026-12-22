import json
import re


def _strict_eq(a, b):
    return type(a) is type(b) and a == b


def check_task(task, completion):
    """Deterministic instruction/constraint checker. Returns structured result for metrics and SFT diagnostics."""
    c = task.get("constraints", {})
    text = completion or ""
    s = text.strip()
    checks = {}
    if "min_chars" in c:
        checks[f"min_chars:{c['min_chars']}"] = len(s) >= c["min_chars"]
    if "max_chars" in c:
        checks[f"max_chars:{c['max_chars']}"] = len(s) <= c["max_chars"]
    if "min_words" in c:
        checks[f"min_words:{c['min_words']}"] = len(s.split()) >= c["min_words"]
    if "max_words" in c:
        checks[f"max_words:{c['max_words']}"] = len(s.split()) <= c["max_words"]
    for kw in c.get("must_include", []):
        checks[f"include:{kw}"] = kw.lower() in s.lower()
    for kw in c.get("must_exclude", []):
        checks[f"exclude:{kw}"] = kw.lower() not in s.lower()
    fmt = c.get("format")
    json_valid = None
    if fmt == "json_object":
        value = None
        try:
            value = json.loads(s)
        except (ValueError, TypeError):
            value = None
        is_obj = isinstance(value, dict)
        json_valid = is_obj
        checks["json_object"] = is_obj
        if is_obj and "json_keys" in c:
            checks["json_keys_exact"] = set(value.keys()) == set(c["json_keys"])
        if is_obj and "json_exact" in c:
            ref = c["json_exact"]
            checks["json_values_exact"] = (set(value.keys()) == set(ref.keys())
                                           and all(_strict_eq(value[k], ref[k]) for k in ref))
    elif fmt in {"bullet_list", "numbered_list"}:
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        if fmt == "bullet_list":
            ok = bool(lines) and all(ln.startswith("- ") and len(ln) > 2 for ln in lines)
            if "item_count" in c:
                ok = ok and len(lines) == c["item_count"]
        else:
            nums = []
            ok = bool(lines)
            for ln in lines:
                m = re.match(r"^(\d+)\.\s+\S", ln)
                if not m:
                    ok = False
                    break
                nums.append(int(m.group(1)))
            if ok:
                expected = list(range(1, len(lines) + 1))
                ok = nums == expected and ("item_count" not in c or len(lines) == c["item_count"])
        checks[fmt] = bool(ok)
    elif fmt == "single_paragraph":
        checks["single_paragraph"] = bool(s) and "\n\n" not in s and "\n" not in s
    elif fmt == "no_markdown":
        checks["no_markdown"] = not ("```" in s or "**" in s or re.search(r"(?m)^\s*#", s))

    if not checks:
        raise ValueError(f"Task {task.get('prompt_id')} has no deterministic constraints")
    failed = [k for k, ok in checks.items() if not ok]
    instruction_pass = not failed
    if task.get("rule_eval", False):
        correct = instruction_pass
    else:
        correct = None
    reward = sum(1 for v in checks.values() if v) / len(checks)
    return {"correct": correct, "instruction": instruction_pass, "json_valid": json_valid,
            "reward": reward, "failed_checks": failed, "checks": checks}
