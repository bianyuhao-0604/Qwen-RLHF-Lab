from datetime import datetime, timezone
from pathlib import Path
from ..config import ROOT, digest, resolve_path, sha256_file, write_jsonl, write_json, read_jsonl
from ..schemas import validate_prompt_row, validate_group_isolation
from .split import norm_text

RUBRIC_V1 = {
    "version": "test-if-helpful-v1",
    "correctness": "0=关键事实/答案错误或缺失; 1=部分正确; 2=完整正确或改写忠实原意",
    "instruction_following": "0=违反关键格式/长度/禁词约束; 1=部分满足约束; 2=所有关键约束满足",
    "clarity": "0=无实质帮助或混乱; 1=可用但冗余/生硬; 2=清楚简洁得体",
}


def _items():
    out = []
    # A. Bare JSON object with exact fields and values (8)
    json_cases = [
        ("zh", "阅读文本并只输出一个裸 JSON 对象（不要用 Markdown 代码块），字段必须恰好为 name、age、city，其中 age 为整数：文本：林岚今年 29 岁，居住在苏州。",
         {"name": "林岚", "age": 29, "city": "苏州"}, ["name", "age", "city"]),
        ("zh", "只输出 JSON 对象本身，不要任何额外解释或代码围栏，字段为 product、quantity、unit，quantity 为整数：物料记录显示型号 M7 螺丝的库存数量为 420 个（unit 填 个）。",
         {"product": "M7", "quantity": 420, "unit": "个"}, ["product", "quantity", "unit"]),
        ("zh", "根据描述输出紧凑 JSON 对象，不要代码块，字段恰好是 book、year、pages（pages 为整数）：小说《夜航船新编》首次出版于 2018 年，全书共 312 页。",
         {"book": "夜航船新编", "year": 2018, "pages": 312}, ["book", "year", "pages"]),
        ("zh", "输出一个不含 Markdown 标记的 JSON 对象，字段为 device、status、priority（priority 为整数）：工单显示设备 SRV-12 当前状态为 offline，优先级为 3。",
         {"device": "SRV-12", "status": "offline", "priority": 3}, ["device", "status", "priority"]),
        ("en", "Output only a raw JSON object (no markdown fences, no commentary) with exactly the keys name, age, city, where age is an integer. Text: Priya is 34 years old and lives in Leeds.",
         {"name": "Priya", "age": 34, "city": "Leeds"}, ["name", "age", "city"]),
        ("en", "Return just one JSON object with keys sku, stock, unit (stock must be an integer). Note: warehouse log lists SKU BOLT-9 with 175 units in stock.",
         {"sku": "BOLT-9", "stock": 175, "unit": "units"}, ["sku", "stock", "unit"]),
        ("en", "Give me only a bare JSON object, nothing else, with exact keys book, year, pages (integers for year and pages). Fact: The novel Quiet Harbor was first published in 2016 and has 284 pages.",
         {"book": "Quiet Harbor", "year": 2016, "pages": 284}, ["book", "year", "pages"]),
        ("en", "Respond with a single JSON object and no code fences. Keys must be server, status, retries (retries integer). Log entry: server edge-03 is healthy and had 2 retries.",
         {"server": "edge-03", "status": "healthy", "retries": 2}, ["server", "status", "retries"]),
        ("zh", "仅输出裸 JSON 对象（禁止 Markdown 代码块或任何解释），键必须恰好为 sensor、temp、unit（temp 为整数）：巡检记录：传感器 T-7 当前读数为 26 摄氏度（unit 填 摄氏度）。",
         {"sensor": "T-7", "temp": 26, "unit": "摄氏度"}, ["sensor", "temp", "unit"]),
        ("en", "Output only a bare JSON object without markdown or extra text, with exact keys tool, copies, active (copies integer and active boolean true). Inventory card: clamp model CL-4 has 12 copies and is active.",
         {"tool": "CL-4", "copies": 12, "active": True}, ["tool", "copies", "active"]),
    ]
    import json as _json
    for i, (lang, q, ref, keys) in enumerate(json_cases):
        ref_str = _json.dumps(ref, ensure_ascii=False)
        out.append((f"json_{i}", lang, "format_json", q, ref_str, ref_str,
                    {"format": "json_object", "json_keys": keys, "json_exact": ref, "max_chars": 220}, True))

    # B. Exact numbered steps (8)
    step_cases = [
        ("zh", "请列出恰好像 4 个步骤的手冲咖啡冲泡流程，用 1. 到 4. 编号，每行一步，不要写标题或其他段落。步骤中必须提到“研磨”和“水温”，总字数不超过 200 字。",
         None, {"format": "numbered_list", "item_count": 4, "must_include": ["研磨", "水温"], "max_chars": 200}, "包含研磨与水温、4 个编号步骤且简明正确"),
        ("zh", "用 1. 到 5. 编号列出恰好 5 条更换自行车内胎的步骤，不要标题或总结句，必须包含“撬胎棒”，总字数不超过 220 字。",
         None, {"format": "numbered_list", "item_count": 5, "must_include": ["撬胎棒"], "max_chars": 220}, "安全合理的换胎步骤、包含撬胎棒、5 条编号"),
        ("zh", "请给出恰好 3 个步骤说明如何在家给牛油果催熟，用 1.、2.、3. 编号输出且不要任何多余说明，必须出现“纸袋”，不超过 120 字。",
         None, {"format": "numbered_list", "item_count": 3, "must_include": ["纸袋"], "max_chars": 120}, "与香蕉/纸袋常温催熟一致的合理方法、3 步编号"),
        ("zh", "用 1. 到 4. 列出给绿植换盆的恰好 4 个步骤，只输出编号列表，必须包含“排水”二字，字数控制在 180 字以内。",
         None, {"format": "numbered_list", "item_count": 4, "must_include": ["排水"], "max_chars": 180}, "换盆步骤合理并注意排水、4 步编号"),
        ("en", "List exactly 4 steps for resetting a tripped circuit breaker safely. Number them 1. through 4. with no title or extra paragraphs, mention the word safety, and stay under 420 characters.",
         None, {"format": "numbered_list", "item_count": 4, "must_include": ["safety"], "max_chars": 420}, "Correct safe breaker reset order with safety note, exactly 4 numbered lines"),
        ("en", "Write exactly 3 numbered steps (1. to 3., nothing else) for cold-brewing coffee at home. Each step must mention steep or filter appropriately and the whole list must include water and stay under 320 characters.",
         None, {"format": "numbered_list", "item_count": 3, "must_include": ["water"], "max_chars": 320}, "Sensible cold brew ratio/steps, includes water, exactly 3 numbered items"),
        ("en", "Give exactly 5 numbered steps (1. to 5.) on how to back up important laptop files to an external drive. Output only the numbered lines, include the word verify, under 450 characters.",
         None, {"format": "numbered_list", "item_count": 5, "must_include": ["verify"], "max_chars": 450}, "Safe backup procedure including verification, 5 numbered lines only"),
        ("en", "Provide exactly 4 numbered steps (1. to 4.) for boiling soft eggs with runny yolks. No intro or outro text, include timer and minutes wording by including minute, total under 360 characters.",
         None, {"format": "numbered_list", "item_count": 4, "must_include": ["minute"], "max_chars": 360}, "Reasonable timing and ice bath step, 4 numbered items, mentions minute"),
    ]
    for i, (lang, q, ref, c, refnote) in enumerate(step_cases):
        out.append((f"steps_{i}", lang, "numbered_steps", q, refnote, refnote, c, True))

    # C. Exact bullet lists (8)
    bullet_cases = [
        ("zh", "列出恰好 4 条适合办公室绿植养护的建议，每行以“- ”开头，不要标题或结束语，必须包含“光照”，总字数不超过 150 字，并且不要出现“总之”。",
         None, {"format": "bullet_list", "item_count": 4, "must_include": ["光照"], "must_exclude": ["总之"], "max_chars": 150}, "4 条实用建议、含光照、格式纯 bullet"),
        ("zh", "只输出恰好 3 条减少外卖包装浪费的做法，每行以“- ”开头，不加任何引言，必须包含“自备”，不得超过 110 字。",
         None, {"format": "bullet_list", "item_count": 3, "must_include": ["自备"], "max_chars": 110}, "3 条可执行做法、含自备、纯 bullet"),
        ("zh", "请给出恰好 4 条面试前准备要点，用“- ”开头的列表呈现且仅此列表，必须提到“简历”，全文不超过 140 字，不要写“加油”。",
         None, {"format": "bullet_list", "item_count": 4, "must_include": ["简历"], "must_exclude": ["加油"], "max_chars": 140}, "4 条面试准备要点、含简历、无加油"),
        ("zh", "列出恰好 3 条判断牛奶是否变质的实用观察点，每行以“- ”开头，不能出现标题，必须包含“气味”，不超过 100 字。",
         None, {"format": "bullet_list", "item_count": 3, "must_include": ["气味"], "max_chars": 100}, "气味/质地/包装等合理观察点、3 条 bullet"),
        ("en", "Give exactly 4 bullet points on saving electricity at home. Each line must start with '- ', no heading or closing line, include the word LED, and keep under 320 characters.",
         None, {"format": "bullet_list", "item_count": 4, "must_include": ["led"], "max_chars": 320}, "4 practical tips with LED, pure bullet lines"),
        ("en", "List exactly 3 tips for staying focused while working from home. Use '- ' at the start of every line and nothing else, include timer, max 260 characters, and do not use the phrase in conclusion.",
         None, {"format": "bullet_list", "item_count": 3, "must_include": ["timer"], "must_exclude": ["in conclusion"], "max_chars": 260}, "3 practical focus tips with timer, exact format"),
        ("en", "Output exactly 4 bullet points ('- ' prefix only) about packing light for a weekend trip. Mention passport or documents by including documents, no extra sentences, under 330 characters.",
         None, {"format": "bullet_list", "item_count": 4, "must_include": ["documents"], "max_chars": 330}, "4 concise packing tips mentioning documents"),
        ("en", "Give exactly 3 bullet points on safe password habits. Every line begins with '- ', include the word manager, no intro/outro, under 250 characters, and avoid the word obviously.",
         None, {"format": "bullet_list", "item_count": 3, "must_include": ["manager"], "must_exclude": ["obviously"], "max_chars": 250}, "Password manager/MFA/unique passwords tips, exact format"),
    ]
    for i, (lang, q, ref, c, refnote) in enumerate(bullet_cases):
        out.append((f"bullets_{i}", lang, "bullet_list", q, refnote, refnote, c, True))

    # D. Concise polite rewrite with length bounds and forbidden filler (10)
    rewrite_cases = [
        ("zh", "把这句话改写得更礼貌简洁，保留原意和“周五”这一时间：'喂，你这个报告写得不行，赶紧在周五之前给我改完，别拖拖拉拉的！' 要求：不超过 40 字，至少 10 字，一句话不换行，不要出现“赶紧”和“拖拉”。",
         "请礼貌提醒对方在周五前修改报告，保留“周五”", {"min_chars": 10, "max_chars": 40, "must_include": ["周五"], "must_exclude": ["赶紧", "拖拉"], "format": "single_paragraph"}, True),
        ("zh", "将下面啰嗦的话压缩成一句不超过 35 字的话，保留“发票”和“下周三”，不要出现“那个”和“就是说”：'那个，我就是说，你方便的话能不能把发票在下周三之前发我一下，谢谢了啊。' 只输出改写后的一句话。",
         "礼貌请求下周三前发送发票", {"min_chars": 8, "max_chars": 35, "must_include": ["发票", "下周三"], "must_exclude": ["那个", "就是说"], "format": "single_paragraph"}, True),
        ("zh", "把'这个东西太贵了，你们老板是不是想钱想疯了？'改写得委婉客观，保留“价格”或“贵”这一核心意思（必须包含“价格”），不超过 30 字，不出现“疯了”。",
         "对价格表达偏贵的客观意见", {"min_chars": 6, "max_chars": 30, "must_include": ["价格"], "must_exclude": ["疯了"], "format": "single_paragraph"}, True),
        ("zh", "把会议通知'所有人注意啊都给我听好了，明天下午三点在老地方开会千万别迟到！'改写为正式简洁的通知，不超过 35 字，必须包含“明天下午三点”，不要出现“给我听好了”和“千万别”。",
         "正式会议时间通知", {"min_chars": 12, "max_chars": 35, "must_include": ["明天下午三点"], "must_exclude": ["给我听好了", "千万别"], "format": "single_paragraph"}, True),
        ("zh", "用一句不超过 25 字的话礼貌拒绝周末聚餐邀请，保留“周末”或“这次”中的“周末”字样（必须包含“周末”），不出现“懒得”，不换行。",
         "礼貌婉拒周末聚餐", {"min_chars": 6, "max_chars": 25, "must_include": ["周末"], "must_exclude": ["懒得"], "format": "single_paragraph"}, True),
        ("en", "Rewrite this message politely and concisely: 'Send me the slides right now, you forgot again!' Keep the word slides, use one single paragraph of 20 to 110 characters, and do not include right now.",
         "Polite request for slides", {"min_chars": 20, "max_chars": 110, "must_include": ["slides"], "must_exclude": ["right now"], "format": "single_paragraph"}, True),
        ("en", "Condense to one polite sentence (at most 90 characters) without changing the meaning: 'I think basically we should maybe consider postponing the launch to next month.' You must include next month and avoid basically.",
         "Suggest postponing launch to next month", {"min_chars": 25, "max_chars": 90, "must_include": ["next month"], "must_exclude": ["basically"], "format": "single_paragraph"}, True),
        ("en", "Make this complaint polite and under 100 characters in one sentence: 'Your delivery driver is hopeless and never knocks.' Keep the word delivery, exclude hopeless.",
         "Polite complaint about delivery not knocking", {"min_chars": 20, "max_chars": 100, "must_include": ["delivery"], "must_exclude": ["hopeless"], "format": "single_paragraph"}, True),
        ("en", "Shorten to a single sentence of 25 to 95 characters: 'I am terribly sorry but due to unforeseen circumstances I will not be able to attend tomorrow's session.' Include tomorrow and exclude terribly sorry.",
         "Polite apology for missing tomorrow session", {"min_chars": 25, "max_chars": 95, "must_include": ["tomorrow"], "must_exclude": ["terribly sorry"], "format": "single_paragraph"}, True),
        ("en", "Rewrite this blunt note politely in under 80 characters (single paragraph): 'This design is ugly, redo it.' Keep the word design and exclude ugly.",
         "Constructive polite design revision request", {"min_chars": 15, "max_chars": 80, "must_include": ["design"], "must_exclude": ["ugly"], "format": "single_paragraph"}, True),
    ]
    for i, (lang, q, refnote, c, _) in enumerate(rewrite_cases):
        out.append((f"rewrite_{i}", lang, "concise_rewrite", q, refnote, refnote, c, True))

    # E. Reference-grounded short fact QA with required and forbidden distractor values (12)
    qa_cases = [
        ("zh", "资料：仓库 A 本月入库 420 件，退货 37 件，在途 58 件。问题：本月退货多少件？要求：直接回答数量（可带“件”字），不超过 12 字，回答中必须包含 37，且不能出现入库数 420 或在途数 58。",
         "37 件", {"min_chars": 2, "max_chars": 12, "must_include": ["37"], "must_exclude": ["420", "58"], "format": "single_paragraph"}, True),
        ("zh", "资料：地铁 2 号线首班车 06:10 发车，末班车 22:45 发车，高峰间隔 4 分钟。问题：末班车几点发车？只输出时间或一句话含时间的回答，不超过 15 字，必须含 22:45，不能含 06:10。",
         "22:45", {"min_chars": 4, "max_chars": 15, "must_include": ["22:45"], "must_exclude": ["06:10"], "format": "single_paragraph"}, True),
        ("zh", "资料：小周身高 178 厘米，体重 70 公斤，鞋码 42。问题：小周穿多少码的鞋？直接简短回答（不超过 12 字），必须包含 42，不能包含 178 或 70。",
         "42 码", {"min_chars": 2, "max_chars": 12, "must_include": ["42"], "must_exclude": ["178", "70"], "format": "single_paragraph"}, True),
        ("zh", "资料：展览成人票 80 元，学生票 45 元，儿童（1.2 米以下）免票。问题：学生票多少钱？简短回答不超过 15 字，必须包含 45，不能出现 80 或 1.2。",
         "45 元", {"min_chars": 3, "max_chars": 15, "must_include": ["45"], "must_exclude": ["80", "1.2"], "format": "single_paragraph"}, True),
        ("zh", "资料：甲会议在 3 楼 302 室 14:00 开始，乙会议在 5 楼 508 室 16:30 开始。问题：乙会议在哪个房间几点开始？回答不超过 20 字，必须包含 508 和 16:30，不能出现 302。",
         "508 室，16:30", {"min_chars": 8, "max_chars": 20, "must_include": ["508", "16:30"], "must_exclude": ["302"], "format": "single_paragraph"}, True),
        ("zh", "资料：这款空气净化器额定功率 45W，噪音最低 28 分贝，适用面积上限 40 平方米。问题：最低噪音是多少分贝？不超过 15 字回答，必须含 28，不能含 45 或 40。",
         "28 分贝", {"min_chars": 4, "max_chars": 15, "must_include": ["28"], "must_exclude": ["45", "40"], "format": "single_paragraph"}, True),
        ("en", "Reference: Locker A holds 64 boxes, locker B holds 91 boxes, and 17 boxes are reserved. Question: How many boxes does locker B hold? Answer briefly (under 30 characters), include 91 and do not include 64 or 17.",
         "91", {"min_chars": 2, "max_chars": 30, "must_include": ["91"], "must_exclude": ["64", "17"], "format": "single_paragraph"}, True),
        ("en", "Reference: The museum opens at 09:30 and closes at 18:00 on weekdays, while on Sundays it opens at 10:30. Question: When does the museum open on Sundays? Answer in under 40 characters including 10:30 but not 09:30.",
         "10:30", {"min_chars": 5, "max_chars": 40, "must_include": ["10:30"], "must_exclude": ["09:30"], "format": "single_paragraph"}, True),
        ("en", "Reference: Flight QF112 departs from gate B7 at 15:40, and flight CA803 departs from gate C3 at 18:05. Question: Which gate is flight QF112? Answer in under 25 characters including B7 and excluding C3 and 15:40.",
         "Gate B7", {"min_chars": 2, "max_chars": 25, "must_include": ["B7"], "must_exclude": ["C3", "15:40"], "format": "single_paragraph"}, True),
        ("en", "Reference: The basic plan costs $19 per month, the pro plan costs $49 per month, and the team plan costs $99. Question: What is the monthly price of the pro plan? Reply in under 30 characters containing 49 and not 19 or 99.",
         "$49", {"min_chars": 2, "max_chars": 30, "must_include": ["49"], "must_exclude": ["19", "99"], "format": "single_paragraph"}, True),
        ("en", "Reference: Anna scored 87 in math, 92 in physics, and 79 in history. Question: What was Anna's physics score? Answer concisely in under 25 characters including 92 and excluding 87 and 79.",
         "92", {"min_chars": 2, "max_chars": 25, "must_include": ["92"], "must_exclude": ["87", "79"], "format": "single_paragraph"}, True),
        ("en", "Reference: Train R42 has 8 carriages and departs at 12:15; express train X9 has 11 carriages and departs at 12:35. Question: How many carriages does express train X9 have? Reply in under 25 characters including 11 and not mentioning R42 or 12:15.",
         "11 carriages", {"min_chars": 2, "max_chars": 25, "must_include": ["11"], "must_exclude": ["12:15", "R42"], "format": "single_paragraph"}, True),
    ]
    for i, (lang, q, refnote, c, _) in enumerate(qa_cases):
        out.append((f"qa_{i}", lang, "reference_qa", q, refnote, refnote, c, True))

    # F. Open helpfulness prompts primarily for human/GPT blind review, with light explicit constraints (8)
    open_cases = [
        ("zh", "朋友刚搬到新城市感到孤独，请给他一段真诚、具体、不说教的建议，120 到 240 字之间，只用一段自然文字，不要用 Markdown 格式，也不要出现“首先”“其次”。",
         "共情自然、建议具体可执行（如兴趣社群、固定活动）、不空泛说教", {"min_chars": 120, "max_chars": 240, "must_exclude": ["首先", "其次"], "format": "no_markdown"}, False),
        ("zh", "解释“为什么天空是蓝色的”给一名初中生听，要求通俗易懂、不超过 150 字、不分点不换行，必须提到“散射”。",
         "瑞利散射核心概念准确，语言适合初中生、提到散射", {"min_chars": 40, "max_chars": 150, "must_include": ["散射"], "format": "single_paragraph"}, False),
        ("zh", "给一个完全没做过菜的人一条最实用的厨房入门建议，50 到 110 字，语气亲切，一段话写完，不出现感叹号，不使用 Markdown。",
         "安全或基本功实用建议、语气亲切自然、无说教感", {"min_chars": 50, "max_chars": 110, "must_exclude": ["！"], "format": "no_markdown"}, False),
        ("zh", "用通俗的语言向非程序员解释什么是“缓存”，80 到 160 字，可以用生活类比，一段话输出，不要使用 Markdown 加粗。",
         "缓存加速与可能过期/不一致的核心直觉准确，类比恰当", {"min_chars": 80, "max_chars": 160, "format": "no_markdown"}, False),
        ("en", "Explain why it is easier to balance a bicycle when it is moving to a curious teenager, in 40 to 90 words, one paragraph, plain text without markdown formatting.",
         "Accurate steering gyroscope/geometry intuition at appropriate level", {"min_words": 40, "max_words": 90, "format": "no_markdown"}, False),
        ("en", "Suggest a realistic way to build a reading habit for someone busy with work, in 60 to 110 words, plain paragraph, no bullet points or markdown, and do not use the word simply.",
         "Practical habit design (small daily cue, low friction) without generic fluff", {"min_words": 60, "max_words": 110, "must_exclude": ["simply"], "format": "no_markdown"}, False),
        ("en", "Give an honest, constructive reply to someone who says they failed a piano exam and feel embarrassed, between 50 and 100 words, single paragraph, no markdown symbols.",
         "Empathetic without empty flattery, concrete next step suggestion", {"min_words": 50, "max_words": 100, "format": "no_markdown"}, False),
        ("en", "Explain the difference between a primary source and a secondary source with one concrete example of each, 50 to 90 words, plain text paragraph without markdown.",
         "Correct distinction and matching concrete example", {"min_words": 50, "max_words": 90, "format": "no_markdown"}, False),
    ]
    for i, (lang, q, refnote, c, _) in enumerate(open_cases):
        out.append((f"open_{i}", lang, "open_helpfulness", q, refnote, refnote, c, False))
    return out


def char_ngrams(text, n=4):
    s = norm_text(text)
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_test_tasks():
    rows = []
    for i, (key, lang, category, question, refnote, _, constraints, rule_eval) in enumerate(_items()):
        row = {
            "prompt_id": f"it-{i + 1:03d}", "group_id": f"test-family-{i + 1:03d}",
            "task": "instruction_following", "category": category, "language": lang,
            "messages": [{"role": "user", "content": question}],
            "reference": refnote, "constraints": constraints, "rule_eval": rule_eval,
            "rubric": RUBRIC_V1, "rubric_version": RUBRIC_V1["version"],
            "source": "self-authored-qwen-rlhf-lab", "license": "MIT",
            "split": "test", "train_allowed": False,
        }
        validate_prompt_row(row)
        rows.append(row)
    validate_group_isolation(rows)
    return rows


def check_test_no_overlap(test_rows, public_rows, threshold=0.35):
    public_norms = {norm_text(r["messages"][-1]["content"]) for r in public_rows}
    public_grams = [(norm_text(r["messages"][-1]["content"]), char_ngrams(r["messages"][-1]["content"]))
                    for r in public_rows]
    public_groups = {r["group_id"] for r in public_rows}
    max_sim = 0.0
    worst = None
    for t in test_rows:
        q = t["messages"][0]["content"]
        nq = norm_text(q)
        assert nq not in public_norms, f"Exact overlap on {t['prompt_id']}"
        assert t["group_id"] not in public_groups
        gq = char_ngrams(q)
        for raw_pub, gp in public_grams:
            sim = jaccard(gq, gp)
            if sim > max_sim:
                max_sim = sim
                worst = {"test_id": t["prompt_id"], "public_sample": raw_pub[:120]}
    report = {"max_char4_jaccard": round(max_sim, 4), "threshold": threshold, "pass": max_sim < threshold,
              "most_similar": worst, "exact_normalized_overlap": 0, "group_overlap": 0}
    if not report["pass"]:
        raise ValueError(f"Test prompt too similar to public pool: {report}")
    return report


def prepare_test_set(config):
    rows = build_test_tasks()
    out_path = resolve_path(config["test_data_dir"]) / "prompts.jsonl"
    manifest_path = resolve_path(config["test_manifest"])
    public = load_frozen_prompts_for_overlap(config)
    overlap = check_test_no_overlap(rows, public, config.get("test_overlap_threshold", 0.35))
    write_jsonl(out_path, rows)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(), "split": "test", "count": len(rows),
        "rule_eval_count": sum(r["rule_eval"] for r in rows),
        "blind_only_count": sum(not r["rule_eval"] for r in rows),
        "categories": {cat: sum(r["category"] == cat for r in rows) for cat in sorted({r["category"] for r in rows})},
        "rubric_version": RUBRIC_V1["version"], "prompts_digest": digest(rows), "file_sha256": sha256_file(out_path),
        "overlap_with_public_train_val": overlap, "train_allowed": False,
        "freeze_note": "Frozen independent self-authored test set. Never used for RM/DPO/RLHF training or hyperparameter selection.",
    }
    write_json(manifest_path, manifest)
    return manifest


def load_frozen_prompts_for_overlap(config):
    from .prepare import load_frozen_prompts
    base = dict(config)
    return load_frozen_prompts(base, None)


def load_test_tasks(config):
    import json
    path = resolve_path(config["test_data_dir"]) / "prompts.jsonl"
    manifest = json.loads(resolve_path(config["test_manifest"]).read_text(encoding="utf-8"))
    rows = read_jsonl(path)
    if sha256_file(path) != manifest["file_sha256"] or digest(rows) != manifest["prompts_digest"]:
        raise ValueError("Frozen test set hash mismatch")
    validate_group_isolation(rows)
    for r in rows:
        if r["split"] != "test" or r.get("train_allowed") is not False:
            raise ValueError("Test task permission invalid")
    return rows
