import hashlib
import random
from collections import Counter, defaultdict


def norm_text(text):
    return " ".join(text.lower().split()).strip()


def simhash64(text):
    norm = norm_text(text)
    grams = [norm[i:i + 3] for i in range(max(1, len(norm) - 2))] if len(norm) >= 3 else [norm]
    vec = [0] * 64
    for g in grams:
        h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little")
        for b in range(64):
            vec[b] += 1 if (h >> b) & 1 else -1
    out = 0
    for b in range(64):
        if vec[b] > 0:
            out |= (1 << b)
    return out


def hamming64(a, b):
    return (a ^ b).bit_count()


def near_duplicate_filter(items, text_key, threshold=4, window=40):
    """Deterministic near-duplicate removal over 64-bit simhash of text_key."""
    keyed = [(simhash64(it[text_key]), i, it) for i, it in enumerate(items)]
    keyed.sort(key=lambda x: (x[0], x[1]))
    kept_indices = set()
    blocked = set()
    for pos, (_, idx, item) in enumerate(keyed):
        if idx in blocked:
            continue
        kept_indices.add(idx)
        lo = max(0, pos - window)
        hi = min(len(keyed), pos + window + 1)
        h = keyed[pos][0]
        for other_pos in range(lo, hi):
            other_idx = keyed[other_pos][1]
            if other_idx not in kept_indices and hamming64(h, keyed[other_pos][0]) <= threshold:
                blocked.add(other_idx)
    return [it for i, it in enumerate(items) if i in kept_indices]


def group_aware_split(rows, train_target, val_target, seed):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group_id"]].append(row)
    groups = sorted(by_group)
    rng = random.Random(seed)
    rng.shuffle(groups)
    train_groups, val_groups = set(), set()
    train_n, val_n = 0, 0
    for g in groups:
        n = len(by_group[g])
        if train_n < train_target:
            train_groups.add(g)
            train_n += n
        elif val_n < val_target:
            val_groups.add(g)
            val_n += n
        else:
            break
    if train_n < train_target or val_n < val_target:
        raise ValueError(f"Insufficient groups after cleaning: train={train_n}, val={val_n}")
    assert not (train_groups & val_groups)
    selected = [row for row in rows if row["group_id"] in (train_groups | val_groups)]
    for row in selected:
        row["split"] = "train" if row["group_id"] in train_groups else "val"
        row["train_allowed"] = row["split"] == "train"
    counts = Counter(r["split"] for r in selected)
    return selected, counts, {"train": len(train_groups), "val": len(val_groups)}
