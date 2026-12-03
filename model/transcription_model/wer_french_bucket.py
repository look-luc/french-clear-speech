import random
import re

from french_words import DEFAULT_FRENCH_PHONETIC_MAP, FRENCH_FILLERS


def normalize_words(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s'àâäéèêëîïôöùûüç-]", " ", text.lower())
    cleaned = cleaned.replace("'", " ")
    return [tok for tok in cleaned.split() if tok]

def levenshtein_word_distance(ref_words: list[str], hyp_words: list[str]) -> tuple[int, int, int, int]:
    """Returns (substitutions, deletions, insertions, distance) via Wagner-Fischer."""
    m = len(ref_words)
    n = len(hyp_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    op = [[""] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = i
        op[i][0] = "D"
    for j in range(1, n + 1):
        dp[0][j] = j
        op[0][j] = "I"

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                op[i][j] = "M"
            else:
                sub_cost = dp[i - 1][j - 1] + 1
                del_cost = dp[i - 1][j] + 1
                ins_cost = dp[i][j - 1] + 1
                best = min(sub_cost, del_cost, ins_cost)
                dp[i][j] = best
                if best == sub_cost:
                    op[i][j] = "S"
                elif best == del_cost:
                    op[i][j] = "D"
                else:
                    op[i][j] = "I"

    i, j = m, n
    subs = dels = ins = 0
    while i > 0 or j > 0:
        move = op[i][j]
        if move == "M" or move == "S":
            if move == "S":
                subs += 1
            i -= 1
            j -= 1
        elif move == "D":
            dels += 1
            i -= 1
        elif move == "I":
            ins += 1
            j -= 1

    return subs, dels, ins, dp[m][n]

def compute_wer(ref_text: str, hyp_text: str) -> float:
    ref_words = normalize_words(ref_text)
    hyp_words = normalize_words(hyp_text)
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    _, _, _, dist = levenshtein_word_distance(ref_words, hyp_words)
    return dist / len(ref_words)

def perturb_french_wer_bucket(
    text: str,
    min_wer: float,
    max_wer: float,
    seed: int = 42,
    phonetic_map: dict[str, list[str]] | None = None,
) -> dict[str, object]:
    """Perturbs French text with phonetic substitutions first, then tunes to [min_wer, max_wer]."""
    rng = random.Random(seed)
    pmap = phonetic_map if phonetic_map is not None else DEFAULT_FRENCH_PHONETIC_MAP
    orig_words = text.split()
    if not orig_words:
        return {
            "perturbed_text": text,
            "actual_wer": 0.0,
            "target_min_wer": min_wer,
            "target_max_wer": max_wer,
            "seed": seed,
        }

    target_mid = (min_wer + max_wer) / 2.0
    cur_words = list(orig_words)

    # Pass 1: Phonetic substitutions on matching tokens
    for idx, tok in enumerate(cur_words):
        norm = re.sub(r"[^\wàâäéèêëîïôöùûüç-]", "", tok.lower())
        if norm in pmap and rng.random() < max(target_mid, 0.25):
            replacement = rng.choice(pmap[norm])
            if tok[:1].isupper():
                replacement = replacement.capitalize()
            cur_words[idx] = replacement

    # Pass 2: Increase WER if below min_wer
    max_steps = len(orig_words) * 6 + 15
    steps = 0
    while compute_wer(text, " ".join(cur_words)) < min_wer and steps < max_steps:
        if not cur_words:
            cur_words.append(rng.choice(FRENCH_FILLERS))
        else:
            pos = rng.randrange(len(cur_words))
            norm = re.sub(r"[^\wàâäéèêëîïôöùûüç-]", "", cur_words[pos].lower())
            if norm in pmap and cur_words[pos].lower() != rng.choice(pmap[norm]):
                cur_words[pos] = rng.choice(pmap[norm])
            else:
                action = rng.choice(["sub", "ins", "del"])
                if action == "sub":
                    cur_words[pos] = f"{cur_words[pos]}s" if not cur_words[pos].endswith("s") else cur_words[pos][:-1]
                elif action == "ins":
                    cur_words.insert(pos, rng.choice(FRENCH_FILLERS))
                elif action == "del" and len(cur_words) > 1:
                    cur_words.pop(pos)
        steps += 1

    # Pass 3: Decrease WER if above max_wer
    while compute_wer(text, " ".join(cur_words)) > max_wer and len(cur_words) > 1 and steps < max_steps * 2:
        pos = rng.randrange(len(cur_words))
        if pos < len(orig_words) and cur_words[pos] != orig_words[pos]:
            cur_words[pos] = orig_words[pos]
        else:
            cur_words.pop(pos)
        steps += 1

    perturbed_text = " ".join(cur_words)
    return {
        "perturbed_text": perturbed_text,
        "actual_wer": compute_wer(text, perturbed_text),
        "target_min_wer": min_wer,
        "target_max_wer": max_wer,
        "seed": seed,
    }
