"""One free-generation score for 32K short-answer evaluation.

Ignore English articles, ASCII punctuation and case, then collapse whitespace.
The best EM and the best token F1 over references are reported separately.
Do not use substring matches. Do not strip an explanation or change a score
only because some other arm produced a different answer.
"""

import re
import string
from collections import Counter


def canonical(s):
    words = re.sub(
        r"\b(a|an|the)\b",
        " ",
        s.lower().translate(str.maketrans("", "", string.punctuation)),
    )
    return " ".join(words.split())


def token_f1(out, expected):
    if out == expected:
        return 1.0
    if out in {"yes", "no", "noanswer"} or expected in {"yes", "no", "noanswer"}:
        return 0.0
    left, right = out.split(), expected.split()
    both = sum((Counter(left) & Counter(right)).values())
    return 2 * both / max(len(left) + len(right), 1)


def benchmark_score(tok, tokens, answer):
    eos = tok.token_to_id("<|im_end|>")
    ids = list(tokens)
    assert len(ids) == 128 and eos is not None
    if eos in ids:
        ids = ids[: ids.index(eos)]
    out = canonical(tok.decode(ids, skip_special_tokens=False))
    assert isinstance(answer, list) and answer
    refs = [canonical(t) for t in answer]
    return {
        "correct": out in refs,
        "token_f1": max(token_f1(out, s) for s in refs),
        "response_tokens": len(ids),
    }


def grade(tok, item, ids):
    if item[0] == "lookup":
        from lookup import score

        r = score(tok, ids, item[2], item[3])
        return {
            "correct": r["exact"],
            "fields": r["correct"] / 8,
            "response_tokens": r["tokens_before_eos"],
        }
    return benchmark_score(tok.backend_tokenizer, ids, item[2])
