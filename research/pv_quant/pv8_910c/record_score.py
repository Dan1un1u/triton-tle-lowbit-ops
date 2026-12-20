def benchmark_score(tok, tokens, answer):
    """Ordered per-field accuracy. The 96 unlabelled ledgers are not scored."""
    import hashlib
    import re
    import struct

    assert len(tokens) == 128
    ids = list(tokens)
    end = tok.token_to_id("<|im_end|>")
    n = ids.index(end) if end in ids else len(ids)
    text = tok.decode(ids[:n], skip_special_tokens=True)
    code = hashlib.sha256(struct.pack(f"<{n}I", *ids[:n])).hexdigest()
    if not answer:
        return dict(correct=None, answer_sha=code, response_tokens=n)
    found = re.findall(r"(?<!\d)[0-9]{6}(?!\d)", text)
    assert len(answer) == len(set(answer)) == 8
    fields = [int(j < len(found) and found[j] == value) for j, value in enumerate(answer)]
    return dict(correct=(found == answer), answer_sha=code, response_tokens=n,
                field_mask=fields, numbers=len(found), recovered=len(set(answer) & set(found)))
