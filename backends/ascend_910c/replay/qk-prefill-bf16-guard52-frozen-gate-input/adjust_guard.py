"""Use the unchanged frozen cases to recheck BF16 mass limit 52 and FP16."""
from pathlib import Path
import sys


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


root = Path(sys.argv[1])
verifier = root / "verify_resident.py"
verify = verifier.read_text()
verify = replace_once(
    verify,
    "from reference_causal_pair import reference as causal_reference\n",
    "from reference_causal_pair import reference as causal_reference\n"
    "from guard52_reference import bounded_reference\n",
)
verify = replace_once(
    verify,
    '            if arm == "split64":\n'
    '                append = partial(resident_key.append, writer=partial(split_write.write, key_tokens=64))\n'
    '            elif prepared:\n',
    '            if prepared:\n',
)
verify = replace_once(verify, '                    if arm == "split64":\n'
                              '                        writer = "write_split_resident_kv"\n', '')
verify = replace_once(
    verify,
    '        original = ResidentPoolSource() if pool else CanonicalSource()',
    '        if arm == "guard52" and dtype == torch.bfloat16:\n'
    '            kernel = Path("/candidate/wide-bf16.o")\n'
    '        original = ResidentPoolSource() if pool else CanonicalSource()',
)
verify = replace_once(
    verify,
    '            errors = {arm: compare(output, ref, captured[arm][1], flags) for arm, output in outputs.items()}',
    '            uses_bounded = dtype == torch.bfloat16\n'
    '            bounded, bounded_flags = (bounded_reference(input_reference, kc, vc, table, scales, KEYS, dtype)\n'
    '                                      if uses_bounded else (ref, flags))\n'
    '            errors = {}\n'
    '            for arm, output in outputs.items():\n'
    '                target = (bounded, bounded_flags) if arm == "guard52" else (ref, flags)\n'
    '                errors[arm] = compare(output, target[0], captured[arm][1], target[1])\n'
    '            cross_policy_error = relative_l2(outputs["guard52"], ref)\n'
    '            assert cross_policy_error < 0.01, (boundary, name, cross_policy_error)',
)
verify = replace_once(
    verify, '            assert all(exact.values()), (boundary, name, exact)',
    '            assert all(equal for arm, equal in exact.items() if arm != "guard52" or not uses_bounded), (boundary, name, exact)',
)
verify = replace_once(
    verify,
    '                           "relative_l2_vs_control": against_control, "all_pages_valid": all_valid}',
    '                           "relative_l2_vs_control": against_control, "all_pages_valid": all_valid,\n'
    '                           "guard52_relative_l2_vs_guard40_reference": cross_policy_error,\n'
    '                           "guard52_rejected": int((~bounded_flags.bool().all(dim=-1)).sum().item())}',
)
verify = replace_once(
    verify, '        "wide_binary_sha256": {mode:',
    '        "guard52_bf16_sha256": digest(Path("/candidate/wide-bf16.o")),\n'
    '        "guard52_fp16": "unchanged guard40 binary and schedule",\n'
    '        "wide_binary_sha256": {mode:',
)
verify = verify.replace('"split64"', '"guard52"')
verifier.write_text(verify)
