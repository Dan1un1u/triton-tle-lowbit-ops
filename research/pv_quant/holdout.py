"""A deterministic structured 32K input. No archived prompt or user data is used."""

import random


def prompt(tokenizer):
    rng = random.Random(216431)
    rows = [
        "整理以下各站的设备巡检笔记。稍后会要求查找其中的一条记录。\n",
    ]
    stations = ("河畔", "东城", "林湖", "湖滨", "花园", "新桥", "江东", "山北")
    parts = ("进水阀", "液压泵", "重力传感器", "气压计", "滤网", "流量计", "温度计")
    actions = ("校准完毕", "需要复检", "停机等待新配件", "清洁后恢复", "同步到数据中心")
    for i in range(1500):
        station, part, action = (
            rng.choice(stations),
            rng.choice(parts),
            rng.choice(actions),
        )
        value = rng.randrange(1000, 9999)
        rows.append(
            f"第{i:04d}号记录。{station}站的{part}，读数为{value}，相对上次变化了{rng.randrange(-9, 10)}。处理结果为{action}。\n"
        )
    intro = tokenizer.encode("".join(rows), add_special_tokens=False)
    question = tokenizer.encode(
        "\n请逐条列出第0073号和第0223号记录中的站名、设备名和读数。\n",
        add_special_tokens=False,
    )
    assert len(intro) > 32768
    return intro[: 32768 - len(question)] + question


def tokens():
    from transformers import AutoTokenizer

    return prompt(AutoTokenizer.from_pretrained("/models/float", local_files_only=True))


def source_prompt(tokenizer):
    """Deterministic fourth prompt from the unmodified, pinned handoff scripts."""
    from pathlib import Path

    base = Path(__file__).resolve().parent
    if (base / "source_fixture").is_dir():
        base = base / "source_fixture"
    names = (
        "t150_prefill_attention.py",
        "t150_decode_attention.py",
        "int8_gemm.py",
        "t150_moe.py",
        "bench_t150_moe.py",
        "bench_gemm.py",
        "validate_t150_portable.py",
        "vllm_t150_ixformer.py",
        "analyze_decode_profile.py",
        "bench_e2e.py",
        "bench_fixed_request.py",
        "bench_t150_gate_prod_audit.py",
        "bench_t150_rms_pack_prod.py",
    )
    context = "".join(
        f"\n## {name}\n" + (base / name).read_text(encoding="utf-8") for name in names
    )
    task = "\nSummarize the attention kernels above, including their inputs, internal data types and major steps.\n"
    text = tokenizer.encode(context, add_special_tokens=False)
    end = tokenizer.encode(task, add_special_tokens=False)
    assert len(text) >= 32768, len(text)
    return text[: 32768 - len(end)] + end


def source_tokens():
    from transformers import AutoTokenizer

    return source_prompt(
        AutoTokenizer.from_pretrained("/models/float", local_files_only=True)
    )


# An independent, fixed suite. Do not use it to choose layers, page widths,
# rounding offsets, or thresholds. Each trace is a diagnostic, not a task score.
ADDITIONAL = (
    "transit",
    "markup",
    "fieldnotes",
    "inventory",
    "equations",
    "eventlog",
    "poems",
    "sequence",
)


def validation_prompts():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("/models/float", local_files_only=True)
    rng = random.Random(721038)
    cities = (
        "Irving",
        "Mason",
        "Cedar",
        "Union",
        "Eagle",
        "Pine",
        "Ellis",
        "Madison",
        "Hill",
    )
    colors = ("red", "blue", "amber", "green", "pink", "purple")
    conditions = (
        "fog",
        "sleet",
        "heavy rain",
        "clouds",
        "drizzle",
        "clear skies",
        "crosswinds",
    )
    places = ("砂洲", "麦田", "石桥", "池塘", "红树林", "山坡", "木栈道", "林间空地")
    birds = ("麻雀", "画眉", "白鹭", "燕子", "翠鸟", "布谷鸟", "乌鸫")
    payload = {k: [] for k in ADDITIONAL}
    for i in range(2400):
        a, b, c = rng.sample(cities, 3)
        color = rng.choice(colors)
        condition = rng.choice(conditions)
        m, j, u, t = rng.sample(range(11, 9999), 4)
        payload["transit"].append(
            f"Run {i:04d} departed {a} via {b}. Under {condition}, the train reached {c} at {m % 24:02d}:{j % 60:02d} with {u % 450} passengers.\n"
        )
        payload["markup"].append(
            f'<node id="{i}" color="{color}" level="{u % 32}"><edge from="{a}" to="{b}">{j}</edge><capacity>{t}</capacity></node>\n'
        )
        payload["fieldnotes"].append(
            f"观察笔记第{i}条。清晨，我在{rng.choice(places)}附近看到{m % 17 + 1}只{rng.choice(birds)}。第一次记录是{t % 24}时{j % 60}分。它们后来朝{rng.choice(places)}飞去。\n"
        )
        payload["inventory"].append(
            f"| SCT-{i:04d} | {a} | {color} | {m} | {u} | {t} |\n"
        )
        payload["equations"].append(
            f"f_{i}(x) = {m} * x^2 + {u} * x - {t}.  g_{i}(x) = {j} * x + {t}.\n"
        )
        payload["eventlog"].append(
            f'{i} {m % 24:02d}:{u % 60:02d}:{j % 60:02d} {a} {color} prev={i - 1} value={t} reason="{condition}" status={rng.choice(("READY", "ACTIVE", "DONE", "REVIEW"))}\n'
        )
        payload["poems"].append(
            f"第{i}节\n{rng.choice(places)}上飘过一团云，{rng.choice(birds)}又飞过{rng.choice(places)}。\n落日把{rng.choice(places)}照亮，有人在{rng.choice(places)}等你。\n"
        )
        payload["sequence"].append(f"{i:04d} / {m:04d} / {t:04d} / {u:04d} / {j:04d}\n")
    prompts = (
        "For runs 0071, 0164, and 0327, give the route, weather and passenger count as a Markdown table.",
        "Write a streaming parser in Python that prints the total capacity for each color. Include sample output for nodes 14 and 237.",
        "请把第93条和第342条观察笔记合并为一段连贯的叙述，不要虚构观察内容。",
        "The columns are SKU, region, color, sold, held, and received. Translate rows 0021 through 0024 to CSV, then explain how to group by region.",
        "Use the coefficients of f_27 and g_190 to derive the derivative of f_27(g_190(x)). Show the intermediate steps.",
        "Explain how you would detect consecutive REVIEW events. Demonstrate on the first five event IDs and then give pseudocode.",
        "选取第47节和第203节中的意象写一首六行的诗，并解释你选择这些意象的原因。",
        "The leftmost field is a record number. Return the four fields for 0117 and 0483 as JSON arrays. Explain how to split the records.",
    )
    result = []
    for name, question in zip(ADDITIONAL, prompts, strict=True):
        rows = tok.encode("".join(payload[name]), add_special_tokens=False)
        query = tok.encode("\n" + question + "\n", add_special_tokens=False)
        assert len(rows) > 32768
        result.append((name, rows[: 32768 - len(query)] + query))
    return tuple(result)


# Fixed before comparing any of the kernels on this suite.
CODE_NAMES = tuple(f"stdlib-{i:02d}" for i in range(24))


def code_windows(tok, root):
    """Disjoint, unmodified next-token spans of CPython 3.12 standard library.

    Only standard modules in the pinned image are read. Never read local user
    scripts or import these modules. No text is included in the benchmark logs.
    """
    packages = (
        "asyncio",
        "collections",
        "email",
        "logging",
        "unittest",
        "tkinter",
        "xml",
        "importlib",
        "concurrent",
        "json",
        "tomllib",
        "zoneinfo",
        "multiprocessing",
    )
    modules = (
        "argparse",
        "ast",
        "calendar",
        "configparser",
        "contextlib",
        "copy",
        "csv",
        "dataclasses",
        "datetime",
        "difflib",
        "dis",
        "doctest",
        "enum",
        "filecmp",
        "fnmatch",
        "fractions",
        "functools",
        "heapq",
        "inspect",
        "locale",
        "numbers",
        "operator",
        "pathlib",
        "pickletools",
        "platform",
        "plistlib",
        "pprint",
        "pydoc",
        "queue",
        "shutil",
        "statistics",
        "string",
        "tarfile",
        "textwrap",
        "timeit",
        "traceback",
        "typing",
        "types",
        "warnings",
        "wave",
        "weakref",
        "_pydecimal",
    )
    paths = [root / (m + ".py") for m in modules]
    for package in packages:
        paths.extend(sorted((root / package).rglob("*.py")))
    paths = [x for x in paths if x.is_file() and not x.is_symlink()]
    assert len(paths) == len(set(paths))
    random.Random(30190519).shuffle(paths)
    step = 32768 + 128
    carry = []
    batches = []
    for path in paths:
        carry.extend(
            tok.encode(
                path.read_text(encoding="utf-8") + "\n", add_special_tokens=False
            )
        )
        while len(carry) >= step:
            batches.append((CODE_NAMES[len(batches)], carry[:32768], carry[32768:step]))
            if len(batches) == len(CODE_NAMES):
                return batches
            carry = carry[step:]
    raise RuntimeError(f"Need {len(CODE_NAMES)} code continuations, got {len(batches)}")


def code_prompts():
    import sys
    import sysconfig
    from pathlib import Path

    from transformers import AutoTokenizer

    assert sys.version_info[:3] == (3, 12, 11)
    tok = AutoTokenizer.from_pretrained("/models/float", local_files_only=True)
    return code_windows(tok, Path(sysconfig.get_path("stdlib")))
