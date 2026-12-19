"""A second input distribution for untimed PV tests. No external data or network."""

from random import Random


def records():
    rng = Random(91020261219)
    places = [
        "青河",
        "长桥",
        "和谐",
        "育林",
        "柏山",
        "北园",
        "北湾",
        "枫林",
        "九曲",
        "猫岭",
        "金沙",
        "北塘",
    ]
    reasons = [
        "采样时钟重新对齐",
        "调整了传感器的安装方位",
        "遇到局部降雨",
        "电表读数延时上报",
        "完成了现场抄表",
        "完成远程校准",
        "数据已通过双人核验",
        "临时接入移动电源",
    ]
    events = ["设备巡检", "演练排程", "测量对照", "档案整理", "异常复核"]
    conditions = ["晴", "多云", "小雨", "大风", "有雾", "间歇降雨"]
    lines = [
        "请阅读以下虚构的气象观测记录，统计各个站点的温度范围。若有缺测时段，单独列出。"
    ]
    for n in range(600):
        day, hour = divmod(n, 24)
        stamp = f"九月{day + 1}日{hour:02d}时"
        site, weather, reason, event = (
            rng.choice(items) for items in (places, conditions, reasons, events)
        )
        temp = rng.randint(140, 320) / 10
        code = rng.randrange(10000, 99000)
        wind, span = rng.randrange(20), rng.randrange(5, 45)
        lines.append(
            rng.choice(
                [
                    f"{stamp}，{site}站{weather}，温度为{temp}摄氏度。{event}期间{reason}。本次记录号{code}。",
                    f"{event}编号{code}。{site}在{stamp}记录到的风速为每秒{wind}米，天气{weather}。由于{reason}，缺测了{span}分钟。",
                    f"[{stamp} / {site}] T={temp}°C，风速{wind} m/s。经复查，{reason}，记录保留。",
                    f"在{site}观测点，{stamp}的温度为{temp}度，较上一时段变化{rng.choice([-1, 1]) * wind / 10}度。天空{weather}，{reason}。",
                    f"{code},{site},{stamp},{temp},{wind},{weather},{event}",
                ]
            )
        )
    return "\n".join(lines)


def tokens(count):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("/models/int8/tokenizer.json")
    ids = tok.encode(records(), add_special_tokens=False).ids
    assert len(ids) > 512 and tok.token_to_id("<|im_end|>") not in ids
    return (ids * ((count + len(ids) - 1) // len(ids)))[:count]


def code_prompt(count):
    """Previously unseen synthetic Python and English text, with a domain shift."""
    from tokenizers import Tokenizer

    rng = Random(41435833)
    tok = Tokenizer.from_file("/models/int8/tokenizer.json")
    sections = [
        (
            "Review this collection of generated tests for a small warehouse simulator. "
            "Each state lists quantities on the shelves after a delivery.\n"
        ),
        "def apply(stock, delta):\n    return [max(a+b, 0) for a, b in zip(stock, delta)]\n",
    ]
    for index in range(480):
        size = rng.randrange(5, 12)
        stock = [rng.randrange(0, 128) for _ in range(size)]
        changes = [rng.randrange(-24, 41) for _ in range(size)]
        end = [max(a + b, 0) for a, b in zip(stock, changes)]
        sections.append(
            f"def test_batch_{index:03d}():\n"
            f"    before = {stock}\n    deliveries = {changes}\n"
            f"    expected = {end}\n    assert apply(before, deliveries) == expected\n"
        )
    ids = tok.encode("\n".join(sections), add_special_tokens=False).ids
    suffix = tok.encode(
        "\nDescribe how this function handles negative inventory and name one uncovered test case.\n",
        add_special_tokens=False,
    ).ids
    assert len(ids) > count > len(suffix) and tok.token_to_id("<|im_end|>") not in ids
    return ids[: count - len(suffix)] + suffix


def shift_prompt(count):
    """Fixed held-back test. The data format switches at the 8K boundary.

    Chosen after freezing prefix_v.py and the candidate binary, before any
    full-model prefix-V tests were inspected. Keep both the seed and order.
    """
    from tokenizers import Tokenizer

    assert count == 32768
    tok = Tokenizer.from_file("/models/int8/tokenizer.json")
    rng = Random(871645109)
    prefix = ["以下是虚构的图书馆工作记录及机器生成的索引，请读完再回答。"]
    authors = ["许晴川", "邵文山", "王映冬", "姚晨露", "周小雨", "赵谷风", "吕秋桥"]
    fields = ["现代建筑", "天文观测", "航运史", "山地地理", "淡水鱼类", "公共艺术"]
    for i in range(340):
        event = rng.choice(("重印", "修订", "馆藏整理", "校对", "重编索引"))
        title = f"{rng.choice(fields)}与{rng.choice(fields)}"
        person = rng.choice(authors)
        prefix.append(
            rng.choice(
                (
                    f"秋季新书会讨论了{person}主编的《{title}》，本次{event}主要补齐了附图。计划邀请读者试读。",
                    f"分馆来信提到《{title}》的{event}工作进展顺利。{person}已核实所有缺页，建议重新装订。",
                    f"周末活动记录。应读者要求，馆员{person}为《{title}》补充了三张插图的说明。{event}工作暂缓。",
                )
            )
        )
    rows = ["# Catalog delivery status, multiple data formats\n"]
    for i in range(1500):
        item = rng.randrange(100000, 1000000)
        shelf = rng.choice(("AC", "B3", "TL", "East", "RV", "K1"))
        alias = rng.choice(("lake", "globe", "voice", "hall", "maps", "urban-design"))
        status = rng.choice(("in_transit", "archived", "reserved", "available"))
        rows.append(
            rng.choice(
                (
                    f'{{"id":{item},"ref":"{shelf}/{i}","name":"{alias}","status":"{status}","copies":{rng.randrange(100)}}}',
                    f"| {i} | {shelf} | {item} | {alias} | {status} | {rng.randrange(100, 19000)} |",
                    f"INSERT INTO catalog VALUES ({i}, {item}, '{shelf}', '{alias}', '{status}');",
                )
            )
        )

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    first = encode("\n".join(prefix))
    tail = encode("\n" + "\n".join(rows))
    end = encode(
        "\nBriefly describe the formats used in this catalog, then show a short example of a consistent record.\n"
    )
    assert len(first) > 8192 and len(tail) > count - 8192 > len(end)
    result = first[:8192] + tail[: count - 8192 - len(end)] + end
    assert len(result) == count and tok.token_to_id("<|im_end|>") not in result
    return result
