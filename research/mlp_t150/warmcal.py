"""Independent placement calibration. Only the first warmup chunk is relevant.

No prompts, answers, scores or precomputed expert counts from the downstream
panels are used here. Changing these tokens only selects *where* a weight is
read, never whether the expert is active. Keep the frozen random suffix.
"""

import random


def warmup_ids(tok, original, text_only=False):
    assert len(original) == 32768
    rng = random.Random(4937217)
    districts = "Riverwood Hillfield Westmoor Salton Parkford Lakeside Southbank Eastmere Chesterbridge Crossmount".split()
    subjects = (
        "harbour",
        "northern library",
        "narrow gauge railway",
        "market hall",
        "science museum",
        "historical society",
        "theatre",
        "football club",
        "university",
        "central park",
        "waterway",
        "publishing house",
        "town council",
        "choir",
        "academy",
        "main bridge",
    )
    names = "Gladys Robin William Anne Hazel Claire Hugo Oliver Kirsten Richard Lauren Jamie Liam Sophia Anita Jordan".split()
    towns = "清河 云城 上石 柳溪 桥东 桃源 东园 池州 西岭 余山 石林 青城".split()
    work = "修复堤岸 调查珍稀鸟类 改建车站 扩建图书馆 测量湿地面积 更新照明设施 复核水位记录 清理运河".split()
    english = []
    chinese = []
    table = []
    for j in range(512 if text_only else 240):
        town, other = rng.sample(districts, 2)
        name, assistant = rng.sample(names, 2)
        a, b = rng.sample(subjects, 2)
        year = rng.randint(1770, 1945)
        number = rng.randint(5, 523)
        english.append(
            rng.choice(
                [
                    f"The {a} in {town} first opened in {year}. After the floods of {year + 9}, its collection went to {other}, where it remained until the new {b} was ready.",
                    f"{name} started collecting records for the {town} {a} in {year}. A few years later, {assistant} came from {other} and recorded nearly {number} interviews for the residents of both towns.",
                    f"During the summer of {year}, staff from the {a} met in {town}. Work on the nearby {b} had begun three years earlier. The director, {assistant}, was born near {other} and moved to the area at the age of {number % 20 + 7}.",
                    f"Who was responsible for the {a} during the reconstruction of {town} in {year}? According to a local newspaper, {name} and {assistant} shared the work, while the regional office in {other} supplied the equipment.",
                ]
            )
        )
        chinese.append(
            f"{year + 80}年，{rng.choice(towns)}开始{rng.choice(work)}。工作人员走访了{number}户居民，并将记录送到{rng.choice(towns)}复核。"
        )
        value = rng.randint(100000, 999999)
        table.append(
            [
                f"Station {j:04d}   sample {value}",
                f"第{j:04d}组，测量编号 {value}。",
                f'<data id="{j:04d}" sample="{value}"/>',
            ][j % 3]
        )

    def encode(rows, n):
        ids = tok.encode("\n".join(rows), add_special_tokens=False)
        assert len(ids) >= n
        return ids[:n]

    if text_only:
        prefix = encode(english, 8192)
    else:
        prefix = encode(english, 4096) + encode(chinese, 1024) + encode(table, 3072)
    assert len(prefix) == 8192
    return prefix + original[len(prefix) :]
