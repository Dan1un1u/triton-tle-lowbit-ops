"""Complete the three-factor screen while retaining the original generator."""

from hashlib import sha256
from pathlib import Path

# Keep v1's source fingerprint intact. These aliases only combine existing
# probes, none changes the reduction tree or the phase mapping.
EXTRA = {
    "offset_shift": ("offset", "shift"),
    "rows16_shift": ("rows16", "shift"),
    "offset_rows16": ("offset", "rows16"),
    "fast3": ("offset", "rows16", "shift"),
}


def register():
    import vector_study

    for key, group in EXTRA.items():
        assert all(vector_study.CASES[name] == (name,) for name in group)
        assert vector_study.CASES.setdefault(key, group) == group
    return vector_study.CASES


def definitions(probes):
    cases = register()
    if not any(name in EXTRA for name in probes):
        return None
    return {
        "source": sha256(
            Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "cases": {name: list(cases[name]) for name in probes},
    }


def verify(config):
    assert definitions(config["vector_study"]) == config.get("interactions")
