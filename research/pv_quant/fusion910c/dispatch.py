"""Validate paired replay evidence before promoting a variant to a live engine.

The stock C8, FP16 PV arm and B orbit8 baseline retain independent binary IDs.
A probe is compiled outside the model. No promotion of unverified graph outputs.
"""
import json
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPLAY = "c8-paged-int8-pv-replay-v11"
BUILD = "c8-paged-int8-pv-build-v12"


def safe_recipe(recipe):
    items=recipe.split("+")
    if any(k.startswith(("rows","pad","limit")) or k in ("compact","writefirst","premerge","postmerge","presum","postsum") for k in items):
        raise ValueError("Wide scheduling ablations remain replay-only")
    if "no-" in recipe or set(items).intersection({"fastsum","cp","wide"}):
        raise ValueError("Replay-only diagnostic, unsafe denominator, or different QK format")
    if len(items)!=len(set(items)):
        raise ValueError("Duplicate variant switch")
    if "prefix" in items and "native" not in items:
        raise ValueError("Native prefix reduction requires the fused V writer")
    if "native" in items and not {"r7","center"} <= set(items):
        raise ValueError("Fused V writer requires signed zero-centered P and a V offset")
    if "r7" in items and "center" not in items:
        raise ValueError("Nonnegative P without V compensation is limited to a replay")
    if "den" in items and "r7" not in items:
        raise ValueError("FP16 reduction needs the reduced gain")
    if "center" in items and {"r7","two","stagger","scalar"}.isdisjoint(items):
        raise ValueError("The restore offset overlaps the Orbit threshold table")


def checked(m, root, recipe, anchor, board, context, *, fp16=False):
    if fp16:
        assert context in (24576,32768) and recipe.startswith("wide+")
        safe_recipe(recipe[5:])
    else:
        safe_recipe(recipe)
    panel = root.resolve(strict=True) / REPLAY
    data = json.loads((panel/"report.json").read_bytes())
    cfg = data["config"]
    assert data["completed"] and cfg["private"] and cfg["board"]==board
    assert not cfg.get("cost_probes") and "no-" not in recipe
    assert ("wide" in recipe.split("+"))==fp16
    assert cfg["standalone_context"]==context
    assert cfg["fusion_anchor"]==anchor.name
    assert cfg["device_source"] == m.digest(panel / "input/sweep_device.py")
    controls = m.read(anchor / REPLAY / "report.json")
    for name in ("inner16","pv8","f16" if context==16384 else "s8"):
        assert controls["sha256"][name]==data["sha256"][name]
    key, = [n for n,v in cfg["variants"].items() if v["name"]==recipe]
    assert (key in cfg.get("wide_variants", []))==fp16
    obj = panel / "input" / (key+".o")
    record = cfg["variants"][key]
    assert m.digest(obj)==record["sha"]==data["sha256"][key]
    built = root.parent / record["root"] / BUILD
    assert built.parent.parent == root.parent and m.digest(built/"paged-int8-pv.o")==record["sha"]
    if "r7" in recipe.split("+"):
        for source in ("c8_band_pv_cube.cce", "c8_paged_int8_pv_cube.cce"):
            assert "copy_cbuf_to_bt(" not in (built/"input"/source).read_text()
    if "center" in recipe.split("+"):
        assert cfg["offset_source"]==m.digest(HERE / "offset_runtime.py")
    if "prefix" in recipe.split("+"):
        assert cfg["prefix_native"]==dict(source=m.digest(HERE/"sum_prefix.cce"),
            binary=m.digest(panel/"input"/"sum_prefix.o"))
    if "native" in recipe.split("+"):
        assert cfg["pack_native"]==dict(source=m.digest(HERE/"pack_edges.cce"),
            runtime=m.digest(HERE/"edge_runtime.py"),binary=m.digest(panel/"input"/"pack_edges.o"))
    if any(k.startswith("fast") and k[4:].isdigit() for k in recipe.split("+")):
        assert cfg["residual_source"]==m.digest(HERE / "residual_pack.py")
    packed = bool(set(recipe.split("+")) & {"vpack","vfast"})
    if packed:
        assert cfg["v_stage"] == m.digest(HERE/"transpose_runtime.py")
    assert set(data["ranks"])=={"0","1"}
    for rank,r in data["ranks"].items():
        assert r["stats"][key]["repeat"]
        assert r["sha256"]==controls["ranks"][rank]["sha256"]
        if packed or recipe in {"qfour","qpack","qpair","qfour+early"}:
            assert r["stats"][key]["same_as_b"]
        for case in ("normal","stress","boundary"):
            check = r[case][key]
            if fp16:
                assert check["reference"]=="f16"
            assert check["rejection_exact"] and not check["flag_diff"]
            assert check["error"]["l2"] < .01, (case, key, check["error"])
    return obj, dict(sha=record["sha"],source=root.name,recipe=recipe,build=record["root"],
                     report=m.digest(panel/"report.json"),rank_l2=[data["ranks"][k]["stats"][key]["l2"] for k in ("0","1")])


PREPARE = '''
def _prepare(shared, state, family):
    from center_runtime import Center
    from offset_runtime import Center as Residual
    values = state.fused_rope.pv_raw.view(32768, 2, 128)
    raw = state.packed[1]
    scale = state.scales[1]
    if not hasattr(shared,"fusion_buffers"):
        shared.fusion_buffers = {}
    if family not in shared.fusion_buffers:
        if family in ("stock","vpack","vfast"):
            if family=="stock":
                obj = Center(raw,scale,values)
            else:
                import transpose_runtime
                obj = transpose_runtime.Center(raw,scale,values,family=="vfast")
            import phase_pages
            phase_pages.deploy(CFG, "pv", obj)
        else:
            assert family in ("offset","signed","native","prefix") or family.startswith("fast")
            if family in ("native","prefix"):
                import edge_runtime
                cls = edge_runtime.Prefix if family=="prefix" else edge_runtime.Center
                obj=cls(raw,scale,values)
            elif family.startswith("fast"):
                import residual_pack
                obj = residual_pack.Center(raw,scale,values,int(family[4:]))
            else:
                obj = Residual(raw,scale,values,bias=family=="signed")
        for k,v in CFG["fusion_policy"]["buffers"].items():
            if v==family:
                link=PagedInt8PVLink(shared.links[k],obj.storage,scale)
                obj.bind(link,wide=k.endswith("16"))
                shared.links[k]=link
        shared.fusion_buffers[family]=obj
    else:
        obj=shared.fusion_buffers[family]
        obj.raw, obj.scale, obj.values=raw,scale,values
        obj.prepare()
        obj.write(0)
    shared.pv_center=obj
'''


def install(m, stage, bench, args, cfg, study):
    import layer_plan as policy
    plan = cfg["fusion_policy"] = dict(extra_fp=sorted(study.extra_fp),keep_orbit=sorted(study.keep_orbit),
                                        buffers=dict(pv="stock",pv16="stock",control="stock",control16="stock"),
                                        series={})
    taken=set(cfg["float_layers"])
    for group in (plan["extra_fp"],plan["keep_orbit"]):
        assert not taken.intersection(group) and set(group)<=set(range(48)) and len(set(group))==len(group)
        taken.update(group)
    assert len(taken)<48
    paths = []
    for ctx,anchor,params in [(32768,study.tail,study.variant),(16384,study.mid,study.mid_variant)]:
        if not params:
            continue
        d,r=params
        obj,entry=checked(m,Path(d),r,anchor,study.board,ctx)
        name = "mix16" if ctx==16384 else "mix"
        entry["binary"]=name
        plan["series"][str(ctx)] = entry
        if ctx==32768:
            plan["series"]["24576"]=dict(entry)
        family="stock"
        if "center" in r.split("+"):
            family="offset" if "r7" in r.split("+") else "signed"
        if "native" in r.split("+"):
            family="native"
            lib=obj.parent/"pack_edges.o"
            if (stage/lib.name).exists():
                assert m.digest(lib)==m.digest(stage/lib.name)
            else:
                shutil.copyfile(lib,stage/lib.name)
                shutil.copyfile(HERE/"edge_runtime.py",stage/"edge_runtime.py")
            entry["pack"]=m.digest(lib)
            if "prefix" in r.split("+"):
                family="prefix"
                lib=obj.parent/"sum_prefix.o"
                if (stage/lib.name).exists():
                    assert m.digest(lib)==m.digest(stage/lib.name)
                else:
                    shutil.copyfile(lib,stage/lib.name)
                entry["prefix"]=m.digest(lib)
        for pack in ("vpack","vfast","fast16","fast32","fast64","fast128"):
            if pack in r.split("+"):
                family=pack
        plan["buffers"][name]=family
        shutil.copyfile(obj,stage/(name+".o"))
        paths.append(f'        binaries["{name}"] = Path("/mid-ab/{name}.o")')
    if getattr(study,"fp16_scores",None):
        import wide_guard
        wide_guard.verify(m,study,cfg,checked)
    assert not (cfg["float_mid"] and study.mid_variant)
    for file in ("layer_plan.py","offset_runtime.py","transpose_runtime.py","residual_pack.py"):
        shutil.copyfile(HERE/file, stage/file)
    probe=stage/"live_probe.py"
    joint=stage/"c8_live_joint.py"
    m.replace_once(joint,'        binaries["control16"] = Path("/mid-ab/control16.o")',
                   '        binaries["control16"] = Path("/mid-ab/control16.o")\n'+"\n".join(paths))
    m.replace_once(joint,"('int8','inner16','guard')","('int8','inner16','guard','orbit8')")
    text = probe.read_text()
    m.replace_once(probe,text[text.index("def _prepare(shared, state):"):text.index("def _cpu(x):")],
                   "import layer_plan\n"+PREPARE+"\n")
    m.replace_once(probe,'elif mode in ("inner16", "guard"):', 'elif mode in ("inner16", "guard","orbit8"):')
    m.replace_once(probe,'    if MODE == "frozen" or not eligible(layer, context):',
                   '    custom = layer_plan.select(CFG, MODE, layer, context)\n    if MODE == "frozen" or not eligible(layer, context):')
    m.replace_once(probe,'    if context == min(CFG["contexts"]):\n        _prepare(shared, state)',
                   '''    family,prepare=layer_plan.preparation(CFG, custom, layer, context, MODE)
    if prepare:
        _prepare(shared, state, family)''')
    m.replace_once(probe,'        "inner16",\n        "guard",','        "inner16",\n        "orbit8",\n        "guard",')
    # Each timed request has a full independent hit list from both ranks.
    m.replace_once(bench,'    modes = ("frozen","inner16","int8","guard")',
                   '    import layer_plan\n    modes = ("frozen","inner16","orbit8","guard")')
    m.replace_once(bench,'("pv-int8-","pv-inner16-","pv-guard-")',
                   '("pv-int8-","pv-inner16-","pv-guard-","pv-orbit8-")')
    text=bench.read_text()
    assert text.count('("pv-inner16-", "pv-guard-")')==3
    text=text.replace('("pv-inner16-", "pv-guard-")','("pv-inner16-", "pv-guard-", "pv-orbit8-")')
    bench.write_text(text)
    check,=[s for s in text.splitlines() if "assert all(h==" in s and "s['hits']" in s]
    m.replace_once(bench,check,'            assert all(h==layer_plan.proof(pv_cfg,mode,i,c) for i,c,h in s["hits"])')
    cfg["calls_expected"]={}
    from collections import Counter
    for mode in ("guard","orbit8","inner16"):
        cfg["calls_expected"][mode]=dict(Counter(policy.select(cfg,mode,i,c) for i in range(48) for c in policy.LENGTHS))
    if plan.get("fp16_scores"):
        import wide_guard
        wide_guard.patch(m,probe,bench)
        assert policy.select(cfg,"guard",47,32768)=="control16"
    else:
        assert policy.select(cfg,"guard",47,32768)=="control"
