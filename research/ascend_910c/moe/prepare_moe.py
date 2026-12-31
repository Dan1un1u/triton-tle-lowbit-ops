"""Create a private MoE runner. The archived Attention is identical in every arm."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

import orbit_board

HERE = Path(__file__).resolve().parent
ATTENTION = "6592cdc84f13fea26a3470692333392fddc04efe224bae0f19ca4cf2f065e71b"
PARENT = "f62af85033c741b9819c0de4fba492ef1813218829ace52d7b663c4d67ba3414"
PREFILL_DOWN = "9f4e26d36d2c52c3335fe61cd3b07537f23a143ca850ab3504065930563b3f60"
BENCH = "bench_c8_vllm_32k.py"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def once(text, anchor, value):
    if text.count(anchor) != 1:
        raise ValueError(f"expected exactly one anchor {anchor[:90]!r}")
    return text.replace(anchor, value)


def pair_launcher(script,rounds,natural,secondary,warmups):
    """Adjust only the Docker watchdog in a private staged A/B script."""
    values=(rounds,natural,secondary,warmups)
    if any(type(n)!=int or n<0 for n in values):
        raise ValueError("invalid pair count")
    # Include engine initialization and final dump / shutdown. Preserve the
    # template for short runs and all settings inside the timed application.
    budget=max(1000,600+10*sum(values))
    return once(script,"timeout --kill-after=20s 1000s docker run",
                f"timeout --kill-after=20s {budget}s docker run")


def private_copy(config, board):
    source = config.parent
    parent = source.parent.parent
    cfg = json.loads(config.read_bytes())
    if not __debug__:
        raise RuntimeError("Python -O disables inherited C8 checks")
    if not (cfg["verified_host"] and cfg["gate_math"]["variant"] == "div"
            and cfg["reduction"]["kind"] == "scaled" and cfg["fixed_kv"]):
        raise ValueError("expected typed host, direct divide, deterministic Down and fixed KV")
    for name, pin in cfg["fusion"]["staged"].items():
        if Path(name).name != name or digest(source / name) != pin:
            raise ValueError(f"unmatched input {name}")
    for filename, pin in {
        "route-scaled.o": PREFILL_DOWN,
        "div.o": cfg["gate_math"]["binary"],
        "mix16.o": PARENT,
    }.items():
        if digest(source / filename) != pin:
            raise ValueError(f"wrong template binary {filename}")
    root = Path(tempfile.mkdtemp(prefix="quant-attention-resume-moe-", dir=parent.parent))
    for entry in parent.iterdir():
        if entry.is_symlink():
            (root / entry.name).symlink_to(entry.resolve(strict=True))
        elif entry.name in ("prefill-fixpipe", "swiglu-prefill-tile32"):
            shutil.copytree(entry, root / entry.name)
    model = root / source.parent.name
    model.mkdir()
    (model / "trajectory").symlink_to((source.parent / "trajectory").resolve(strict=True))
    (model / "w8a8").mkdir()
    out = model / source.name
    shutil.copytree(source, out)
    orbit_board.bind(out, cfg["board"], board, model=True)
    cfg["board"] = board
    return root, out, cfg


def lock_attention(cfg, binary, out):
    if digest(binary) != ATTENTION:
        raise ValueError("MoE study requires the complete Orbit bound + ZW binary")
    if cfg["mass_limits"]["wide"]["sha"] != PARENT:
        raise ValueError("expected Orbit bound (68)")
    for row in cfg["fusion_policy"]["series"].values():
        if row["binary"] != "mix16" or row["sha"] != PARENT:
            raise ValueError("unexpected Orbit layer policy")
        row["sha"] = ATTENTION
    cfg["mass_limits"]["wide"]["sha"] = ATTENTION
    shutil.copyfile(binary, out / "mix16.o")


def install_hooks(out):
    def edit(name, old, new):
        file = out / name
        file.write_text(once(file.read_text(), old, new))

    edit("runtime_overlay.py",
         "            result = init_custom(hidden_states, topk_ids, row_idx_type=1, **kwargs)",
         """            import moe_live
            result = moe_live.dispatch(call.ordinal, init_custom, hidden_states, topk_ids, kwargs)""")
    edit("gate_half_vllm_overlay.py",
         "                    scaled_weight, gain, quant, scale = self.pipeline.run(x, w, weights_scale, groups, token_scale)",
         """                    import moe_live
                    scaled_weight, gain, quant, scale = moe_live.gate(
                        layer, self.pipeline, x, w, weights_scale, groups, token_scale)""")
    edit("route_worker.py", "    answer = run(KIND, *inputs)",
         """    import moe_live
    answer = moe_live.down(ordinal, run, KIND, inputs)""")
    edit("tp_gather_sum.py", "                return baseline(partial)",
         """                import moe_live
                return moe_live.reduce(partial, baseline)""")
    edit(BENCH, "    def flagos_select_pv(self, mode):",
         """    def flagos_select_pv(self, mode, choice="base", probe="off"):
        import moe_live
        moe_live.begin(self.rank, mode, choice, probe)""")
    edit(BENCH, "        details=live_probe.status(self.rank)",
         """        import moe_live
        details=live_probe.status(self.rank)
        details["moe"] = moe_live.finish(self.rank, op.pipeline)""")
    edit(BENCH, "    def call(mode, label, audit=False, host=None, free=False):",
         """    def call(mode, label, audit=False, host=None, free=False, choice="base", probe="off"):""")
    edit(BENCH, '        enable(engine,"flagos_select_pv",mode)',
         '        enable(engine,"flagos_select_pv",mode,choice,probe)')
    # Retain all the existing live KV, Attention, routing and graph checks.
    p = out / BENCH
    text = p.read_text()
    start = text.index("    for mode in modes:\n        call(mode,")
    end = text.index('    report["kv_after"]', start)
    p.write_text(text[:start] + """    import moe_schedule
    moe_schedule.run(call, engine, report, lambda: write(output, report))
""" + text[end:])


def panel_files(panel, out, first, count, reverse):
    meta = json.loads((panel / "panel.json").read_bytes())
    if digest(panel / "questions.json") != meta["questions"]:
        raise ValueError("question manifest mismatch")
    last = first + count if count else meta["total"]
    assert 0 <= first < last <= meta["total"]
    shutil.copyfile(panel / "questions.json", out / "questions.json")
    spec = dict(meta, first=first, last=last, reverse=reverse)
    (out / "moe_panel.json").write_text(json.dumps(spec, indent=2))
    return spec


def add_panel(p):
    p.add_argument("--panel",type=Path)
    p.add_argument("--first",type=int,default=0)
    p.add_argument("--count",type=int,default=0)
    p.add_argument("--reverse", action="store_true")


def bind_mixed_down(root, out, sources, arm, parts=1, *, control=False, parent=None, meta_only=False, policy=None, same_prefill=False, blocked=False):
    """Load the measured scaled Down in guard only, keeping the base audit independent."""
    from make_columns import PINS
    if arm == "base":
        raise ValueError("mixed Prefill Down requires a distinct candidate")
    spec = root / "index.json"
    index = json.loads(spec.read_text())
    recipes = {n: sources["files"][n] for n in ("make_columns.py", "build_columns.sh")}
    extra=()
    if index["settings"].get("weight_layout"):
        cfg=index["settings"]
        load_mode=cfg.get("load_mode")
        issue=cfg.get("issue_mode")
        if blocked and (control or not policy or load_mode not in ("tiles","tileskeep")):
            raise ValueError("blocked SwiGLU requires the matched Down build")
        if load_mode or issue:
            if (load_mode and issue or cfg.get("weight_layout")!="nz-bulk" or
                    cfg.get("paired")!="reuse" or cfg.get("widths")!=[512] or not cfg.get("piped_store")):
                raise ValueError("select one compatible NZ producer experiment")
        if load_mode:
            from make_columns import LOAD_MODES, load_code
            from hashlib import sha256
            if load_mode not in LOAD_MODES or load_mode.startswith("tiles")!=blocked:
                raise ValueError("select a row-major activation load or bind its matched tiled producer")
            source=Path(__file__).with_name("nz_load.cce")
            recipes[source.name]=sources["files"][source.name]
            if digest(source)!=recipes[source.name]:
                raise ValueError("untracked load policy")
            if blocked:
                dep=source.with_name("nz_tiles.cce")
                recipes[dep.name]=sources["files"][dep.name]
                if digest(dep)!=recipes[dep.name]:
                    raise ValueError("untracked tiled address helper")
            expected=sha256(load_code(source.read_bytes(),load_mode)).hexdigest()
        else:
            recipes["nz_panel.cce"]=sources["files"]["nz_panel.cce"]
            expected=recipes["nz_panel.cce"]
        if issue:
            from issue import MODES
            if issue not in MODES:
                raise ValueError("unknown store policy")
            recipes["issue.py"]=sources["files"]["issue.py"]
            if digest(Path(__file__).with_name("issue.py"))!=recipes["issue.py"]:
                raise ValueError("store policy changed")
        if index["files"].get("w512/nz.cce")!=expected:
            raise ValueError("wrong direct NZ source")
        extra=("nz.cce","nz.bc")
    if index.get("generator") != recipes or index.get("parents") != PINS:
        raise ValueError("rebuild Down with the selected recipe and pinned IR")
    width = 2048//parts
    if width not in index["settings"]["widths"]:
        raise ValueError(f"compile the selected Down width {width}")
    sub = f"w{width}"
    for name in ("col.mlir", "store.cce", "scaled.bc", "scaled.o", "restore.cce", "restore.o", *extra):
        rel = sub + "/" + name
        if digest(root / rel) != index["files"][rel]:
            raise ValueError("modified Down artifact " + name)
    pin = index["files"][sub+"/scaled.o"]
    if parts==1 and control:
        raise ValueError("a paired Down control must use a divided output")
    if parts == 1:
        shutil.copyfile(root / sub / "scaled.o", out / "moe_mixed_down.o")
    else:
        folder = out / ("parent_parts" if control else "moe_parts")
        (folder / sub).mkdir(parents=True)
        shutil.copyfile(spec,folder / "index.json")
        for f in ("restore.o","scaled.o"):
            shutil.copyfile(root / sub / f,folder / sub / f)
    result=dict(binary=pin,reference=PREFILL_DOWN,manifest=digest(spec),parts=parts,
                restore=index["files"][sub+"/restore.o"] if parts>1 else None,
                settings=index["settings"],generator=recipes)
    if policy is not None:
        from moe_policy import describe
        if parts!=4 or index["settings"].get("weight_layout")!="nz-bulk":
            raise ValueError("need a four-plane direct NZ Down")
        binaries={"512":pin}
        if 2 in policy["planes"]:
            if (index["settings"].get("output_planes")!=512 or 1024 not in index["settings"]["widths"] or
                    index["files"]["w1024/restore.o"]!=result["restore"] or
                    index["files"]["w1024/nz.cce"]!=recipes["nz_panel.cce"]):
                raise ValueError("compile --wide-output for 1024 and retain the 512-column recovery")
            for name in ("col.mlir","store.cce","scaled.bc","scaled.o","restore.cce","restore.o",*extra):
                rel="w1024/"+name
                if digest(root/rel)!=index["files"][rel]:
                    raise ValueError("modified wide artifact "+name)
            (folder/"w1024").mkdir()
            for f in ("restore.o","scaled.o"):
                shutil.copyfile(root/"w1024"/f,folder/"w1024"/f)
            binaries["1024"]=index["files"]["w1024/scaled.o"]
        pin=binaries[str(512*policy["planes"][0])]
        result.update(policy=policy,width_binaries=binaries,binary=pin)
        describe(result)
    if control:
        return result
    if parent is not None:
        if parent["parts"]!=parts or parent["restore"]!=result["restore"]:
            raise ValueError("keep the number of parts and the restore binary fixed for this A/B")
        if policy is not None:
            if not same_prefill and parent["policy"]==policy:
                from moe_policy import producer_swap
                producer_swap(parent,result,blocked=blocked)
            elif parent["manifest"]!=result["manifest"] or (parent["policy"]==policy)!=same_prefill:
                raise ValueError("unexpected schedule or different source builds")
        elif meta_only:
            if parent["manifest"]!=result["manifest"] or parent["binary"]!=pin:
                raise ValueError("metadata A/B must keep the identical Down build")
        elif parent["binary"]==pin:
            raise ValueError("both Down schedules point to the same binary")
    driver = out / BENCH
    point = '    active_down = down_pins["direct"]'
    text = once(driver.read_text(), point, point + f"\n    guard_binary = [{PREFILL_DOWN!r}]")
    text = once(text, f"{PREFILL_DOWN!r} if label.startswith('pv-guard-')",
                "guard_binary[0] if label.startswith('pv-guard-')")
    text = once(text, "report['prefill_down_for_guard'] if mode=='guard'", "guard_binary[0] if mode=='guard'")
    begin = '        enable(engine,"flagos_select_pv",mode,choice,probe)'
    guard={"base":PREFILL_DOWN,"parent":parent["binary"] if parent else PREFILL_DOWN}
    text = once(text,begin,f'        guard_binary[0] = {guard!r}.get(choice,{pin!r})\n'+begin)
    driver.write_text(text)
    return result


def identify_blocked_producer(text, original, candidate, layout):
    """The archived guard must select the same physical object as activation_spec."""
    check="assert s['arithmetic']=={'binary': "
    if not candidate or candidate in ("previous","parent","base"):
        raise ValueError("missing blocked arm")
    binary=layout["binary"]
    if len(binary)!=64 or any(c not in "0123456789abcdef" for c in binary):
        raise ValueError("blocked object digest")
    selected=f"({binary!r} if mode=='guard' and arm=={candidate!r} else {original})"
    return once(text,check+original,check+selected)


def install_sample_layout(out):
    """The archived tail sampler indexes logical rows. Never change the returned q."""
    path=out/"gate_half_vllm_overlay.py"
    marker="""            if inspect_output:
                self.record(layer, x, weights_scale, xs, groups, hidden, activation, quant, scale)
                if layer in (0, LAYERS - 1):
                    self.full_checks[layer] = self.verify_full_tail(layer, hidden, quant, scale)"""
    edit="""            if inspect_output:
                import moe_live
                from moe_policy import sample_view
                logical = sample_view(moe_live.STATE, layer, quant, scale)
                self.record(layer, x, weights_scale, xs, groups, hidden, activation, logical, scale)
                if layer in (0, LAYERS - 1):
                    self.full_checks[layer] = self.verify_full_tail(layer, hidden, logical, scale)"""
    path.write_text(once(path.read_text(),marker,edit))


def stage_layout(root,out,sources,activation,suffix):
    """Tie the generated epilogue to the same deployment as the chosen consumer."""
    from blocked import source, GROUP, KINDS
    from vector_option import resolve
    if suffix not in KINDS:
        raise ValueError("unknown blocked epilogue")
    folder=root/"vector"
    pins={k:h for h,k in (s.split() for s in (folder/"objects.sha256").read_text().splitlines())}
    gen={f:sources["files"][f] for f in ("blocked.py","moe_activation.cce")}
    for file,h in gen.items():
        if pins["/m/"+file]!=h or digest(HERE/file)!=h:
            raise ValueError("rebuild blocked epilogue from this bundle")
    expected=source((HERE/"moe_activation.cce").read_text()).encode()
    binary=pins["blocked.o"]
    if (any((folder/f).is_symlink() or digest(folder/f)!=pins[f] for f in ("blocked.o","blocked.cce"))
            or (folder/"blocked.cce").read_bytes()!=expected or binary==activation["binary"]):
        raise ValueError("unexpected Vector build")
    dest=out/"moe_objects"/"blocked.o"
    if dest.exists():
        raise ValueError("duplicate blocked object")
    shutil.copyfile(folder/"blocked.o",dest)
    symbol=resolve(suffix,dest,binary)
    return dict(symbol=symbol,binary=binary,reference=activation["reference"],object=dest.name,
                generator=gen,source=pins["blocked.cce"],group=GROUP,shape=[8,12,GROUP,32])


def install_weight(out,study,args):
    """Install only for a manifest that explicitly says the binary consumes NZ."""
    spec=study.get("mixed_down",{})
    layout=spec.get("settings",{}).get("weight_layout")
    if not layout:
        if getattr(args,"weight_control",None):
            raise ValueError("--weight-control requires an NZ candidate")
        return
    from moe_nz import LAYOUTS
    if (layout not in LAYOUTS or not args.fold or not args.down or args.parts!=4 or
            args.norm_epilogue!="packed" or args.tp_x4 or args.tp_groups or
            args.activation_pairs or args.mode=="capture" or args.stack_control):
        raise ValueError("NZ Down needs 4 folded slices and the matching Decode GEMV")
    paired=bool(args.down_pairs or args.mode=="pair")
    if args.down_pairs and study.get("comparison") not in ("weight_only","policy_only"):
        raise ValueError("use --weight-control for an isolated layout change")
    if args.down_pairs and study.get("comparison")=="weight_only":
        a=study["down_control"]["settings"]
        b=dict(spec["settings"])
        del b["weight_layout"]
        if a!=b:
            raise ValueError("control and direct NZ schedules differ")
    study["nz_storage"]=dict(mode="paired" if paired else "isolated",layout=layout)
    p=out/"tle_moe_runtime.py"
    source=once(p.read_text(),"        packed = self.pack_weight(w)",
                "        import moe_nz\n        packed = moe_nz.select(self,call.ordinal,w)")
    source=once(source,"        state.update(tle_gmm2=self.tle_launches,",
                "        import moe_nz\n        state['nz_weights']=moe_nz.format_report()\n"
                "        state.update(tle_gmm2=self.tle_launches,")
    p.write_text(source)
    # Calibration and the base audit keep using the archived kernels. They
    # require the original layout, but not a persistent pack for every layer.
    p=out/"mid_request.py"
    old='and state["tle_packed_layers"] == LAYERS'
    required="LAYERS" if paired else "0"
    p.write_text(once(p.read_text(),old,f'and state["tle_packed_layers"] == {required}\n'
                f'            assert state["nz_weights"]["copies"] == {required}\n'
                '            assert state["nz_weights"]["original_layers"] == LAYERS'))


def comparison(args):
    """Name a combined change explicitly. Preserve single-change controls by default."""
    policy=getattr(args,"down_policy",None)
    control=getattr(args,"parent_policy",None)
    reads=getattr(args,"gate_read",None)
    plane=getattr(args,"plane_reuse",None)
    other=getattr(args,"parent_reuse",None)
    if other and (not plane or not control or not args.down_pairs):
        raise ValueError("parent reuse requires two explicit paired plane choices")
    if plane:
        if (policy!=dict(ahead=False,planes=[1]*4) or args.vector!="skew256" or
                (control and (control!=policy or bool(other==plane)!=bool(reads or args.down_control))) or
                (args.down_control and not args.blocked_vector)):
            raise ValueError("reuse requires fixed 512-column timing and one controlled intervention")
    if getattr(args,"blocked_vector",None) and (not policy or (reads and control) or args.vector!="skew256" or
            policy["planes"]!=[1]*4 or (control and not args.down_control)):
        raise ValueError("blocked activations need skew256 control, 512-column policy and a paired build")
    if reads and (not policy or not args.gate or (args.down_pairs and control!=policy)):
        raise ValueError("Gate read comparison requires identical joint Prefill policies")
    if policy is not None or control is not None:
        swap=bool(args.down_control)
        if swap and (reads or policy!=control or not control or args.down_control==args.mixed_down):
            raise ValueError("producer A/B needs identical policies, different builds and one Decode graph")
        if (not policy or args.fold!="tokens" or args.parts!=4 or args.candidate!="route16" or
                not args.mixed_down or args.weight_control or args.stack_control or
                not args.decode_link or args.link_lanes not in (None,2) or args.link_pull_width is None or
                args.link_windows or args.tp_x4 or args.tp_groups or args.transport_panel or
                args.activation_pairs or args.norm_epilogue!="packed" or not args.down or
                bool(control)!=bool(args.down_pairs) or (control and args.mode!="pair") or (not (plane or reads or swap) and control==policy)):
            raise ValueError("use distinct Down policies with the joint direct and Decode controls")
        return (args.down_control or args.mixed_down,"policy_only") if control else (None,None)
    if getattr(args,"weight_control",None):
        if (args.down_control or args.stack_control or args.tp_x4 or args.tp_groups or args.decode_link or
                args.activation_pairs or args.mode!="pair" or args.down_pairs<2 or
                not args.fold or not args.mixed_down or args.link_pull_width is not None):
            raise ValueError("--weight-control requires a separate folded pair with shared decoding")
        return args.weight_control,"weight_only"
    if getattr(args,"link_pull_width",None) is not None:
        if getattr(args,"decode_link",None) is None or args.link_lanes not in (None,2):
            raise ValueError("--link-pull-width needs the two-lane Decode link")
    if getattr(args,"decode_link",None) is not None:
        if (not args.down or not args.fold or args.down_control or args.stack_control or args.tp_x4
                or args.tp_groups or args.activation_pairs or args.transport_panel):
            raise ValueError("--decode-link requires a Decode Down candidate and fixed Prefill controls")
        return (args.mixed_down,"tp_only") if args.down_pairs else (None,None)
    if getattr(args,"link_lanes",None) is not None:
        raise ValueError("--link-lanes requires --decode-link")
    if getattr(args,"tp_x4",None) is not None:
        if (args.parts!=4 or args.norm_epilogue!="packed" or not args.mixed_down or args.fold!="tokens"
                or args.down_control or args.stack_control or args.tp_groups is not None or args.activation_pairs):
            raise ValueError("--tp-x4 requires packed folded Down and an independent communication control")
        if args.down_pairs:
            return args.mixed_down,"tp_only"
        return None,None
    if getattr(args,"tp_groups",None) is not None:
        groups=args.tp_groups
        if not (args.norm_epilogue=="packed" and args.mixed_down and args.fold):
            raise ValueError("--tp-groups needs packed stripes and folded metadata")
        if not groups or min(groups)<=0 or sum(groups)!=args.parts:
            raise ValueError("--tp-groups must cover all parts exactly once, e.g. 3,1")
        if args.stack_control or args.down_control:
            raise ValueError("change only TP for this control")
        if args.down_pairs:
            if all(v==1 for v in groups):
                raise ValueError("TP group control already sends each part separately")
            return args.mixed_down,"tp_only"
        return None,None
    if args.stack_control:
        if args.down_control or not args.fold or args.mode!="pair" or args.down_pairs<2:
            raise ValueError("--stack-control requires --fold and --down-pairs without --down-control")
        return args.stack_control, "schedule_and_metadata"
    if args.fold and args.down_control:
        raise ValueError("use --stack-control to change both schedule and metadata")
    if args.fold and args.down_pairs:
        return args.mixed_down, "metadata_only"
    return args.down_control, None


def packet_transport(build,src,out):
    base=Path(build).resolve(strict=True)
    pins={Path(k).name:v for v,k in (row.split() for row in (base/"objects.sha256").read_text().splitlines())}
    target=out/"peer_objects"
    target.mkdir()
    objects={}
    for name in ("x4_packet","x4_fused"):
        file=name+".o"
        if (src["files"][name+".cce"]!=pins[name+".cce"] or
                digest(base/file)!=pins[file] or (base/file).is_symlink()):
            raise ValueError("rebuild the peer sender from this worktree")
        shutil.copyfile(base/file,target/file)
        objects[file]=pins[file]
    driver=out/BENCH
    marker="    def flagos_select_pv(self, mode, choice=\"base\", probe=\"off\"):"
    body=once(driver.read_text(),marker,
        "    def flagos_release_moe_x4(self):\n        import moe_x4\n        return moe_x4.close(self.rank)\n\n"+marker)
    driver.write_text(body)
    return dict(format="bf16_x4_32",objects=objects)


def token_transport(build,lanes,src,out):
    base=Path(build).resolve(strict=True)
    pins={Path(k).name:v for v,k in (r.split() for r in (base/"objects.sha256").read_text().splitlines())}
    if (src["files"]["small_peer.cce"]!=pins["small_peer.cce"] or
            digest(base/"small_peer.o")!=pins["small_peer.o"] or (base/"small_peer.o").is_symlink()):
        raise ValueError("rebuild small_peer in this worktree")
    target=out/"peer_objects"
    target.mkdir()
    shutil.copyfile(base/"small_peer.o",target/"small_peer.o")
    driver=out/BENCH
    marker='    def flagos_select_pv(self, mode, choice="base", probe="off"):'
    driver.write_text(once(driver.read_text(),marker,
        "    def flagos_release_moe_link(self):\n        import moe_link\n        return moe_link.close(self)\n\n"+marker))
    return dict(binary=pins["small_peer.o"],lanes=2 if lanes is None else lanes,format="bf16_token")


def prepare(args):
    control, attribution = comparison(args)
    src = json.loads((HERE / "sources.json").read_bytes())
    for name, pin in src["files"].items():
        if Path(name).name != name or digest(HERE / name) != pin:
            raise ValueError("invalid source bundle " + name)
    if args.rounds < 2 or args.rounds % 2 or args.warmups < 1 or args.natural < 0:
        raise ValueError("use balanced A/B, at least one warmup, nonnegative natural pairs")
    config = args.template.resolve(strict=True)
    root, out, cfg = private_copy(config, args.board)
    lock_attention(cfg, args.attention, out)
    install_hooks(out)
    for filename in src["files"]:
        if filename.startswith("moe_") and filename.endswith(".py"):
            shutil.copyfile(HERE / filename, out / filename)
    study = dict(source=digest(HERE / "sources.json"), commit=src["commit"], parent=digest(config),
                 board=args.board, devices=orbit_board.dies(args.board), attention=ATTENTION,
                 mode=args.mode, candidate=args.candidate, layers=args.layers, rounds=args.rounds,
                 warmups=args.warmups, natural=args.natural)
    if args.transport_panel is not None:
        groups=args.transport_panel
        if (args.mode!="panel" or not args.tp_x4 or args.down_pairs or not groups or
                min(groups)<=0 or sum(groups)!=args.parts or len(groups)>=args.parts):
            raise ValueError("--transport-panel requires --mode panel, --tp-x4 and a compact grouping")
        study["transport_panel"]=groups
        shutil.copyfile(HERE/"check_model.py",out/"check_model.py")
    extra_decode = args.mode=="decode" and args.panel is not None
    if extra_decode and (not 1<=args.count<=16 or args.down_pairs):
        raise ValueError("supplemental Decode capture requires --count 1..16 and one candidate graph")
    if args.mode == "panel" or extra_decode:
        study["panel"] = panel_files(args.panel, out, args.first, args.count, args.reverse)
        if args.transport_panel and (study["panel"]["last"]-args.first)%6:
            raise ValueError("select a multiple of six questions for the transport crossover")
        driver = out / BENCH
        text = once(driver.read_text(), "        row, _ = one_request(engine, ids,",
                    "        row, answer = one_request(engine, ids,")
        text = once(text, "    def request(label, instrument_lanes=False, verify_attention=False):",
            """    last_generation = []
    def set_prompt(prompt):
        nonlocal ids
        ids = prompt
    def request(label, instrument_lanes=False, verify_attention=False):""")
        pos = text.index("\n",text.index("        row, answer = one_request("))
        text = text[:pos] + "\n        last_generation[:] = answer" + text[pos:]
        driver.write_text(once(text, "moe_schedule.run(call, engine, report, lambda: write(output, report))",
            "moe_schedule.run(call, engine, report, lambda: write(output, report), set_prompt, lambda: last_generation)"))
        shell = out / "run.sh"
        shell.write_text(once(shell.read_text(), "20s 1000s docker run", "20s 6200s docker run"))
    if args.objects:
        objects = args.objects.resolve(strict=True)
        dest = out / "moe_objects"
        dest.mkdir()
        pins = {k:h for h, k in (s.split() for s in (objects / "objects.sha256").read_text().splitlines())}
        binaries = {}
        for name, pin in pins.items():
            if not name.endswith(".o"):
                continue
            if Path(name).name != name or digest(objects / name) != pin:
                raise ValueError("invalid object " + name)
            source = Path(name).with_suffix(".cce").name
            if src["files"][source] != pins["/src/"+source]:
                raise ValueError(f"rebuild {name} in this checkout")
            shutil.copyfile(objects / name, dest / name)
            binaries[name] = pin
        (dest/"objects.sha256").write_text("".join(f"{v}  {k}\n" for k,v in binaries.items()))
        study["objects"] = binaries
    if args.fold:
        if not (args.parts>1 and args.mixed_down and args.candidate in ("direct","route16")
                and "moe_fold.o" in study.get("objects",{})):
            raise ValueError("--fold requires sliced Down, direct dispatch and an explicit moe_fold build")
        study["fold"]=args.fold
        if args.tp_x4:
            study["tp_x4"]=packet_transport(args.tp_x4,src,out)
        if args.tp_groups:
            study["tp_groups"]=list(args.tp_groups)
        if attribution:
            study["comparison"]=attribution
            args.down_control=control
    if args.activation_pairs:
        if args.mode!="pair" or not args.vector or args.activation_pairs<2 or args.activation_pairs%2:
            raise ValueError("--activation-pairs needs --vector and an even crossover count")
        study["activation_pairs"]=args.activation_pairs
    if args.vector:
        if args.candidate=="base" or "moe_activation.o" not in study.get("objects",{}):
            raise ValueError("--vector requires a nonbase arm and a rebuilt moe_activation")
        control=cfg["gate_math"]["binary"]
        variant=study["objects"]["moe_activation.o"]
        from vector_option import resolve
        symbol=resolve(args.vector,objects/"moe_activation.o",variant)
        study["activation"]=dict(symbol=symbol,binary=variant,reference=control)
        driver=out/BENCH
        point="        moe_live.begin(self.rank, mode, choice, probe)"
        text=once(driver.read_text(),point,point+"\n        moe_live.activation(self.flagos_gate_half, mode, choice)")
        text=once(text,"    def validate(mode):",'    def validate(mode, arm="base"):')
        text=once(text,"        proofs = validate(mode)","        proofs = validate(mode,choice)")
        activation_pin=f"({control!r} if mode!='guard' or arm in ('base','previous') else {variant!r})"
        text=once(text,"assert s['arithmetic']=={'binary': "+repr(control),
                       "assert s['arithmetic']=={'binary': "+activation_pin)
        driver.write_text(text)
    if args.capture_norm:
        study["capture_norm"] = True
    if args.norm_epilogue:
        if not args.objects or "moe_norm.o" not in study.get("objects",{}) or args.candidate=="base":
            raise ValueError("--norm-epilogue requires a candidate and a matching residual object")
        if args.norm_epilogue=="packed" and (args.parts!=4 or not args.mixed_down):
            raise ValueError("packed handoff requires 4 producer columns")
        study["epilogue"]=args.norm_epilogue
        if args.norm_epilogue=="packed":
            expected=study["objects"]["moe_qkv.o"]
            driver=out/BENCH
            mark='        assert all(s["binary_sha256"] == os.environ["FLAGOS_QKV_SHA256"] for s in qkv)'
            qkv_arms=("pv-guard-"+args.candidate+"-","pv-guard-previous-")
            if args.down_control:
                qkv_arms+=("pv-guard-parent-",)
            if args.transport_panel:
                from moe_contrast import EXTRA
                qkv_arms+=tuple("pv-guard-"+a+"-" for a in EXTRA)
            code=once(driver.read_text(),mark,
                '        pin='+repr(expected)+' if label.startswith('+repr(qkv_arms)+') else os.environ["FLAGOS_QKV_SHA256"]\n'
                '        assert all(s["binary_sha256"]==pin for s in qkv),qkv')
            driver.write_text(code)
    if args.prefix:
        if args.candidate not in ("direct","route16"):
            raise ValueError("--prefix requires direct expert dispatch")
        study["prefix"] = args.prefix
    if args.down_pairs:
        if args.mode != "pair" or not args.mixed_down or args.down_pairs<2 or args.down_pairs%2:
            raise ValueError("--down-pairs takes a positive even round count with --mode pair --mixed-down")
        study["down_pairs"] = args.down_pairs
    if args.parts>1 and not args.mixed_down:
        raise ValueError("--parts requires --mixed-down")
    if args.down_control:
        if not args.down_pairs or args.parts<=1:
            raise ValueError("--down-control requires --down-pairs and sliced output")
        study["down_control"]=bind_mixed_down(args.down_control,out,src,args.candidate,args.parts,control=True,
                                              policy=args.parent_policy)
    if args.mixed_down:
        study["mixed_down"] = bind_mixed_down(args.mixed_down, out, src, args.candidate, args.parts,
                                             parent=study.get("down_control"),meta_only=attribution in ("metadata_only","tp_only"),
                                             policy=args.down_policy,same_prefill=bool(args.gate_read or (args.plane_reuse and not args.blocked_vector)),
                                             blocked=bool(args.blocked_vector))
    if args.blocked_vector:
        install_sample_layout(out)
        study["layout"]=stage_layout(args.mixed_down,out,src,study["activation"],args.blocked_vector)
        study["objects"]["blocked.o"]=study["layout"]["binary"]
        driver=out/BENCH
        driver.write_text(identify_blocked_producer(driver.read_text(),activation_pin,args.candidate,study["layout"]))
        with (out/"moe_objects"/"objects.sha256").open("a") as f:
            f.write(study["layout"]["binary"]+"  blocked.o\n")
    if args.plane_reuse:
        from moe_policy import plane_spec
        for key,mode in [("mixed_down",args.plane_reuse),("down_control",args.parent_reuse)]:
            if mode:
                study[key]["plane"]=plane_spec(mode,study["objects"])
    install_weight(out,study,args)
    cfg_graph = {k:getattr(args,k) for k in ("pick","act","gate","down","router") if getattr(args,k)}
    if cfg_graph:
        if args.router and not args.pick:
            raise ValueError("--router requires a verified linked --pick")
        if args.candidate=="base" or not args.objects:
            raise ValueError("a candidate arm and its objects are required to change the decode graph")
        if args.gate_read:
            if "moe_read.o" not in study["objects"]:
                raise ValueError("Gate prefetch requires a matched moe_read build")
            if args.down_pairs:
                study["parent_graph"]=cfg_graph.copy()
            cfg_graph["gate"]="gate"+str(args.gate_read)
        study["graph"]=cfg_graph
        if args.decode_link:
            study["decode_link"]=token_transport(args.decode_link,args.link_lanes,src,out)
            if args.link_pull_width:
                study["decode_link"]["pull_width"]=args.link_pull_width
        tp=out/"tp_gather_sum.py"
        tp.write_text(once(tp.read_text(), 'self.capture_mode in ("direct", "down")',
                           'self.capture_mode in ("direct", "down", "moe")'))
        driver=out/BENCH
        text=once(driver.read_text(),"    def flagos_build_native_down_ab(self):",
                  """    def flagos_build_native_down_ab(self):
        import moe_graph
        return moe_graph.capture(self,self.flagos_build_control_graph())

    def flagos_build_control_graph(self):""")
        point="        moe_live.begin(self.rank, mode, choice, probe)"
        driver.write_text(once(text,point,point+"""
        if mode=="guard":
            import moe_graph
            moe_graph.select(self,choice)"""))
    elif args.mode == "decode":
        driver=out/BENCH
        point="        token_runtime.down_capture = True"
        end="                token_runtime.down_capture = False"
        body=once(driver.read_text(),point,point+"\n        import moe_decprobe\n        unhook = moe_decprobe.install(self)")
        driver.write_text(once(body,end,end+"\n                unhook()"))
    if args.link_windows:
        if args.mode!="pair" or not args.decode_link or not args.down_pairs or not args.metrics:
            raise ValueError("--link-windows requires both token graphs, paired timing and --metrics")
        study["link_windows"]=True
    if args.mode in ("trace", "survey") or args.link_windows:
        if args.metrics:
            shutil.copyfile(root / "tle-e2e-decode-profile-input/decode_telemetry.py", out / "decode_telemetry.py")
            for file in ("prefill_profile_worker.py", "decode_telemetry.py"):
                path = out / file
                path.write_text(once(path.read_text(), "api.AiCMetrics.AiCoreNone",
                                     "api.AiCMetrics." + args.metrics))
            study["metrics"] = args.metrics
        export=out/"moe_windows.py" if args.link_windows else args.fusion/"model_trace.py"
        shutil.copyfile(export, out / "moe_export.py")
        run = out / "run.sh"
        run.write_text(once(run.read_text(),
            '    if [[ "$FLAGOS_32K_TRACE" == 1 ]]; then\n'
            '        python3 -u /mid-ab/export_c8_vllm_32k.py /result /result/c8-trace.json || true',
            '    if [[ "$benchmark_status" == 0 ]]; then\n'
            '        python3 -u /mid-ab/moe_export.py || benchmark_status=$?'))
    if args.mode=="pair":
        launcher=out/"run.sh"
        launcher.write_text(pair_launcher(launcher.read_text(),args.rounds,args.natural,args.down_pairs,args.warmups))
    staged = {}
    for p in sorted(out.glob("*.py")):
        compile(p.read_bytes(), str(p), "exec")
        staged[p.name] = digest(p)
    study["staged"] = staged
    study["run"] = digest(out / "run.sh")
    cfg["fusion"]["staged"] = staged
    (out / "pv_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out / "moe_plan.json").write_text(json.dumps(study, indent=2) + "\n")
    shutil.copyfile(HERE / "sources.json", out / "moe_sources.json")
    return root


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--template", required=True, type=Path)
    p.add_argument("--attention", required=True, type=Path)
    p.add_argument("--board", required=True, type=int, choices=range(8))
    p.add_argument("--fusion", required=True, type=Path)
    add_panel(p)
    p.add_argument("--mode", choices=("trace", "survey", "capture", "pair", "audit", "panel", "decode"), required=True)
    p.add_argument("--candidate", default="base")
    p.add_argument("--norm-epilogue",choices=("post","both","packed"),
                   help="32K post-Attention only, both residual joins, or consume 4 columns directly")
    p.add_argument("--capture-norm",action="store_true",help="extra untimed probe before timed requests")
    p.add_argument("--prefix", choices=("counts","slots","match"), help="stable prefill histogram")
    p.add_argument("--router",choices=("v2048","nd","vsnake","vweave"),help="research-only single token BF16 logits, requires --pick")
    p.add_argument("--pick",help="single-token router and activation layout")
    p.add_argument("--act",action="store_true",help="indexed activation epilogue")
    p.add_argument("--gate",action="store_true",help="whole-K Decode Gate/Up")
    p.add_argument("--gate-read",choices=(2,3,4,6),type=int,
                   help="experimental staged Gate loads, requires --gate and a joint Prefill policy")
    p.add_argument("--vector",metavar="SUFFIX",
                   help="Prefill Gate/Up epilogue with unchanged C8 input and output contract")
    from moe_policy import PLANES
    p.add_argument("--plane-reuse",choices=PLANES,help="reuse one 64 MiB accumulator in the experimental arm")
    p.add_argument("--parent-reuse",choices=PLANES,help="also reclaim in the selected parent arm")
    p.add_argument("--blocked-vector",choices=("pairs","shuffle","step"),
                   help="change both sides of the routed INT8 layout, requires the matching Down build")
    p.add_argument("--activation-pairs",type=int,default=0,
                   help="compare the selected prefill vector against the original at fixed routing/TP")
    p.add_argument("--down",help="NZ Decode Down implementation")
    p.add_argument("--objects", type=Path)
    p.add_argument("--mixed-down", type=Path, help="build_columns.sh Prefill build directory")
    p.add_argument("--fold",choices=("tokens",),help="reuse dispatch bins to fold Down metadata per token")
    p.add_argument("--down-control",type=Path,help="with --down-pairs, compare two sliced schedules with the same handoff")
    from moe_policy import parse as policy_arg
    p.add_argument("--down-policy",type=policy_arg,
                   help="direct NZ working schedule, e.g. ahead or late:2,1,1")
    p.add_argument("--parent-policy",type=policy_arg,
                   help="compare with this policy using --down-pairs on the identical Decode graph")
    p.add_argument("--weight-control",type=Path, help="compare NZ storage with an otherwise identical packed Down")
    p.add_argument("--stack-control",type=Path,
                   help="explicit two-change comparison: sliced control without fold vs new schedule with fold")
    p.add_argument("--transport-panel",type=lambda v:[int(s) for s in v.split(",")],metavar="3,1",
                   help="balanced natural requests in one engine across ungrouped, grouped and X4 TP")
    p.add_argument("--link-pull-width",type=int,choices=(128,256,512),
                   help="write one private BF16 copy from the active Decode tail and pull from the other die")
    p.add_argument("--decode-link",type=Path,help="optional one-token TP objects for the local MoE output")
    p.add_argument("--link-lanes",type=int,choices=(0,1,2,4,8,16,32),help="AIV blocks (default 2), 0 selects SDMA")
    p.add_argument("--tp-x4",type=Path,help="optional X4 build folder for a single two-die board")
    p.add_argument("--tp-groups",type=lambda v:[int(s) for s in v.split(",")],metavar="3,1",
                   help="all-reduce consecutive ready stripes together. With --down-pairs isolate grouped TP")
    p.add_argument("--parts",type=int,choices=(1,2,4,8),default=1,help="equal Down column partitions with early TP")
    p.add_argument("--link-windows",action="store_true",
                   help="after timing, sample the original MoE graph and its communication candidate in reverse order")
    p.add_argument("--metrics", choices=("PipeUtilization", "Memory", "MemoryL0", "MemoryUB",
                                         "L2Cache", "MemoryAccess"))
    p.add_argument("--rounds", default=24, type=int)
    p.add_argument("--down-pairs",type=int,default=0,help="also compare the candidate with only its Prefill Down reverted")
    p.add_argument("--natural", default=6, type=int)
    p.add_argument("--layers", nargs="+", type=int, choices=range(48), default=[0, 2, 20, 47])
    p.add_argument("--warmups", default=2, type=int)
    return p


if __name__ == "__main__":
    print(prepare(parser().parse_args()))
