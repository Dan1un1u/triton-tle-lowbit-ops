"""Stage a private, pinned C8 overlay. Only long-prefill PV may switch."""

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import phase_pages
import phase_policy

HERE = Path(__file__).resolve().parent
PROJECT = Path("/data/flagos-qwen3-int8-2507")
SOURCE = PROJECT / "source/triton-tle-lowbit-ops"
REPLAY = "c8-paged-int8-pv-replay-v11"


def original(source):
    file = source / "benchmarks/ascend_910c/attention.py"
    spec = importlib.util.spec_from_file_location("attention_c8", file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    subprocess.run(
        ["sha256sum", "--strict", "--quiet", "-c", "SHA256SUMS"],
        cwd=m.PIPELINE,
        check=True,
    )
    assert m.digest(m.FROZEN / m.SHARED / "shared-s8.o") == m.BASELINE
    assert m.digest(m.FROZEN / m.SHARED / "shared-f16.o") == m.F16
    assert (
        subprocess.check_output(
            ["docker", "image", "inspect", m.IMAGE, "--format", "{{.Id}}"], text=True
        ).strip()
        == m.IMAGE_ID
    )
    return m


def stage_c8(m, board, private=False):
    mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True)
    m.check_board(mapping, board)
    root = m.new_run({m.MODEL, m.SHARED, "prefill-fixpipe", "swiglu-prefill-tile32"})
    out = root / m.MODEL / "w8a8"
    out.mkdir(parents=True)
    (root / m.SHARED).symlink_to(m.FROZEN / m.SHARED, target_is_directory=True)
    (root / m.MODEL / "trajectory").symlink_to(
        m.FROZEN / m.MODEL / "trajectory", target_is_directory=True
    )
    for name in ("prefill-fixpipe", "swiglu-prefill-tile32"):
        (root / name).mkdir()
    for obj in (m.PIPELINE / "kernels").glob("*.o"):
        folder = (
            "swiglu-prefill-tile32"
            if obj.name == "tile32-tree.o"
            else "prefill-fixpipe"
        )
        shutil.copyfile(obj, root / folder / obj.name)
    stage = root / m.MODEL / "w8a8-input"
    subprocess.run(
        [sys.executable, m.PIPELINE / "prepare_overlay.py", stage], check=True
    )
    if private:
        m.replace_once(
            stage / "run.sh",
            "logs/ascend-baselines.lock",
            f"logs/pv-private-board-{board}.lock",
        )
    devices = [2 * board, 2 * board + 1]
    m.replace_once(stage / "run.sh", "proc-mem -i 3 ", f"proc-mem -i {board} ")
    m.replace_once(
        stage / "run.sh",
        "ASCEND_VISIBLE_DEVICES=6,7 ",
        f"ASCEND_VISIBLE_DEVICES={devices[0]},{devices[1]} ",
    )
    m.replace_once(
        stage / "bench_c8_vllm_32k.py",
        "physical_devices=[6, 7], physical_board=3,",
        f"physical_devices={devices}, physical_board={board},",
    )
    return root, stage, out


METHODS = """
    def flagos_select_pv(self, mode):
        import live_probe
        live_probe.select(mode)
        return self.rank

    def flagos_get_pv(self):
        import live_probe
        return live_probe.status(self.rank)

"""

DISPATCH = """
        import live_probe
        result,mode = live_probe.dispatch(shared,state,context,output,prepared,layer_id,runtime.rank,check)
"""

SHADOW = """
    pv_cfg = json.loads(Path('/mid-ab/pv_config.json').read_text())
    report['pv'] = pv_cfg
    report['prefill_swiglu_arms'] = ['pipe8']
    modes = (pv_cfg.get('control','frozen'),'int8')
    selected = {(i,c) for i in pv_cfg['layers'] for c in pv_cfg['contexts']}
    def validate(mode):
        proofs = sorted(get_workers(engine, 'flagos_get_pv'),key=lambda s:s['rank'])
        for s in proofs:
            assert mode == s['mode']
            target = set() if mode == 'frozen' else selected
            assert set((i,c) for i,c,_ in s['hits']) == target
            assert len(s['hits']) == len(target)
            if pv_cfg.get('direct_v') or mode=='direct':
                assert sorted(s["direct_layers"]) == (pv_cfg["layers"] if mode in ("matched","direct") else [])
            assert all(h==(pv_cfg['control_sha'] if mode in ('matched', 'direct') else pv_cfg['mid_sha' if c==16384 else 'sha']) for i,c,h in s['hits'])
        return proofs

    enable(engine, "flagos_prefill_swiglu_only", True)
    get_test_workers('arg_cache')
    enable(engine, 'flagos_select_pv','shadow')
    run(candidate,'pv-shadow')
    report['pv_shadow'] = validate('shadow')
    write(output,report)
    if not rounds:
        report['shadow_only'] = True
        write(output,report)
        print('PV_SHADOW_DONE',flush=True)
        return
"""

DOCUMENT_PHASE = """
        from recall import input_rows
        from e2e_bench_common import token_hash
        report["shadow_only"] = True
        report["diagnostic"] = "Full-tensor shadow checks only. No timing or scoring."
        report["document_checks"] = []
        ranges = [(i,1) for i in pv_cfg["documents"]]
        for case,_,(prompt,_,meta) in input_rows(ranges):
            ids = prompt
            assert len(ids) == 32768 and token_hash(ids) == meta["sha256"]
            enable(engine,'flagos_select_pv','candidate-shadow' if pv_cfg.get('candidate_states') else 'shadow')
            before = get_test_workers("arg_cache")
            sample = run(candidate, f"pv-doc-{case}")
            proofs = validate("shadow")
            after = sorted(get_workers(engine, "flagos_host_decode_status"), key=lambda x:x["rank"])
            for left,right in zip(before,after,strict=True):
                assert right["graph_calls"] - left["graph_calls"] == 127
                assert right["graph_fallbacks"] == left["graph_fallbacks"]
            row=dict(case=case,input_token_sha256=token_hash(prompt),proofs=proofs,
                     graph_replays=127,output_token_sha256=sample['output_token_sha256'])
            if pv_cfg.get("all_documents"):
                from document_proof import store as store_doc
                row = store_doc(output, row, pv_cfg)
            report["document_checks"].append(row)
            print("PV_DOC",case,len(proofs),max(x["l2"] for w in proofs for x in w["checks"]),flush=True)
            if not pv_cfg.get("all_documents") or case % 8 == 0:
                write(output,report)
        assert [x["case"] for x in report["document_checks"]] == pv_cfg["documents"]
        report["documents_completed"] = True
        write(output,report)
"""

RECALL_PHASE = """
        from recall import input_rows, score
        from e2e_bench_common import token_hash
        report["shadow_only"] = True
        report["diagnostic"] = "Greedy retrieval. No forced tokens. No timing."
        report["retrieval"] = []
        for case,tok,(prompt,gold,locations) in input_rows([pv_cfg['recall']]):
            ids = prompt
            assert len(ids) == 32768
            result = {"case":case, "input_token_sha256":token_hash(prompt)}
            order = ("frozen","int8") if case%2==0 else ("int8","frozen")
            for mode in order:
                enable(engine,'flagos_select_pv',mode)
                before = get_test_workers("arg_cache")
                label = f"pv-{mode}-recall-{case}"
                sample = run(candidate,label)
                proof = validate(mode)
                after = sorted(get_workers(engine, "flagos_host_decode_status"), key=lambda x:x["rank"])
                for left,right in zip(before,after,strict=True):
                    assert right["graph_calls"] - left["graph_calls"] == 127
                    assert right["graph_fallbacks"] == left["graph_fallbacks"]
                generated=pv_ids.pop(label)
                assert token_hash(generated) == sample['output_token_sha256']
                result[mode] = dict(score(tok,generated,gold,locations), output_token_sha256=token_hash(generated),
                                    calls=[len(w["hits"]) for w in proof], graph_replays=127)
            report['retrieval'].append(result)
            print("RECALL",case,result['frozen']['correct'],result['int8']['correct'],flush=True)
            write(output,report)
        assert len(report['retrieval']) == pv_cfg['recall'][1]
        report["retrieval_completed"] = True
"""

REPORT = """
        proofs = validate(mode)
        dispatch = [dict(rank=w['rank'], context_calls=w['context_calls'], last_binaries=w['context_binaries'], expanded_layers=w['shared_counts']['v_expand'])
                    for w in row['attention_workers']]
        return metrics(row) | {"pv_workers":proofs,"attention_dispatch":dispatch,"fixed_decode_workers": replaced,"""


TEACHER_METHODS = """
    def flagos_tv_begin(self, mode, iteration):
        import pv_teacher
        pv_teacher.begin(self.rank,mode,iteration)
        self.flagos_fixed_request.begin()
        return self.rank

    def flagos_tv_finish(self):
        import pv_teacher
        replaced=self.flagos_fixed_request.finish()
        return dict(replaced=replaced, **pv_teacher.finish(self.rank))

    def flagos_tv_summary(self):
        import pv_teacher
        return pv_teacher.summarize(self.rank)
"""

TEACHER_PHASE = """
        if pv_cfg.get("teacher"):
            # The reference continuation was generated naturally by this engine.
            # For every arm and repeat feed back that exact prefix, while reading
            # the logits before normal sampling. These requests are NEVER timed.
            from e2e_bench_common import token_hash
            trajectory = pv_ids["pv-frozen-repeat"]
            sha_teacher = token_hash(list(trajectory))
            enable(engine,"flagos_install_fixed_decode",list(trajectory))
            teacher_arms=["frozen","matched","direct","int8"]
            if pv_cfg.get("prefix_sha256"):
                teacher_arms.append("cached8")
            prefix_label={"direct":"matched-direct","cached8":"int8-cached"}
            orders=[]
            for rep in range(len(teacher_arms)):
                order=teacher_arms[rep:]+teacher_arms[:rep]
                orders.append(order)
                for name in order:
                    label='pv-'+prefix_label.get(name,name)+'-teacher-'+str(rep)
                    enable(engine,"flagos_select_pv",name)
                    enable(engine,"flagos_tv_begin",name,rep)
                    entry=run(candidate,label)
                    observed=sorted(get_workers(engine,'flagos_tv_finish'),key=lambda t:t['rank'])
                    assert [t['length'] for t in observed]==[128,0] and all(t['replaced']==128 for t in observed)
                    assert tuple(pv_ids[label]) == trajectory and entry['output_token_sha256']==sha_teacher
                    validate(name)
            final=sorted(get_workers(engine,'flagos_tv_summary'),key=lambda x:x['rank'])
            report["next_token"]=dict(continuation_sha=sha_teacher,orders=orders,**final[0])
"""


def add_gate_reference(m, stage):
    """Keep the archive guard and add a separate check for the actual Fixpipe rounding order."""
    gate = stage / "gate_half_vllm_overlay.py"
    m.replace_once(
        gate,
        "        self.scales = {}",
        "        self.sample_gain = {}\n        self.scales = {}",
    )
    m.replace_once(
        gate,
        "                    hidden = scaled_weight.float()",
        """                    packed, _ = self.fixpipe.packed_scales(x, weights_scale)
                    self.sample_gain[layer] = gain, packed.detach().cpu().contiguous()
                    hidden = scaled_weight.float()""",
    )
    m.replace_once(
        gate,
        "            assert torch.isfinite(actual).all().item() and error < 0.01",
        """            # Gate scales are a power of two. The FP16 rounding actually occurs
            # before token_scale is applied, with subsequently fused FP32 activation.
            gain, packed = self.sample_gain[layer]
            # Use the actual scale words supplied to Fixpipe, not its outputs.
            # Keep the archived test below, including its original limits.
            fp_scale=packed[expert].to(torch.int32).view(torch.float32)
            source_scale=channel_scale / gain
            scale_delta=float((fp_scale-source_scale).norm()/source_scale.norm().clamp_min(1e-12))
            assert scale_delta < .001, (self.rank,layer,scale_delta)
            fixed_half=(raw.float()*fp_scale).half().float()
            precise=fixed_half*(token_scale*gain)[:,None]
            projection_error=float((precise-delivered_half).norm()/delivered_half.norm().clamp_min(1e-12))
            pg,pu=precise.chunk(2,dim=-1)
            av=((pg*pu)*torch.reciprocal(torch.exp(-pg)+1.0)).half().float()
            peak=av.abs().amax(1)
            sc=peak*(1./127.)
            code=(av*(127.0/peak.clamp_min(2.**(-24)))[:,None]).round().clamp(-127,127)
            target=code*sc[:,None]
            pv_error=float((actual-target).norm()/target.norm().clamp_min(1e-12))
            print("PV_GATE_CHECK", self.rank, layer, error, half_error, pv_error, scale_delta, projection_error, flush=True)
            assert pv_error < .01, (self.rank,layer,pv_error)
            assert torch.isfinite(actual).all().item() and error < 0.01""",
    )
    m.replace_once(
        gate,
        "relative_l2=error, preact_l2=half_error,",
        "relative_l2=error, fixpipe_order_l2=pv_error, scale_delta=scale_delta, projection_error=projection_error, preact_l2=half_error,",
    )


def add_dense_audit(m, stage, bench):
    """Run the original checks and a second full-tensor check in the actual Fixpipe order.

    Keep both 1% thresholds. This run exits after the four audit requests. It
    supplies no latency samples or QA answers. The CPU input is the exact FP16
    projection multiplied by the activation factor supplied to the kernel.
    """
    gate = stage / "gate_half_vllm_overlay.py"
    m.replace_once(
        gate,
        "        self.snapshots[layer] = (",
        "        self.boundary_rows = sampled\n        self.snapshots[layer] = (",
    )
    m.replace_once(
        gate,
        "        matches = 0",
        "        matches = 0\n        power, energy, misses, worst = 0., 0., 0, 0.\n        row_totals=[]",
    )
    m.replace_once(
        gate,
        "            matches += (actual_codes == ref_codes).sum().item()",
        """            matches += (actual_codes == ref_codes).sum().item()
            fused = ((gate*up)*torch.reciprocal(torch.exp(-gate)+1.)).half().float()
            peak = fused.abs().amax(1)
            scale = peak * (1./127.)
            code = (fused*(127./peak.clamp_min(2.**(-24)))[:,None]).round().clamp(-127,127)
            target = code * scale[:,None]
            numerator = (actual.double()-target.double()).square().sum(1)
            denominator = target.double().square().sum(1)
            assert torch.isfinite(numerator).all() and torch.isfinite(denominator).all()
            row_totals.append(torch.stack((numerator,denominator)))
            power += float(numerator.sum())
            energy += float(denominator.sum())
            misses += int((actual_codes != code).sum())
            worst = max(worst, float((actual_codes.float()-code).abs().max()))""",
    )
    m.replace_once(
        gate,
        "        return dict(layer=layer, rows=hidden.shape[0], values=codes.numel(), code_matches=matches,",
        """        assert energy>0
        direct=(power/energy)**0.5
        # Untimed sensitivity only. Keep every archived pass/fail check unchanged.
        totals = torch.cat(row_totals,1)
        assert len(self.boundary_rows) <= 12
        shifts = torch.zeros_like(totals)
        for row in self.boundary_rows:
            shifts += torch.roll(totals,-row,1)
        assert (shifts[1]>0).all()
        rel=(shifts[0]/shifts[1]).sqrt()
        assert torch.isfinite(rel).all()
        ss=dict(n=rel.numel(),rows=self.boundary_rows,selected=float(rel[0]),
                median=float(rel.median()),worst=float(rel.max()),over=int((rel>=.01).sum()))
        print("PV_GATE_DENSE",self.rank,layer,hidden.shape[0],l2,direct,misses,worst,ss,flush=True)
        assert direct<0.01,(self.rank, layer, direct)
        return dict(layer=layer, rows=hidden.shape[0], values=codes.numel(), code_matches=matches,
                    fixpipe_order_l2=direct,fixpipe_code_diff=misses,fixpipe_code_peak=worst,shift_audit=ss,""",
    )
    m.replace_once(
        bench,
        "    if not rounds:\n        report['shadow_only'] = True",
        "    if not rounds and not pv_cfg.get('gate_check'):\n        report['shadow_only'] = True",
    )
    m.replace_once(
        bench,
        '        call(mode, f"pv-{mode}-audit", audit=True)',
        """        checked = call(mode, f"pv-{mode}-audit", audit=True)
        report.setdefault("gate_dispatch", {})[mode] = {
            "workers": checked["pv_workers"],
            "replays":checked["decode_graph_replays"],
        }""",
    )
    key = '    for target, count in (("warmups", warmups), ("samples", rounds)):'
    m.replace_once(
        bench,
        key,
        """    report["gate_check_completed"]=True
    report["shadow_only"]=True
    write(output,report)
    return

"""
        + key,
    )


def patch_score_grid(m, bench, dispatcher, *, qa):
    """Frozen/mixed PV x narrow/wide Fixpipe scores, no layer or cache changes.

    Reuse the validated 16K binaries at 24K/32K only after matching the 32K
    standalone grid by hash. Keep every label distinct from the layer policy.
    """
    m.replace_once(
        dispatcher,
        "live_probe.MODE != 'int8'",
        "live_probe.MODE not in ('int8','wide')",
    )
    m.replace_once(
        bench,
        '0 if label.startswith("pv-int8-") else LAYERS',
        '0 if label.startswith(("pv-int8-","pv-wide-")) else LAYERS',
    )
    m.replace_once(
        bench,
        '"pv16" if label.startswith("pv-int8-") else "f16"',
        '"pv16" if label.startswith(("pv-int8-","pv-wide-")) else "f16"',
    )
    for c in (24576, 32768):
        s = f'"{c}": state["shared_ids"]['
        m.replace_once(bench, s, s + '"pv16" if label.startswith("pv-wide-") else ')
    m.replace_once(
        bench,
        "    modes = (pv_cfg.get('control','frozen'),'int8')",
        '    from itertools import permutations\n    modes = ("frozen","matched","int8","wide")\n    orders = tuple(permutations(modes))',
    )
    m.replace_once(
        bench,
        "else pv_cfg['mid_sha' if c==16384 else 'sha']) for i,c,h in s['hits'])",
        "else pv_cfg['mid_sha' if (c==16384 or mode=='wide') else 'sha']) for i,c,h in s['hits'])",
    )
    if qa:
        m.replace_once(
            bench,
            '            order = ("frozen","int8") if case%2==0 else ("int8","frozen")',
            '            order = orders[case % 24]\n            result["order"] = list(order)',
        )
        m.replace_once(
            bench,
            """print("RECALL",case,result['frozen']['correct'],result['int8']['correct'],flush=True)""",
            'print("SCORE4",case,*(result[x]["correct"] for x in modes),flush=True)',
        )
        m.replace_once(
            bench,
            "            report['retrieval'].append(result)",
            """                result[mode]["handoffs"] = [
                    [sum(h==pv_cfg[k] for _,_,h in w["hits"]) for k in ("control_sha","sha","mid_sha")]
                    for w in proof]
            report['retrieval'].append(result)""",
        )
        m.replace_once(
            bench.parent / "run.sh", "20s 7200s docker run", "20s 9600s docker run"
        )
    else:
        m.replace_once(
            bench,
            "            order = modes if i % 2 == 0 else modes[::-1]",
            "            order = orders[i % 24]",
        )


def score_grid_config(args, cfg, report, baseline, f16):
    """Fail closed on a mislabeled score interface or mismatched center ABI."""
    assert not cfg["wide"] and cfg["layers"] == list(range(48))
    assert cfg["contexts"] == [16384, 24576, 32768]
    c = report["config"]
    assert c["score_pair"] and c["wide"] and c["overlap"] and report["completed"]
    assert c["board"] == args.board and c["standalone_context"] == 32768
    assert c["center_sha256"] == cfg["center_sha256"]
    assert report["sha256"] == {
        "s8": baseline,
        "f16": f16,
        "pv8": cfg["mid_sha"],
        "narrow": cfg["sha"],
    }
    assert len(set(report["sha256"].values())) == 4
    for rank in ("0", "1"):
        data = report["ranks"][rank]
        for arm, ref in (("narrow", "s8"), ("pv8", "f16")):
            assert data["stats"][arm]["repeat"]
            for case in ("normal", "stress", "boundary"):
                trial = data[case][arm]
                assert trial["reference"] == ref and trial["rejection_exact"]
                assert not trial["flag_diff"] and 0 <= trial["error"]["l2"] < 0.01
    cfg.update(score_grid=True, control_sha=f16)


def patch_three_way(m, bench, dispatcher, *, qa=False, shadow=False):
    """Compare frozen C8, protected pages and the same kernel using half on every page.

    Reuse a single Center allocation for both new arms. All six orders are equally
    frequent over measured triples. No changes to the trajectory or graph replay.
    """
    anchor = '        binaries["pv16"] = Path("/mid-ab/pv16.o")'
    m.replace_once(
        dispatcher,
        anchor,
        anchor + '\n        binaries["control"] = Path("/mid-ab/control.o")'
        '\n        binaries["control16"] = Path("/mid-ab/control16.o")',
    )
    if shadow:
        m.replace_once(
            bench,
            "else pv_cfg['mid_sha' if c==16384 else 'sha']) for i,c,h in s['hits'])",
            "else pv_cfg['inner_mid_sha' if c==16384 else 'inner_sha'] if i in pv_cfg['float_layers'] "
            "else pv_cfg['mid_sha' if c==16384 else 'sha']) for i,c,h in s['hits'])",
        )
        return
    m.replace_once(
        dispatcher,
        "expanded = stage_value and live_probe.MODE != 'int8'",
        "expanded = stage_value and live_probe.MODE not in ('int8','inner16')",
    )
    m.replace_once(
        bench,
        '0 if label.startswith("pv-int8-") else LAYERS',
        '0 if label.startswith(("pv-int8-","pv-inner16-")) else LAYERS',
    )
    m.replace_once(
        bench,
        '"pv16" if label.startswith("pv-int8-") else "f16"',
        '"pv16" if label.startswith("pv-int8-") else "control16" if label.startswith("pv-inner16-") else "f16"',
    )
    for c in (24576, 32768):
        tag = f'"{c}": state["shared_ids"]['
        m.replace_once(
            bench, tag, tag + '"control" if label.startswith("pv-inner16-") else '
        )
    m.replace_once(
        bench,
        "    modes = (pv_cfg.get('control','frozen'),'int8')",
        '    from itertools import permutations\n    modes = ("frozen","inner16","int8")\n    orders = tuple(permutations(modes))',
    )
    if qa:
        m.replace_once(
            bench,
            '            order = ("frozen","int8") if case%2==0 else ("int8","frozen")',
            '            order = orders[case % 6]\n            result["order"] = list(order)',
        )
        m.replace_once(
            bench,
            "print(\"RECALL\",case,result['frozen']['correct'],result['int8']['correct'],flush=True)",
            'print("QA3",case,*(result[x]["correct"] for x in modes),flush=True)',
        )
    else:
        m.replace_once(
            bench,
            "            order = modes if i % 2 == 0 else modes[::-1]",
            "            order = orders[i % 6]",
        )
    m.replace_once(
        bench,
        "else pv_cfg['mid_sha' if c==16384 else 'sha']) for i,c,h in s['hits'])",
        "else pv_cfg['inner_mid_sha' if c==16384 else 'inner_sha'] if mode=='inner16' "
        "else pv_cfg['mid_sha' if c==16384 else 'sha']) for i,c,h in s['hits'])",
    )


def patch_sensitive(m, bench, dispatcher, *, qa, last_float=False):
    """Validate the selected layer schedule for both the four- and eight-layer replay.

    Use the same binaries as the triple. No new operator, scales or answer-
    dependent decisions. All 24 permutations repeat before restarting.
    """
    m.replace_once(
        dispatcher,
        "live_probe.MODE not in ('int8','inner16')",
        "live_probe.MODE not in ('int8','inner16','guard')",
    )
    m.replace_once(
        bench, '("pv-int8-","pv-inner16-")', '("pv-int8-","pv-inner16-","pv-guard-")'
    )
    # The original engine inspects layer 47. validate() also checks every other layer.
    text = bench.read_text()
    final = "pv-inner16-" if last_float else "pv-int8-"
    key = f'label.startswith("{final}")'
    assert text.count(key) == 3
    bench.write_text(text.replace(key, f'label.startswith(("{final}", "pv-guard-"))'))
    m.replace_once(
        bench,
        'modes = ("frozen","inner16","int8")',
        'modes = ("frozen","inner16","int8","guard")',
    )
    m.replace_once(
        bench,
        "if mode=='inner16' else pv_cfg['mid_sha'",
        "if (mode=='inner16' or (mode=='guard' and i in pv_cfg['float_layers'])) else pv_cfg['mid_sha'",
    )
    if not qa:
        m.replace_once(bench, "orders[i % 6]", "orders[i % 24]")
        return
    m.replace_once(bench, "orders[case % 6]", "orders[case % 24]")
    m.replace_once(bench, 'print("QA3",case,', 'print("QA4",case,')
    m.replace_once(
        bench,
        "            report['retrieval'].append(result)",
        """                fp = {pv_cfg['inner_sha'],pv_cfg['inner_mid_sha']}
                result[mode]['floating_calls'] = [sum(h in fp for _,_,h in w['hits']) for w in proof]
            report['retrieval'].append(result)""",
    )
    m.replace_once(
        bench.parent / "run.sh", "20s 7200s docker run", "20s 9600s docker run"
    )


def patch_guard_grid(m, bench, dispatcher, *, scoring):
    """Compare protected layers with an exact layer-2 bypass on the same requests."""
    m.replace_once(
        dispatcher,
        "expanded = stage_value and live_probe.MODE not in ('int8','inner16','guard')",
        "expanded = stage_value and (live_probe.MODE not in ('guard4','guard','keep2')"
        " or (live_probe.MODE == 'keep2' and layer_id == 2))",
    )
    m.replace_once(
        bench,
        '0 if label.startswith(("pv-int8-","pv-inner16-","pv-guard-")) else LAYERS',
        '1 if label.startswith("pv-keep2-") else 0 if label.startswith(("pv-guard4-","pv-guard-")) else LAYERS',
    )
    text = bench.read_text()
    for old, new in (
        (
            'label.startswith(("pv-inner16-", "pv-guard-"))',
            'label.startswith(("pv-guard-", "pv-keep2-"))',
        ),
        ('label.startswith("pv-int8-")', 'label.startswith("pv-guard4-")'),
    ):
        assert text.count(old) == 3
        text = text.replace(old, new)
    bench.write_text(text)
    m.replace_once(
        bench,
        'modes = ("frozen","inner16","int8","guard")',
        "import guard_policy\n    modes = guard_policy.GRID",
    )
    old = next(
        line
        for line in text.splitlines()
        if "assert all(h==(pv_cfg['control_sha']" in line
    )
    assert "i in pv_cfg['float_layers']" in old
    m.replace_once(
        bench,
        old,
        "            assert all(h==guard_policy.grid_hash(pv_cfg,mode,i,c) for i,c,h in s['hits'])",
    )
    if scoring:
        m.replace_once(
            bench,
            "            report['retrieval'].append(result)",
            """                c8 = {pv_cfg['baseline'], pv_cfg['frozen_mid_sha']}
                result[mode]['frozen_calls'] = [sum(h in c8 for _,_,h in w['hits']) for w in proof]
            report['retrieval'].append(result)""",
        )


def prepare_prompt(folder, stage, case=None):
    from longbench import TOKENS, check
    from run import REPORTS
    from run import digest as file_digest

    root = folder.resolve(strict=True)
    assert REPORTS in root.parents and root.name == "prepared"
    rows = check(root)
    assert len(rows) == 387
    digest, idx = min((row["sha256"], i) for i, row in enumerate(rows))
    if case is not None:
        assert 0 <= case < len(rows)
        idx, digest = case, rows[case]["sha256"]
    with (root / "inputs.bin").open("rb") as stream:
        stream.seek(TOKENS.size * idx)
        raw = stream.read(TOKENS.size)
    require = stage / "panel-prompt.bin"
    with require.open("xb") as dest:
        dest.write(raw)
    assert file_digest(require) == digest
    return {"panel_case": idx, "panel_prompt": digest}


def patch(m, stage, args, cfg):
    add_gate_reference(m, stage)
    d = stage / "c8_live_joint.py"
    m.replace_once(
        stage / "live_fused_rope.py",
        "            self.pending = state, (q.data_ptr(),",
        "            self.pv_raw = v\n            self.pending = state, (q.data_ptr(),",
    )
    b = stage / "bench_c8_vllm_32k.py"
    if args.heldout:
        # First validate pinned setup. Explicitly change the actual workload and its fingerprint.
        shutil.copyfile(HERE / "heldout.py", stage / "heldout.py")
        m.replace_once(
            b,
            "    assert engine.llm_engine.vllm_config.scheduler_config.async_scheduling",
            """    from heldout import tokens
    from e2e_bench_common import token_hash
    ids = tokens(INPUT_TOKENS)
    assert len(ids) == 32768 and token_hash(ids) != config["input_token_sha256"]
    config = dict(config, input_token_sha256=token_hash(ids), input_kind="synthetic-zh-weather-v1")
    assert engine.llm_engine.vllm_config.scheduler_config.async_scheduling""",
        )
    if args.transfer:
        shutil.copyfile(HERE / "heldout.py", stage / "heldout.py")
        # Keep the archived calibration request. Switch only after it has
        # populated the static K and V scales, before the first real reference.
        key = (
            '    report["calibration"] = metrics(run("post_pack", "rope-calibration"))'
        )
        m.replace_once(
            b,
            key,
            key
            + """
    from heldout import code_prompt
    from e2e_bench_common import token_hash
    report["calibration_input_sha256"] = config["input_token_sha256"]
    ids = code_prompt(INPUT_TOKENS)
    assert len(ids)==INPUT_TOKENS and token_hash(ids)!=config["input_token_sha256"]
    config = dict(config, input_token_sha256=token_hash(ids), input_kind="synthetic-python-static-kv-v1")
    report["config"] = config""",
        )
    if cfg.get("panel_prompt"):
        m.replace_once(
            b,
            "    from heldout import code_prompt",
            """    import struct
    def code_prompt(length):
        with Path(__file__).with_name("panel-prompt.bin").open("rb") as stream:
            return list(struct.unpack("<32768I", stream.read()))""",
        )
        m.replace_once(
            b,
            "synthetic-python-static-kv-v1",
            "retrieval-32k-panel"
            if args.retrieval_panel is not None
            else "longbench-32k-panel",
        )
    if args.shift:
        m.replace_once(
            b,
            "from heldout import code_prompt",
            "from heldout import shift_prompt as code_prompt",
        )
        m.replace_once(
            b, "synthetic-python-static-kv-v1", "synthetic-zh-catalog-shift-v1"
        )
    if args.float_qk:
        m.replace_once(
            stage / "live_fused_rope.py",
            "            self.pv_raw = v",
            """            import live_probe
            if live_probe.MODE == "shadow":
                shadow_pv = tuple(torch.empty_like(x) for x in (q, k, v))
                original(data, *shadow_pv, *args[4:], **kwargs)
                assert v.equal(shadow_pv[2])
                self.pv_ref = shadow_pv[:2]
            self.pv_raw = v""",
        )
    m.replace_once(
        d,
        '        root = Path("/result") / f"c8-joint-rank{runtime.rank}"',
        '        binaries["pv"] = Path("/mid-ab/pv.o")\n        root = Path("/result") / f"c8-joint-rank{runtime.rank}"',
    )
    if cfg.get("no_expand"):
        # In the mixed mode, every post-8K consumer reads private V8.
        # The fallback constructs its own sparse FP16 values from the cache.
        m.replace_once(
            d,
            "    stage_value = context == 2 * QUERY",
            "    stage_value = context == 2 * QUERY\n    expanded = stage_value",
        )
        m.replace_once(
            d,
            "        if stage_value:\n            shared.prepare_value(state.packed[1], state.scales[1])",
            "        import live_probe\n        expanded = stage_value and live_probe.MODE != 'int8'\n        if expanded:\n            shared.prepare_value(state.packed[1], state.scales[1])",
        )
        m.replace_once(
            d,
            'runtime.shared_counts["v_expand"] += int(stage_value)',
            'runtime.shared_counts["v_expand"] += int(expanded)',
        )
        m.replace_once(
            b,
            '(q_total, counts["v_expand"], counts["native_8k"]) == (3 * LAYERS, LAYERS, LAYERS)',
            '(q_total, counts["v_expand"], counts["native_8k"]) == (3 * LAYERS, 0 if label.startswith("pv-int8-") else LAYERS, LAYERS)',
        )
    if cfg.get("teacher"):
        for name in ("pv_teacher.py", "raw_value.py"):
            shutil.copyfile(HERE / name, stage / name)
        m.replace_once(
            stage / "fixed_decode_tokens.py",
            "        result = self.original(logits, spec_decode_metadata)",
            "        if self.active:\n            import pv_teacher\n            pv_teacher.observe(logits)\n        result = self.original(logits, spec_decode_metadata)",
        )
        m.replace_once(
            d,
            "expanded = stage_value and live_probe.MODE != 'int8'",
            "expanded = stage_value and live_probe.MODE not in ('int8','cached8','direct')",
        )
        m.replace_once(
            b,
            '0 if label.startswith("pv-int8-") else LAYERS',
            '0 if label.startswith(("pv-int8-","pv-matched-direct-")) else LAYERS',
        )
    if cfg.get("direct_v"):
        # In this control only, pack the projected BF16 V once, instead of
        # unpacking the existing INT8 cache into BF16. Decode is unchanged.
        shutil.copyfile(HERE / "raw_value.py", stage / "raw_value.py")
        m.replace_once(
            d,
            "expanded = stage_value and live_probe.MODE != 'int8'",
            "expanded = stage_value and live_probe.MODE not in ('int8','matched')",
        )
        m.replace_once(
            b,
            '0 if label.startswith("pv-int8-") else LAYERS',
            '0 if label.startswith(("pv-int8-","pv-matched-")) else LAYERS',
        )
    if cfg.get("mid_sha"):
        m.replace_once(
            d,
            '        binaries["pv"] = Path("/mid-ab/pv.o")',
            '        binaries["pv"] = Path("/mid-ab/pv.o")\n        binaries["pv16"] = Path("/mid-ab/pv16.o")',
        )
        m.replace_once(
            b,
            '"16384": state["shared_ids"]["f16"]',
            '"16384": state["shared_ids"]["pv16" if label.startswith("pv-int8-") else "f16"]',
        )
    m.replace_once(
        d,
        "        result = shared.attend(state.packed, state.scales, context, output, mode, prepared=prepared, observe=check)",
        DISPATCH,
    )
    m.replace_once(
        b,
        "    def flagos_prefill_swiglu_only(",
        METHODS
        + (TEACHER_METHODS if cfg.get("teacher") else "")
        + "    def flagos_prefill_swiglu_only(",
    )
    if args.private and not args.recall:
        # A natural-generation job ahead of this private replay may occupy
        # the same board for over 30 minutes. Keep the per-job timeout and
        # device checks intact while extending only this private queue wait.
        m.replace_once(
            stage / "run.sh",
            "flock -w 1600 9",
            "flock -w 14400 9"
            if args.retrieval_panel is not None
            or args.thresholds != phase_policy.DEFAULT
            else "flock -w 5400 9",
        )
    if args.heldout or args.natural:
        # A different prompt cannot use the pinned continuation. Finish the
        # untimed natural-generation check before constructing FixedRequestReplay.
        key = "    replay = FixedRequestReplay(engine, config)"
        # Keep temporary IDs in memory only. Persist just digests and agreement.
        m.replace_once(
            b, "    def request(label,", "    pv_ids = {}\n    def request(label,"
        )
        old = "        row, _ = one_request(engine, ids, sampler, arm, attention, moe, label, physical_sha=active_attention,down_sha=active_down)"
        m.replace_once(
            b,
            old,
            old.replace("row, _", "row, pv_tokens")
            + "\n        if label.startswith('pv-'):\n            pv_ids[label] = tuple(pv_tokens)",
        )
        alternate = SHADOW.replace(
            "    run(candidate,'pv-shadow')", "    held = run(candidate,'pv-shadow')"
        ).replace(
            "        report['shadow_only'] = True",
            """        report['shadow_only'] = True
        report['natural_frozen_sha'] = held['output_token_sha256']
        enable(engine,'flagos_select_pv','int8')
        free = run(candidate,'pv-int8-unforced')
        report['natural_int8_sha'] = free['output_token_sha256']
        report['natural_workers'] = validate('int8')
        def agreement(a,b):
            x,y = pv_ids[a], pv_ids[b]
            assert len(x) == len(y) == OUTPUT_TOKENS
            return dict(same_positions=sum(i==j for i,j in zip(x,y)),
                        same_prefix=next((i for i in range(len(x)) if x[i]!=y[i]),len(x)))
        enable(engine,'flagos_select_pv','frozen')
        again = run(candidate,'pv-frozen-repeat')
        validate('frozen')
        enable(engine,'flagos_select_pv','int8')
        twice = run(candidate,'pv-int8-repeat')
        validate('int8')
        report['natural_checks'] = dict(
            frozen_repeat=agreement('pv-shadow','pv-frozen-repeat'),
            int8_repeat=agreement('pv-int8-unforced','pv-int8-repeat'),
            frozen_int8=agreement('pv-frozen-repeat','pv-int8-repeat'))
        if pv_cfg.get('compare_natural'):
            enable(engine, 'flagos_select_pv','matched')
            control_row=run(candidate,'pv-matched-unforced')
            report['natural_matched_sha'] = control_row['output_token_sha256']
            report['natural_matched_workers'] = validate('matched')
            report['natural_checks'].update(
                frozen_matched=agreement('pv-frozen-repeat','pv-matched-unforced'),
                matched_int8=agreement('pv-matched-unforced','pv-int8-repeat'))""",
        )
        if cfg.get("teacher"):
            alternate = alternate.replace(
                "        write(output,report)",
                TEACHER_PHASE + "        write(output,report)",
            )
            assert alternate.count('report["next_token"]') == 1
        if args.recall:
            from longbench import deploy

            if args.continuation:
                from continuation import METHODS as text_methods
                from continuation import stage_files

                stage_files(stage, args.continuation)
                key_method = "    def flagos_prefill_swiglu_only("
                m.replace_once(b, key_method, text_methods + key_method)
            else:
                deploy(stage, args.longbench, reserve=cfg.get("reserve_table", False))
            # Benchmark execution is unchanged until after the pinned calibration
            # and candidate shadow pass. Test completions are always unconstrained.
            alternate = SHADOW.replace(
                "        report['shadow_only'] = True",
                DOCUMENT_PHASE if args.document_check else RECALL_PHASE,
            )
            if args.document_check and args.continuation:
                # These requests only use the original 32K prefix. No target
                # tokens are forced and no text scores are read or written.
                alternate = (
                    alternate.replace(
                        "from recall import input_rows",
                        "from continuation import texts",
                    )
                    .replace(
                        'ranges = [(i,1) for i in pv_cfg["documents"]]',
                        'assert pv_cfg["documents"]==list(range(344))',
                    )
                    .replace(
                        "for case,_,(prompt,_,meta) in input_rows(ranges):",
                        "for case,prompt,_,meta in texts(0,344):",
                    )
                    .replace('meta["sha256"]', 'meta["prompt"]')
                )
            if cfg.get("audit_set") == "format":
                shutil.copyfile(HERE / "format_stress.py", stage / "format_stress.py")
                alternate = alternate.replace(
                    "from recall import input_rows",
                    "from format_stress import input_rows",
                )
            elif args.document_check and not args.longbench and not args.continuation:
                # A retrieval input has answer positions as its metadata.
                # Independently verify all prompt IDs against the baseline report.
                alternate = alternate.replace(
                    ' and token_hash(ids) == meta["sha256"]', ""
                )
            if args.longbench:
                alternate = alternate.replace(
                    "Greedy retrieval.", "LongBench v2 32K subset, greedy decode."
                )
            m.replace_once(
                stage / "run.sh",
                "20s 1000s docker run",
                "20s 12600s docker run"
                if cfg.get("all_documents")
                else "20s 7200s docker run"
                if args.three_way or cfg.get("score_grid")
                else "20s 4800s docker run",
            )
            m.replace_once(
                stage / "run.sh",
                "flock -w 1600 9",
                "flock -w 14400 9"
                if args.retrieval_panel is not None
                or args.thresholds != phase_policy.DEFAULT
                else "flock -w 5400 9",
            )
        m.replace_once(b, key, alternate + key)
    else:
        m.replace_once(b, '    modes = ("serial", "pipe8")', SHADOW)
    m.replace_once(
        b,
        '        enable(engine, "flagos_prefill_swiglu_only", mode == "pipe8")',
        '        enable(engine,"flagos_select_pv",mode)\n        enable(engine,"flagos_prefill_swiglu_only",True)',
    )
    m.replace_once(
        b, 'return metrics(row) | {"fixed_decode_workers": replaced,', REPORT
    )
    m.replace_once(b, "    warmups, rounds =", "    import json\n    warmups, rounds =")
    # The optional matched arm changes only the QK handoff in the C8 control.
    # Always run the initial C8 audits and capture with the frozen dispatch.
    control = (
        '("f16" if label.startswith("pv-matched-") else "s8")'
        if args.matched or cfg.get("compare_natural") or cfg.get("score_grid")
        else '"s8"'
    )
    for context in (24576, 32768):
        old = f'"{context}": state["shared_ids"]["s8"]'
        m.replace_once(
            b,
            old,
            f'"{context}": state["shared_ids"]["pv" if label.startswith("pv-int8-") and {context} in {cfg["contexts"]} and 47 in {cfg["layers"]} else {control}]',
        )
    x = b.read_text()
    assert x.count('mode == "pipe8"') == 3
    x = x.replace('mode == "pipe8"', "True").replace(
        'f"prefill-swiglu-audit-{mode}"', 'f"pv-{mode}-audit"'
    )
    x = x.replace('f"prefill-swiglu-{target}-{mode}-{i}"', 'f"pv-{mode}-{target}-{i}"')
    b.write_text(x)
    m.replace_once(
        stage / "run.sh", "FLAGOS_32K_ROUNDS=12", f"FLAGOS_32K_ROUNDS={args.rounds}"
    )
    if cfg.get("score_grid"):
        patch_score_grid(m, b, d, qa=bool(args.recall))
    if args.three_way:
        patch_three_way(m, b, d, qa=bool(args.recall), shadow=args.document_check)
        if cfg.get("paired_phases") or cfg.get("vector_trial"):
            import phase_pair

            phase_pair.dispatch_config(m, d)
            if cfg.get("peer_control"):
                import vector_pair

                vector_pair.patch_peers(m, d)
        if cfg.get("float_layers") and not args.document_check:
            patch_sensitive(
                m, b, d, qa=bool(args.recall), last_float=47 in cfg["float_layers"]
            )
    if cfg.get("candidate_states"):
        # The final layer is protected for all three contexts. Require the
        # serving worker to report the binary whose output it passed onward.
        for condition, target in (
            ('"pv16" if label.startswith("pv-int8-") else "f16"', "control16"),
            ('"pv" if label.startswith("pv-int8-") and 24576 in', "control"),
            ('"pv" if label.startswith("pv-int8-") and 32768 in', "control"),
        ):
            m.replace_once(
                b,
                condition,
                f'"{target}" if label.startswith("pv-doc-") else ' + condition,
            )
    if cfg.get("vector_trial") and not args.document_check:
        import vector_pair

        vector_pair.patch(m, b, d)
    if cfg.get("guard_grid"):
        patch_guard_grid(m, b, d, scoring=bool(args.recall))
    if cfg.get("choice_probe"):
        import choice_probe

        choice_probe.patch(m, stage, b)
    if cfg.get("observe_segments"):
        import segment_probe

        segment_probe.patch(m, stage, b)
    if cfg.get("observe_decode"):
        import host_observe

        host_observe.patch(m, stage, b)
    if cfg.get("gate_check"):
        add_dense_audit(m, stage, b)
    if args.continuation and not args.document_check:
        from continuation import inject_text

        inject_text(m, b, grid=bool(cfg.get("score_grid")))
        m.replace_once(
            stage / "run.sh", "20s 9600s docker run", "20s 12600s docker run"
        )
    for f in (b, d, stage / "gate_half_vllm_overlay.py"):
        compile(f.read_text(), str(f), "exec")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.set_defaults(name="pv8")
    cli.add_argument("--source", type=Path, default=SOURCE)
    cli.add_argument("--board", type=int, required=True)
    cli.add_argument("--rounds", type=int, default=0)
    cli.add_argument(
        "--mid",
        type=Path,
        help="Optional matched 16K build from run.py --context 16384",
    )
    cli.set_defaults(layers=list(range(48)))
    cli.set_defaults(contexts=[24576, 32768])
    cli.add_argument("--capture", action="store_true")
    cli.add_argument("--raw", action="store_true")
    cli.add_argument(
        "--heldout",
        action="store_true",
        help="Untimed independent input, never mixed with performance pairs",
    )
    cli.add_argument(
        "--float-qk",
        action="store_true",
        help="Untimed post-RoPE BF16 Q/K samples for FP32 attention reference",
    )
    cli.add_argument(
        "--all-q",
        action="store_true",
        help="Capture all BF16 query rows for exhaustive checks",
    )
    cli.add_argument(
        "--natural",
        action="store_true",
        help="Untimed natural generation with the frozen prompt, no forced decode",
    )
    cli.add_argument(
        "--no-expand",
        action="store_true",
        help="Skip the old whole-V expansion only when 16/24/32K all switch",
    )
    cli.add_argument(
        "--matched",
        action="store_true",
        help="Separate timed experiment with the C8 FP16 score / BF16 PV control at all three lengths",
    )
    cli.add_argument(
        "--transfer",
        action="store_true",
        help="Untimed Python test prompt, reusing the frozen prompt's K and V calibration",
    )
    cli.add_argument(
        "--direct-v",
        action="store_true",
        help="Use raw BF16 V for the matched arm, once per layer. Requires --matched and --no-expand.",
    )
    cli.add_argument(
        "--teacher",
        action="store_true",
        help="Untimed, identical-prefix distribution check against same-process controls",
    )
    cli.add_argument(
        "--shift",
        action="store_true",
        help="Untimed change of format after 8K. Use archived K/V calibration.",
    )
    cli.add_argument(
        "--private", action="store_true", help="Board-local research queue"
    )
    cli.add_argument(
        "--recall",
        type=int,
        nargs=2,
        metavar=("START", "COUNT"),
        help="Untimed, 32K retrieval probes shared with T150",
    )
    cli.add_argument("--longbench", type=Path, help="Prepared 32K task directory")
    cli.add_argument(
        "--format-stress",
        action="store_true",
        help="Sequential untimed audit of independent record widths and offsets. No answer scoring.",
    )
    cli.add_argument(
        "--document-check",
        action="store_true",
        help="Untimed. One real shadow request per LongBench domain-length cell.",
    )
    cli.add_argument(
        "--all-documents",
        action="store_true",
        help="Full shadow run over the selected prompts. Requires --document-check --four-way.",
    )
    cli.add_argument(
        "--three-way",
        action="store_true",
        help="Balance all orders of frozen C8, new all-FP16 PV, new mixed PV. Supply two --float-control replay directories.",
    )
    cli.add_argument(
        "--four-way",
        action="store_true",
        help="Measure the fixed layer policy selected from synthetic head error.",
    )
    cli.add_argument(
        "--continuation",
        type=Path,
        help="Score a document continuation with --four-way or --score-grid. No timing.",
    )
    cli.add_argument(
        "--gate-check",
        action="store_true",
        help="Untimed four-way audits of the full layer 0 and 47 SwiGLU in the Fixpipe rounding order.",
    )
    cli.add_argument(
        "--score-grid",
        type=Path,
        help="WORK from --score-pair. Run the two-by-two score/PV comparison, without layer guards.",
    )
    cli.add_argument(
        "--real-panel",
        type=Path,
        help="Export one 32K prompt chosen by input hash, after the pinned calibration. No timings.",
    )
    cli.add_argument(
        "--retrieval-panel",
        type=int,
        choices=range(216),
        metavar="N",
        help="Private retrieval fixture at index N after unmodified C8 calibration.",
    )
    cli.add_argument(
        "--thresholds",
        choices=phase_pages.CHOICES,
        default=phase_policy.DEFAULT,
        help="Set the fixed P rounding table once on worker creation.",
    )
    cli.add_argument(
        "--phase-grid",
        action="store_true",
        help="Untimed matched schedules on --retrieval-panel.",
    )
    cli.add_argument(
        "--real-case",
        type=int,
        help="Explicit index for a separate diagnostic capture. Requires --real-panel.",
    )
    cli.add_argument(
        "--route-audit",
        action="store_true",
        help="Diagnostic only. Separate internal rejection bits, effective tile decisions and output error on all prompts.",
    )
    cli.add_argument(
        "--outer-eight",
        action="store_true",
        help="Additional four-way study. Protect layers 0, 1, and 42 through 47. Requires --four-way.",
    )
    cli.add_argument(
        "--guard-grid",
        action="store_true",
        help="Compare C8, four or eight protected layers, and eight plus exact C8 layer 2. Use --rounds 24 or untimed scoring.",
    )
    cli.add_argument(
        "--candidate-states",
        action="store_true",
        help="Untimed LongBench audit. Propagate candidate outputs and run C8 on the same layer inputs.",
    )
    cli.add_argument(
        "--pair-protection",
        action="store_true",
        help="Untimed shadow only. Replay both modes on the same QKV on all eight protected layers.",
    )
    cli.add_argument(
        "--observe-decode",
        action="store_true",
        help="Explicit diagnostic. Sample thread CPU and wall intervals from the frozen parameter update hook.",
    )
    cli.add_argument(
        "--observe-segments",
        action="store_true",
        help="Separate event diagnostic. Capture QK norm/RoPE, write, preparation and all four prefill chunks at all layers.",
    )
    cli.add_argument(
        "--choice-probe",
        action="store_true",
        help="Diagnostic only. Force a constant five-token answer prefix and score the next letter.",
    )
    cli.add_argument(
        "--paired-phases",
        action="store_true",
        help="Shadow only. Measure legacy, rotate and orbit against exactly one C8 output.",
    )
    cli.add_argument(
        "--vector-trial",
        nargs=4,
        metavar=("TAIL_WORK", "MID_WORK", "TAIL_NAME", "MID_NAME"),
        help="Compare one verified Vector schedule to orbit with the same eight protected layers.",
    )
    cli.add_argument(
        "--reserve-table",
        action="store_true",
        help="Use all 216 preselected reserve retrieval requests without changing the scoring rule.",
    )
    cli.add_argument(
        "--check-peer-control",
        nargs=2,
        metavar=("PEER_TAIL", "PEER_MID"),
        help="Additionally check both FP16 schedules byte for byte on protected layers. Untimed only.",
    )
    args = cli.parse_args()
    if args.check_peer_control and not (
        args.document_check and args.vector_trial and not args.rounds
    ):
        cli.error(
            "--check-peer-control requires an untimed --document-check --vector-trial"
        )
    if args.reserve_table and (
        args.recall != [0, 216]
        or args.longbench
        or args.continuation
        or not (
            args.vector_trial
            or (
                args.thresholds == "orbit"
                and args.four_way
                and args.outer_eight
                and not args.rounds
                and not args.document_check
                and not args.guard_grid
                and not args.score_grid
                and not args.phase_grid
            )
        )
        or args.format_stress
        or args.paired_phases
    ):
        cli.error(
            "--reserve-table requires --recall 0 216 with an orbit scheduling run or final eight-layer policy"
        )
    if args.vector_trial and not (
        args.thresholds == "orbit"
        and args.outer_eight
        and args.four_way
        and not any(
            (
                args.guard_grid,
                args.choice_probe,
                args.pair_protection,
                args.gate_check,
                args.paired_phases,
                args.observe_decode,
                args.phase_grid,
            )
        )
        and (
            (args.rounds == 24 and not args.document_check)
            or (
                not args.rounds
                and not args.document_check
                and (args.longbench or args.continuation or args.recall == [0, 216])
            )
            or (
                args.document_check
                and args.all_documents
                and args.route_audit
                and not args.rounds
            )
        )
    ):
        cli.error(
            "--vector-trial needs eight-layer orbit timing, full scoring or a document check"
        )
    if args.paired_phases and not (
        args.thresholds == "orbit"
        and args.document_check
        and args.all_documents
        and args.four_way
        and args.outer_eight
        and args.route_audit
        and not args.pair_protection
        and not args.candidate_states
        and not args.rounds
        and not args.longbench
        and not args.continuation
        and (args.recall or args.format_stress)
    ):
        cli.error(
            "--paired-phases requires orbit, an eight-layer document audit and retrieval or format inputs"
        )
    if args.choice_probe and (
        not args.longbench
        or not args.outer_eight
        or args.guard_grid
        or args.document_check
        or args.rounds
    ):
        cli.error(
            "--choice-probe requires untimed --outer-eight --four-way --longbench DIR"
        )
    if (args.observe_decode or args.observe_segments) and (
        (args.observe_decode and args.observe_segments)
        or not args.outer_eight
        or args.guard_grid
        or args.rounds != 24
        or args.recall
        or args.continuation
        or args.longbench
        or args.document_check
    ):
        cli.error(
            "Choose one observation mode with --outer-eight --four-way --rounds 24, without other diagnostics"
        )
    if args.candidate_states and not (
        args.outer_eight
        and args.longbench
        and args.document_check
        and args.all_documents
        and args.route_audit
        and not args.pair_protection
    ):
        cli.error(
            "--candidate-states is only for the full eight-layer document audit without paired controls"
        )
    if args.pair_protection and not (
        args.outer_eight
        and args.document_check
        and args.all_documents
        and args.route_audit
    ):
        cli.error(
            "--pair-protection requires --outer-eight --document-check --all-documents --route-audit"
        )
    if args.guard_grid and (
        not args.outer_eight or args.document_check or args.gate_check
    ):
        cli.error(
            "--guard-grid requires --outer-eight --four-way with --rounds 24 or untimed scoring"
        )
    if args.outer_eight and (
        not args.four_way
        or args.gate_check
        or (args.document_check and not args.all_documents)
    ):
        cli.error(
            "--outer-eight requires --four-way without --gate-check. For document checks use --all-documents."
        )
    if args.route_audit and not args.all_documents:
        cli.error("--route-audit requires --all-documents")
    if args.retrieval_panel is not None and args.real_panel:
        cli.error("Select exactly one capture source")
    if args.phase_grid and (
        args.retrieval_panel is None or args.thresholds != phase_policy.DEFAULT
    ):
        cli.error("--phase-grid needs --retrieval-panel with legacy thresholds")
    if args.thresholds != phase_policy.DEFAULT and not (
        args.outer_eight or args.retrieval_panel is not None or args.real_panel
    ):
        cli.error(
            "Non-default thresholds require an eight-layer run or a panel capture"
        )
    if args.real_case is not None and not args.real_panel:
        cli.error("--real-case requires --real-panel")
    if args.real_panel or args.retrieval_panel is not None:
        if (
            not args.mid
            or not args.no_expand
            or args.rounds
            or args.natural
            or args.teacher
            or args.longbench
            or args.continuation
            or args.recall
            or args.transfer
            or args.heldout
            or args.shift
            or args.matched
            or args.direct_v
            or args.four_way
            or args.three_way
            or args.score_grid
            or args.gate_check
        ):
            cli.error(
                "--real-panel needs --mid and --no-expand with no other experiments"
            )
        args.capture = args.raw = args.float_qk = args.all_q = args.transfer = True
    if args.score_grid and (
        not args.mid
        or not args.no_expand
        or args.three_way
        or args.four_way
        or args.gate_check
        or args.teacher
        or args.capture
        or args.shift
        or args.transfer
        or args.heldout
        or args.raw
        or args.natural
        or args.matched
        or args.direct_v
        or args.document_check
        or args.name != "pv8"
        or (
            not args.longbench
            and not args.continuation
            and not args.recall
            and args.rounds != 24
        )
    ):
        cli.error(
            "--score-grid needs --mid, --no-expand and either --rounds 24 or standalone scoring"
        )

    if args.gate_check and (
        not args.four_way
        or args.rounds
        or args.longbench
        or args.recall
        or args.continuation
        or args.capture
        or args.natural
        or args.transfer
        or args.heldout
        or args.shift
        or args.teacher
        or args.direct_v
    ):
        cli.error(
            "--gate-check requires a dedicated --four-way run without timing or scoring"
        )
    if args.continuation and (
        args.longbench
        or (args.document_check and not args.all_documents)
        or not (args.four_way or args.score_grid)
        or args.rounds
    ):
        cli.error(
            "--continuation requires untimed --four-way or --score-grid without --longbench, or a full source-document shadow check"
        )
    documents = args.longbench or args.continuation
    if args.format_stress:
        import format_stress

        if (
            documents
            or args.recall
            or not (
                args.all_documents
                and args.route_audit
                and args.outer_eight
                and args.document_check
            )
        ):
            cli.error(
                "--format-stress requires a separate eight-layer document audit with --route-audit"
            )
        args.recall = [0, format_stress.TOTAL]
    scoring = bool(documents or args.recall)
    if args.four_way:
        if (
            args.three_way
            or (scoring and args.rounds)
            or (not scoring and not args.gate_check and args.rounds != 24)
        ):
            cli.error(
                "Use --four-way with a scoring mode or with --rounds 24. Do not pass --three-way."
            )
        args.three_way = True
    if args.three_way and (
        not args.no_expand
        or not args.mid
        or args.name != "pv8"
        or args.matched
        or args.direct_v
        or (args.document_check and not args.four_way)
        or (scoring and args.rounds)
        or (
            not scoring
            and not args.gate_check
            and args.rounds not in (6, 12, 18, 24, 30)
        )
    ):
        cli.error(
            "--three-way requires --mid --no-expand with either timed multiples of six or untimed scoring"
        )
    if args.all_documents and not (args.document_check and args.four_way):
        cli.error("--all-documents requires --document-check --four-way")
    if args.document_check and (
        not args.no_expand
        or not args.mid
        or not (
            (args.longbench and not args.recall)
            or (
                args.all_documents
                and args.outer_eight
                and args.route_audit
                and (
                    (args.continuation and not args.recall)
                    or args.format_stress
                    or (not documents and args.recall == [0, 216])
                )
            )
        )
    ):
        cli.error(
            "--document-check requires --mid --no-expand and --longbench. "
            "For --outer-eight --all-documents --route-audit, --recall 0 216 "
            "or --continuation DIR may replace --longbench."
        )
    total = format_stress.TOTAL if args.format_stress else 216
    if documents:
        if args.continuation:
            from continuation import check
        else:
            from longbench import check
        total = len(check(documents))
        if args.recall is None:
            args.recall = [0, total]
    if args.recall:
        start, count = args.recall
        if (
            count < 1
            or start < 0
            or start + count > total
            or args.rounds
            or args.capture
            or args.teacher
            or args.transfer
            or args.heldout
            or args.shift
        ):
            cli.error(
                "Select a valid standalone retrieval slice without timing, teacher forcing, or tracing."
            )
        args.natural = True
    if args.shift:
        if args.transfer:
            cli.error("--shift selects its own transfer prompt")
        args.transfer = True
    if args.direct_v and not (args.no_expand and args.matched):
        cli.error("--direct-v requires --matched and --no-expand")
    if args.transfer:
        if args.heldout or args.natural:
            cli.error("--transfer selects its own prompt")
        args.natural = True
    if args.teacher and (
        args.rounds or not args.no_expand or not (args.natural or args.heldout)
    ):
        cli.error(
            "--teacher requires --no-expand and --natural, --heldout or --transfer without timings"
        )
    if args.no_expand and not args.mid:
        cli.error("--no-expand requires --mid")
    if args.all_q:
        assert args.float_qk
    if args.heldout or args.natural:
        assert args.rounds == 0
    if args.float_qk:
        assert args.capture and args.raw and not args.rounds
    assert not args.raw or args.capture
    assert 0 <= args.rounds <= 32 and 0 <= args.board < 8
    assert set(args.layers) <= set(range(48))
    m = original(args.source)
    root, stage, out = stage_c8(m, args.board, args.private)
    center_sha = m.digest(HERE / "center_runtime.py")

    def validate_source(work, mid):
        source = work / REPLAY / "input"
        result = m.read(source.parent / "report.json")
        assert not result["config"].get("diagnose")
        phase_pages.check_live(result["config"], args.thresholds)
        if args.thresholds in phase_pages.PAGED:
            assert result["config"]["page_source"] == m.digest(HERE / "phase_pages.py")
        digest = m.digest(source / (args.name + ".o"))
        expected = m.F16 if mid else m.BASELINE
        assert result["completed"] and result["sha256"][args.name] == digest != expected
        assert result["sha256"]["f16" if mid else "s8"] == expected
        assert result["config"]["board"] == args.board and "ranks" in result
        assert (
            result["config"]["mid"] == mid
            and result["config"]["center_sha256"] == center_sha
        )
        for rank in ("0", "1"):
            record = result["ranks"][rank]
            for case in ("normal", "stress", "boundary"):
                trial = record[case][args.name]
                assert not trial["flag_diff"] and trial["rejection_exact"]
        return source, digest

    source, digest = validate_source(args.work, False)
    prefix_sha = m.read(args.work / REPLAY / "report.json")["config"].get(
        "prefix_sha256"
    )
    if prefix_sha:
        assert prefix_sha == m.digest(HERE / "prefix_v.py")
        shutil.copyfile(HERE / "prefix_v.py", stage / "prefix_v.py")
    mid_sha = None
    if args.mid:
        second, mid_sha = validate_source(args.mid, True)
        assert (
            m.read(args.mid / REPLAY / "report.json")["config"].get("prefix_sha256")
            == prefix_sha
        )
        args.contexts = [16384, 24576, 32768]
        shutil.copyfile(second / (args.name + ".o"), stage / "pv16.o")
    cfg = {
        "sha": digest,
        "private": args.private,
        "recall": args.recall,
        "benchmark": "longbench_v2_32k"
        if args.longbench
        else ("retrieval" if args.recall else None),
        "center_sha256": center_sha,
        "mid_sha": mid_sha,
        "no_expand": args.no_expand,
        "wide": m.read(args.work / REPLAY / "report.json")["config"].get("wide", False),
        "all_q": args.all_q,
        "name": args.name,
        "board": args.board,
        "contexts": args.contexts,
        "layers": args.layers,
        "capture": args.capture,
        "raw": args.raw,
        "float_qk": args.float_qk,
        "heldout": args.heldout,
        "natural": args.heldout or args.natural,
        "transfer": args.transfer,
        "baseline": m.BASELINE,
        "stage_sha": m.digest(stage / "bench_c8_vllm_32k.py"),
    }
    if prefix_sha:
        cfg["prefix_sha256"] = prefix_sha
    if args.shift:
        cfg["shift"] = True
    if args.real_panel:
        cfg.update(prepare_prompt(args.real_panel, stage, args.real_case))
    if args.retrieval_panel is not None:
        import retrieval_case

        cfg.update(retrieval_case.deploy(args.retrieval_panel, stage, PROJECT))
    if args.thresholds != phase_policy.DEFAULT or args.phase_grid:
        assert not prefix_sha and not cfg["wide"]
        for panel in (args.work, args.mid):
            sw = m.read(panel / REPLAY / "report.json")["config"]
            assert sw["advance_tiles"] and not sw.get("tune")
        cfg.update(
            thresholds=args.thresholds,
            threshold_sha256=phase_pages.fingerprint(args.thresholds),
            page_source=m.digest(HERE / "phase_pages.py"),
            threshold_source=m.digest(HERE / "phase_policy.py"),
        )
        shutil.copyfile(HERE / "phase_policy.py", stage / "phase_policy.py")
        shutil.copyfile(HERE / "phase_pages.py", stage / "phase_pages.py")
    if args.phase_grid:
        cfg["phase_grid"] = {k: phase_policy.fingerprint(k) for k in phase_policy.NAMES}
        shutil.copyfile(HERE / "document_proof.py", stage / "document_proof.py")
    if args.continuation:
        from continuation import FORMAT

        cfg["benchmark"] = FORMAT
    if args.score_grid:
        score_grid_config(
            args,
            cfg,
            m.read(args.score_grid / REPLAY / "report.json"),
            m.BASELINE,
            m.F16,
        )
    if args.mid and cfg["wide"] and cfg["natural"] and not args.recall:
        cfg.update(compare_natural=True, control_sha=m.F16)
    if args.four_way:
        import guard_policy

        if args.outer_eight:
            cfg["outer_eight"] = True
        if args.observe_decode:
            cfg["observe_decode"] = True
        if args.observe_segments:
            cfg["observe_segments"] = True
        if args.choice_probe:
            cfg["choice_probe"] = True
        if args.guard_grid:
            cfg.update(guard_grid=True, frozen_mid_sha=m.F16)
        cfg["float_layers"] = list(guard_policy.select(args.outer_eight))
        if args.gate_check:
            cfg["gate_check"] = True
    if args.three_way:
        for path, key, file in [
            (source, "inner_sha", "control.o"),
            (second, "inner_mid_sha", "control16.o"),
        ]:
            pair = m.read(path.parent / "report.json")
            expected = ["pv8", "inner16"]
            if pair["config"].get("advance_tiles"):
                expected += ["prior8", "prior16"]
                assert all(
                    row["stats"][name]["same_v2"] and row["stats"][name]["repeat"]
                    for row in pair["ranks"].values()
                    for name in ("pv8", "inner16")
                )
            if pair["config"].get("phase_controls"):
                phase_pages.validate(pair["config"])
                expected += ["legacy", "rotate", "roll"]
            assert pair["config"]["names"] == expected
            binary = path / "inner16.o"
            cfg[key] = m.digest(binary)
            assert cfg[key] == pair["sha256"]["inner16"] != pair["sha256"]["pv8"]
            for rec in pair["ranks"].values():
                assert (
                    rec["stats"]["inner16"]["repeat"]
                    and rec["stats"]["inner16"]["l2"] < 0.01
                )
                for case in ("normal", "stress", "boundary"):
                    assert (
                        not rec[case]["inner16"]["flag_diff"]
                        and rec[case]["inner16"]["rejection_exact"]
                    )
            shutil.copyfile(binary, stage / file)
    if args.document_check:
        from longbench import shadow_cases

        if args.format_stress:
            cfg.update(
                audit_set="format",
                benchmark=format_stress.FORMAT,
                format_source=m.digest(HERE / "format_stress.py"),
            )
            assert total == format_stress.TOTAL
        elif args.longbench:
            cases = shadow_cases(check(args.longbench))
            assert total == 387 and len(cases) == 17
        else:
            assert args.all_documents and args.outer_eight and args.route_audit
            assert total == (344 if args.continuation else 216)
            cfg["audit_set"] = "source" if args.continuation else "retrieval"
        if args.all_documents:
            cases = list(range(total))
            cfg["all_documents"] = True
            cfg["route_audit"] = args.route_audit
            if args.candidate_states:
                cfg["candidate_states"] = True
            if args.pair_protection:
                cfg["pair_protection"] = True
            shutil.copyfile(HERE / "document_proof.py", stage / "document_proof.py")
        cfg["documents"] = cases
        if args.four_way:
            cfg["shadow_guard"] = True
    if args.teacher:
        if not cfg.get("compare_natural"):
            cli.error("--teacher needs FP16 scores at all three positions")
        cfg["teacher"] = True
    if args.matched:
        if not (args.mid and cfg["wide"] and args.rounds):
            cli.error("--matched requires a wide build, --mid and positive --rounds")
        cfg.update(control="matched", control_sha=m.F16)
    if args.direct_v:
        cfg.update(direct_v=True, packing_sha=m.digest(HERE / "raw_value.py"))
    if args.paired_phases:
        import phase_pair

        phase_pair.stage_controls(m, stage, cfg, source, second)
    if args.reserve_table:
        cfg["reserve_table"] = True
    if args.vector_trial:
        import vector_pair

        vector_pair.stage_trial(
            m,
            stage,
            cfg,
            args.vector_trial,
            (source, second),
            REPLAY,
            PROJECT / "reports",
        )
        if args.check_peer_control:
            vector_pair.stage_peers(
                m, stage, cfg, args.check_peer_control, REPLAY, PROJECT / "reports"
            )
    m.save(stage / "pv_config.json", cfg)
    shutil.copyfile(source / (args.name + ".o"), stage / "pv.o")
    shutil.copyfile(
        source / "c8_paged_int8_pv_runtime.py", stage / "c8_paged_int8_pv_runtime.py"
    )
    for file in ("live_probe.py", "center_runtime.py", "guard_policy.py"):
        shutil.copyfile(HERE / file, stage / file)
    patch(m, stage, args, cfg)
    print("PAIRED", out / "paired", flush=True)
    subprocess.run(["bash", stage / "run.sh", root], check=True)
    final = m.read(out / "paired/c8-result.json")
    assert final["pv"] == cfg and len(final["pv_shadow"]) == 2
    assert final.get("completed") if args.rounds else final.get("shadow_only")
    if args.vector_trial:
        assert vector_pair.check_pair(cfg, final["pv_shadow"]) == 240
    if args.real_panel or args.retrieval_panel is not None:
        assert final["config"]["input_token_sha256"] == cfg["panel_prompt"]
        assert final["config"]["input_kind"] == (
            "retrieval-32k-panel"
            if args.retrieval_panel is not None
            else "longbench-32k-panel"
        )
    if args.phase_grid:
        for worker in final["pv_shadow"]:
            assert len(worker["checks"]) == 144
            assert all(
                set(x["phase_grid"]) == set(phase_policy.NAMES[1:])
                for x in worker["checks"]
            )
    if args.document_check:
        assert final["documents_completed"] and len(final["document_checks"]) == len(
            cfg["documents"]
        )
        if args.all_documents:
            import document_proof

            assert document_proof.verify_raw(out / "paired/c8-result.json") == total
    elif args.recall:
        assert (
            final["retrieval_completed"] and len(final["retrieval"]) == args.recall[1]
        )
    if args.gate_check:
        assert (
            final["gate_check_completed"]
            and not final["samples"]
            and not final["warmups"]
        )
    if args.teacher:
        assert final["next_token"]["positions"] == 128
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
