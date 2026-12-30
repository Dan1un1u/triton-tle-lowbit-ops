"""CPU-only negative controls for attribution and AB/BA receipts, no model inputs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import flow
import tally
import opportunity
import summary
import screening
import ffn_recipe
import ffn_ordering
import device_stats
import loops
import milestone
import study_protocol


def load():
    return tally.read(tally.ROOT/"bw1000_pv/promotion_evidence/s296/s296bridge/solo.json")


class AuditTest(unittest.TestCase):
    def test_e4m5_rounding_grid(self):
        import struct
        def f(x):
            return struct.unpack('!f',struct.pack('!I',x))[0]
        def u(x):
            return struct.unpack('!I',struct.pack('!f',x))[0]
        for top in (10,14):
            bias=(top-15+127)<<23
            threshold=2.**(top-14)
            def restore(m):
                a=f((m<<18)+bias)
                return min(a,a*2-threshold)
            def encode(v):
                return min(511,(u(max(v,v*.5+.5*threshold))-bias+131072)>>18)
            for m in range(512):
                exact=((m&31)+32*(m>=32))*2.**(max(1,m>>5)+top-20)
                self.assertEqual(exact,restore(m))
                self.assertEqual(encode(exact),m)
                if m!=511:
                    self.assertEqual(encode((exact+restore(m+1))*.5),m+1)
            self.assertEqual(encode(2.**20),511)

    def test_product_block_contrast(self):
        from product_pairs import stats
        r=stats([[100+i,108+i,112+i,104+i] for i in range(16)])
        self.assertEqual(r["wins"],16)
        self.assertEqual(r["block_interval_ms"],[8.,8.])
        self.assertEqual(r["net_ms"],8.)
        self.assertEqual(stats([[99,100,100,101]]*16)["net_ms"],0.)

    def test_full_rows_ownership(self):
        import row_plan
        budget=[row_plan.owner(n) for n in row_plan.MODULES]
        self.assertEqual([q["int32_per_lane"] for q in budget],[96,64,32])
        self.assertTrue(all(q["logical_handoff_saved_bytes"]==192*2**20 for q in budget))
        self.assertEqual(budget[-1]["input_bytes_per_cta"]["staged"],6*128*1024)
        self.assertEqual(sorted(row_plan.fragment(i) for i in range(64)),list(range(64)))

    def test_two_capture_orders(self):
        from product_position import folded,combine
        from ffn_product_link import capture_slots
        self.assertEqual(folded([10,14,16,12]),4.)
        def trial(reverse):
            swing=3 if reverse else -3
            return dict(bus=1,code={},capture=capture_slots(reverse),
                        timings=dict(decode_s=dict(net_ms=11+swing)),
                        active_difference=dict(tail=10,gate=-1,attention=swing,between_ms=2))
        s=combine(trial(False),trial(True))
        self.assertEqual((s["graph_ms"],s["edited_trace_ms"],s["unedited_trace_ms"]),(11.,9.,0.))
        with self.assertRaises(AssertionError): combine(trial(False),trial(False))
        with self.assertRaises(AssertionError): combine(trial(False),dict(trial(True),bus=2))

    def test_product_contract(self):
        import io,contextlib,launch
        import ffn_product_link as wire
        from ffn_recipe import physical
        args=("--gpu render --ref-src ref --root proof --cases qa --out result --op-proof x "
              "--decode-proof y --decode-pair rgt --arms s296 p_u1+cross --packed-decode 164 "
              "--compact-proof z --audit-dev --limit 16 --telemetry --mirror-product natural").split()
        trial=launch.parse(args)
        self.assertEqual(physical(trial.arms,trial.packed_decode),60)
        self.assertFalse(trial.prior_first)
        self.assertTrue(launch.parse(["--prior-first",*args]).prior_first)
        self.assertEqual(wire.capture_slots(True),[0,2,1,4,3])
        self.assertEqual(wire.capture_slots(False),[0,1,2,3,4])
        for old,new in [("rgt","rt"),("164","64"),("16","128"),("p_u1+cross","pd128+cross")]:
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse([new if x==old else x for x in args])
        for mode,name in wire.MODES.items():
            r=dict(study="v",contracts={},ref="ref",index="x",bus=42,
                   libraries=dict(ffn_rank="h",ffn_tail="d"))
            q=dict(r,sites=508,verified=True,comparison=wire.FIELDS,route_width=8,consumers=128,
                   product_layout=dict(pitch=1536,width=768,down_panel=60,dtype="BF16"),
                   libraries=dict(r["libraries"],ffn_product="new"),
                   producer_modes={"control":[10,64],name:[13,mode]},
                   checks={name:[0]*8,"control":[0]*8},
                   reference={"out":[0,0.,0.],"encoded":[0,0.,0.]})
            c=wire.bind_product(q,r,mode,60,"v")
            self.assertEqual(wire.gate_record(c)["kernel_mode"],13)
            for field,value in [("sites",507),("index","other"),("bus",19),
                                ("comparison",wire.FIELDS[:-1]),("libraries",r["libraries"]),
                                ("producer_modes",{name:[10,mode]}),("study","next")]:
                with self.assertRaises(AssertionError):
                    wire.bind_product(dict(q,**{field:value}),r,mode,60,"v")
            for i in range(8):
                broken=copy.deepcopy(q)
                broken["checks"][name][i]=1
                with self.assertRaises(AssertionError):
                    wire.bind_product(broken,r,mode,60,"v")

    def test_scaled_quartet_bins(self):
        import struct
        def f(b):
            return struct.unpack("!f",struct.pack("!I",b))[0]
        def u(v):
            return struct.unpack("!I",struct.pack("!f",v))[0]
        # The extrema in each FP32 interval suffice by monotonicity.
        for e in range(95,158):
            cut=[0]+[(i<<21)-65536 for i in range(1,5)]+[1<<23]
            for a,b in zip(cut,cut[1:]):
                for m in (a,b-1):
                    peak=(e<<23)+m
                    code=((peak+65536)>>21)-379
                    self.assertTrue(1<=code<=253)
                    step=f((code+352)<<21)
                    inv=f(u(1./step)&-128)
                    self.assertTrue(1.-2**-16 <= step*inv <= 1.)
                    self.assertLess(f(peak)*inv,127.5)
                    self.assertGreaterEqual(f(peak)/step,102.)

    def test_panel_prefetch(self):
        from ffn_hcu_banks import BANKS,PUBLISH,DEPTH,SLICE,FLAT,schedule,move
        for size in (12,32):
            for key,(slots,distance,_,_) in (BANKS|PUBLISH|DEPTH|SLICE|FLAT).items():
                rows=schedule(size,key)
                self.assertEqual([v[2] for v in rows],[i%slots for i in range(size-1)])
                self.assertEqual([v[1][0] for v in rows if v[1]],list(range(distance,size)))
                self.assertEqual([v[3] for v in rows],[3*min(distance-1,size-2-j) for j in range(size-1)])
                self.assertEqual([v[1][1] for v in rows if v[1]],[(i-1)%slots for i in range(distance,size)])
                self.assertEqual(sum(v[1] is not None for v in rows)+distance-1,size-1)
        self.assertEqual(move("v[75:78], v75, s[4:7]",75,123),"v[123:126], v123, s[4:7]")
        self.assertEqual(move("v75, v[94:95]",90,137),"v75, v[141:142]")

    def test_prefetch_preserves_gate_source_order(self):
        from ffn_hcu_prescale import gate_routes,X_ID,GATE_ROUTES,prefetch
        seq=["s_nop 0"]*62
        for i,v in zip(X_ID["gate"],(69,67,65,71)):
            seq[i]=f"global_load_dword v109, v[{v}:{v+1}], off"
        self.assertEqual(gate_routes(seq),GATE_ROUTES)
        loads,_=prefetch("gate","x",149,{})
        self.assertEqual([int(op.rsplit(" v",1)[1]) for op in loads if op.startswith("v_lshr")],
                         [69,67,65,71])
        seq[18],seq[61]=seq[61],seq[18]
        with self.assertRaises(AssertionError): gate_routes(seq)

    def test_bf16_row_pairing(self):
        # Every 16-bit pattern transports exactly. Signed zeros differ.
        src=list(range(65536))
        raw=[(x&0xffff)|((65535-x)<<16) for x in src]
        self.assertEqual([x&65535 for x in raw],src)
        self.assertEqual([x>>16 for x in raw],src[::-1])
        # For finite BF16 values, unsigned magnitude compares as bits.
        import struct
        val=lambda x:struct.unpack("<f",struct.pack("<I",x<<16))[0]
        self.assertTrue(all(val(x)<val(x+1) for x in range(0x7f7f)))
        cols=[j*128+t+64*h for j in range(6) for t in range(64) for h in range(2)]
        self.assertEqual(sorted(cols),list(range(768)))

    def test_source_operand_permutations(self):
        from ffn_hcu_number import CASES,READ,permutation,change
        for part,groups in READ.items():
            for k in ("idle4","slots4up","phase0","phase1","phase2","phase3"):
                lut=permutation(part,k)
                undo={b:a for a,b in lut.items()}
                self.assertEqual(len(lut),len(undo))
                for g in groups:
                    s=f"ds_read2st64_b64 v[{g}:{g+3}], v71 offset1:16"
                    self.assertEqual(change(change(s,lut),undo),s)
                if k.startswith("phase"):
                    self.assertEqual([lut[groups[j]] for j in (1,2,5,6)],
                                     list(range(groups[-1]-12+CASES[k],groups[-1]+4+CASES[k],4)))
        with self.assertRaises(AssertionError):
            change("ds_read_b128 v[13:16], v4",{15:20})

    def test_stripe_addresses(self):
        import operator
        from ffn_hcu_stripes import convert,certify,coord
        for variant in ("copy","tight","stripe"):
            cert=certify(variant)
            self.assertEqual((cert["words"],cert["deliveries"]),(3072,8192))
            if variant=="stripe":
                self.assertEqual(cert["start_banks_16"],16)
                self.assertEqual(cert["separation"],512)
            # Independently interpret the few emitted prologue operations.
            ops=convert(variant,"a","b","t","u")
            for address in range(0,8192,8):
                tab={"a":address}
                def src(x): return tab[x] if x in tab else int(x,0)
                for ins in ops:
                    op,d,x,*y=ins.replace(",","").split()
                    if op=="v_mov_b32_e32":tab[d]=src(x)
                    else:
                        f={"and":operator.and_,"xor":operator.xor,"or":operator.or_,
                           "lshrrev":lambda a,b:b>>a,"lshlrev":lambda a,b:b<<a}
                        tab[d]=f[op.split("_")[1]](src(x),src(y[0]))
                self.assertEqual(tab["b"],coord(address,variant))
        self.assertEqual(len({coord(a,"stripe") for a in range(0,8192,8)}),1024)

    def test_flat_addresses(self):
        from ffn_flat_address import triplets
        for n in (12,32):
            base=0
            for i,(x,w,advance) in enumerate(triplets(n)):
                self.assertEqual(x,(i+1)*64)
                self.assertEqual(w+base,i*1024)
                self.assertTrue(0<=w<4096 and 0<x<4096)
                base+=advance
            self.assertEqual(base,(n-1)*1024)
        with self.assertRaises(AssertionError): list(triplets(13))

    def test_decode_zero_weight_payload(self):
        from zero_traffic import traffic,SPECS
        count=8*48*127
        c=dict(verified=True,diagnostic=True,protocol="first eight fit, last eight screen",
               layers=48,steps=127,counts="values covered",observer="synthetic",
               widths=[1,4,8,16,32,64],peak_zero=0,near_half_step=1,results={})
        for kind,(k,experts,_) in SPECS.items():
            size=count*k*experts
            zeros=size if kind=="gate" else size//4
            r=c["results"][kind]=dict(values=size)
            for v in ("observed","sorted","optimistic_fixed_bound"):
                r[v]=dict(counts=[zeros]*6)
        result=traffic(c)
        item=result["layouts"]["observed"]["16"]
        self.assertEqual(item["ideal_skipped_mib"],(24+12/4)*48*127)
        self.assertEqual(item["percent"],75.)
        self.assertEqual(item["near_sensitivity_max_mib"]-item["ideal_skipped_mib"],16*2048/(8*2**20))
        c["results"]["down"]["observed"]["counts"][4]-=1
        with self.assertRaises(AssertionError):traffic(c)

    def test_activation_lds_staging(self):
        from ffn_hcu_slice import KEYS,DOT,page,shifted
        from ffn_hcu_banks import publish
        wait="s_waitcnt lgkmcnt(0)"
        gate="s_barrier"
        reads=["ds_read2st64_b64 v[103:106], v85 offset0:%d offset1:%d"%(i,i+4)
               for i in (32,0,16,40,32,0,16,40)]
        x=["ds_write_b64 v72, v[90:91] offset:16384","ds_write_b64 v75, v[92:93] offset:16384"]
        w=["ds_write2st64_b64 v72, v[94:95], v[98:99] offset1:16",
           "ds_write2st64_b64 v75, v[96:97], v[100:101] offset1:16"]
        dots=[DOT+"v%d"%i for i in range(8)]
        for n in (12,32):
            self.assertEqual((page(0,n),page(n-1,n)),(0,0))
            for key in KEYS:
                bank=0
                for i in range(n-1):
                    d=3 if i<n-2 else 0
                    base=[wait,gate,*reads,wait,wait,gate]
                    stores=[f"s_waitcnt vmcnt({d})",*w,*x] if n==12 else [
                        f"s_waitcnt vmcnt({d+2})",*x,f"s_waitcnt vmcnt({d})",*w]
                    publish(base,stores,dots,True)
                    ops=shifted(base,key,i,n,d)
                    self.assertEqual(sum("offset0:48 " in s or "offset0:56 " in s for s in ops),4*bank)
                    fence=ops.index(gate,2)
                    self.assertGreater(ops.index(w[0]),fence)
                    update=next(j for j,s in enumerate(ops) if s.startswith("ds_write_b64"))
                    early=key not in ("xorder","xping") and i<n-2
                    self.assertEqual(update<fence,early)
                    other=int("offset:24576" in ops[update])
                    if early: self.assertNotEqual(other,bank)
                    bank=other
                self.assertEqual(bank,0)

    def test_static_and_dynamic_scale_offsets(self):
        from ffn_hcu_prescale import X_ID, W_OFFSETS, address_check, prefetch
        for name, src in X_ID.items():
            address_check(name)
            pos = {j+101: "global_load_dword v1, v2, s[14:15] offset:"+str(4*i)
                   for j,i in enumerate(sorted(W_OFFSETS))}
            for groups, n in (("",0), ("x",4), ("w",16), ("xw",20)):
                load, dest=prefetch(name, groups, 149, pos)
                self.assertEqual(sum(x.startswith("global_load") for x in load),n)
                self.assertEqual(set(dest.values()),set(range(149,149+n)))
                if "x" in groups:
                    self.assertTrue(all(i in dest for i in src))
            pos.popitem()
            with self.assertRaises(AssertionError):
                prefetch(name,"w",149,pos)

    def test_paired_activations_in_32k(self):
        from ffn_hcu_rotor import layout, relocate, remap
        for n in (32, 12):
            trace = layout(n)
            self.assertEqual(len(trace), n*3//2)
            self.assertEqual(trace[-1][1], {0: ("w",n-1), 1: ("w",n-1), 2: ("x",n-1)})
            for a,b in trace:
                self.assertFalse(set(a)&set(b))
                self.assertTrue((set(a)|set(b)).issubset(range(4)))
        with self.assertRaises(AssertionError):
            layout(16)
        w = "ds_read2st64_b64 v[109:112], v76 offset1:8"
        self.assertTrue(relocate(w,"w",2).endswith("offset0:32 offset1:40"))
        with self.assertRaises(AssertionError):
            relocate(w,"w",1)
        x = "ds_read2st64_b64 v[102:105], v85 offset0:32 offset1:36"
        self.assertTrue(relocate(x,"x",0).endswith("v85 offset1:4"))
        self.assertTrue(remap(x,{102+i:173+i for i in range(4)}).startswith("ds_read2st64_b64 v[173:176]"))
        with self.assertRaises(AssertionError):
            remap(x,{105:176})

    def test_double_lds_retirement(self):
        from ffn_hcu_banks import publish, schedule, DOT
        from ffn_hcu_pages import STUDIES, pages, FENCE, offset, relocate, coverage
        self.assertEqual(coverage()["qwords"],6144)
        reads=["ds_read2st64_b64 v[103:106], v85 "+s for s in
               ("offset0:32 offset1:36","offset1:8","offset0:16 offset1:24","offset0:40 offset1:44")]*2
        x=["ds_write_b64 v72, v[90:91] offset:16384","ds_write_b64 v75, v[92:93] offset:16384"]
        w=["ds_write2st64_b64 v72, v[94:95], v[98:99] offset1:16",
           "ds_write2st64_b64 v75, v[96:97], v[100:101] offset1:16"]
        self.assertTrue(offset(w[0]).endswith("offset0:48 offset1:64"))
        self.assertTrue(offset(x[0]).endswith("offset:40960"))
        with self.assertRaises(AssertionError):
            offset("ds_write_b64 v71, v[91:92] offset:24576")
        for n in (12,32):
            for key,(_,joined,_,how) in STUDIES.items():
                self.assertEqual(schedule(n,key),schedule(n,"publish8"))
                barrier_count=0
                expected=reads
                for i,(r,p,keep) in enumerate(pages(key,n)):
                    base=FENCE+reads+[FENCE[0]]+FENCE
                    stores=["s_waitcnt vmcnt(0)",*w,*x] if n==12 else [
                        "s_waitcnt vmcnt(2)",*x,"s_waitcnt vmcnt(0)",*w]
                    dots=[DOT+f"v{j}" for j in range(16 if how=="stream16" else 8)]
                    publish(base,stores,dots,True)
                    new=relocate(base,key,i,n)
                    self.assertEqual(new[:2],FENCE)
                    self.assertEqual(new[2:10],expected)
                    self.assertEqual([j for j in new if j.startswith(DOT)],dots)
                    self.assertEqual([j for j in new if j.startswith("ds_write_b64")],
                                     list(map(offset,x)) if p else x)
                    if r==p:self.assertTrue(keep)
                    expected=list(map(offset,reads)) if p else reads
                    barrier_count+=new.count("s_barrier")
                self.assertEqual(expected,reads)
                self.assertEqual(barrier_count,n if joined else 2*(n-1))

    def test_distributed_issue_keeps_matrix_order_and_waits(self):
        from ffn_hcu_banks import publish, DOT
        stores=["s_waitcnt vmcnt(2)","ds_write A","ds_write B",
                "s_waitcnt vmcnt(0)","ds_write C","ds_write D"]
        for n in (8,16):
            dots=[DOT+str(i) for i in range(n)]
            for stream in (False,True):
                out=[]
                publish(out,stores,dots,stream)
                self.assertEqual([s for s in out if s.startswith(DOT)],dots)
                self.assertEqual([s for s in out if not s.startswith(DOT)],stores)
                self.assertEqual(out.index(stores[3]),3+(n//2 if stream else 0))

    def test_relative_message(self):
        from relative_contract import proof
        evidence=proof()
        self.assertEqual(evidence["checked"],128*2*(31*128+1)*2)
        self.assertEqual(evidence["exact"],[128*2*(31*64+1)]*2)

    def test_dev_crossover_effects(self):
        from crossover import contrast
        import launch,io,contextlib
        z=contrast([[101.,99.,91.,87.]]*16)
        self.assertEqual((z["prefill_effect"],z["slot_effect"],z["interaction"],z["saved"]),(11,3,-2,14))
        opts=("--gpu render --ref-src r --root jobs --cases c --out dest "
              "--telemetry --arms s296 p_u1+cross --decode-pair rgt --op-proof op "
              "--decode-proof dec --packed-decode 64 --compact-proof co "
              "--dev-crossover original locked --audit-dev").split()
        good=launch.parse(opts+["--limit","16","natural"])
        self.assertTrue(good.dev_crossover)
        for invalid in ("--limit 384 natural","--limit 8 natural","--panel panel3 natural","fixed"):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse(opts+invalid.split())

    def test_balanced_compact_coverage(self):
        # Per CTA assign widths 16/12/8. A shifted last tile may read
        # overlapping values but may never write one output twice.
        def grid(n):
            return [(j*n,n) for j in range((2048+n-1)//n)]
        mix=grid(16)[:96]+grid(8)[192:]
        layouts=[grid(n) for n in (16,12,8)]+[
            mix,mix[96:]+mix[:96],[mix[(j%5)*32+j//5] for j in range(160)]]
        for trial in layouts:
            writes=[]
            for base,width in trial:
                first=min(base,2048-width)
                for group in range(4):
                    for i in range(width//4):
                        c=first+group+4*i
                        self.assertLess(c,2048)
                        if c>=base:
                            writes.append(c)
                        if width!=12:
                            self.assertEqual(c//16,(first+group)//16)
            self.assertEqual(sorted(writes),list(range(2048)))

    def test_packed_wave_mirror(self):
        # At the N16 K64 address verify activation correspondence for
        # every DOT4 and prove that each logical byte is consumed once.
        for rotate in (0,4,8,12):
            for route in range(8):
                cp=(route&3) if rotate&4 else 0
                kp=((route>>1)&3) if rotate&8 else 0
                reads=set()
                writes=[]
                for lane in range(64):
                    sub=(lane&3)+4*(lane//16)
                    group=(lane//4)%4
                    if sub<4:
                        writes.append(group+4*(sub^cp))
                    for i in range(4):
                        for k in range(3):
                            word=16*k+(sub^(kp<<2))
                            addr=(word//4)*64+(group+(i^cp)*4)*4+word%4
                            reads.add(addr)
                            for p in range(4):
                                act=64*k+((4*sub+p)^(kp<<4))
                                self.assertEqual(act,4*word+p)
                self.assertEqual(reads,set(range(16*48)))
                self.assertEqual(sorted(writes),list(range(16)))

    def test_cta_order_is_bijective(self):
        from ffn_cta_table import TILES,WIDTHS,order,window_stats
        for n in (6,8):
            for span in WIDTHS:
                ids=order(n,span)
                self.assertEqual(sorted(ids),[i*8+j for i in range(TILES) for j in range(n)])
                self.assertEqual(ids[:min(span,4)],[x*8 for x in range(min(span,4))])
                packets=[(128<<23)+((j//4)<<16)+128*j for j in range(8)]+[0]*(TILES-8)
                stats=window_stats(packets,ids,4)
                self.assertEqual(stats["live"],n*8)
                if span==4:
                    self.assertEqual(stats["weight_keys"],n*2)
                elif span==1:
                    self.assertEqual(stats["weight_keys"],n*8)
        with self.assertRaises(ValueError):
            order(8,0)

    def test_m124_address_and_pass_receipts(self):
        root=Path(__file__).resolve().parent/"evidence"
        measured=tally.read(root/"m106-op.json")
        flag=tally.read(root/"m124.json")
        other=tally.read(root/"m124-dtk.json")
        self.assertEqual(flag["production"]["source"],measured["sha256"])
        self.assertTrue(flag["flagtree"] and not other["flagtree"])
        self.assertNotEqual(flag["backend"],other["backend"])
        for collection in (flag["production"]["runs"],flag["minimal"],other["minimal"]):
            self.assertEqual(len({tuple(x["input"]) for x in collection.values()}),1)
            self.assertEqual(len({x["instructions"]["v_mmac_i32_16x16x32_i8"]
                                  for x in collection.values()}),1)
            for name,r in collection.items():
                vector=name.endswith(("_hint","_add"))
                self.assertEqual(r["layout"],r["after_coalesce"])
                self.assertIn("sizePerThread = [16, 1]" if vector else "sizePerThread = [1, 1]",
                              r["layout"][0])
                self.assertEqual(r["instructions"]["buffer_load_ubyte"]==0,vector)
        for n,x in flag["production"]["runs"].items():
            self.assertEqual(x["binary"],measured["binaries"][n]["sha256"])

    def test_study_proof_requires_identical_requests(self):
        rows=[dict(request=n,response=0,domain="test",replay=127,forced=0,
               prefill_s=2.,decode_s=1.,wall_s=3.) for n in range(384)]
        trial=[dict(r,wall_s=r["wall_s"]-.1) for r in rows]
        a=study_protocol.consistency(trial,rows,"test")
        self.assertEqual(a["sequence_differences"],0)
        self.assertEqual(a["timing"]["wall_s"]["blocks_faster"],24)
        trial[13]["response"]=1
        self.assertEqual(study_protocol.consistency(trial,rows,"test")["sequence_differences"],1)
        for key in ("request","replay","forced"):
            copy_trial=[dict(r) for r in trial]
            copy_trial[-1][key]+=1
            with self.assertRaises(AssertionError):
                study_protocol.consistency(copy_trial,rows,"test")

    def test_milestone_cannot_mix_captures(self):
        root=Path(__file__).resolve().parent/"evidence"
        reports=[tally.read(root/(s+".json")) for s in
                 ("m61ab","m61ab-timing","m61-op","m61-pmc")]
        result=milestone.combine(*reports)
        self.assertGreater(result["saved_ms"]["prefill_ms"]["whole_span"],60)
        self.assertLess(result["prefill_lab"]["peak_relative_l2"],.01)
        for i,name in ((0,"source"),(1,"study"),(2,"fixture"),(3,"study")):
            stale=reports.copy()
            stale[i]=dict(reports[i],**{name:"from another run"})
            with self.assertRaises(AssertionError):
                milestone.combine(*stale)
        reports[-1]["kernels"]["down_tier61"]["sha256"]="other layout"
        with self.assertRaises(AssertionError):
            milestone.combine(*reports)

    def test_overlap_split(self):
        import random
        source=random.Random(120)
        for counts in ([65536]+[0]*127,[512]*128,[65536-127]+[1]*127,
                       [0]*127+[65536],*[None]*32):
            if counts is None:
                points=[0]+sorted(source.randrange(65537) for _ in range(127))+[65536]
                counts=[end-start for start,end in zip(points,points[1:])]
            starts=[]
            row=0
            for n in counts:
                starts.extend(range(row,row+n,128))
                row+=n
            self.assertTrue(512<=len(starts)<=639)
            for k in (192,288,384):
                self.assertTrue(0<starts[k]<=128*k)
                self.assertTrue(65536-starts[k]<=128*(639-k))
                self.assertEqual(k%4,0)

    def test_phase_permutations(self):
        offsets=list(range(0,2048,64))
        for lanes in (range(6),range(32)):
            for j in lanes:
                aligned=[(i+j*320)&2047 for i in offsets]
                self.assertEqual(sorted(aligned),offsets)
                self.assertEqual(aligned,[((i//64+j*5)&31)*64 for i in offsets])
                xor=j*(320 if len(lanes)==6 else 64)
                self.assertEqual(sorted(i^xor for i in offsets),offsets)

    def test_down_both_consumers(self):
        import dw_budget
        slots={str(60+i):[p,64] for i,p in enumerate((16,32,128,2048))}
        modes={str(i):60+(i-60)%4 for i in range(60,80)}
        args=dict(bus=1,study="A",layouts=slots,diagnostic=True,sha256="test")
        site=dict(checks={name:dict(exact=True,ok=True,output_l2=0.)
                          for name in ("tier61",*slots)})
        meta=dict(entries={k:dict(median_us=[300 if k=="tier61" else 200]*4)
                           for k in site["checks"]})
        pre=dict(args,site_checks=dict.fromkeys("1234",site),timing=dict(down=meta,from_topk=meta))
        times={"18":13.,**dict.fromkeys(modes,16.)}
        dec=dict(args,sites=508,mode=modes,checks=dict.fromkeys(("18",*modes),[0]*4),
                 us_per_layer=dict(chain=times,tail=times),full_chain=dict.fromkeys(modes,0))
        result=dw_budget.screen(pre,dec)
        self.assertAlmostEqual(result["rows"]["64"]["projected_ms"],.912)
        dec["mode"]["67"]=60
        with self.assertRaises(AssertionError):
            dw_budget.screen(pre,dec)
        dec["mode"]["67"]=63
        dec["full_chain"]["67"]=2
        with self.assertRaises(AssertionError):
            dw_budget.screen(pre,dec)

    def test_minimal_bf16_interval(self):
        from ffn_delta_bound import bound
        from fractions import Fraction
        self.assertEqual(bound(1023),(Fraction(16383,32768),1152))
        self.assertGreater(bound(1022)[0],Fraction(1,2))
        self.assertEqual(bound(1024)[0],Fraction(127,256))

    def test_lab_decode_arguments(self):
        import launch
        common="--gpu render --ref-src ref --root proof --cases qa --out result --inputs capture".split()
        flags="--decode --decode-chain --burst 4".split()
        args=launch.parse([*common,"lab",*flags])
        self.assertIsNone(args.decode_pair)
        self.assertIsNone(args.decode_proof)
        self.assertEqual(args.extra,flags)
        self.assertEqual(launch.command(args)[-5:],["moe",*flags])

    def test_trace_attribution(self):
        import graph_drift
        groups=list(graph_drift.groups("gt"))
        self.assertEqual(len(groups),436)
        for key,n in (("outer",5),("gate",48),("hidden",47),("router",48),("tail",48)):
            self.assertEqual(sum(k==key for k,t in groups),n)
        g=[dict(ts=i,dur=1.,name=hint or "outside") for i,(_,hint) in enumerate(groups)]
        graphs=[[dict(e,ts=e["ts"]+500*j) for e in g] for j in range(127)]
        t=graph_drift.summarize(graphs,"gt")
        self.assertAlmostEqual(t["components"]["gate"]["ms"],6.096)
        self.assertAlmostEqual(t["between_ms"],8.064)
        graphs[17][22]["ts"]-=.5
        self.assertAlmostEqual(graph_drift.summarize(graphs,"gt")["overlap_ms"],.0005)
        spans,shared=graph_drift.exclusive([dict(ts=0,dur=9),dict(ts=2,dur=4),dict(ts=3,dur=7)])
        self.assertEqual((spans,shared),([2.,0.,1.],7.))

    def test_gate_fragment_relay(self):
        # All K64 panels use the same offsets relative to the slab.
        # Public and private loads have to feed the identical MMAC lane.
        for plane in (0,1):
            stage=[(128*plane+i//4,(i%4)^((i//8)&3)) for i in range(512)]
            for w in range(8):
                seen=set()
                for lane in range(64):
                    row=w//2*32+lane%4*4+lane%16//4
                    k=lane//16
                    for shift in (0,16):
                        n=row+shift
                        private=(128*plane+n,k)
                        seen.add(private)
                        self.assertEqual(stage[4*n+(k^((n//2)&3))],private)
                self.assertEqual(len(seen),128)

    def test_code_address(self):
        for a in (1,16,128,65536):
            for r in range(65536):
                base=(r//a)*(768*a)+(r%a)*128
                for k in (0,5):
                    p=base+k*(a*128)+127
                    block,offset=divmod(p,768*a)
                    step,within=divmod(offset,128*a)
                    self.assertEqual((block*a+within//128,step*128+within%128),(r,k*128+127))

    def test_decode_wave_coverage(self):
        for n in (2,3,4,6):
            owned=[]
            for base in range(0,2048,4*n):
                start=min(base,2048-4*n)
                for group in range(4):
                    for sub in range(n):
                        col=start+n*group+sub
                        self.assertLess(col*768+767,2048*768)
                        if col>=base:
                            owned.append(col)
            self.assertEqual(owned,list(range(2048)))

    def test_e5m6(self):
        # Enumerate both signs, both parities of a tie, and the subnormal range.
        import struct
        def fp(u):
            return struct.unpack("<e",struct.pack("<H",u))[0]
        last=0x7bf0
        self.assertEqual(fp(last),65024.)
        for sign in (0,32768):
            for word in range(0x7c00):
                x=sign|min(word,last)
                code=(x+7+(x>>4&1))>>4
                self.assertLess(code,4096)
                lo=x&~15
                high=min(lo+16,sign|last)
                best=min((lo,high),key=lambda a:(abs(fp(a)-fp(sign|word)),(a>>4)&1))
                self.assertEqual(code<<4,best)
                self.assertEqual(((code>>4)<<8)|((code&15)<<4),best)

    def test_two_graphs(self):
        import hashlib
        c={k:48 for k in ("rank.count","tail.calls","pages.count","route.count","qkv.graph","o.captured","panel.captures")}
        seal=dict(mode="duplicate",counters=c,second_counters=c,distinct_pool=True)
        seal["id"]=hashlib.sha256(json.dumps(seal,sort_keys=True).encode()).hexdigest()
        def request(i):
            t=dict(slot=i%2,mode="duplicate",proof=seal["id"])
            return dict(pair=i,arm="s296",audit={"ffn_graph":t})
        rows=dict(warmup=[request(-2),request(-1)],samples=[request(0),request(1)],
                  arms=["s296"],ffn_graphs=seal)
        plan=dict(decode_pair="duplicate")
        tally.check_graphs(rows,plan)
        for k,v in (("proof","bogus"),("slot",0),("mode","g")):
            r=copy.deepcopy(rows)
            r["samples"][1]["audit"]["ffn_graph"][k]=v
            with self.assertRaises(AssertionError):
                tally.check_graphs(r,plan)
        with self.assertRaises(AssertionError):
            tally.check_graphs(rows,{})
        reversed_plan=dict(plan,candidate_first=True)
        with self.assertRaises(AssertionError):
            tally.check_graphs(rows,reversed_plan)
        body={**seal,"capture_slots":[1,0]}
        del body["id"]
        digest=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
        r=copy.deepcopy(rows)
        r["ffn_graphs"]=dict(body,id=digest)
        for rec in r["samples"]+r["warmup"]:
            rec["audit"]["ffn_graph"]["proof"]=digest
        tally.check_graphs(r,reversed_plan)
        with self.assertRaises(AssertionError):
            tally.check_graphs(r,plan)

    def test_independent_capture(self):
        import hashlib
        import launch
        import contextlib
        import io
        common="--gpu render --ref-src ref --root proof --cases qa --out result".split()
        common+="--arms tier61+cross --op-proof pref --decode-proof dec --solo-decode t".split()
        x=launch.parse([*common,"--verify-projection","fixed"])
        self.assertEqual(x.solo_decode,x.decode_pair)
        self.assertEqual(x.arms,["tier61+cross"])
        for bad in ("--candidate-first fixed","natural","--decode-pair t fixed","--profile-pair fixed",
                    "--arms s296 tier61+cross --rounds 6 fixed"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                launch.parse([*common,*bad.split()])
        checks=dict(checks={"t":[0]*12},sha256="op",libraries=dict(ffn_tail="dummy"))
        override=dict(tail=dict(symbol="tail16",mode=18,tree=2,library="dummy"))
        plan=dict(decode_pair="t",standalone=True,decode_checked=checks)
        c={k:48 for k in ("rank.count","tail.calls","pages.count","route.count","qkv.graph","o.captured","panel.captures")}
        body=dict(mode="t",counters=c,counts={"t":48},capture_slots=[1],decode_validation="op",
                  standalone=True,distinct_pool=False,extra_reserved=0,extra_capture_seconds=0.,overrides=override)
        dig=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
        sample=dict(pair=0,audit=dict(ffn_graph=dict(slot=1,mode="t",proof=dig)))
        r=dict(arms=x.arms,warmup=[],samples=[sample],ffn_graphs=dict(body,id=dig),
               decode_graph_override=override)
        tally.check_graphs(r,plan)
        for bad in (dict(plan,standalone=False),dict(plan,candidate_first=True)):
            with self.assertRaises(AssertionError): tally.check_graphs(r,bad)
        sample["audit"]["ffn_graph"]["slot"]=0
        with self.assertRaises(AssertionError): tally.check_graphs(r,plan)

    def test_overlay_python_globals(self):
        # Untimed collection should fail before even loading the model if
        # a capture wrapper is installed outside its defining scope.
        from pathlib import Path
        import builtins,symtable
        def visit(table):
            yield table
            for child in table.get_children():
                yield from visit(child)
        for file in Path(__file__).parent.glob("ffn_*.py"):
            scope=symtable.symtable(file.read_text(encoding="utf8"),str(file),"exec")
            names={t.get_name() for t in scope.get_symbols()
                   if t.is_imported() or t.is_assigned() or t.is_namespace()}
            for block in visit(scope):
                for v in block.get_symbols():
                    if v.is_global() and v.is_referenced():
                        s=v.get_name()
                        self.assertTrue(s in names or hasattr(builtins,s) or s in {"__file__","__name__"},
                                        (file.name,block.get_name(),s))

    def test_bracket(self):
        from ffn_intervals import population
        v=population([1,1,3,3],[3,4,5,5],[1<<23,0],2,8,2,2)
        self.assertTrue(v["valid"])
        self.assertEqual((v["peak_cta"],v["mean_equivalent_waves"],v["work_equivalent_waves"]),(3,9,5))
        self.assertEqual((v["p10"],v["p90"]),(8,12))
        self.assertFalse(population([1,2],[3,4],[1,1],1,8,1,1)["valid"])
        self.assertFalse(population([9],[7],[1],1,8,1,1)["valid"])

    def test_window_is_bijection(self):
        for n in (6,8):
            goal={(i,j) for i in range(639) for j in range(n)}
            for b,d in ((1,0),(1,1),(4,0),(16,0),(32,0),(16,1)):
                seen=set()
                for pid in range(640*n):
                    i=pid//(b*n)*b+pid%b
                    j=pid//b%n
                    if d: j=j^(i&7) if n==8 else (j+(i&3))%6
                    if i<639: seen.add((i,j))
                self.assertEqual(seen,goal)

    def test_ratio_bound(self):
        import struct
        from ffn_exact_ratio import prove,nearest,check_multiplier,MIN_E,MAX_E
        z=prove()
        self.assertEqual(z["half"],dict(other=127,power=127))
        self.assertEqual(z["smallest_gap"],[1,64516])
        self.assertEqual(nearest(125,2),62)
        self.assertEqual(nearest(127,2),64)
        for e in range(MIN_E,MAX_E):
            self.assertEqual(check_multiplier(e*128+126,(260-e)<<23),0)
        word=127*128
        raw=struct.unpack("I",struct.pack("f",z["bias"]))[0]
        self.assertGreater(check_multiplier(word,raw),0)
        with self.assertRaises(AssertionError): check_multiplier(word,raw-128)

    def test_raw_captures_require_independent_storage(self):
        import tempfile,zipfile
        from pathlib import Path
        from rebuild_check import archive_compare
        with tempfile.TemporaryDirectory() as root:
            def save(k,meta,value):
                path=Path(root)/(k+".pt")
                with zipfile.ZipFile(path,"x") as z:
                    z.writestr(k+"/data.pkl",meta)
                    z.writestr(k+"/data/0",b'x'*(2**20)+value)
                    z.writestr(k+"/.data/serialization_id",k)
                return path
            orig=save("a",b"meta",b"v")
            copy=save("b",b"meta",b"v")
            with self.assertRaises(AssertionError): archive_compare(orig,orig)
            self.assertEqual(archive_compare(orig,copy),
                             dict(storages=1,storage_bytes=2**20+1,records=2,different=0))
            self.assertEqual(archive_compare(orig,save("c",b"meta",b"w"))["different"],1)
            self.assertEqual(archive_compare(orig,save("d",b"m",b"v"))["different"],1)

    def test_lane4_uses_owned_registers_and_inverts_permutation(self):
        # Linear layout derived from the production 128 x 256 dot.
        # Short tiles need separate ISA and on-card checks.
        physical={}
        for warp in range(8):
            for lane in range(64):
                for i in range(4):
                    r=i*32+warp//4*16+lane%16
                    for piece in range(4):
                        cols=[piece*64+16*(warp%4)+lane//16+4*k for k in range(4)]
                        physical[r,cols[0]//16*4+cols[0]%4]=cols
        self.assertEqual(len(physical),128*64)
        for r in range(128):
            row=sum([physical[r,h] for h in range(64)],[])
            self.assertEqual(sorted(row),list(range(256)))
            for c in range(256):
                flip=(c//16)*16+(c%4)*4+(c//4)%4
                self.assertEqual(row[flip],c)
                self.assertEqual(row[c],flip)
                self.assertEqual(flip//4,(c//16)*4+c%4)

    def test_lane4_fractional_steps(self):
        import struct
        import ffn_lane_scale as ls
        a=ls.prove()
        self.assertEqual((a["checked"],a["ties"]),(155712,6608))
        self.assertLess(a["relative_l2_upper_bound"],.01)
        self.assertEqual(ls.header(0),0)
        for word in (1,ls.MIN_E*128-1,ls.END_E*128,0x7f80):
            with self.assertRaises(ValueError):ls.header(word)
        for code in range(254):
            value=struct.unpack("f",struct.pack("I",(code+352)<<21))[0]
            self.assertEqual(ls.step(code),value)
            inv=struct.unpack("f",struct.pack("f",1./value))[0]
            biased=struct.unpack("I",struct.pack("f",inv*ls.BIAS))[0]
            self.assertGreater(ls.check_inverse(code,biased),0)
        with self.assertRaises(AssertionError):
            ls.check_inverse(0,struct.unpack("I",struct.pack("f",1./float(ls.step(0))))[0])

    def test_mmac_columns_tile_every_bf16_location_once(self):
        from ffn_gate_transport import column,fragment
        for q,width in enumerate((1,4,8,8)):
            self.assertEqual(sorted(column(i,q) for i in range(256)),list(range(256)))
            for i in range(128):
                self.assertEqual(column(i+128,q),column(i,q)+128)
            reg,lane,wave=fragment(q)
            def build(bits,value):
                return sum((m*128+n) for ix,(m,n) in enumerate(bits) if value>>ix&1)
            all_indices=[]
            for w in range(8):
                for l in range(64):
                    rows=[]
                    for z in range(32):
                        want=(l%16+w//4*16+z//8*32)*128+column(
                            (w%4)*16+l//16+z%4*4+(z//4%2)*64,q)
                        addr=build(reg,z)+build(lane,l)+build(wave,w)
                        self.assertEqual(addr,want)
                        rows.append(addr)
                    for j in range(0,len(rows),width):
                        self.assertEqual(rows[j]%width,0)
                        self.assertEqual(rows[j:j+width],list(range(rows[j],rows[j]+width)))
                    all_indices.extend(rows)
            self.assertEqual(sorted(all_indices),list(range(128*128)))

    def test_down_columns_arrive_at_the_original_aligned_addresses(self):
        from ffn_gate_transport import column,fragment
        from ffn_recipe import COL_DOWN,PITCH,DW
        for key,(mode,direct) in COL_DOWN.items():
            self.assertEqual((PITCH[key],DW[key]),(2112,60))
            if not direct: continue
            reg,lane,wave=fragment(mode)
            reg.insert(3,[0,128])
            def offset(bits,v):
                return sum(m*256+n for b,(m,n) in enumerate(bits) if v>>b&1)
            idx=[]
            width=4 if mode==1 else 8
            for w in range(8):
                for l in range(64):
                    group=[]
                    for z in range(64):
                        wanted=(l%16+w//4*16+z//16*32)*256+column(
                            (w%4)*16+l//16+z%4*4+(z//4%4)*64,mode)
                        have=offset(reg,z)+offset(lane,l)+offset(wave,w)
                        self.assertEqual(have,wanted)
                        group.append(have)
                    for j in range(0,len(group),width):
                        self.assertEqual(group[j]%width,0)
                        self.assertEqual(group[j:j+width],list(range(group[j],group[j]+width)))
                    idx.extend(group)
            self.assertEqual(sorted(idx),list(range(128*256)))

    def test_gate_gain_is_paired_and_graph_bound(self):
        from gate_review import pair
        item=dict(graph_replay_verified=True,graph_batch=3,
                  median_us=dict(gate_b=120.,gate_d=77.),
                  samples_us=dict(gate_b=[80.,120.,133.],gate_d=[77.,78.,22.]))
        rows=[dict(site=site,parts=copy.deepcopy(item)) for site in (0,60,120,191)]
        r=pair(rows,"parts","b","d",3)
        self.assertEqual([x["median_gain_us"] for x in r["sites"]],[42.]*4)
        self.assertEqual((r["wins"],r["pairs"]),(12,12))
        for field,bad in (("graph_replay_verified",False),("graph_batch",1)):
            rows[1]["parts"][field]=bad
            with self.assertRaises(AssertionError):
                pair(rows,"parts","b","d",3)
            rows[1]["parts"][field]=item[field]

    def test_column_schedule_stays_in_the_lab(self):
        import contextlib,io,launch
        args=("--gpu render --ref-src r --root jobs --cases c --out dest --inputs cap "
              "--arms s296 tier61 pd16 p_u1 p_top8 p_issue p_col2b").split()
        launch.parse(args[:-2]+["p_dcol2b","p_dcol2d","--rounds","27","lab"])
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            launch.parse(args+["p_col2d","p_dcol2b","p_dcol2d","--rounds","27","lab"])
        launch.parse(args+["p_col2d","--rounds","25","lab"])
        for suffix in (["--rounds","25","lab"],["p_col2d","--rounds","25","fixed"]):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                launch.parse(args+suffix)

    def test_gate_owners_preserve_every_channel_pair(self):
        from ffn_recipe import DOWN_PAIR,OWNER_GATE
        self.assertEqual(set(OWNER_GATE.values()),set(range(4)))
        for key in OWNER_GATE:self.assertEqual(DOWN_PAIR[key],DOWN_PAIR["p_u1"])
        for j in range(6):
            cols=[j*256+c//8*4+c%4+(c//4)%2*128 for c in range(256)]
            self.assertEqual(sorted(cols),list(range(j*256,(j+1)*256)))
            for r in range(128):
                first=r//4*8+r%4
                self.assertEqual((cols[first],cols[first+4]),(j*256+r,j*256+r+128))

    def test_rebuild_gate_exception_at_each_phase(self):
        from rebuild_check import operator_stats
        record=dict(ok=True,exact=True,product_l2=0.,down_l2=0.,output_l2=1e-4,gate_bits=65536*768)
        tests=[dict(site=i,checks=dict(p_u1=record),timed_output_exact=True,norm_boundary=dict(exact=True))
               for i in (0,60,120,191)]
        op=dict(tests=tests,reference=0,binaries=dict(s296=0))
        dec=dict(count=508,checks=dict(rgt=[0]*12),libraries={})
        co=dict(sites=508,checks={"64":[0]*4},chain_mismatch={"64":0},libraries={},sector_map={"64":60})
        def run(): return operator_stats(op,dec,co,"p_u1","64")
        self.assertEqual(run()["physical"],60)
        for obj,key,bad in ((record,"output_l2",.01),(co["chain_mismatch"],"64",1),
                            (dec,"count",507),(tests[0]["norm_boundary"],"exact",False)):
            good=obj[key]
            obj[key]=bad
            with self.assertRaises(AssertionError):run()
            obj[key]=good

    def test_return_bounds(self):
        from ffn_return_bounds import verify,exponent
        self.assertEqual(verify(),32639)
        self.assertEqual(exponent(0),127)
        self.assertEqual(exponent(0x3ffe),121)
        self.assertEqual(exponent(0x3fff),122)
        with self.assertRaises(ValueError): exponent(0x7f80)

    def test_issue_ir(self):
        from ffn_hcu_issue import ISSUE, order, registers, edit
        self.assertEqual(registers("ds_write_b64 v72, v[90:91] offset:16384"),{72,90,91})
        for name,n in (("gate",67),("down",66)):
            for key,(first,delay,at) in ISSUE.items():
                x=order(name,key)
                self.assertEqual(sorted(x),list(range(n)))
                self.assertEqual(x.index(6),4 if first else 6)
                self.assertEqual(x[-1],n-1)
                self.assertEqual(x.index(59),59-delay)
                self.assertEqual(x.index(4)+1,x.index(5))
                self.assertEqual([v for v in x if 58<=v<n-1],list(range(58,n-1)))
                with self.assertRaises(ValueError): edit("no matched loop",name,key)

    def test_stretch_ir(self):
        from ffn_hcu_stretch import edit, MODE
        q="    %out = tt.dot %x0, %w1, %a_1#0 : tensor<64x64xi8, #i> * tensor<64x256xi8, #w> -> tensor<64x256xi32, #o>\n"
        for key,n in MODE.items():
            text=edit(q,key,1)
            self.assertEqual(text.count("tt.dot "),n)
            self.assertEqual(text.count("%a_1#0"),1)
            self.assertTrue(text.splitlines()[-1].startswith("    %out = "))
            for i in range(n-1):
                self.assertEqual(text.count("%m158_1_"+str(i)),2)
        with self.assertRaises(ValueError): edit(q,"dot4",6)
        with self.assertRaises(ValueError): edit(q.replace("xi8","xf16"),"dot2",1)

    def test_lead_ir(self):
        from ffn_hcu_lead import LEADS, panel_ids, edit, rename
        for n in (12,32):
            for what in LEADS.values():
                for side in "XW":
                    self.assertEqual(panel_ids(n,side in what),list(range(n)))
        self.assertEqual(rename("%a_9 %a_93 %a_9#1 %a_9#10",
                         {"%a_9":"%r","%a_9#1":"%z"}),"%r %a_93 %z %a_9#10")
        self.assertEqual(edit("original bytes","original"),"original bytes")
        with self.assertRaises(ValueError): edit("unknown layout","x_lead")

    def test_map_ir(self):
        from ffn_hcu_map import MODES,edit,proxy
        text=("#mma = #ttg.amd_mfma<{warpsPerCTA = [2, 4]}>\n"
              "#mma1 = #ttg.amd_mfma<{warpsPerCTA = [1, 8]}>\n"
              "#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 8}>\n"
              "#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 8}>\n")
        for key in MODES:
            new=edit(text,key)
            delta=[i for i,(a,b) in enumerate(zip(text.splitlines(),new.splitlines())) if a!=b]
            self.assertEqual(delta,{"original":[],"more_a":[0],"more_b":[0],
                                    "a_phase1":[2],"b_phase1":[3]}[key])
        assert [proxy(128,256,64,*w)["payload"] for w in ((2,4),(1,8),(4,2))]==[65536,81920,81920]

    def test_selection_study_is_development_only(self):
        import contextlib,io,launch
        from ffn_recipe import DW,DOWN_PAIR,PITCH
        for t in (DW,DOWN_PAIR,PITCH):
            self.assertEqual(t["p_top8"],t["p_u1"])
        args=("--gpu render --ref-src r --root jobs --cases c --out dest "
              "--op-proof op --decode-pair rgt --decode-proof dec "
              "--arms s296 p_u1+cross p_top8+cross --rounds 14").split()
        self.assertTrue(launch.parse(args+["--verify-projection","fixed"]).verify_projection)
        for bad in (["fixed"],["natural"],["--verify-projection","natural"]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse(args+bad)
        args.remove("p_u1+cross")
        self.assertTrue(launch.parse(args+["--limit","8","--audit-dev","natural"]).audit_dev)
        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
            launch.parse(args+["natural"])

    def test_graph_packet_order_and_clock_inversion(self):
        from paired_trace import packet_order
        def packet(i):
            return [dict(name="op"+str(k),ts=i*2000+k*3,dur=1,
                         args=dict(stream=0,device=0,correlation=i)) for k in range(436)]
        packets=[packet(i) for i in range(127)]
        stats={}
        a,b=packets[30][10:12]
        b["ts"]=a["ts"]-1
        b["dur"]=3
        packet_order(packets,stats)
        self.assertEqual(stats["time_inversions"][0]["step"],30)
        self.assertEqual(stats["time_inversions"][0]["start_inversion_us"],1)
        for key,bad in (("dur",.5),("name","other"),("args",dict(a["args"],stream=3)),
                        ("args",dict(a["args"],correlation=3))):
            v=b[key]
            b[key]=bad
            with self.assertRaises(AssertionError):
                packet_order(packets,{})
            b[key]=v
        for g in packets:g[10]["name"]="controlled_gate"
        with self.assertRaises(AssertionError):
            packet_order(packets,{})
        packets[0].pop()
        with self.assertRaises(AssertionError):
            packet_order(packets,{})

    def test_choice_reads_rounds_from_host_plan(self):
        import ffn_mode
        from argparse import Namespace
        self.assertEqual(ffn_mode.settings({"rounds":56},Namespace(burst=4)),(56,4))
        for n,b in ((15,4),(16.0,4),(16,0)):
            with self.assertRaises(AssertionError):
                ffn_mode.settings({"rounds":n},Namespace(burst=b,rounds=56))

    def test_choice_counts_cover_both_endpoints(self):
        import ffn_mode
        import study_protocol
        with self.assertRaises(AssertionError):
            study_protocol.identity(dict(device_crossover=True),{})
        for i in range(16):
            z=ffn_mode.order(i)
            self.assertEqual(sorted(z),[0,0,1,1])
            self.assertEqual(z,z[::-1])
            self.assertEqual(ffn_mode.order(i+1),[1-x for x in z])
        for mode in (0,1):
            self.assertEqual(ffn_mode.check_counts([mode,0,0,0,0],mode,6096),[0,0])
            counts=[0,0]
            counts[mode]=6096
            self.assertEqual(ffn_mode.check_counts([mode+2,*counts,*counts],mode+2,6096),counts)
            for wrong in ([mode+2,*counts,0,0],[mode+2,*counts,*reversed(counts)],
                          [mode,*counts,*counts]):
                with self.assertRaises(AssertionError):
                    ffn_mode.check_counts(wrong,mode+2,6096)

    def test_product_issue_is_dev_only(self):
        import launch,contextlib,io
        from ffn_recipe import physical
        cmd=("--gpu card --ref-src ref --root checked --out run --cases dev --arms s296 p_issue+cross "
             "--decode-pair rgt --op-proof leaf --decode-proof dec --compact-proof tail "
             "--packed-decode 164 --audit-dev --limit 16 --telemetry").split()
        self.assertEqual(physical(launch.parse(cmd+["natural"]).arms,164),60)
        for bad in (["--limit","384"],["--limit","32"],["--packed-decode","160"]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse(cmd+bad+["natural"])

    def test_issue_only_changes_gate(self):
        from ffn_issue_live import validate,TWO_SLOT,CONTROL
        rec=dict(before="0"*64,after="1"*64,code=TWO_SLOT,input_code=CONTROL,lds=32768,wave=64,
                 vgprs=149,schedule=dict(banks=2,distance=2,panels=32,loads=93,overlap="stream8"))
        old=dict(gate=dict(sha256=rec["before"]),down=10)
        new=dict(gate=dict(sha256=rec["after"],spills=0,vgprs=149),down=10)
        validate(rec,dict(p_top8=old,p_issue=new))
        for bad in (dict(new,down=19),dict(new,gate=dict(new["gate"],spills=8)),old):
            with self.assertRaises(AssertionError):
                validate(rec,dict(p_top8=old,p_issue=bad))

    def test_one_graph_pairs_keep_order_and_the_prompt_unit(self):
        import crossover_review as cross
        def row(i,z,profile=False):
            return dict(prompt=i,policy=z,graph=dict(slot=1,mode="rgt",proof="selection"),replays=127,
                        prefill_s=2,decode_s=1.0-.01*(z%2),wall_s=3.1-.01*(z%2),
                        file=f"ffn-choice-{z}-dev{i}.trace.json" if profile else None,
                        counts=[0,0] if z<2 else [6096,0] if z==2 else [0,6096])
        data=dict(diagnostic=True,verified=True,graph_id="selection",matched=74,mode=["10/64","13/164"],
                  rows=[row(i,z) for i in range(16) for z in cross.order(i)],
                  traces=[row(i,z,True) for i in range(3) for z in (i%2,1-i%2)],
                  stamps=[row(i,z) for i,z in ((0,2),(0,3),(15,3),(15,2))])
        proof=cross.summarize(data,True,80)
        self.assertEqual((proof["n"],proof["timed"]),(16,64))
        import ffn_replay_clock as clk
        ev=dict(steps=127,events_ms=[6.]*127,between_ms=[.7]*126,window_ms=850.2,
                host_api_ms=[.09]*127,cpu_span_ms=842.)
        probe=copy.deepcopy(data)
        probe.update(matched=140,clocked=[dict(v,events=ev) for v in probe["rows"]],
                     warm_event=[dict(row(0,i),events=ev) for i in range(2)],
                     event_order=[[i,z,k] for i in range(16) for z,k in clk.sequence(i)])
        ck=cross.summarize(probe,True,80)["clock"]
        self.assertEqual(ck["measured_steps"],64*127)
        self.assertAlmostEqual(ck["stats"]["graph"]["means_ms"][0],762.)
        self.assertAlmostEqual(ck["stats"]["event_effect"]["saved_ms"],0.)
        ev["window_ms"]=840.
        with self.assertRaises(AssertionError):
            cross.summarize(probe,True,80)
        self.assertAlmostEqual(proof["stats"]["decode_s"]["saved_ms"],10)
        for change in [dict(counts=[1,0]),dict(replays=126),dict(graph={}),dict(file="extra"),dict(policy=1)]:
            with self.assertRaises(AssertionError):
                cross.summarize(dict(data,rows=[dict(data["rows"][0],**change)]+data["rows"][1:]),True,80)
        data["arms"]=list(cross.ARMS)
        data["matched"]=72
        data["gates"]=[dict(sha256=k) for k in ("lhs","rhs")]
        data["untimed"]=[row(0,i) for i in range(2)]
        for a in data["rows"]+data["traces"]+data["untimed"]:
            a.update(calls=192,gate=data["gates"][a["policy"]]["sha256"])
            if a["file"]: a["file"]=a["file"].replace("choice","issue")
        self.assertEqual(cross.summarize(data,False,80)["kind"],"issue")
        data["rows"][0]["gate"]="rhs"
        with self.assertRaises(AssertionError):
            cross.summarize(data,False,80)

    def test_replay_clocks_restore_class_after_cancel_or_short_run(self):
        from ffn_replay_clock import ReplayClock,sequence
        from collections import Counter
        from ffn_mode import order
        for j in range(8):
            positions=Counter(sequence(i)[j] for i in range(4))
            self.assertEqual(set(positions.values()),{1})
        for i in range(16):
            for b in (True,False):
                self.assertEqual([z for z,mark in sequence(i) if mark==b],order(i))
        class Device:
            cuda_stream=12
            @classmethod
            def current_stream(cls):return cls
            @staticmethod
            def is_current_stream_capturing():return False
            class Event:
                n=0
                def __init__(self,enable_timing):assert enable_timing
                def record(self,*a):
                    type(self).n+=1
                    self.ms=type(self).n
                def elapsed_time(self,other):return other.ms-self.ms
                def synchronize(self):pass
        class Base:
            def replay(self):return "ok"
        class Graph(Base):pass
        g=Graph()
        other=Graph()
        timer=ReplayClock(g,Device)
        for n in (0,1,127):
            timer.start()
            self.assertEqual(other.replay(),"ok")
            self.assertFalse(timer.records)
            for _ in range(n):self.assertEqual(g.replay(),"ok")
            if n==0:timer.end(cancel=True)
            if n==1:
                with self.assertRaises(AssertionError):timer.end()
            if n==127:self.assertEqual(timer.end()["window_ms"],253.)
            self.assertNotIn("replay",Graph.__dict__)
            self.assertIs(Graph.replay,Base.replay)

    def test_choice_scope(self):
        import launch,contextlib,io
        cmd=("--gpu card --ref-src ref --root checked --out run --cases dev --arms s296 p_top8+cross "
             "--decode-pair rgt --op-proof leaf --decode-proof dec --compact-proof tail "
             "--packed-decode 164 --audit-dev --limit 16 --telemetry --device-crossover").split()
        self.assertTrue(launch.parse(cmd+["natural"]).device_crossover)
        self.assertTrue(launch.parse(cmd+["--event-audit","natural"]).event_audit)
        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
            launch.parse(cmd[:-1]+["--event-audit","natural"])
        for bad in (["--value-audit"],["--candidate-first"],["--limit","384"],["--packed-decode","160"]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse(cmd+bad+["natural"])

    def test_decode_product_panel_aliases(self):
        from ffn_recipe import decode_layout,physical
        for kind in (160,164,168):
            self.assertEqual(decode_layout(kind),60)
            self.assertEqual(physical(["p_top8+cross"],kind),60)
            with self.assertRaises(ValueError):
                physical(["pd128+cross"],kind)
        for kind in (31,59,80,161,169):
            with self.assertRaises(ValueError):
                decode_layout(kind)

    def test_down_packing_proof(self):
        import launch,ffn_recipe,contextlib,io
        from ffn_recipe import DW,physical
        common=("--gpu render --ref-src ref --root proof --cases qa --out result --op-proof x "
                "--decode-proof y --decode-pair rgt --arms s296 pd128+cross").split()
        for k in range(60,80):
            n=(16,32,128,2048)[(k-60)%4]
            for prefix in ("d","pd"):
                arm=prefix+str(n)
                self.assertEqual(physical(["s296",arm+"+cross"],k),DW[arm])
                self.assertEqual(arm in ffn_recipe.PITCH,prefix=="pd")
        for k in [None,62,66,70,74,78]:
            opt=["--packed-decode",str(k),"--compact-proof","z"] if k else []
            self.assertEqual(launch.parse([*common,*opt,"--rounds","6","fixed"]).packed_decode,k)
        opt=("--packed-decode 62 --compact-proof z --verify-projection --release-row-control fixed").split()
        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
            launch.parse(common+opt)
        solo=[x.replace("--decode-pair","--solo-decode") for x in common if x!="s296"]
        self.assertTrue(launch.parse(solo+opt).release_row_control)
        self.assertTrue(launch.parse(solo+["--pack-per-layer"]+opt).pack_per_layer)
        compact=solo+"--packed-decode 62 --compact-proof z --release-row-control --pack-per-layer".split()
        a=launch.parse(compact+"--limit 16 --audit-dev natural".split())
        self.assertTrue(a.solo_decode and a.pack_per_layer and a.audit_dev)
        replica=compact+"--primary-replica pair reg freeze --telemetry --audit-dev natural".split()
        self.assertTrue(launch.parse(replica).primary_replica)
        for drop in ("--pack-per-layer","--release-row-control","--telemetry","--audit-dev"):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse([s for s in replica if s!=drop])
        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
            launch.parse(["--limit","16",*replica])
        for bad in ("--limit 16 natural","--limit 384 --audit-dev natural",
                    "--limit 1 --audit-dev natural","--limit 4 --verify-projection natural"):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse(compact+bad.split())
        for trial in (common,solo):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse(trial+["--pack-per-layer"]+opt[:-2]+["fixed"])
        for bad in ("--packed-decode 62","--compact-proof z","--packed-decode 76 --compact-proof z",
                    "d32+cross","tier61+cross --packed-decode 62 --compact-proof z"):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse([*common,*bad.split(),"--rounds","6","fixed"])

    def test_rotation(self):
        import hashlib
        import launch
        opts="--gpu render --ref-src ref --root proof --cases qa --out result".split()
        a=launch.parse(opts+"--arms s296 tier61+cross --op-proof pf --pool-pairs 4 --decode-pair duplicate --rounds 16 fixed".split())
        self.assertEqual(a.pool_pairs,4)
        c={k:48 for k in ("rank.count","tail.calls","pages.count","route.count","qkv.graph","o.captured","panel.captures")}
        slots=[0,1,3,2,4,5,7,6]
        b=dict(mode="duplicate",capture_slots=slots,counters=c,pairs=4,distinct_pool=True,
               replicas=[dict(slot=i,counters=c) for i in slots[1:]])
        dig=hashlib.sha256(json.dumps(b,sort_keys=True).encode()).hexdigest()
        def sample(j,slot):
            return dict(pair=j,arm=a.arms[slot%2],audit=dict(ffn_graph=dict(slot=slot,mode="duplicate",proof=dig)))
        samples=[sample(i,sl) for i in range(-8,16) for sl in
                 (slots[(i%8)//2*2:(i%8)//2*2+2])]
        rec=dict(ffn_graphs=dict(b,id=dig),arms=a.arms,samples=samples[16:],warmup=samples[:16])
        plan=dict(pool_pairs=a.pool_pairs,task=a.task,decode_pair=a.decode_pair)
        tally.check_graphs(rec,plan)
        samples[2]["audit"]["ffn_graph"]["slot"]=4
        with self.assertRaises(AssertionError):
            tally.check_graphs(rec,plan)

    def test_capture_order_parser(self):
        import launch
        opts="--gpu render --ref-src ref --root proof --cases qa --out result".split()
        args=launch.parse(opts+["--decode-pair","duplicate","--candidate-first","fixed"])
        self.assertTrue(args.candidate_first)
        self.assertEqual(args.arms,["s296"])

    def test_output_address(self):
        # Rows represent sorted, token or rank-major routes. Each transform
        # must preserve all logical columns up to the last physical row.
        for band,pitch in ((2048,2048),(2048,2080),(2048,2112),(128,2048),(256,2048)):
            for pos in (0,5,127,128,8191,8192,65527,65535):
                for r in (pos,pos%8*8192+pos//8):
                    for c in range(0,2048,127):
                        address=r*pitch+c if band==2048 else (c//band*65536+r)*band+c%band
                        self.assertTrue(0<=address<65536*pitch)
                        if band==2048:
                            self.assertEqual(divmod(address,pitch),(r,c))
                        else:
                            group,local=divmod(address,65536*band)
                            self.assertEqual((local//band,group*band+local%band),(r,c))

    def test_emit_operand_lane(self):
        for packed in (True,False):
            for wave in range(4):
                for q in range(4):
                    for frag in range(2):
                        for x in range(4):
                            lane=4*x+q
                            r=wave*32+(lane%4)*4+lane//4+frag*16
                            src=r//32*32+r%16//4*8+r%4+r%32//16*4 if packed else r
                            out=wave*32+(8*q+frag*4 if packed else 4*q+frag*16)+x
                            self.assertEqual(src,out)

    def test_interleaved_ownership(self):
        for b in (80,160,640):
            for r in (16,32):
                producers=list(range(b*6))
                encoded=[]
                d=128//r
                for i in range(0,640-b,b):
                    ready=len(producers)//6
                    for pid in range(b*(6+d)):
                        j=pid%(6+d)
                        row=i+pid//(6+d)
                        if j<6:
                            producers.append((row+b)*6+j)
                        else:
                            self.assertLess(row,ready)
                            encoded.append(row*d+j-6)
                encoded.extend(range((640-b)*d,640*d))
                self.assertEqual(producers,list(range(640*6)))
                self.assertEqual(encoded,list(range(640*d)))

    def test_down_physical_offsets(self):
        import ast
        tree=ast.parse(Path(__file__).with_name("ffn_shared_dw.py").read_text(encoding="utf-8"))
        modes=ast.literal_eval(next(z.value for z in tree.body if isinstance(z,ast.Assign)))
        for kind,(p,k) in modes.items():
            if kind>=60:
                self.assertEqual(p,(16,32,128,2048)[kind-60])
            else:
                self.assertEqual(p,16 if kind==19 else 128 if kind in (20,22,24)
                                 else 2048 if kind>18 else 1)
            self.assertEqual(k,768 if kind==18 else 128 if kind<=21 else 256 if kind<=23 else 64)
            for n in (0,12,124,128,2044):
                for i in range(4):
                    for word in range(48):
                        h=k//16
                        gemv=(n//p)*(p*48)+(word//h)*(p*h)+(n%p+i)*h+word%h
                        if p==1: gemv=(n+i)*48+word
                        u,b=word//8*128,word%8*16
                        mmac=(n+i)//p*(p*768)+(n+i)%p*k+(b//k)*(p*k)+b%k
                        mmac+=u*p if k<=128 else (u//k)*(p*k)+u%k
                        self.assertEqual(gemv*16,mmac)
                        self.assertLess(gemv*16,2048*768)

    def test_xpanel_addresses(self):
        # Verify the producer and the indirect consumer agree on both ends
        # of every slice, including a 64-byte gap after the last token.
        for r in (0,1,16,128,8192):
            for token in {0,1,8191,min(r,8191),max(0,r-1)}:
                for k in range(0,2048,64):
                    v=token*2048+k
                    prod=(v//(2048*r)*(2048*r)+v%2048//64*(64*r)+v//2048%r*64+v%64
                          if r else v//2048*2112+v%2048)
                    cons=((token//r)*(2048*r)+(token%r)*64+k*r if r else token*2112+k)
                    self.assertEqual(prod,cons)
                    self.assertLess(prod+63,8192*(2048 if r else 2112))

    def test_ingress_lanes(self):
        for wide in (False,True):
            threads=512 if wide else 256
            out=128 if wide else 64
            for height in (32,64,128):
                x,w,answers=set(),set(),set()
                for t in range(threads):
                    r=t//4
                    q=t%4^((r>>1)&3)
                    for j in (0,1):
                        rr=r+j*64
                        if rr<height and (not wide or not j): x.add((rr,q))
                        group=j*2+r//64 if wide else j
                        w.add((group*32+r%32+r%64//32*128,q))
                    for i in range(height//32):
                        for h in range(8):
                            col=(t//128)*32+(h//4)*16+(t//16%4)*4+h%4
                            answers.add(((t//64%2)*(height//2)+t%16+16*i,col))
                self.assertEqual(x,{(r,g) for r in range(height) for g in range(4)})
                self.assertEqual(w,{(z+j,g) for z in (0,128) for j in range(out) for g in range(4)})
                self.assertEqual(answers,{(r,c) for r in range(height) for c in range(out)})

    def test_pack_eight_epilogue(self):
        for wide in (False,True):
            n=4 if wide else 2
            # Native MMAC gives physical indices 4*q+h after B's 4x4 transpose.
            # Permuting the two 16-column groups must agree with the stores,
            # including the 128-channel offset for the other projection.
            used=set()
            for wn in range(n):
                for g in range(4):
                    for j in range(4):
                        for h in range(4):
                            line=wn*64+j*16+4*g+h
                            loaded=(line//64*32+(line%16)//4*8+line%4+
                                    (line%32)//16*4+line%64//32*128)
                            expected=wn*32+8*g+j%2*4+h+(j//2)*128
                            self.assertEqual(loaded,expected)
                            used.add(loaded)
            self.assertEqual(used,{v+off for off in (0,128) for v in range(n*32)})

    def test_post_lds_stride_and_mm_rows(self):
        def addr(row,col):
            return col//4*64+4*row+(col%4^(row//2%4))
        writes={addr(r,c) for r in range(16) for c in range(256)}
        self.assertEqual(writes,set(range(4096)))
        reads=set()
        for lane in range(64):
            r,g=lane%16,lane//16
            for k in range(128):
                p=k%2*2+g//2
                i=addr(r,g//2)*2+g%2+k//2*128+(addr(r,p)-addr(r,g//2))*2
                self.assertEqual(i,addr(r,(k*4+g)//2)*2+g%2)
                reads.add(i)
        self.assertEqual(reads,set(range(8192)))

    def test_isa_loop(self):
        # A physically earlier branch target may be an exit block.
        src="""
    s_branch .LBB0_2
.LBB0_1:
    s_endpgm
.LBB0_2:
    v_mmac_i32_16x16x32_i8 v[0:3],v[4:5],v[6:7],v[0:3]
    s_cbranch_scc0 .LBB0_2
    s_branch .LBB0_1
"""
        self.assertEqual([x["counts"]["M"] for x in loops.parse(src)["loops"]],[1])
        r=loops.parse("""  .LBB0_3: ; main
    buffer_load_dwordx4 v[3:6], v9
    ds_read_b128 v[0:3], v0
    s_waitcnt lgkmcnt(1)
    v_mmac_i32_16x16x32_i8 v[0:3],v[4:5],v[6:7],v[0:3]
    s_barrier
    s_cbranch_scc1 .LBB0_3
    s_waitcnt vmcnt(0)
    s_endpgm
""")
        self.assertEqual(len(r["loops"]),1)
        self.assertEqual(r["loops"][0]["before_first_M"],"VRl1")
        self.assertEqual(r["waits"],2)

    def test_projection_coverage(self):
        # Each wave owns adjacent columns. Up is only paired for Gate.
        for gate in (False,True):
            for private in (False,True):
                rows,cols=(8,2) if private else (2,8)
                width=cols//2 if gate else cols
                area=64 if gate else 128
                visits=[0]*(128*area)
                for wave in range(4):
                    for i in range(rows*16):
                        r=i if private else i+wave*32
                        for u in range(width*16):
                            col=u+wave*width*16 if private else u
                            visits[r*area+col]+=1
                self.assertEqual(set(visits),{1})
        for m in (16,32,64,96):
            for live in range(1,129):
                flag=65535+127*65536+(live<<23)
                alt=flag-2**31
                self.assertLess(alt,0)
                self.assertEqual((alt&2147483647)>>23,live)
                rows=next(n for n in ((32,64,128) if m==96 else (m,128)) if n>=live)
                self.assertGreaterEqual(rows,live)
        self.assertTrue(ffn_recipe.load_priority("gd41",True))
        self.assertFalse(ffn_recipe.load_priority("d41",True))
        self.assertTrue(ffn_recipe.load_priority("d41",False))
        for arm in ffn_recipe.SHORT:
            self.assertEqual(ffn_recipe.layout(arm,True),2)

    def test_gate_panel_alignment(self):
        for panel in (1,16,128,256,1536):
            for p in range(0,2048,64):
                ref=p//128*128*panel+p%128
                self.assertEqual(ref%64,0)
                self.assertEqual(p+(p>>7)*((panel-1)*128),ref)
                self.assertEqual((p//128)*128*panel+(p&127),ref)
                if panel==1: self.assertEqual(p,ref)

    def test_integral_partial_bound(self):
        # Even counting -128 on both sides, signed i24 is sufficient for
        # every group input and signed i32 for the whole weighted sum.
        for g in (2,3,6):
            p=768//g*128*128
            self.assertLess(p,2**23)
            self.assertLess(p*128*g,2**31)
            self.assertGreater(p*128*g,2**30)
            self.assertTrue(all((p<<i)==p*(2**i) for i in range(8)))

    def test_panel_pairing(self):
        # The two independent accumulation planes use the very same 16x64
        # packed weights as the contiguous 256-column projection.
        for panel in range(6):
            for k in (0,63,64,127,1345,2047):
                def offset(j):
                    return (j//16)*32768+(j%16)*64+(k//64)*1024+k%64
                base=[offset(panel*256+x) for x in range(128)]
                self.assertEqual([x+128*2048 for x in base],
                                 [offset(panel*256+128+x) for x in range(128)])
        for key in ("tier61","pitch99","dual103","pad_dual103"):
            self.assertEqual(ffn_recipe.WIDE[key],(8,False,True))
            self.assertEqual(ffn_recipe.EXACT[key],ffn_recipe.EXACT["tier61"])
            self.assertEqual(ffn_recipe.SIBLING.get(key),1 if "dual" in key else None)
            self.assertEqual(ffn_recipe.PITCH.get(key,2048),
                             2112 if key.startswith(("pitch","pad")) else 2048)

    def test_wrapped_rows(self):
        # Occupancy of the final row group is unrelated to expert order.
        # Redirect only invalid lanes. They cannot contribute to live dots.
        for h in (32,64,128):
            for n in range(1,h+1):
                for first in (0,32769,65536-n):
                    reads=[(first+i)&65535 for i in range(h)]
                    self.assertEqual(reads[:n],list(range(first,first+n)))
                    self.assertTrue(all(0<=i<65536 for i in reads))
        for k,(gate,_) in ffn_recipe.WRAP.items():
            self.assertEqual(ffn_recipe.SHORT[k][0],64)
            self.assertIn(ffn_recipe.SHORT[k][1],(32,96))
            self.assertTrue(ffn_recipe.load_priority(k,True))
            self.assertTrue(ffn_recipe.load_priority(k,False))
            self.assertEqual(ffn_recipe.EXACT[k],ffn_recipe.EXACT["seed45p"])

    def test_optional_hidden_and_pitch(self):
        import launch,ffn_recipe,io
        import contextlib
        opts="--gpu render --ref-src src --root ref --cases qa --out path".split()
        self.assertTrue(launch.parse(opts+["--trace-decode","--trace-hidden","capture"]).trace_hidden)
        for tail in (["--trace-hidden","capture"],["--trace-hidden","fixed"]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse(opts+tail)
        r=dict(gate="g",mix="m",encode="q",down="d")
        ctrl={"kernels":{"pack4_kn":"g"}}
        for name in ffn_recipe.PITCH:
            self.assertEqual(ffn_recipe.SHORT[name],ffn_recipe.SHORT["tier61"])
            v=dict(r,gate="padded",down="short")
            with self.assertRaises(AssertionError):
                ffn_recipe.own_proof(name+"+cross",ctrl,r,v)
            ffn_recipe.own_proof(name+"+cross",ctrl,r,dict(v,rms="writer"))

    def test_fixed_three_arm(self):
        import launch,screening,contextlib,io
        opts=("--gpu render --ref-src src --root ref --cases qa --out probe "
              "--arms s296 tier61+cross pitch99+cross --op-proof x --decode-proof y --decode-pair rgt").split()
        self.assertEqual(len(launch.parse(opts+["--verify-projection","fixed"]).arms),3)
        for tail in (["--rounds","7","fixed"],["--profile-pair","fixed"],["natural"]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse(opts+tail)
        s=dict(summary={},comparisons={},n=4,natural=False,graph_replays=127)
        for some,v in (("a+cross",12),("b+cross",15)):
            s["summary"][some]={"mean":{t:(3000-v)/1000 for t in screening.TIMES}}
            s["comparisons"][some]={t:{"pairs_ms":[v]*4} for t in screening.TIMES}
        self.assertEqual(screening.ablation(s)["wall"]["ci95_block_ms"],[3.,3.])

    def test_compact_k64_stripes(self):
        for n in (1,2,4):
            groups=16//n
            def own(lane):
                return (lane//4)%groups, lane%4+4*(lane//(groups*4))
            reads=[]
            writes=[]
            for lane in range(64):
                g,s=own(lane)
                for gap in (1,2)+((32,) if n>=2 else ())+((16,) if n==4 else ()):
                    self.assertEqual(own(lane^gap)[0],g)
                if s<n: writes.append(g+s*groups)
                for k in range(12//n):
                    word=k*4*n+s
                    self.assertEqual(divmod(word,16),
                                     (k//(4//n),s+4*n*(k%(4//n))))
                    for i in range(n):
                        reads.append((g+i*groups,word))
            self.assertEqual(sorted(reads),[(c,h) for c in range(16) for h in range(48)])
            self.assertEqual(sorted(writes),list(range(16)))
            for p in (16,32,128,2048):
                def address(col,h):
                    return col//p*(p*48)+h//4*(p*4)+col%p*4+h%4
                for first in (0,128,2032):
                    self.assertEqual(len(set(address(first+c,h) for c,h in reads)),16*48)
                    self.assertLess(max(address(first+c,h) for c,h in reads),2048*48)

    def test_expert_wave_exchange(self):
        # In each wave the low bit selects the column, bits [3,5]
        # identify one of the eight experts. Reductions have to start
        # with experts 0+2 and 1+3 to preserve S296 rounding.
        lanes=[(i//8,i%2) for i in range(64)]
        for mask in (16,8,32):
            lanes=[(v,lanes[i^mask]) for i,v in enumerate(lanes)]
        for col in (0,1):
            e=[(i,col) for i in range(8)]
            self.assertEqual(lanes[col],
               (((e[0],e[2]),(e[1],e[3])),((e[4],e[6]),(e[5],e[7]))))
        for waves in (4,8):
            write=[(b*waves+w)*2+i for b in range(1024//waves)
                   for w in range(waves) for i in (0,1)]
            self.assertEqual(write,list(range(2048)))
            self.assertEqual(sorted(w+a for w in range(waves) for a in range(0,8,waves)),
                             list(range(8)))
        self.assertEqual(sorted(k*32+4*s+p for s in range(8) for k in range(6) for p in range(4)),
                         list(range(192)))

    def test_scatter_tail_ownership(self):
        source=[(l&48)+4*(l&3)+(l>>2&3) for l in range(64)]
        self.assertEqual(sorted(source),list(range(64)))
        for l in range(64):
            sub=(l&3)+4*(l>>4)
            self.assertEqual([source[(l&51)|(p<<2)] for p in range(4)],
                             [4*sub+p for p in range(4)])
        # Linearity over int32 within the proved range. Every weight
        # contributes a unique bit, exposing omissions and duplications.
        r=[[1<<(4*l+i) for i in range(4)] for l in range(64)]
        for mask in (1,2):
            r=[[a[i+bool(l&mask)]+r[l^mask][i+bool(l&mask)]
                for i in range(0,len(a),2)] for l,a in enumerate(r)]
        q=[t[0] for t in r]
        for mask in (16,32):
            q=[x+q[l^mask] for l,x in enumerate(q)]
        for l in range(16):
            self.assertEqual(q[l],sum(1<<(4*t+(l&3)) for t in range(64)
                                      if t&12==l&12))

    def test_quad_tail_ownership(self):
        for width in (16,32,128,2048):
            for step in (1,4):
                for base in range(0,2048,16):
                    writes=[]
                    reads=set()
                    for lane in range(64):
                        sub,group=divmod(lane,4)
                        for xor in (32,16,8,4):
                            self.assertEqual((lane^xor)%4,group)
                        col=base+group*(4 if step==1 else 1)
                        if sub<4:
                            writes.append(col+sub*step)
                        for i in range(4):
                            c=col+i*step
                            for fetch in range(3):
                                word=fetch*16+sub
                                off=(c//width*width*48+word//4*width*4+c%width*4+word%4)
                                reads.add(off)
                                # invert the K64 panel and the DOT4 broadcast
                                self.assertEqual((off//(width*48))*width+off//4%width,c)
                                self.assertEqual((off//(width*4))%12*4+off%4,word)
                                self.assertEqual((lane&~3)+i,4*sub+i)
                    self.assertEqual(sorted(writes),list(range(base,base+16)))
                    self.assertEqual(len(reads),16*48)

    def test_tail_ownership(self):
        # Decode reads each (output channel, 16-byte word) exactly once per
        # expert. Reordering words must keep the reduction within an owner.
        for s in range(5):
            width=8 if s>=3 else 16
            groups=64//width
            n=16//groups
            step=groups if s in (1,2,4) else 1
            def owner(lane):
                if s==2: return lane//8%4, lane%8+8*(lane//32)
                return divmod(lane,width)
            reads=[]
            writers=[]
            first=[]
            for lane in range(64):
                g,h=owner(lane)
                group=[g0 for g0 in range(64) if owner(g0)[0]==g]
                self.assertEqual(sorted(owner(x)[1] for x in group),list(range(width)))
                for mask in ([32] if s==2 else [8] if width==16 else [])+[4,2,1]:
                    self.assertEqual(g,owner(lane^mask)[0])
                for i in range(n):
                    col=(g if step!=1 else g*n)+step*i
                    if h==i: writers.append(col)
                    for j in range(48//width):
                        word=width*j+h
                        reads.append((col,word))
                        # Each lane consumes four DOT4 words from its
                        # corresponding position in the shared row.
                        self.assertEqual(divmod(word,16),
                                         (j//2,h+8*(j%2)) if s>=3 else (j,h))
                        if i==j==0: first.append(col*8+word%8+(word//8)*128)
            self.assertEqual(sorted(reads),[(c,k) for c in range(16) for k in range(48)])
            self.assertEqual(sorted(writers),list(range(16)))
            if s==4: self.assertEqual(first,list(range(64)))

    def test_telemetry(self):
        with self.assertRaises(ValueError):
            device_stats.sensors("gpu7")
        r=dict(complete=True,period=.5,fields=["busy_percent","used_MiB"],
               samples=[dict(ns=n,busy_percent=v,used_MiB=z)
                        for n,v,z in ((50,94,50),(52,12,30),(54,100,41),(58,91,78))])
        calls=dict(complete=True,samples=[dict(arm="a",ffn_clock=[49,53]),dict(arm="b",ffn_clock=[54,59])])
        s=device_stats.summary(r,calls)
        self.assertEqual(s["per_arm"]["a"]["values"]["used_MiB"]["mean"],40)
        self.assertEqual(s["busy90"]["busy_percent"]["n"],3)
        calls["samples"][0]["ffn_clock"]=[5,9]
        with self.assertRaises(AssertionError): device_stats.summary(r,calls)

    def test_balance(self):
        for a in [0,1,31,32,63,64,127,128,149,512,639]:
            for b in range(129):
                hot=list(range(1,a+1))
                tail=list(range(a+1,a+b+1))
                w=ffn_ordering.spread(hot,tail)
                self.assertEqual([v for v in w if v<=a],hot)
                self.assertEqual([v for v in w if v>a],tail)
        for counts in ([512]*128,[8192]*8+[0]*120,[8191]*8+[0]*119+[8],
                       [513]*127+[385],[1]*120+[8177]*8):
            orders,r=ffn_ordering.variants(counts)
            for v in orders.values():
                self.assertEqual(sum(w>>23 for w in v),65536)
                self.assertEqual(len(v),639)
                self.assertEqual(len(set(v[:r["tiles"]])),r["tiles"])

    def test_proof_binding(self):
        self.assertEqual(ffn_recipe.layout("px27",True),2)
        self.assertEqual(ffn_recipe.layout("max26",True),1)
        self.assertEqual(ffn_recipe.layout("du35",True),3)
        self.assertEqual(ffn_recipe.layout("bucket",False),0)
        original={"kernels":{"pack4_kn":"known"},"sha256":"stage"}
        a=dict(gate="known",encode="r",down="d",mix="m")
        b=dict(a,gate="compiled",down="scheduled")
        bind=ffn_recipe.own_proof
        self.assertIs(bind("s296",original,a,a),original)
        for name in ("seed26+cross","px27","rn23"):
            proof=bind(name,original,a,b,"op")
            self.assertEqual(proof["kernels"]["pack4_kn"],"compiled")
            self.assertEqual(proof["archived_proof"],"stage")
            self.assertEqual(proof["sha256"],"op")
            self.assertEqual(original["kernels"]["pack4_kn"],"known")
            for suspect in [a,dict(b,gate="known"),dict(b,down="d"),
                            dict(b,encode="r2"),dict(b,mix="m2")]:
                with self.assertRaises(AssertionError):
                    bind(name,original,a,suspect)
        with self.assertRaises(AssertionError): bind("s296",original,a,b)
        grid=dict(rounding=dict(compared=326400,mismatch=0),
                  inverse={"8":dict(tested=65280,mismatch=1)})
        with self.assertRaises(AssertionError): ffn_recipe.validate_grid("seed26",grid)
        grid["inverse"]["8"]["mismatch"]=0
        ffn_recipe.validate_grid("p27",grid)

    def test_order_blocks(self):
        z=screening.by_order([4,-2]*8,repeats=80)
        self.assertEqual(z["by_order_ms"],[4,-2])
        self.assertEqual(z["ci95_block_ms"],[1,1])
        self.assertEqual(z["positive_blocks"],8)
        with self.assertRaises(AssertionError):
            screening.by_order([1]*5)

    def test_mutual_tile_ownership(self):
        import random
        rng=random.Random(296)
        populations=[[8192]*8+[0]*120,[512]*128,[1,32,33,64,65,127,128,129,130,
                                                 255,256,257,4096,5000]]
        for _ in range(16):
            cuts=sorted([0,65536]+[rng.randrange(65537) for _ in range(127)])
            populations.append([v-u for u,v in zip(cuts,cuts[1:])])
        for counts in populations:
            if sum(counts)<65536:
                counts+=[65536-sum(counts)]+[0]*(127-len(counts))
            start=0
            words=[]
            for e,count in enumerate(counts):
                for i in range(0,count,128):
                    n=min(count-i,128)
                    word=start+i+(e<<16)+(n<<23)
                    self.assertTrue(0<word<2**31)
                    self.assertEqual((word&65535,(word>>16)&127,word>>23),(start+i,e,n))
                    words.append(word)
                start+=count
            self.assertEqual(start,65536)
            self.assertLessEqual(len(words),639)
            for threshold in (128,64,32):
                pieces={128:[(128,0)],64:[(128,64),(64,0)],32:[(128,64),(64,32),(32,0)]}
                covered=0
                for word in words:
                    n=word>>23
                    self.assertEqual(sum(lo<n<=m for m,lo in pieces[threshold]),1)
                    covered+=n
                self.assertEqual(covered,65536)

    def test_archive(self):
        r=load()
        q=tally.fixed_receipt(r,Path(__file__))
        self.assertEqual(q["trials"],16)
        for field,val in (("graph_replays",126),("frozen_output_steps",0)):
            z=copy.deepcopy(r)
            z["samples"][-1]["audit"][field]=val
            with self.assertRaises(AssertionError):
                tally.fixed_receipt(z,Path(__file__))
        r["samples"][0]["audit"]["producer"]["method"]="q32_vec2_rcp"
        with self.assertRaises(AssertionError):
            tally.fixed_receipt(r,Path(__file__))

    def test_split(self):
        r=load()
        cfg=dict(arms=["s296","test"],overlay={},ref={"source":tally.REVS["s296"]},
                 study={"source":"synthetic"},proof={"sha256":"mock","libraries":{},
                                                   "binaries":{"test":{"down":"mock"}}})
        r.update(arm="ffn",arms=cfg["arms"],order="alternating",ffn_proof=cfg["proof"])
        r["median"]={k:{t:tally.st.median(x[t] for x in r["samples"]) for t in tally.T} for k in cfg["arms"]}
        for key,start in (("warmup",-2),("samples",0)):
            orig=r[key][-2:] if key=="warmup" else r[key]
            r[key]=[]
            for i,row in enumerate(orig,start):
                for arm in cfg["arms"][::-1 if i%2 else 1]:
                    x=dict(row,arm=arm,pair=i)
                    if arm!="s296":
                        x["ffn"]={"calls":192,"arm":arm,"binaries":{"down":"mock"}}
                    r[key].append(x)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"requests.json"
            f.with_name("ffn-plan.json").write_text(json.dumps(cfg))
            f.write_text(json.dumps(r))
            out=tally.screen(f)
            self.assertEqual(out["comparisons"]["test"]["wall_s"]["mean_saved_ms"],0)
            self.assertEqual(out["comparisons"]["test"]["identical_sequences"],16)
            for what in ("order","binary","calls"):
                x=copy.deepcopy(r)
                if what=="order":
                    x["samples"][:2]=reversed(x["samples"][:2])
                elif what=="binary":
                    x["samples"][1]["ffn"]["binaries"]["down"]="invalid"
                else:
                    x["samples"][1]["ffn"]["calls"]=191
                f.write_text(json.dumps(x))
                with self.assertRaises(AssertionError):
                    tally.split(f)

            pair=copy.deepcopy(cfg)
            pair["arms"]=r["arms"]=["s296","test+cross"]
            proof=pair["proof"]
            proof["norm"]={"rowparity":{"sha256":"p"}}
            proof["binaries"]["test+cross"]=proof["binaries"].pop("test")
            r["ffn_proof"]=proof
            r["median"]["test+cross"]=r["median"].pop("test")
            r["ffn_norm_proof"]=dict(mode="shadow",verified=True,calls=188,final=4,
                                      code={"sha256":"p"},changes=[0,0,0])
            for row in r["warmup"]+r["samples"]:
                active=row["arm"]!="s296"
                if active: row["arm"]=row["ffn"]["arm"]="test+cross"
                row["audit"]=copy.deepcopy(row["audit"])
                row["audit"]["mixer"]["calls"]=4 if active else 192
                row["audit"]["mix_norm"]=dict(mode="rowparity" if active else "split",verified=True,
                    calls=188 if active else 0,final=4 if active else 0,code={"sha256":"p"})
            f.with_name("ffn-plan.json").write_text(json.dumps(pair))
            f.write_text(json.dumps(r))
            data,_=tally.split(f)
            self.assertNotIn("mix_norm",data["s296"]["samples"][0]["audit"])
            self.assertIn("mix_reference",data["test+cross"])
            r["ffn_norm_proof"]["changes"][2]=1
            f.write_text(json.dumps(r))
            with self.assertRaises(AssertionError): tally.split(f)

    def test_shapes(self):
        self.assertEqual(flow.tensor("encode"),(96*2**20,48*2**20+65536*4))
        self.assertEqual(flow.tensor("down")[1],256*2**20)
        self.assertEqual(flow.tensor("mix")[1],32*2**20)

    def test_opportunity(self):
        e=Path(__file__).resolve().parent/"evidence"/"m00-trace.json"
        x=opportunity.budget(tally.read(e))
        self.assertAlmostEqual(x["required_ms"],135.47,2)
        self.assertEqual(x["decode"]["tail"]["weight_only_MiB_per_call"],12.)
        self.assertTrue(x["isolated"]["dynamic_encoding"]["multiplier"] is None)
        self.assertAlmostEqual(x["prefill"]["gate_swiglu"]["useful_TOPs"],327.46,2)

    def test_statistics(self):
        trials={"old":[5.,10.,17.,33.,31.],"new":[4.,9.,15.,32.,28.]}
        measurements={"median_us":{"old":17,"new":15},"samples_us":trials,"graph_replay_verified":True}
        stats=summary.summarize([summary.timing(measurements)])
        self.assertEqual(stats["entries"]["new"]["pair_median_saved_us"],[1.])
        with self.assertRaises(AssertionError):
            summary.timing(dict(measurements,graph_replay_verified=False))

    def test_emit_lane_and_slab(self):
        for k in (1,2):
            g=4*k
            def index(r,q):
                return r*g+(q^((r>>(2-k))&(g-1)))
            loads={index(t//g+64*h,t%g) for t in range(512) for h in range(k)}
            self.assertEqual(loads,set(range(128*g)))
            for rows in (1,2,4):
                for source in (True,False):
                    def row(t,i):
                        return (t//64%2)*16*rows+t%16+16*i if source else t//128*32+t%16+16*i
                    reads={index(row(t,i),t//16%4+4*h) for t in range(512)
                           for i in range(rows if source else 2) for h in range(k)}
                    self.assertEqual(reads,set(range((32*rows if source else 128)*g)))
        for r in range(128):
            channel=r//32*32+r%16//4*8+r%4+r%32//16*4
            self.assertEqual(channel,r//32*32+(r//4%4)*8+(r//16%2)*4+r%4)
        self.assertEqual(len({r//32*32+r%16//4*8+r%4+r%32//16*4 for r in range(128)}),128)

    def test_development_only(self):
        import devpanel
        a=dict(frozen_output_steps=0,graph_replays=127,scheduled_items=[8192]*4+[1]*127)
        row=dict(audit=a,shard=0,index=0,input_hash="a"*64,domain="squad",
                 score=dict(correct=1),prefill_s=2.0,decode_s=1.0,wall_s=3.01)
        run=dict(complete=True,natural=True,case_set=tally.stage.PRIMARY,arm="pv",options=tally.stage.CHECKS,
                 sampling=dict(temperature=0.,min_tokens=0,max_tokens=128,ignore_eos=True),
                 input_tokens=32768,output_tokens=128,chunk=8192,graph_mode=tally.stage.GRAPH,
                 dispatch=dict(visible_devices=1,pci_bus_id=0),samples=[row])
        self.assertEqual(devpanel.review(run)[0]["n"],1)
        for changes in (dict(chunk=32768),dict(samples=[row,row]),dict(case_set="holdout"),dict(natural=False)):
            with self.assertRaises(AssertionError): devpanel.review(dict(run,**changes))
        a["graph_replays"]=126
        with self.assertRaises(AssertionError): devpanel.review(run)

    def test_intervals(self):
        # Virtual row ids must be covered once even when an expert spans a split.
        import itertools, random
        rng=random.Random(2141)
        for counts in ([8192]*8+[0]*120,
                       [0]*7+[8192]*8+[0]*113,
                       [1]*120+[8177]*8,
                       [rng.randrange(1,768) for _ in range(128)]):
            prefix=list(itertools.accumulate(counts,initial=0))
            tiles=list(itertools.accumulate(((n+127)//128 for n in counts),initial=0))
            owners=list(itertools.chain.from_iterable([e]*((n+127)//128) for e,n in enumerate(counts)))
            for block in (64,144,288,640):
                spans=[]
                for lo in range(0,len(owners),block):
                    for tile,e in enumerate(owners[lo:lo+block]):
                        first=tiles[e]-lo if e>0 else 0
                        start=prefix[e]+(tile-first)*128
                        spans.extend(range(start,min(start+128,prefix[e+1])))
                self.assertEqual(spans,list(range(sum(counts))))


class SegmentLayout(unittest.TestCase):
    def test_deferred_peak_states(self):
        from ffn_deferred import grid,ideal,round_even
        words,peaks=grid()
        self.assertEqual((len(set(words)),len(set(peaks))),(2051,1025))
        self.assertEqual(round_even(1,254),0)
        self.assertEqual(round_even(3,254),2)
        self.assertEqual(round_even(5,254),2)
        r=ideal()
        self.assertEqual(r["1"]["states"],255)
        self.assertEqual(r["2"]["states"],445)
        self.assertEqual(r["1025"]["states"],2045)
        self.assertEqual(r["1025"]["symbol_bits"],11)
        self.assertEqual(r["1025"]["block_bits"],1397)
        self.assertEqual(r["1025"]["peak_at_most_one_bits"],1408)
        self.assertEqual(r["1025"]["peak_one_bits"],1405)

    def test_recipe_prints_only_paired_and_locked_protocol(self):
        from moe_runs import commands,STAGES
        from types import SimpleNamespace
        from pathlib import Path
        a=SimpleNamespace(workspace=Path("tmp"),gpu="device",ref_src=Path("ref"),
            cases=Path("primary"),reference=Path("ref_result"),inputs=None,
            print_only=True,candidate="p_u1",tail=64,panel=Path("registered"),prefix="case-")
        plans={}
        for a.stage in STAGES:
            if a.stage=="witness":
                with self.assertRaises(ValueError): list(commands(a))
                continue
            plans[a.stage]=list(commands(a))
        self.assertEqual(len(plans["proof"]),3)
        self.assertEqual(Path(plans["proof"][0][plans["proof"][0].index("--out")+1]).name,"case-op")
        self.assertIn("--profile-pair",plans["fixed"][0])
        import launch
        for stage,steps in plans.items():
            for cmd in steps:
                if cmd[2].endswith("launch.py") and stage!="independent":
                    launch.parse(cmd[3:])
        self.assertNotIn("--packed-decode",plans["isolate"][0])
        self.assertIn("--release-row-control",plans["single"][0])
        self.assertNotIn("--panel",plans["primary"][0])
        for stage in ("primary","independent"):
            jobs=plans[stage]
            self.assertEqual(len(jobs),4)
            self.assertIn("assess",jobs[-1])
            self.assertIn("p_u1+cross",jobs[1])
            for cmd in jobs[:3]:
                self.assertNotIn("--limit",cmd)
                self.assertEqual("--panel" in cmd,stage=="independent")
        a.stage="proof"
        a.tail=65
        with self.assertRaises(ValueError):
            list(commands(a))

    def test_product_run_recipe_and_panel_binding(self):
        import contextlib,io,launch,study_protocol as proto
        from types import SimpleNamespace
        from pathlib import Path
        from moe_runs import STAGES,commands
        a=SimpleNamespace(workspace=Path("tmp"),gpu="device",ref_src=Path("ref"),
            cases=Path("primary"),reference=Path("ref_result"),inputs=None,
            print_only=True,candidate="p_top8",tail=164,panel=Path("registered"),prefix="new-")
        jobs={}
        for a.stage in STAGES:
            if a.stage=="isolate":
                with self.assertRaises(ValueError): list(commands(a))
                continue
            jobs[a.stage]=list(commands(a))
            for line in jobs[a.stage]:
                if line[2].endswith("launch.py") and a.stage!="independent":
                    launch.parse(line[3:])
        self.assertIn("--forward-product",jobs["proof"][-1])
        self.assertIn("p_u1",jobs["proof"][0])
        self.assertIn("--selection-lock",jobs["independent"][1])
        self.assertIn("--selection-lock",jobs["primary"][1])
        args=jobs["primary"][1][3:]
        key=args.index("--selection-lock")
        for bad in (args[:key]+args[key+2:],args[:-1]+["--limit","16","natural"]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse(bad)
        self.assertEqual(proto.reserve(dict(packed_decode=164,candidate="p_top8+cross")),proto.SEAL4)
        self.assertEqual(proto.reserve(dict(packed_decode=64,candidate="p_u1+cross")),proto.SEAL3)
        with self.assertRaises(AssertionError):
            proto.reserve(dict(packed_decode=160,candidate="p_top8+cross"))

    def test_issue_recipe_and_fresh_controls(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import contextlib,io,launch,unseen,study_protocol as proto
        from moe_runs import commands
        args=SimpleNamespace(workspace=Path("tmp"),gpu="device",ref_src=Path("ref"),
            cases=Path("primary"),reference=Path("s296-lock"),inputs=None,
            print_only=True,candidate="p_issue",tail=164,panel=Path("sealed"),prefix="issue-")
        rec=json.loads((Path(__file__).parent/"evidence/m201-seal.json").read_bytes())
        self.assertEqual(rec["sha"],unseen.SEAL5)
        self.assertEqual(rec["tag"],unseen.PROTOCOLS[unseen.SEAL5])
        self.assertEqual(rec["prior"],[unseen.SEAL,unseen.SEAL2,unseen.SEAL3,unseen.SEAL4])
        with patch("unseen.digest",return_value=unseen.SEAL5):
            for stage in ("proof","counters","fixed","screen","single","primary","independent"):
                args.stage=stage
                lines=list(commands(args))
                for line in lines:
                    if not line[2].endswith("launch.py"): continue
                    cfg=launch.parse(line[3:])
                    if cfg.task in ("fixed","natural"):
                        self.assertTrue(cfg.issue_serving)
                    if stage=="independent":
                        self.assertIsNotNone(cfg.selection_lock)
                        n=line.index("--selection-lock")
                        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                            launch.parse(line[3:n]+line[n+2:])
                if stage=="proof":
                    self.assertIn("p_top8",lines[0])
                    self.assertIn("p_issue",lines[0])
        pair=lines[1][3:]
        for also in (["--device-crossover"],["--value-audit"],["--candidate-first"],["--audit-dev"]):
            with patch("unseen.digest",return_value=unseen.SEAL5):
                with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                    launch.parse(pair[:-1]+also+pair[-1:])
        with patch("unseen.digest",return_value=unseen.SEAL4):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                launch.parse(pair)
        self.assertEqual(proto.reserve(dict(candidate="p_issue+cross",packed_decode=164,issue="d"*64)),unseen.SEAL5)

    def test_scheduled_witness_only_uses_the_original_development_set(self):
        from types import SimpleNamespace
        import contextlib,io,launch
        from moe_runs import commands
        for name in ("p_duet","p_issue"):
            a=SimpleNamespace(workspace=Path("tmp"),gpu="device",ref_src=Path("ref"),
                cases=Path("primary"),reference=Path("s296-lock"),inputs=None,
                print_only=True,candidate=name,tail=164,panel=None,prefix="q-",stage="witness")
            cmd,proof=list(commands(a))
            self.assertTrue(proof[2].endswith("witness_check.py"))
            argv=cmd[3:]
            opts=launch.parse(argv)
            self.assertTrue(opts.value_audit and opts.telemetry)
            self.assertFalse(opts.issue_serving)
            self.assertEqual(opts.limit,16)
            for add in ("--issue-serving","--code-census","--device-crossover","--factorial-product"):
                with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                    launch.parse(argv[:-1]+[add,argv[-1]])

    def test_offset5_schedule_and_counter_schedule(self):
        from types import SimpleNamespace
        from moe_runs import commands
        import ffn_duet_live as dd
        import launch
        a=SimpleNamespace(workspace=Path("tmp"),gpu="device",ref_src=Path("ref"),
            cases=Path("primary"),reference=Path("s296-lock"),inputs=None,
            print_only=True,candidate="p_duet",tail=164,panel=None,prefix="shift-",
            down_schedule="offset5")
        for a.stage in ("proof","counters"):
            run=list(commands(a))
            self.assertEqual(sum("--down-schedule" in cmd for cmd in run),1)
            i=run[0].index("--down-schedule")
            self.assertEqual(run[0][i+1],"offset5")
            self.assertEqual(launch.parse(run[0][3:]).arms[-1],"p_duet")
        a.candidate="p_issue"
        with self.assertRaises(ValueError): list(commands(a))
        first="a"*64
        second="b"*64
        obj={"p_issue":{"down":dict(sha256=first)},
             "p_duet":{"down":dict(sha256=second,vgprs=171,spills=0)}}
        rec=dict(before=first,after=second,key="offset5",input_code=dd.CONTROL,
                 code=dd.OPTIONS_BY_KEY["offset5"][0],lds=32768,wave=64,vgprs=171,
                 spills=0,schedule=dict(banks=5,distance=5,panels=12,loads=33,
                    overlap="stream8",barrier_pairs=11,extra_registers=48,main_mmac=352,
                    prefetch_after=10,offsets=dict(variant="both",groups=11,removed=57,
                                                 max_load_offset=3072)))
        self.assertEqual(dd.selected(dict(task="natural",down_issue=rec)),"offset5")
        dd.validate(rec,obj)
        for defect in (dict(code=dd.TARGET),dict(key=dd.SCHEDULE),dict(vgprs=159),
                       dict(schedule=dict(rec["schedule"],distance=4)),
                       dict(schedule=dict(rec["schedule"],offsets={}))):
            with self.assertRaises(AssertionError):
                dd.validate(dict(rec,**defect),obj)

    def test_duet_issue_binding(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import contextlib,io,launch,unseen,study_protocol as proto
        from moe_runs import commands
        from ffn_issue_live import TWO_SLOT,CONTROL
        import ffn_duet_live as dd
        args=SimpleNamespace(workspace=Path("tmp"),gpu="device",ref_src=Path("ref"),
            cases=Path("primary"),reference=Path("s296-lock"),inputs=None,
            print_only=True,candidate="p_duet",tail=164,panel=Path("sealed"),prefix="duet-")
        with patch("unseen.digest",return_value=unseen.SEAL5):
            for stage in ("proof","counters","fixed","screen","single","primary","independent"):
                args.stage=stage
                for line in commands(args):
                    if not line[2].endswith("launch.py"): continue
                    cfg=launch.parse(line[3:])
                    if cfg.task in ("fixed","natural"):
                        self.assertTrue(cfg.issue_serving)
                        self.assertEqual(cfg.arms[-1],"p_duet+cross")
                    if cfg.task=="lab" and "p_duet" in cfg.arms:
                        self.assertIn("p_issue",cfg.arms)
                        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                            launch.parse([k for k in line[3:] if k!="p_issue"])
        gate=dict(before="0"*64,after="1"*64,code=TWO_SLOT,input_code=CONTROL,lds=32768,wave=64,
                  vgprs=149,schedule=dict(banks=2,distance=2,panels=32,loads=93,overlap="stream8"))
        down=dict(before="2"*64,after="3"*64,code=dd.TARGET,input_code=dd.CONTROL,lds=32768,wave=64,
                  vgprs=159,spills=0,key=dd.SCHEDULE,schedule=dict(banks=4,distance=4,panels=12,
                  loads=33,overlap="stream8",barrier_pairs=11,extra_registers=36))
        a=dict(gate=dict(sha256=gate["before"]),down=dict(sha256=down["before"]))
        b=dict(a,gate=dict(sha256=gate["after"],vgprs=149,spills=0))
        c=dict(b,down=dict(sha256=down["after"],vgprs=159,spills=0))
        data={"p_top8+cross":a,"p_issue+cross":b,"p_duet+cross":c}
        plan=dict(arms=["s296","p_duet+cross"],issue_serving=True,gate_issue=gate,down_issue=down,
                  proof=dict(binaries=data))
        sig=proto.issue_signature(plan)
        down["load_s"]=1.2
        self.assertEqual(sig,proto.issue_signature(plan))
        for k,v in (("key","publish8"),("after",down["before"]),("code",gate["code"]),("vgprs",123)):
            with self.assertRaises(AssertionError):
                proto.issue_signature(dict(plan,down_issue=dict(down,**{k:v})))
        self.assertEqual(proto.reserve(dict(packed_decode=164,candidate="p_duet+cross",issue=sig)),unseen.SEAL5)
        c["gate"]=a["gate"]
        with self.assertRaises(AssertionError): proto.issue_signature(plan)

    def test_issue_binding_ignores_only_launch_timings(self):
        from ffn_issue_live import TWO_SLOT,CONTROL
        import study_protocol as proto
        rec=dict(before="0"*64,after="1"*64,code=TWO_SLOT,input_code=CONTROL,lds=32768,wave=64,
                 vgprs=149,schedule=dict(banks=2,distance=2,panels=32,loads=93,overlap="stream8"))
        before=dict(gate=dict(sha256=rec["before"]),down=1)
        after=dict(gate=dict(sha256=rec["after"],spills=0,vgprs=149),down=1)
        plan=dict(arms=["s296","p_issue+cross"],issue_serving=True,gate_issue=rec,
                  proof=dict(binaries={"p_top8+cross":before,"p_issue+cross":after}))
        saved=proto.issue_signature(plan)
        rec.update(load_s=1.3,assemble_s=12)
        self.assertEqual(saved,proto.issue_signature(plan))
        for bad in (dict(plan,issue_serving=False),dict(plan,device_crossover=True),
                    dict(plan,gate_issue=dict(rec,lds=65536)),dict(plan,gate_issue=dict(rec,after="2"*64))):
            with self.assertRaises(AssertionError): proto.issue_signature(bad)
        after["down"]=2
        with self.assertRaises(AssertionError): proto.issue_signature(plan)

    def test_new_panel_controls_require_same_checkout_and_full_coverage(self):
        import study_protocol as proto
        code=dict(candidate="p_issue+cross",issue="0"*64,packed_decode=164,
                  source="1"*40,s296=tally.REVS["s296"],checkout_tree="2"*40,raw_sha256="3"*64,
                  overlay=proto.stamp({"ffn_gate.py":"9"*64}),launcher="4"*64,runner="5"*64)
        reg=dict(identity=code,independent=proto.SEAL5,primary=proto.PRIMARY,requests_per_set=384,
                 require_s296_output_match=True,allowed_capture_pairs=1)
        plan=dict(task="bf16",arms=["s296"],panel=reg["independent"],telemetry=True,audit_dev=False,
                  ref=dict(source=code["s296"]),study=dict(source=code["source"],
                  tree=code["checkout_tree"],raw_sha256=code["raw_sha256"]),
                  overlay={"ffn_gate.py":"9"*64},launcher=code["launcher"],runner=code["runner"])
        for name in ("bf16","native"):
            self.assertEqual(proto.control_launch(dict(plan,task=name),reg),proto.stamp(reg))
        for change in (dict(panel=proto.SEAL4),dict(audit_dev=True),dict(launcher="f"*64),
                       dict(overlay={}),dict(telemetry=False),dict(task="natural"),
                       dict(study=dict(plan["study"],tree="7"*40))):
            with self.assertRaises(AssertionError): proto.control_launch(dict(plan,**change),reg)
        for change in (dict(requests_per_set=16),dict(independent=proto.SEAL3),
                       dict(allowed_capture_pairs=2),dict(require_s296_output_match=False)):
            with self.assertRaises(AssertionError): proto.control_launch(plan,dict(reg,**change))

    def test_wave_ownership_and_footprint(self):
        import ffn_self_read_check as g
        for height in (128,64,32):
            for own,passed in g.CASES.values():
                rec=g.validate(height,own,passed)
                self.assertEqual(rec["reads_B"],height*256+32768-(8192*passed if height==128 else 0))
                self.assertEqual(rec["writes_B"],(height+256)*64)
                self.assertEqual(rec["output_B"],height*256)
        with self.assertRaises(AssertionError):g.validate(128,1,2)
        with self.assertRaises(AssertionError):g.validate(96,3,3)
        with self.assertRaises(AssertionError):g.emitted("")

    def test_lane_store_permutation_and_reads(self):
        import ffn_self_read_check as g
        for t in range(64):
            idx=g.lane_addr(t//4,t%4)
            self.assertEqual(idx,t%4*16+(t//4%4)*4+t//16)
            self.assertEqual(t,g.lane_addr(idx//4,idx%4))
        for h in (128,64,32):
            for layout,passed in g.PANELS.values():
                self.assertEqual(g.validate(h,2,passed,layout),g.validate(h,2,passed))
        with self.assertRaises(AssertionError):g.validate(128,3,3,2)

    def test_machine_instructions(self):
        import projection_isa as pi
        q=pi.instructions("v_pk_fma_f32 v[2:3],v[4:5],v[6:7] // 43\n"
                          " // v_pk_mul_f32\n v_mmac_i32_16x16x32_i8 a")
        self.assertEqual(q,{"v_pk_fma_f32":1,"v_mmac_i32_16x16x32_i8":1})

    def test_time_sensitivity(self):
        from robustness import sensitivity,COUNTS
        data=[]
        for name,n in COUNTS.items():
            for _ in range(n):
                i=len(data)
                data.append(dict(request=str(i),index=i,shard=i//64,domain=name,replay=127,
                       forced=False,correct=1,response=str(i),prefill_s=4.,decode_s=2.,wall_s=6.))
        trial=[dict(r,prefill_s=2.,decode_s=1.,wall_s=3.) for r in data]
        trial[-1].update(correct=0,response="changed")
        z=sensitivity(data,trial,draws=100)
        self.assertEqual(z["seconds"]["wall_s"]["ratio_block_ci95"],[2.,2.])
        self.assertEqual(z["quality"]["all"]["losses"],1)
        self.assertEqual(z["quality"]["lookup"]["matched_outputs"],95)
        with self.assertRaises(AssertionError):
            sensitivity(data,trial[::-1])
        trial[4]["forced"]=True
        with self.assertRaises(AssertionError):
            sensitivity(data,trial)

    def test_top8_order(self):
        # Sort-key interpretation on the complete finite BF16 grid.
        def key(u,i):
            if u&32767==0:
                u=0
            return ((u^(65535 if u&32768 else 32768))<<7)|(127-i)
        words=list(range(0xff7f,0x8000,-1))+list(range(0x7f80))
        self.assertEqual(key(0,0),key(0x8000,0))
        self.assertGreater(key(words[0],127),0)
        for x,y in zip(words,words[1:]):
            self.assertLess(key(x,0),key(y,127))
        for u in words:
            k=key(u,33)
            self.assertEqual(127-(k&127),33)
            b=k>>7
            self.assertEqual(b^(32768 if b&32768 else 65535),u)

    def test_combined_peak_cost(self):
        from ffn_peak_message import LOW,COUNT,pack128,unpack128,counts
        for i in range(128):
            for base in (LOW,LOW+COUNT-1):
                words=[(base-1-(j*11%1024))|((j&1)<<15) for j in range(128)]
                words[i]=base|((i&1)<<15)
                words[(i+1)%128]=0
                msg=pack128(words)
                self.assertLess(msg,1<<1418)
                self.assertEqual(unpack128(msg),
                                 [w if base-(w&32767)<1023 else 0 for w in words])
        try:
            import numpy as np
        except ImportError:
            return
        # Compare the last-distinguishing-peak algorithm against all
        # signatures directly, including equal adjacent codes.
        n,d=25,9
        q=np.zeros((n+d,2*d+1),dtype=np.int16)
        for row in range(n+d):
            q[row,:d]=sorted([127,127-row%2,*(max(0,(j*row)%8-2)
                                               for j in range(d-2))],reverse=True)
        hist,sel=counts(q,n,d)
        for l in range(n):
            traces={tuple(q[l+k,m+k] for k in range(d+1)) for m in range(d+1)}
            self.assertEqual(2*len(traces)-1,hist[l])
        for v,l in zip(sel,sel[1:]):
            self.assertLess(q[l,l-v],127)

    def test_peak_messages(self):
        import itertools
        from ffn_deferred import tradeoff
        for n in (1,2,3,4):
            for k in (1,2,5):
                words=list(itertools.product(range(-k,k+1),repeat=n))
                public=sum(max(map(abs,w))==k for w in words)
                z=tradeoff(2*k+1,n)
                self.assertEqual(z["peak_one_bits"],(public-1).bit_length())
                self.assertEqual(z["peak_at_most_one_bits"],(len(words)-1).bit_length())

    def test_runtime_files_import_other_included_modules(self):
        # A local host-only helper is not copied into a replay container.
        import ast
        here=Path(__file__).parent
        local={p.stem for p in here.glob("*.py")}
        for f in here.glob("ffn_*.py"):
            for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                if isinstance(node,ast.ImportFrom):
                    self.assertFalse(node.module in local and not node.module.startswith("ffn_"),
                                     (f.name,node.module))
                if isinstance(node,ast.Import):
                    for item in node.names:
                        self.assertFalse(item.name in local and not item.name.startswith("ffn_"),
                                         (f.name,item.name))

    def test_invalid_clock_excludes_complete_estimate(self):
        from ffn_intervals import population
        from exposure import bracket
        good=population([1,3],[3,5],[128<<23,16<<23],1,8,1,1)
        bad=population([1,3],[2,1],[128<<23,16<<23],1,8,1,1)
        self.assertTrue(good["valid"])
        self.assertFalse(bad["valid"])
        got=bracket([good]*7,8)
        self.assertEqual(got["mean_waves"],[8.]*7)
        self.assertEqual(got["short_cta_area_fraction"],.5)
        invalid=bracket([good]*6+[bad],8)
        self.assertFalse(invalid["valid"])
        self.assertEqual(invalid["invalid"],1)
        self.assertNotIn("mean_waves",invalid)

    def test_projected_vector_rewrites_preserve_the_slot(self):
        from ffn_recipe import GROUPED,GATE_PAIR,DOWN_PAIR,PITCH,EXACT,physical,OWNER_BF
        for arm in (*GROUPED,*GATE_PAIR,*DOWN_PAIR,*OWNER_BF):
            self.assertEqual(EXACT[arm],EXACT["pd16"])
            self.assertEqual(PITCH[arm],2112)
            self.assertEqual(physical(["s296",arm+"+cross"],64),60)
            with self.assertRaises(ValueError):
                physical(["s296",arm+"+cross"],65)

    def test_power_of_two_swaps_are_local_involutions(self):
        # Units are 256 adjacent BF16 elements. Involutions give a bijective
        # permutation without a lookup table or an uninitialized tail.
        for f in (lambda r,c:(r,c^(r&7)),
                  lambda r,c:(r,c^((r>>3)&7)),
                  lambda r,c:(r^c,c),
                  lambda r,c:((r&~7)+c,r&7)):
            for row in range(65536):
                for segment in range(8):
                    r,c=f(row,segment)
                    if r//8!=row//8 or not 0<=c<8 or f(r,c)!=(row,segment):
                        self.fail((row,segment,r,c))

    def test_cpu_review_rejects_mismatched_task_totals(self):
        import evidence_review as review
        tasks={k:dict(n=v,hits=v//2,em=.5) for k,v in {**review.COUNTS,"all":384}.items()}
        review.validate_quality(tasks)
        tasks["squad"].update(hits=47,em=47/96)
        with self.assertRaises(AssertionError):
            review.validate_quality(tasks)
        tasks["all"]["hits"]=191
        with self.assertRaises(ValueError):
            review.validate_quality(tasks)

    def test_external_gate_output_is_two_logical_halves(self):
        # 6 groups of (128 Gate,128 Up) restore to logical [768|768].
        cols=[]
        for j in range(6):
            for start in range(0,256,64):
                for v in range(64):
                    to=j*128+(start%128)+(start//128)*768+v
                    self.assertEqual((to//768,to%768),((start+v)//128,j*128+(start+v)%128))
                    cols.append(to)
        self.assertEqual(sorted(cols),list(range(1536)))

    def test_padding_budget(self):
        import load_budget as lb
        balanced=lb.work([512]*128)
        self.assertEqual(balanced["full"],65536)
        inp=[352,672]+[512]*126
        item=lb.work(inp)
        self.assertEqual(item["tail96"],1)
        self.assertEqual(item["live"]-item["ideal32"],32)
        self.assertEqual(item["ideal32"],65536)
        self.assertEqual(item["full"],65536+128)
        with self.assertRaises(AssertionError):
            lb.work([513]*128)
        # Removing the common component leaves the signs of residuals.
        self.assertAlmostEqual(lb.correlation([5,8,9,12],[7,6,11,10],[1,2,3,4]),-1.)
        self.assertIsNone(lb.correlation([1,1,1],[2,1,9]))

    def test_cancel_triples_recover_and_reject_bad_tree(self):
        import ffn_tree as tr
        import struct
        def add(a,b):
            return struct.unpack("f",struct.pack("f",a+b))[0]
        for tree in ((((0,2),(4,6)),((1,3),(5,7))),(((((((0,1),2),3),4),5),6),7),
                     (((0,4),(1,5)),((2,6),(3,7)))):
            codes=[tr.evaluate(tree,tr.values(*q),add) for q in tr.triples()]
            self.assertEqual(len(codes),168)
            self.assertEqual(sum(codes),56)
            self.assertEqual(tr.infer(codes),tree)
            for bad in (codes[:-1],[1-codes[0]]+codes[1:],[2]+codes[1:]):
                with self.assertRaises(ValueError):
                    tr.infer(bad)

    def test_untimed_probe_handles_full_panel_order(self):
        import ast
        from pathlib import Path
        # Load just the selection rule, without importing the vLLM runtime.
        path=Path(__file__).with_name("ffn_driver.py")
        node,=[x for x in ast.parse(path.read_text(encoding="utf8")).body
               if isinstance(x,ast.FunctionDef) and x.name=="audit_examples"]
        scope={}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),scope)
        pick=scope["audit_examples"]
        initial=("hotpot","squad","squad","squad","hotpot","squad","hotpot","hotpot","lookup")
        rows=[(0,i,(v,)) for i,v in enumerate(initial)]
        snapshot=rows[:]
        self.assertEqual(pick(rows),[rows[0],rows[1],rows[8]])
        self.assertEqual(rows,snapshot)
        self.assertEqual(pick(pick(rows)),pick(rows))
        with self.assertRaises(AssertionError):pick(rows[:-1])

    def test_host_interval_is_subset_of_all_admissible_stage_intervals(self):
        from sensor_panel import interior
        p,d=70,30
        for slack in (0,1,10):
            (a,b),(c,k)=interior(2,2+slack+p+d,p,d,2)
            for s in range(2,3+slack):
                self.assertTrue(s<a<b<s+p<c<k<s+p+d)
        with self.assertRaises(AssertionError):interior(0,99,p,d,0)

    def test_final_code_verifies_isa_length_order_and_words(self):
        from hip_decode_isa import analyze
        fields={"wavefront_size":64,"sgpr_count":20,"vgpr_count":76,
                "group_segment_fixed_size":512,"private_segment_fixed_size":0,
                "vgpr_spill_count":0,"sgpr_spill_count":0}
        notes="k.kd\n"+"\n".join(f".{k}:   {v}" for k,v in fields.items())
        text=("0000 <k>:\n  global_load_dword v0 // 0000: DC508000 030C0001\n"
              "  s_endpgm // 0008: BF810000\n")
        code=bytes.fromhex("008050dc01000c03000081bf")
        blob=dict(symbols={"k":(0,len(code))},image=code,meta=notes,offset=0,dis=text)
        self.assertEqual(analyze(blob,"k")["load32"],[0])
        for changed in (dict(dis=text.replace("0008:","0004:")),dict(image=code[::-1]),
                        dict(dis=text.replace("s_endpgm","<unknown>"))):
            with self.assertRaises(AssertionError):
                analyze({**blob,**changed},"k")

    def test_paired_decode_writer_covers_both_operands_exactly(self):
        exposures=set()
        published=[]
        for block in range(96):
            for wave in range(2):
                def column(lane):
                    return (block//16)*256+(block%16)*8+wave*4+(lane//4)%4+128*((lane//16)%2)
                for lane in range(64):
                    n=column(lane)
                    self.assertEqual(column(lane^16),n^128)
                    pos=(lane//32)*4+lane%4
                    exposures.add((n,pos))
                    if not pos and not (lane&16):
                        self.assertLess(n%256,128)
                        published.append((n//256)*128+n%128)
        self.assertEqual(exposures,{(i,k) for i in range(1536) for k in range(8)})
        self.assertEqual(sorted(published),list(range(768)))

    def test_decode_profile_requires_matching_layers_and_product_proof(self):
        from flow import decode_shapes
        modes={"gate":7,"tail":31,"newgate":10,"newtail":18,
               "packedtail":64,"productgate":13,"producttail":164}
        kernels=[dict(part=k,mode=n,layer=i) for k,n in modes.items() for i in (0,12,24,47)]
        proof=dict(kernels=kernels,packed_mode=64,layout=60,product_mode=164,
                   product_gate=13,poison_checks=12,timing=dict(us_per_layer=dict.fromkeys(modes)))
        decode_shapes(proof)
        for change in (dict(poison_checks=11),dict(kernels=kernels[:-1]+[kernels[-2]]),
                       dict(kernels=kernels[:-1]+[dict(kernels[-1],mode=64)]),
                       dict(timing=dict(us_per_layer={"producttail":0}))):
            with self.assertRaises(AssertionError):
                decode_shapes(dict(proof,**change))

    def test_no_timing_or_partial_decodes_in_value_proof(self):
        import ffn_witness as w
        import study_protocol
        rows=[dict(pair=i,domain=("lookup","hotpot","squad")[i%3],
                   observer="fixed",layers=48,replays=127,same_sequence=True,
                   steps=[6096,6096],diff_words=dict.fromkeys(w.LENGTHS,0)) for i in range(16)]
        self.assertEqual(w.verify(rows)["comparisons"],97536)
        for change in [dict(diff_words={"out":0}),dict(steps=[6095,6096]),
                       dict(diff_words=dict(rows[0]["diff_words"],product=1)),dict(same_sequence=False)]:
            with self.assertRaises(AssertionError):
                w.verify([dict(rows[0],**change)]+rows[1:])
        with self.assertRaises(AssertionError):
            study_protocol.identity(dict(value_audit=True),{})

    def test_message_programs_identify_the_exact_stage(self):
        from message_profile import pair_payload
        self.assertEqual(pair_payload("send_bf16"),("p_u1","p_u1_down","down"))
        self.assertEqual(pair_payload("send_raw_even"),("raw_even","raw_even_send","down"))
        self.assertEqual(pair_payload("merge_64"),("lane4_fraction","lane4_fraction_next","restore_mix"))
        with self.assertRaises(KeyError): pair_payload("send_unknown")

    def test_prefill_trace_requires_all_calls_on_one_route(self):
        from paired_trace import anchors,product_signature
        base=[dict(name="void topkGatingSoftmax")] * 192
        fused=[dict(name="void top8::select8<8,true,0>")] * 192
        self.assertFalse(anchors(base,False)[1])
        self.assertTrue(anchors(fused,True)[1])
        for subset in (base,base+fused,fused[:-1],fused[:-1]+base[:1]):
            with self.assertRaises(AssertionError): anchors(subset,True)
        graph=[dict(name="selected_mv<2, 0, 5, 4>"),dict(name="tail16<60,4,5,272>")]*48
        self.assertEqual(product_signature([graph]*127,164)["sites_each"],6096)
        with self.assertRaises(AssertionError): product_signature([graph]*127,160)
        with self.assertRaises(AssertionError): product_signature([graph]*126+[graph[:-1]],164)

    def test_cpu_review_binds_panel_and_selection(self):
        import evidence_review as review
        lock=dict(primary=review.PRIMARY,independent=review.SEAL3,target=2.1,
                  requests_per_set=384,require_s296_output_match=True,identity={})
        record=dict(name="primary",protocol=review.stamp(lock))
        for label,sig in (("independent",record["protocol"]),("primary","stale")):
            with self.assertRaises(AssertionError):
                review.bind(lock,record,dict(selection=sig),label)


class ConditionalEffects(unittest.TestCase):
    def test_order_and_interaction(self):
        import factorial
        d=dict(verified=True,diagnostic=True,matched=128,probed=3,top8="t",graph_id="g",op_sha256="abc",
               regimes=["product","prior","prior","product"],rows=[])
        for i in range(16):
            for c in factorial.order(i):
                x=c//4
                y=int(c%4 in (0,3))
                d["rows"].append(dict(prompt=i,cell=c,slot=c%4+1,replays=127,arm=factorial.PRES[x],
                    prefill_s=2-x*.002,decode_s=1-y*.004-x*y*.001,wall_s=3.01-x*.002-y*.004-x*y*.001))
        summary=factorial.summarize(d,40)["metrics_ms"]["wall"]
        self.assertAlmostEqual(summary["total"]["mean"],7)
        self.assertAlmostEqual(summary["interaction"]["mean"],1)
        d["rows"][8],d["rows"][9]=d["rows"][9],d["rows"][8]
        with self.assertRaises(AssertionError):
            factorial.summarize(d,40)


if __name__=="__main__":
    unittest.main()
