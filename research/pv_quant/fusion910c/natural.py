"""Second timing block. Use the normal sampler and never inject trajectory IDs."""

BLOCK = '''
    # Calibrated on a disjoint development set. No QA labels in this run.
    # Six permutations of three arms following the fixed-trajectory crossover.
    report["free_output"] = []
    subset = ("frozen", "orbit8" if "orbit8" in modes else "int8", "guard")
    for i,order in enumerate(permutations(subset)):
        batch = {"order":order}
        for name in order:
            rec = call(name,f"pv-{name}-free-{i}",free=True)
            assert not rec["fixed_decode_workers"] and rec["output_token_sha256"]
            batch[name] = rec
        report["free_output"].append(batch)
        print("FUSION_NATURAL",i,{n: round(batch[n]["wall_s"]*1000,3) for n in order},flush=True)
        write(output,report)
'''


def install(m,bench,cfg):
    cfg["natural_timing"]=True
    text=bench.read_text()
    signature,=[line for line in text.splitlines() if line.startswith("    def call(mode, label, audit=False")]
    m.replace_once(bench,signature,signature[:-2]+", free=False):")
    text=bench.read_text()
    i=text.index('        enable(engine, "flagos_begin_fixed_decode")')
    j=text.index('        end = sorted(get_workers(engine, "flagos_host_decode_status")',i)
    old=text[i:j]
    assert old.count("row = run(candidate, label)")==1
    m.replace_once(bench,old,'''        if free:
            assert not audit
            replaced = []
            row = run(candidate, label)
        else:
'''+''.join("    "+s+"\n" for s in old.splitlines()))
    k='    report["kv_after"] = fixed_tables("check")'
    m.replace_once(bench,k,BLOCK+k)
