"""Build or check a separate T150-format natural benchmark directory.

No weights, model outputs or prompt material enter the repository. Use either:
  prepare_cases.py /shared/bench --check
  prepare_cases.py /new/private/path --inputs /protected/fresh1/inputs --repo /git/clone
Only the five manifest entries needed for scoring are copied. No files executed.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess


T150 = "5faa5c074ade4ec0cee248952ef0b1055c0e46f0"
MANIFEST = "f31fb37af48c505bb51f086097686d5f8476fac662d4acad3acd209939ae67c8"
ORDERED_INPUTS = "98186181ea60000d4f959e9df1ee2473b3bbe964deb0da34ebcb8b8b8923b7ed"
REF = {
    "stage_eval.py":"53ac3316543ffb16d00d1b7277f44453081e4d08f24184622efbeafee6b09e6d",
    "stage_qa.py":"1804205cff403b1060df4e2b708dfba010bf4b294fe6fa7ee14bdb8ec0710ad6",
    "recall.py":"d7a02efbdf5e2636c5e8407d1ac9b24d5d606c00101ad2c2b206eb1cefac17ad",
}
REPO = Path(__file__).resolve().parents[2]


def expect(data, digest, filename):
    if sha256(data).hexdigest()!=digest:
        raise ValueError(f"Wrong T150 input or scorer: {filename}")
    return data


def sequence(ref):
    rows=json.loads(ref)
    seq=[r["values"]["bf16"]["input_hash"] for r in rows]
    if len(seq)!=384 or len(set(seq))!=384:
        raise ValueError("Expected 384 distinct token sequences")
    # stage_pairs contains timing metadata too. Only this ordered projection is
    # consumed by natural_stage.py. No answer data from the file is used.
    expect("".join(seq).encode(),ORDERED_INPUTS,"ordered input hashes")
    return seq


def data_files(src):
    data=expect((src/"manifest.json").read_bytes(),MANIFEST,"manifest.json")
    files={"manifest.json":data}
    batches=json.loads(data)["batches"]
    for i in (0,1,8,9,10):
        spec=batches[i]
        key=spec["file"]
        if Path(key).name!=key:
            raise ValueError("Unsafe filename in manifest")
        files[key]=expect((src/key).read_bytes(),spec["sha256"],key)
    return files


def check(root):
    for key,digest in REF.items():
        expect((root/"ref"/key).read_bytes(),digest,key)
    sequence((root/"ref/stage_pairs.json").read_bytes())
    data_files(root/"fresh1/inputs")
    print("Verified T150 scorer, five private blocks, and ordered hashes for 384 requests.")


def create(root,src,repo):
    if root==REPO or REPO in root.parents or root==repo or repo in root.parents:
        raise SystemExit("Keep private data outside the worktrees")
    files=data_files(src)
    refs={}
    for name in [*REF,"stage_pairs.json"]:
        item=subprocess.check_output(["git","-C",str(repo),"show",T150+":research/pv_quant/"+name])
        if name in REF:
            expect(item,REF[name],name)
        else:
            sequence(item)
        refs[name]=item
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    for directory,items in (("fresh1/inputs",files),("ref",refs)):
        dst=root/directory
        dst.mkdir(parents=True)
        for name,data in items.items():
            (dst/name).write_bytes(data)
    check(root)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check",action="store_true")
    g.add_argument("--inputs",type=Path)
    ap.add_argument("--repo",type=Path,default=REPO)
    a=ap.parse_args()
    if a.check:
        check(a.root)
    else:
        create(a.root.resolve(),a.inputs.resolve(),a.repo.resolve())
