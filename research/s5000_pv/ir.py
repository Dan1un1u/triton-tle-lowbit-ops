"""Extract mp_31 image metadata and selected static IR call counts."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct

import msgpack

data = Path("/tmp/note.dat").read_bytes()
n, size, _ = struct.unpack_from("<III", data)
start = 12 + (n+3)//4*4
note = msgpack.unpackb(data[start:start+size])["mtgpu.kernels"][0]
source = Path("/tmp/kernel.ll").read_text()
calls = Counter(re.findall(r"call [^@\n]*@(llvm\.(?:musa|fma|exp2)[\w.]+)\(", source))
print(json.dumps(dict(sha256=hashlib.sha256(Path("/work/candidate.so").read_bytes()).hexdigest(),
                      binary_metadata={k:v for k,v in note.items() if isinstance(v, (int, bool))},
                      ir_calls=calls), indent=2))
