"""Aggregate *sampled*, fixed-input sensitivity independently of model quality."""

import json
import math
import sys

# Lead tokens use raw FP16 PV. A non-empty exclusion skips only the first
# chunk of that layer, retaining production 124 and all its cache writes.
# All follow-up paths inherit the exact lead/shifted-window policy of 1119.
# This table is intentionally explicit: unregistered variants must fail closed.
# 1201..1204 each refine one KV head. 1205 includes the middle two.
LOCAL_KV = {1201:(0,),1202:(1,),1203:(2,),1204:(3,),1205:(1,2)}
# Each selected head gets one extra signed INT32 seed per 128 V codes.
# Unselected heads retain 1153 with P127 and alternating orientation.
WIDE_LOCAL = {1213:(2,), 1214:(1,2), 1215:(0,1,2,3)}
# A253 keeps 1215 as the all-head control, 1213 as the KV2 control.
# 1300/1303 target KV1 only, and are not valid deployment policies.
WIDE_LOCAL.update({1300:(1,), 1301:(0,1,2,3), 1302:(0,1,2,3), 1303:(1,), 1304:(2,)})
LOCAL_KV.update(WIDE_LOCAL)
# B257. Increase the unsigned P grid without introducing local V ratios.
# All other heads still run 1246. The stage always computes the complete
# column seeds so head masks cannot benefit from a hidden smaller workload.
WIDE_CENTERED = {1305:(0,1,2,3),1306:(1,),1307:(2,)}
# Operator-only probes. Preserve the same operands and P127 contract as 1246.
SAME_CODES = {1320:"int8-padded-depth16",1321:"fp16-widen-register",1322:"int8-widen-discard"}
STRIPES = {1310:(512,False),1311:(128,False),1312:(32,False),1313:(128,True),1314:(32,True)}
# P127 mass is an independent contract. Codes from protected groups
# must never contribute to this denominator.
CODE_MASS = frozenset((1210, 1211, 1212))
# B232 applies a common saturation threshold to every interior page.
# Pairs of variants change only the time at which the integer PV is restored.
# They are sensitivity measurements on the last chunk only.
PAIR_PROBE = frozenset((1290,1291,1292))
SHARED_PROBE = {v: (5+3*((v-1280)//2), bool(v%2)) for v in range(1280,1288)}
# Only the new suffix uses the extra gain. Earlier values retain all
# 127 levels of the fitted interval and the same center.
RECENT_GAIN = {1218:1.5, 1219:1.5, 1220:1.25}
# A 64-bit mask per KV head replaces the uniform multiplier. 1 bit
# applies to a completed group of 128 keys independently of query order.
RANGE_ALARM = {1221:256,1222:256,1223:64,1224:512,1225:256,
               1226:256,1227:256,1228:256,1229:256,1234:256,1236:256,1237:256,1238:256,
               **{v:256 for v in (*range(1245,1259),*range(1260,1265),*range(1266,1274),*SHARED_PROBE,*PAIR_PROBE,*WIDE_CENTERED,*STRIPES,*SAME_CODES)}}
BOUNDED = frozenset((1209, 1211, 1212, 1216, 1217, 1219, 1220,1222,1223,1224,1225,
                     1226,1227,1228,1229,*range(1230,1259),*range(1260,1265),*range(1266,1274),*SHARED_PROBE,*PAIR_PROBE,*WIDE_CENTERED,*STRIPES,*SAME_CODES))
NEXT = {
    1221: "gain-at-256",
    1222: "shift8-gain-at-256",
    1223: "shift8-gain-at-64",
    1224: "shift8-gain-at-512",
    1225: "shift8-gain-at-256-tight",
    1226: "carry-pair-add",
    1227: "carry-quartet-add",
    1228: "carry-pair-seed",
    1229: "carry-quartet-seed",
    1230: "panel-bound-fp16",
    1231: "panel-bound-p127",
    1232: "panel-bound-fp16-carry",
    1233: "panel-bound-p127-carry",
    1234: "panel-bound-p127-carry-gain",
    1235: "direct-bound-p127-carry",
    1236: "p-issue-after-one",
    1237: "p-issue-after-two",
    1238: "p-issue-at-first-use",
    1239: "pressure-bound-same",
    1240: "pressure-bound-mirror",
    1241: "pressure-bound-mirror-lds",
    1242: "pressure-bound-mmac",
    1243: "pressure-bound-mirror-mmac",
    1244: "pressure-bound-mirror-lds-mmac",
    1245: "p-prepack-4-k-phase-4",
    1246: "p-prepack-0-k-phase-4",
    1247: "p-prepack-0-k-phase-3",
    1248: "p-prepack-0-k-phase-5",
    1249: "p-prepack-2-k-phase-4",
    # Additional instruction pressure only. Never used for model speed.
    1250: "pressure-vector-encode",
    1251: "pressure-vector-permute",
    1252: "pressure-vector-both",
    1253: "pressure-vector-restore",
    1254: "pressure-vector-codec-restore",
    1255: "pressure-vector-gather",
    1256: "pressure-vector-peak",
    1257: "pressure-vector-peak-gather",
    1258: "pressure-vector-all",
    1260: "restore-after-one",
    1261: "restore-after-two",
    1262: "restore-stagger-two-rows",
    1263: "restore-before-first",
    1264: "restore-after-one-open",
    1266: "restore-after-one-row0",
    1267: "restore-after-one-row1",
    1268: "restore-after-one-col0",
    1269: "restore-after-one-col1",
    1270: "deinterleave-p-codes",
    1271: "serial-p-codes",
    1272: "stage-k-bias-producer",
    1273: "stage-k-bias-read",
    **{v:"centered-p255-"+"".join(map(str,h)) for v,h in WIDE_CENTERED.items()},
    **{v:f"cta-{w}-mirror-{int(m)}" for v,(w,m) in STRIPES.items()},
    **{v:"diagnostic-same-codes-"+name for v,name in SAME_CODES.items()},
    1315: "direct-next-k-4",
    1316: "direct-next-k-4-carry",
    1317: "direct-next-k-4-carry-late",
    1318: "direct-next-k-0-carry-late",
    1290: "two-panels-fp32-register",
    1291: "two-panels-bf16-register",
    1292: "two-panels-bf16-lds",
    **{v:"diagnostic-shared-%d-%s"%(power,"int32" if carry else "fp32")
       for v,(power,carry) in SHARED_PROBE.items()},
    1218: "unfitted-gain-1p5",
    1219: "shift8-unfitted-gain-1p5",
    1220: "shift8-unfitted-gain-1p25",
    1210: "mass-dot4",
    1211: "mass-dot4-causal-bound",
    1212: "mass-dot4-split-causal-bound",
    1209: "shift8-causal-norm-bound",
    1206: "paired-shift9-clamped",
    1207: "per-lane-shift9-clamped",
    1208: "paired-shift8-bounded-probe",
    **{v:("p255-" if v in WIDE_LOCAL else "")+"local-v-heads-"+"".join(map(str,h)) for v,h in LOCAL_KV.items()},
    1216: "shift8-tight-1024",
    1217: "shift8-tight-2048",
    1195: "two-panel-wide-V-lds",
    1196: "two-panel-wide-V-lds-mmac",
    1197: "single-panel-late-same-address",
    1198: "single-panel-late-independent-address",
    1199: "single-panel-late-double-mmac",
    1200: "single-panel-late-both",
    1186: "two-panel-same-address",
    1187: "two-panel-independent-address",
    1188: "two-panel-double-mmac",
    1189: "two-panel-both",
    1190: "one-panel-same-address",
    1191: "one-panel-independent-address",
    1192: "one-panel-double-mmac",
    1193: "one-panel-both",
    1194: "duplicate-store-only",
    1181: "block128-channel-v",
    1182: "block128-channel-v-grid",
    1183: "block128-channel-v-unit",
    1184: "block128-channel-v-step",
    1185: "block128-channel-v-direct",
    1175: "shared-edge-fp16-two-panel",
    1176: "shared-edge-late-int8-two-panel",
    1177: "shared-edge-late-int8",
    1178: "shared-edge-fp16-two-panel-hwexp",
    1179: "shared-edge-late-int8-two-panel-hwexp",
    1180: "shared-edge-early-int8-hwexp",
    1168: "scale-shared-late-k",
    1169: "compact-late-k",
    1170: "compact-serial-k",
    1171: "compact-single-k-window",
    1172: "compact-short-edge",
    1173: "compact-early-scale",
    1174: "scale-shared-serial-k",
    1163: "dpp-key-scale",
    1164: "wave-key-scale",
    1165: "packed-weight-midpoint",
    1166: "dpp-and-packed-weights",
    1167: "wave-and-packed-weights",
    1159: "midpoint-unpacked",
    1160: "midpoint-packed-parallel",
    1161: "midpoint-packed-tree",
    1162: "midpoint-power-two",
    1154: "visible-edge-no-mask",
    1155: "edge-dual-issue",
    1156: "visible-edge-paired",
    1157: "dyadic-shared-edge",
    1158: "dyadic-visible-edge",
    1149: "serial-edge",
    1150: "shared-edge-k",
    1151: "shared-serial-edge",
    1152: "serial-edge-early-peak",
    1153: "shared-edge-k-early-peak",
    1143: "dyadic-rcp",
    1144: "dyadic-direct",
    1145: "one-mantissa-bit",
    1146: "two-mantissa-bits",
    1147: "dyadic-direct-early-peak",
    1148: "three-mantissa-bits",
    1139: "fp16-two-panel",
    1140: "fp16-two-panel-exp2",
    1141: "int8-two-panel",
    1142: "int8-two-panel-exp2",
    1134: "late-k-int8",
    1135: "late-k-fp16",
    1136: "late-k-fp16-two-panels",
    1137: "late-k-fp16-two-panels-exp2",
    1138: "late-k-int8-exp2",
    1130: "parallel-peak",
    1131: "tree-peak",
    1132: "parallel-peak-before-v",
    1133: "tree-peak-before-v",
    1126: "fp16-pv-32k-lds",
    1127: "int8-pv-32k-lds",
    1128: "fp16-pv-32k-lds-exp2",
    1129: "int8-pv-32k-lds-exp2",
}
FRONT = {
    **dict.fromkeys(NEXT, 2048),
    932: 512,
    933: 1024,
    934: 2048,
    935: 4096,
    **dict.fromkeys(range(1002, 1006), 1024),
    **dict.fromkeys(range(1006, 1010), 2048),
    **dict.fromkeys(range(1010, 1014), 1024),
    **dict.fromkeys(range(1014, 1018), 2048),
    **dict.fromkeys(range(1044, 1071), 2048),
    **dict.fromkeys(range(1071, 1073), 1024),
    **dict.fromkeys(range(1091, 1126), 2048),
}
FRONT_EXCLUSIONS = {}

# Risk is checked over 32 positions x 128 channels. Tuples give the
# maximum tolerable order of the discarded code energy, first/later.
# Equality triggers protection. 1122 keeps a count + peak control.
CLIP_BUDGET = {
    **dict.fromkeys(NEXT, (4096, 4096)),
    1225: (1024, 1024),
    1216: (1024, 1024),
    1217: (2048, 2048),
    1117: (1024, 1024),
    1118: (2048, 2048),
    1119: (4096, 4096),
    1120: (1024, 2048),
    1121: (512, 1024),
    1123: (512, 512),
    1124: (256, 256),
    1125: (4096, 4096),  # hardware exp2 control for 1119
}


def first_layers(variant):
    if variant not in FRONT:
        raise ValueError("Not a first-chunk policy")
    return set(range(48)).difference(FRONT_EXCLUSIONS.get(variant, ()))


def target(layer, keys):
    if layer == 45 or (keys == 16384 and layer >= 42):
        return 0
    if layer >= 42 or (keys == 16384 and layer in (27, 34, 36, 37, 38, 39, 40, 41)):
        return 2048
    if keys >= 24576 and layer in (22, 27, 34, 36, 37, 39):
        return 1024
    return 256


def report(data):
    results = {"positions_per_head": data["count_per_head"], "chunks": {}}
    for n in (16384, 24576, 32768):
        rows = [data["scores"][f"{l}-{n}"] for l in range(48)]
        info = results["chunks"][str(n)] = {
            "sampled_peak_min": min(r["peak_min"] for r in rows),
            "sampled_peak_max": max(r["peak_max"] for r in rows),
            "max_mass_log2": max(r["mass_max_log2"] for r in rows),
            "largest_per_layer_saturation": max(r["v_saturated"] for r in rows),
            "max_mass_layer": max(range(48), key=lambda i: rows[i]["mass_max_log2"]),
            "window": {},
        }
        for window in (32, 128, 512, n):
            tails = (0, 256, 1024, 2048, "T150") if window in (32, 128) else (256,)
            for tail in tails:
                valid = [
                    (l, target(l, n) if tail == "T150" else tail)
                    for l in range(48)
                    if tail != "T150" or target(l, n)
                ]
                values = {l: rows[l]["per_window"][f"{window}-{t}"] for l, t in valid}
                den = sum(rows[l]["den"] for l, t in valid)
                info["window"][f"{window}-{tail}"] = {
                    "mixed": len(values),
                    "l2": math.sqrt(sum(v["error2"] for v in values.values()) / den),
                    "max": max(v["l2"] for v in values.values()),
                    "exceed": [l for l, v in values.items() if v["l2"] >= 0.01],
                    "l2_by_layer": {l: v["l2"] for l, v in values.items()},
                }
    return results


if __name__ == "__main__":
    print(json.dumps(report(json.load(open(sys.argv[1]))), indent=2))


def width(tail, layer, keys):
    """A skipped layer remains on the unchanged 124/123 implementation."""
    if keys == 8192 and tail == 256 and 0 <= layer < 48:
        return tail
    if keys not in (16384, 24576, 32768) or not 0 <= layer < 48:
        raise ValueError((keys, layer))
    if tail == 0:
        return target(layer, keys)
    if tail in (-1, -2):
        # From independent activation replays. Never use per-question scores
        # or test-set prompt hashes to choose a fallback.
        if layer in (0, 45):
            return 0
        if tail == -2 and layer in (4, 14, 15, 22, 34, 42, 44, 46):
            return 1024
        return 256
    if 128 <= tail <= 2048 and not tail % 128:
        return tail
    raise ValueError("Use -2 (wide BW), -1 (BW), 0 (T150), or a multiple of 128 to 2048")
