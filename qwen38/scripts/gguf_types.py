# Print the per-tensor type histogram of a GGUF shard, grouped by tensor family.
#
#   python gguf_types.py <file.gguf> [--list FAMILY]
#
# The abliterated GSQ-RCO builds are byte-level transplants: the 144
# "write-to-residual-stream" tensors are replaced, 95 of them change their
# quantization type to Q8_0, and the 48 routed-expert tensors keep the
# upstream type (Q2_0 / IQ4_NL) but carry different values.
import sys, struct, collections

TYPES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',
         10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',
         16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',
         22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',
         29:'IQ1_M',30:'BF16',34:'TQ1_0',35:'TQ2_0',39:'MXFP4',40:'NVFP4',
         41:'Q1_0',42:'Q2_0'}

def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')

def read_val(f, t):
    F = {0:('B',1),1:('b',1),2:('H',2),3:('h',2),4:('I',4),5:('i',4),6:('f',4),
         7:('?',1),10:('Q',8),11:('q',8),12:('d',8)}
    if t == 8:
        return read_str(f)
    if t == 9:
        et = struct.unpack('<I', f.read(4))[0]
        n = struct.unpack('<Q', f.read(8))[0]
        if et == 8:
            return [read_str(f) for _ in range(n)]
        fmt, sz = F[et]
        return [struct.unpack('<'+fmt, f.read(sz))[0] for _ in range(n)]
    fmt, sz = F[t]
    return struct.unpack('<'+fmt, f.read(sz))[0]

path = sys.argv[1]
want = None
if '--list' in sys.argv:
    want = sys.argv[sys.argv.index('--list')+1]

f = open(path, 'rb')
assert f.read(4) == b'GGUF'
f.read(4)
n_tensors = struct.unpack('<Q', f.read(8))[0]
n_kv = struct.unpack('<Q', f.read(8))[0]
for _ in range(n_kv):
    k = read_str(f); t = struct.unpack('<I', f.read(4))[0]; read_val(f, t)

tensors = []
for _ in range(n_tensors):
    name = read_str(f)
    nd = struct.unpack('<I', f.read(4))[0]
    dims = struct.unpack('<' + 'Q'*nd, f.read(8*nd))
    ttype = struct.unpack('<I', f.read(4))[0]
    off = struct.unpack('<Q', f.read(8))[0]
    tensors.append((name, dims, ttype, off))

def family(name):
    for k in ('ssm_out', 'attn_output', 'ffn_down_shexp', 'ffn_down_exps',
              'ffn_gate_exps', 'ffn_up_exps', 'ffn_down_shexp_b', 'token_embd',
              'output', 'attn_q', 'attn_k', 'attn_v', 'attn_qkv', 'inp_embd'):
        if k in name:
            return k
    return name.split('.')[0] if '.' not in name else name.rsplit('.',1)[0]

if want:
    for n, d, t, o in tensors:
        if want in n:
            print("%-60s %-10s %s" % (n, TYPES.get(t, t), list(d)))
    sys.exit()

hist = collections.Counter()
famhist = collections.defaultdict(collections.Counter)
for n, d, t, o in tensors:
    tn = TYPES.get(t, str(t))
    hist[tn] += 1
    famhist[family(n)][tn] += 1

print("file :", path)
print("tensors:", n_tensors)
print("--- full-file type histogram ---")
for k, v in hist.most_common():
    print("  %-10s %5d" % (k, v))

print("--- families of interest ---")
for fam in ('ssm_out', 'attn_output', 'ffn_down_shexp', 'ffn_down_exps',
            'token_embd', 'output', 'per_layer_token_embd'):
    c = famhist.get(fam)
    if not c:
        continue
    parts = " ".join("%s x%d" % (k, v) for k, v in c.most_common())
    print("  %-22s %s" % (fam, parts))
