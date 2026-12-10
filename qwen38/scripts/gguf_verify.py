# Verify a local GGUF shard against the same file on Hugging Face.
#
#   python gguf_verify.py <local.gguf> <hf-repo> <path-in-repo> [--max-tensor-mb 8] [--max-samples 24]
#
# 1. parses both tensor tables (the remote one over HTTP Range, header only)
# 2. computes every tensor's byte size from (type, dims) with llama.cpp's own
#    quantization size table
# 3. compares type / size per tensor
# 4. spot-checks the actual bytes of a sample of tensors (sha256)
import sys, os, struct, io, hashlib, urllib.request, collections

sys.path.insert(0, r'C:\src\llama.cpp\gguf-py')
from gguf.constants import GGML_QUANT_SIZES   # noqa: E402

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

def parse(buf):
    f = io.BytesIO(buf)
    assert f.read(4) == b'GGUF'
    f.read(4)
    n_tensors = struct.unpack('<Q', f.read(8))[0]
    n_kv = struct.unpack('<Q', f.read(8))[0]
    kv = {}
    for _ in range(n_kv):
        k = read_str(f); t = struct.unpack('<I', f.read(4))[0]
        kv[k] = read_val(f, t)
    tensors = []
    for _ in range(n_tensors):
        name = read_str(f)
        nd = struct.unpack('<I', f.read(4))[0]
        dims = struct.unpack('<' + 'Q'*nd, f.read(8*nd))
        ttype = struct.unpack('<I', f.read(4))[0]
        off = struct.unpack('<Q', f.read(8))[0]
        tensors.append((name, list(dims), ttype, off))
    header_end = f.tell()
    align = kv.get('general.alignment', 32)
    data_start = (header_end + align - 1) // align * align
    return kv, tensors, data_start

def tsize(ttype, dims):
    ne0 = dims[0]
    rows = 1
    for d in dims[1:]:
        rows *= d
    if ttype in (0, 1, 24, 25, 26, 27, 28, 30):   # plain scalar types
        per = {0:4, 1:2, 24:1, 25:2, 26:4, 27:8, 28:8, 30:2}[ttype]
        return ne0 * per * rows
    blk, tsize_b = GGML_QUANT_SIZES[ttype]
    return ne0 // blk * tsize_b * rows

def fetch_range(url, start, length):
    req = urllib.request.Request(url, headers={'Range': 'bytes=%d-%d' % (start, start+length-1)})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()

def family(name):
    for k in ('ssm_out','attn_output','ffn_down_shexp','ffn_down_exps','ffn_gate_exps',
              'ffn_up_exps','ffn_gate_up_exps','token_embd','per_layer_token_embd','output'):
        if k in name:
            return k
    return 'other'

if __name__ == '__main__':
    local_path, repo, path = sys.argv[1], sys.argv[2], sys.argv[3]
    max_mb = 8
    max_samples = 24
    if '--max-tensor-mb' in sys.argv:
        max_mb = float(sys.argv[sys.argv.index('--max-tensor-mb')+1])
    if '--max-samples' in sys.argv:
        max_samples = int(sys.argv[sys.argv.index('--max-samples')+1])

    lf = open(local_path, 'rb')
    lkv, lt, lds = parse(lf.read(24 << 20))
    url = 'https://huggingface.co/%s/resolve/main/%s' % (repo, path)
    rhead = fetch_range(url, 0, 24 << 20)
    rkv, rt, rds = parse(rhead)

    print("local  %s" % os.path.basename(local_path))
    print("       size=%d bytes (%.2f GiB)  kv=%d tensors=%d data_start=%d" %
          (os.path.getsize(local_path), os.path.getsize(local_path)/2**30, len(lkv), len(lt), lds))
    print("remote %s" % path)
    print("       kv=%d tensors=%d data_start=%d" % (len(rkv), len(rt), rds))
    print()

    lmap = {n: (dims, ttype, off) for n, dims, ttype, off in lt}
    rmap = {n: (dims, ttype, off) for n, dims, ttype, off in rt}

    same_type = []
    diff_type = []
    for n in lmap:
        if n not in rmap:
            continue
        ld, lt_t, lo = lmap[n]
        rd, rt_t, ro = rmap[n]
        ls = tsize(lt_t, ld)
        rs = tsize(rt_t, rd)
        if lt_t != rt_t or ls != rs:
            diff_type.append((n, TYPES.get(rt_t, rt_t), rs, TYPES.get(lt_t, lt_t), ls))
        else:
            same_type.append((n, ls, lo, ro))

    print("tensors with identical type and size : %d" % len(same_type))
    print("tensors with a changed type/size      : %d" % len(diff_type))
    fam = collections.Counter(family(n) for n, _, _, _, _ in diff_type)
    print("  changed by family:")
    for k, v in fam.most_common():
        print("     %-22s %d" % (k, v))
    print("  changed type transitions:")
    tr = collections.Counter((a, b) for _, a, _, b, _ in diff_type)
    for (a, b), c in tr.most_common():
        print("     remote %-10s -> local %-10s  x%d" % (a, b, c))
    print("  bytes in the changed tensors:")
    lb = sum(l for _, _, _, _, l in diff_type)
    rb = sum(r for _, _, r, _, _ in diff_type)
    print("     remote %.2f MiB -> local %.2f MiB  (%+.2f MiB)" % (rb/2**20, lb/2**20, (lb-rb)/2**20))
    print("  bytes in the untouched tensors:")
    ls = sum(s for _, s, _, _ in same_type)
    rs = sum(tsize(rmap[n][1], rmap[n][0]) for n, _, _, _ in same_type)
    print("     remote %.2f MiB -> local %.2f MiB" % (rs/2**20, ls/2**20))
    print()

    # byte-level spot check
    lim = int(max_mb * 2**20)
    samples = [x for x in same_type if x[1] <= lim][:max_samples]
    ident = 0
    differing = 0
    for n, sz, lo, ro in samples:
        lf.seek(lds + lo)
        lb = lf.read(sz)
        rb = fetch_range(url, rds + ro, sz)
        ok = hashlib.sha256(lb).hexdigest() == hashlib.sha256(rb).hexdigest()
        ident += 1 if ok else 0
        differing += 0 if ok else 1
        print("  %-46s %-9s %9d B  %s" % (n, TYPES.get(lmap[n][1]), sz, "IDENTICAL" if ok else "DIFFERS"))
    print()
    print("spot check: %d sampled, %d identical, %d differing" % (len(samples), ident, differing))
