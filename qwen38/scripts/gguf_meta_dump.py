import sys, struct, json, os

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
f = open(path, 'rb')
assert f.read(4) == b'GGUF'
ver = struct.unpack('<I', f.read(4))[0]
n_tensors = struct.unpack('<Q', f.read(8))[0]
n_kv = struct.unpack('<Q', f.read(8))[0]
kv = {}
order = []
for _ in range(n_kv):
    k = read_str(f)
    t = struct.unpack('<I', f.read(4))[0]
    kv[k] = read_val(f, t)
    order.append(k)

print("file      :", os.path.basename(path))
print("gguf ver  :", ver, " tensors:", n_tensors, " kv:", n_kv)
print("=" * 70)

def show(k, v):
    if isinstance(v, str):
        s = v.replace('\n', '\\n')
        if len(s) > 4000:
            s = s[:4000] + '...[TRUNC %d chars]' % len(v)
        print("%-45s = %s" % (k, s))
    elif isinstance(v, list):
        if len(v) > 24:
            print("%-45s = [%d items] %s ... " % (k, len(v), v[:12]))
        else:
            print("%-45s = %s" % (k, v))
    else:
        print("%-45s = %s" % (k, v))

# print everything except the huge tokenizer arrays first
for k in order:
    if k.startswith('tokenizer.ggml.tokens') and len(kv[k]) > 60:
        print("%-45s = [%d tokens] e.g. %s" % (k, len(kv[k]), kv[k][:8]))
    else:
        show(k, kv[k])
