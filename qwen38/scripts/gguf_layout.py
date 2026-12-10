import sys, struct, os

F = {
 0:('B',1),1:('b',1),2:('H',2),3:('h',2),4:('I',4),5:('i',4),6:('f',4),
 7:('?',1),10:('Q',8),11:('q',8),12:('d',8),
}

def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')

def read_val(f, t):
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

def parse(path):
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF', 'not gguf'
    ver = struct.unpack('<I', f.read(4))[0]
    n_tensors = struct.unpack('<Q', f.read(8))[0]
    n_kv = struct.unpack('<Q', f.read(8))[0]
    kv = {}
    for _ in range(n_kv):
        k = read_str(f)
        t = struct.unpack('<I', f.read(4))[0]
        kv[k] = read_val(f, t)
    tensors = []
    for _ in range(n_tensors):
        name = read_str(f)
        nd = struct.unpack('<I', f.read(4))[0]
        dims = list(struct.unpack('<' + 'Q'*nd, f.read(8*nd)))
        ttype = struct.unpack('<I', f.read(4))[0]
        offs = struct.unpack('<Q', f.read(8))[0]
        tensors.append((name, dims, ttype, offs))
    f.close()
    return kv, tensors

# ggml type sizes (block size, type size)
TS = {0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,24),7:(32,24),8:(32,34),9:(32,36),
      10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),15:(256,292),
      16:(256,66),17:(256,74),18:(256,98),19:(256,50),20:(256,110),21:(256,82),
      22:(256,136),23:(256,170),24:(1,1),25:(1,2),26:(1,4),27:(1,8),28:(1,8),
      29:(256,54),30:(256,56),34:(256,86),35:(1,2)}

def nbytes(dims, ttype):
    bs, ts = TS.get(ttype, (1,4))
    n = 1
    for d in dims: n *= d
    return n // bs * ts

def is_expert(name):
    return ('ffn_gate_up_exps' in name or 'ffn_gate_exps' in name or
            'ffn_up_exps' in name or 'ffn_down_exps' in name)

def layer_of(name):
    if name.startswith('blk.'):
        rest = name[4:]
        return int(rest.split('.')[0])
    return -1

def main(paths):
    grand_exp = 0
    grand_all = 0
    for p in paths:
        kv, tensors = parse(p)
        size = os.path.getsize(p)
        align = kv.get('general.alignment', 32)
        data_off = kv.get('general.data_offset')
        items = []
        for name, dims, ttype, offs in tensors:
            nb = nbytes(dims, ttype)
            items.append((offs, nb, name, layer_of(name), is_expert(name)))
        items.sort()
        exp = [it for it in items if it[4]]
        dense = [it for it in items if not it[4]]
        exp_bytes = sum(it[1] for it in exp)
        all_bytes = sum(it[1] for it in items)
        grand_exp += exp_bytes; grand_all += all_bytes
        # mapped span if only non-expert tensors are served from the mapping
        if dense:
            lo = min(it[0] for it in dense)
            hi = max(it[0]+it[1] for it in dense)
        else:
            lo = hi = 0
        span = hi - lo
        # how much of the span is expert bytes (holes that stay mapped)
        holes = 0
        for it in exp:
            a, b = it[0], it[0]+it[1]
            ia, ib = max(a, lo), min(b, hi)
            if ib > ia: holes += ib-ia
        print('='*78)
        print(os.path.basename(p))
        print('  file size            : %.2f MiB' % (size/1048576))
        print('  tensors              : %d  (expert %d)' % (len(items), len(exp)))
        print('  all tensor bytes     : %.2f MiB' % (all_bytes/1048576))
        print('  expert bytes         : %.2f MiB' % (exp_bytes/1048576))
        print('  dense bytes          : %.2f MiB' % ((all_bytes-exp_bytes)/1048576))
        print('  dense span [lo,hi)   : %.2f MiB  (off %.2f .. %.2f MiB)' % (span/1048576, lo/1048576, hi/1048576))
        print('  expert bytes INSIDE  : %.2f MiB  <-- stays mapped even when copied to pinned' % (holes/1048576))
        print('  expert layers        : %s' % sorted(set(it[3] for it in exp))[:8])
        # show the first few gaps
        print('  layout (first 12):')
        for it in items[:12]:
            print('     %10.2f MiB  %8.2f MiB  L%-3d %-8s %s' % (it[0]/1048576, it[1]/1048576, it[3], 'EXPERT' if it[4] else 'dense', it[2]))
    print('='*78)
    print('TOTAL expert %.2f MiB | total tensor %.2f MiB' % (grand_exp/1048576, grand_all/1048576))

if __name__ == '__main__':
    main(sys.argv[1:])
