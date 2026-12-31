"""usage: compare_vf.py V1,V2 F1,F2   (outputs with and without the vendor libraries)"""
import sys, math, collections
def load(fs):
    d = collections.defaultdict(list); bad = set()
    for f in fs.split(','):
        sec = ''
        for l in open(f):
            if l.startswith('# weak') or l.startswith('# random'): sec = l.split()[1]
            p = l.rstrip().split(',')
            if p[0] == 'T': d[sec, p[1], p[2], p[3]].append(float(p[4]))
            if p[0] == 'X': bad.add((sec, *p[1:]))
    return d, bad
(v, bv), (n, bn) = load(sys.argv[1]), load(sys.argv[2])
gm = lambda x: math.exp(sum(map(math.log, x)) / len(x))
print('failed with vendor:', sorted(bv)); print('failed without:', sorted(bn))
R = {k: min(n[k]) / min(v[k]) for k in v if k in n}
for name, d in (('with', v), ('without', n)):
    sp = [max(x) / min(x) for x in d.values() if len(x) > 1]
    if sp: print('pass-to-pass spread', name, 'median %.3f  90%% %.3f' % (sorted(sp)[len(sp)//2], sorted(sp)[len(sp)*9//10]))
for sec in ('random', 'weak'):
    ops = collections.defaultdict(list)
    for k, r in R.items():
        if k[0] == sec: ops[k[1]].append(r)
    if not ops: continue
    print('==', sec, 'time without / time with; op shapes geomean >1.1x >1.5x worst')
    for o, r in sorted(ops.items(), key=lambda t: -gm(t[1])): print(f'{o:7}{len(r):4} {gm(r):6.3f} {sum(x>1.1 for x in r):3} {sum(x>1.5 for x in r):3} {max(r):6.2f}')
    a = [x for r in ops.values() for x in r]
    print(f'all, ops weighted equally {gm([gm(r) for r in ops.values()]):.3f}; shapes {len(a)}, >1.1x {100*sum(x>1.1 for x in a)/len(a):.0f}%, >1.5x {100*sum(x>1.5 for x in a)/len(a):.0f}%, <0.9x {100*sum(x<.9 for x in a)/len(a):.0f}%')
print('== weak spots and the 15 worst random shapes')
for k, r in [x for x in R.items() if x[0][0] == 'weak'] + sorted((x for x in R.items() if x[0][0] == 'random'), key=lambda t: -t[1])[:15]:
    print(f'{r:6.2f}x', *k, f'{min(v[k]):.4f} -> {min(n[k]):.4f} ms')
