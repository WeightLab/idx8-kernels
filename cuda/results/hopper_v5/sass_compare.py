"""SASS warp-stall comparison of fused_matvec4 (fused4_sass_run3.csv) and fused_matvec5 (fused5_sass.csv), first launch (lm_head) of ncu_v4.ncu-rep / ncu_v5.ncu-rep of this session,
exported with: ncu --import X.ncu-rep --page source --kernel-name regex:fused --launch-skip 0 --launch-count 1 --print-source sass --csv (ncu 2025.3.1). Run: python3 -I sass_compare.py (in this folder)."""
import csv,collections,sys
def load(n):
    rows=list(csv.reader(open(n))); hdr=rows[1]; idx={h:i for i,h in enumerate(hdr)}
    seen=set();u=[]
    isn=lambda x:x.replace(".","",1).isdigit()
    for r in rows[2:]:
        if len(r)<40 or not isn(r[idx["Warp Stall Sampling (All Samples)"]]) or r[0] in seen: continue
        seen.add(r[0]);u.append(r)
    return u,idx
S="Warp Stall Sampling (All Samples)"
for v,W in((4,256512),(5,None)):
    u,idx=load(f"fused{v}_sass{'_run3' if v==4 else ''}.csv"); f=lambda r,c: float(r[idx[c]]) if r[idx[c]].replace(".","",1).isdigit() else 0.0
    tot=sum(f(r,S) for r in u); ex=sum(f(r,"Instructions Executed") for r in u)
    print("== v",v,len(u),"instr",int(tot),"samples; executed",int(ex))
    print(" stalls:", ", ".join(f"{c[6:]} {sum(f(r,c) for r in u)/tot*100:.1f}%" for c in idx if c.startswith("stall_") and sum(f(r,c) for r in u)/tot>0.01 and 'not_issued' not in c))
    # opcode histogram of executed
    h=collections.Counter(); hs=collections.Counter()
    for r in u:
        op=r[1].split()[0] if not r[1].strip().startswith('@') else r[1].split()[1]
        op=op.split('.')[0]; h[op]+=f(r,"Instructions Executed"); hs[op]+=f(r,S)
    print(" top ops (exec share, sample share):", [(o,round(c/ex*100,1),round(hs[o]/tot*100,1)) for o,c in h.most_common(14)])
    # top sample instructions
    for r in sorted(u,key=lambda r:-f(r,S))[:8]:
        print(f"   {f(r,S)/tot*100:5.1f}%  exec {f(r,'Instructions Executed'):>10.0f}  {r[1][:70]}")
