import math, numpy as np, json
rng=np.random.default_rng(11)
def run(c, rs, weeks=104, n=400, tau=3.0):
    """rs = share of talks that are reassurance-seeking (no problem-solving, +comfort, extra fatigue)."""
    S=[]
    for j in range(n):
        P,F,U=0.0,0.0,0.5; hist=[]; tot=0
        for t in range(weeks):
            P+=rng.poisson(0.5); P-=rng.binomial(int(P),0.05) if P>=1 else 0; U+=0.15
            talks=rng.poisson(c/4); comfort=0
            for _ in range(talks):
                reass = rng.random()<rs
                engage=max(0,1-F/(tau*2))
                cred=math.exp(-0.15*max(0,sum(hist[-4:])+talks-2))
                if not reass and P>=1: P-=rng.binomial(int(P),0.35*engage)
                U*=(1-(0.6 if not reass else 0.4)*cred*engage)
                comfort+= 0.9 if reass else 0.3
                F+= 1.5 if reass else 1.0
            F*=0.7; hist.append(talks)
            si=10-0.8*P-1.2*U+comfort-0.2*talks
            sr=10-0.8*P-max(0,F-tau)**1.5-0.4*talks
            tot+=(si+sr)/2
        S.append(tot/weeks)
    return float(np.mean(S))
out={}
for rs in [0,0.25,0.5,0.75]:
    out[rs]={c:round(run(c,rs),2) for c in [2,4,6,8]}
    print(rs,out[rs], 'best', max(out[rs],key=out[rs].get))
json.dump({str(k):v for k,v in out.items()},open('types.json','w'))
