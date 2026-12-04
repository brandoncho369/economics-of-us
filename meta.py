"""Meta-conversation simulation for 'The Economics of Us', Section 8.
Compares TYPES of relationship talk at a fixed frequency (4/month), plus a one-off
'process' talk that sets ground rules, plus soft vs harsh openings.
Same engine as sim.py (problems P, fatigue F, uncertainty U). Parameters illustrative.
Run: python3 meta.py
"""
import math, json
import numpy as np

# type: (resolve_mult, ucut, fatigue, comfort, cred_counts, growth_learn, backfire_p)
TYPES = {
    "state":      (0.0, 0.40, 1.5, 0.9, True,  0.00, 0.00),  # "Are we okay?"
    "repair":     (1.0, 0.60, 1.0, 0.3, False, 0.00, 0.00),  # "What happened Tuesday?"
    "preference": (0.4, 0.30, 0.7, 0.4, False, 0.03, 0.00),  # "What makes you feel loved?"
    "future":     (0.0, 0.70, 2.0, 0.5, True,  0.00, 0.30),  # "Where is this going?"
}

def run(mix, c=4, weeks=104, n=500, tau=3.0, process=False, harsh=0.0, seed=1):
    rng = np.random.default_rng(seed)
    names, probs = list(mix), np.array(list(mix.values()), float)
    probs = probs / probs.sum()
    Sj, Pend, Uend = [], [], []
    for _ in range(n):
        P, F, U, g = 0.0, 0.0, 0.5, 0.15
        t_eff, fat_mult, cred_k = tau, 1.0, 0.15
        hist, tot = [], 0.0
        if process:  # one ground-rules talk: costs fatigue now, then raises tolerance,
            F += 1.5  # softens each talk, and makes honesty safe (slower credibility decay)
            t_eff, fat_mult, cred_k = tau * 1.4, 0.8, 0.075
        for t in range(weeks):
            P += rng.poisson(0.5)
            P -= rng.binomial(int(P), 0.05) if P >= 1 else 0
            U += g
            talks = rng.poisson(c / 4)
            comfort = 0.0
            for _ in range(talks):
                kind = names[rng.choice(len(names), p=probs)]
                res, ucut, fat, com, credc, learn, back = TYPES[kind]
                hard = rng.random() < harsh  # harsh startup: half the repair, double the fatigue
                engage = max(0.0, 1 - F / (t_eff * 2))
                cred = math.exp(-cred_k * max(0, sum(hist[-4:]) + talks - 2)) if credc else 1.0
                if P >= 1 and res > 0:
                    P -= rng.binomial(int(P), min(1, 0.35 * res * engage * (0.5 if hard else 1)))
                if rng.random() < back:
                    U += 0.5  # vague or ambiguous answer raises doubt
                else:
                    U *= (1 - ucut * cred * engage)
                g = max(0.075, g * (1 - learn))  # learning each other's signals slows doubt growth
                comfort += com
                F += fat * fat_mult * (2 if hard else 1)
            F *= 0.7
            hist.append(talks)
            si = 10 - 0.8 * P - 1.2 * U + comfort - 0.2 * talks
            sr = 10 - 0.8 * P - max(0, F - t_eff) ** 1.5 - 0.4 * talks
            tot += (si + sr) / 2
        Sj.append(tot / weeks); Pend.append(P); Uend.append(U)
    return round(float(np.mean(Sj)), 2), round(float(np.mean(Pend)), 2), round(float(np.mean(Uend)), 2)

out = {}
scen = {
    "A. All 'Are we okay?'": ({"state": 1}, False, 0.0),
    "B. All 'Where is this going?'": ({"future": 1}, False, 0.0),
    "C. All specific repair": ({"repair": 1}, False, 0.0),
    "D. Balanced mix": ({"repair": .5, "preference": .25, "state": .25}, False, 0.0),
    "E. Balanced mix + ground-rules talk": ({"repair": .5, "preference": .25, "state": .25}, True, 0.0),
    "F. Balanced mix, half harsh openings": ({"repair": .5, "preference": .25, "state": .25}, False, 0.5),
}
for k, (mix, proc, harsh) in scen.items():
    out[k] = run(mix, process=proc, harsh=harsh)
    print(k, out[k])

# ground rules raise the optimal frequency?
for proc in [False, True]:
    res = [(c, run({"repair": .5, "preference": .25, "state": .25}, c=c, process=proc, n=300)[0]) for c in range(1, 13)]
    best = max(res, key=lambda x: x[1])
    out[f"opt_process_{proc}"] = best
    print("process", proc, "best", best, res)

# value of preference talks over time: doubt growth after 2 years
json.dump(out, open("/home/claude/sims/meta_results.json", "w"), indent=1, default=str)
