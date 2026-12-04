"""v2 realism upgrades for 'The Economics of Us'.
1) Heterogeneous couples: tolerance, problem rate, and doubt sensitivity drawn per couple.
2) Exit: couples can break up when the relationship stays bad (communication-driven breakups only).
3) Robustness of the question-type ranking to perturbed type parameters.
Parameters illustrative. Run: python3 sim_v2.py
"""
import math, json
import numpy as np

BASE_TYPES = {
    "state":      [0.0, 0.40, 1.5, 0.9, True,  0.00, 0.00],
    "repair":     [1.0, 0.60, 1.0, 0.3, False, 0.00, 0.00],
    "preference": [0.4, 0.30, 0.7, 0.4, False, 0.03, 0.00],
    "future":     [0.0, 0.70, 2.0, 0.5, True,  0.00, 0.30],
}
MIX = {"repair": .5, "preference": .25, "state": .25}

def run(mix, c=4, weeks=104, n=600, process=False, harsh=0.0, types=BASE_TYPES, seed=3, hetero=True, exit_on=True):
    rng = np.random.default_rng(seed)
    names = list(mix); probs = np.array(list(mix.values()), float); probs /= probs.sum()
    S, alive, weeks_alive = [], 0, []
    for _ in range(n):
        if hetero:
            tau = float(np.clip(rng.lognormal(math.log(3.0), 0.35), 1.2, 8))
            lam_p = rng.uniform(0.3, 0.7)
            wU = rng.uniform(0.8, 2.0)
        else:
            tau, lam_p, wU = 3.0, 0.5, 1.2
        P, F, U, g = 0.0, 0.0, 0.5, 0.15
        t_eff, fat_mult, cred_k = tau, 1.0, 0.15
        if process:
            F += 1.5; t_eff, fat_mult, cred_k = tau * 1.4, 0.8, 0.075
        hist, tot, recent, broke, wk = [], 0.0, [], False, 0
        for t in range(weeks):
            P += rng.poisson(lam_p)
            P -= rng.binomial(int(P), 0.05) if P >= 1 else 0
            U += g
            talks = rng.poisson(c / 4); comfort = 0.0
            for _ in range(talks):
                kind = names[rng.choice(len(names), p=probs)]
                res, ucut, fat, com, credc, learn, back = types[kind]
                hard = rng.random() < harsh
                engage = max(0.0, 1 - F / (t_eff * 2))
                cred = math.exp(-cred_k * max(0, sum(hist[-4:]) + talks - 2)) if credc else 1.0
                if P >= 1 and res > 0:
                    P -= rng.binomial(int(P), min(1, 0.35 * res * engage * (0.5 if hard else 1)))
                if rng.random() < back: U += 0.5
                else: U *= (1 - ucut * cred * engage)
                g = max(0.075, g * (1 - learn)); comfort += com
                F += fat * fat_mult * (2 if hard else 1)
            F *= 0.7; hist.append(talks)
            si = 10 - 0.8 * P - wU * U + comfort - 0.2 * talks
            sr = 10 - 0.8 * P - max(0, F - t_eff) ** 1.5 - 0.4 * talks
            sj = (si + sr) / 2
            tot += sj; wk += 1; recent.append(sj)
            # exit: if the last 8 weeks averaged below 2 (out of a 10-point ceiling), 1% weekly breakup hazard
            if exit_on and t >= 8 and np.mean(recent[-8:]) < 2 and rng.random() < 0.01:
                broke = True; break
        S.append(tot / wk); weeks_alive.append(wk)
        alive += (not broke)
    return dict(sat=round(float(np.mean(S)), 2), together=round(alive / n * 100, 1))

out = {}
print("== frequency (balanced mix of question types? no: generic talks = baseline repair-like) ==")
# frequency curve using the balanced mix, with and without ground rules
for proc in [False, True]:
    curve = []
    for c in [0, 1, 2, 3, 4, 6, 8, 10, 12, 16]:
        r = run(MIX, c=c, process=proc)
        curve.append((c, r["sat"], r["together"]))
    out[f"freq_process_{proc}"] = curve
    print("process", proc, curve)

print("== question types at 4/month ==")
scen = {
    "repair": ({"repair": 1}, False, 0.0), "rules_mix": (MIX, True, 0.0), "mix": (MIX, False, 0.0),
    "harsh": (MIX, False, 0.5), "state": ({"state": 1}, False, 0.0), "future": ({"future": 1}, False, 0.0),
}
qt = {}
for k, (m, p, h) in scen.items():
    qt[k] = run(m, process=p, harsh=h); print(k, qt[k])
out["types"] = qt

print("== robustness of ranking: perturb every type parameter by x U(0.5,1.5) ==")
rng = np.random.default_rng(99)
wins = {"repair>state": 0, "mix>state": 0, "rules>mix": 0, "state>future_or_close": 0, "soft>harsh": 0}
D = 30
for d in range(D):
    T = {}
    for k, v in BASE_TYPES.items():
        vv = list(v)
        for i in (0, 1, 2, 3, 5, 6):
            vv[i] = vv[i] * rng.uniform(0.5, 1.5)
        vv[1] = min(vv[1], 0.95); vv[6] = min(vv[6], 0.9)
        T[k] = vv
    f = lambda m, p=False, h=0.0: run(m, process=p, harsh=h, types=T, n=150, seed=d)["sat"]
    rep, st, mx, ru, fu, ha = f({"repair": 1}), f({"state": 1}), f(MIX), f(MIX, True), f({"future": 1}), f(MIX, False, 0.5)
    wins["repair>state"] += rep > st; wins["mix>state"] += mx > st; wins["rules>mix"] += ru > mx
    wins["state>future_or_close"] += st > fu - 0.5; wins["soft>harsh"] += mx > ha
out["robust_types"] = {k: f"{v}/{D}" for k, v in wins.items()}
print(out["robust_types"])
json.dump(out, open("/home/claude/sims/v2_results.json", "w"), indent=1)
