"""Simulations for 'The Economics of Us'. All parameters are illustrative.
Run: python3 sim.py  -> prints results + writes results.json
"""
import json, math
import numpy as np

out = {}

# ---------- S1: ask threshold under prospect-theory preferences ----------
# Outcomes relative to a hopeful reference point r=50.
# Ask & loved: +50 | Ask & not loved: -50 | Don't ask & loved: +10 | Don't ask & not loved: -20
def v(x, lam, a=0.88, b=0.88):
    return x**a if x >= 0 else -lam * (-x)**b

def pstar(lam, F=0.0, delta=0.0):
    # F = per-period future gain from learning bad news early (can act on it),
    # capitalized with discount factor delta: delta/(1-delta)*F added to "ask & not loved"
    A, B, C, D = v(50, lam), v(-50, lam), v(10, lam), v(-20, lam)
    B = B + (delta / (1 - delta)) * F if delta > 0 else B
    if B >= D:  # learning bad news beats staying in the dark: always ask
        return 0.0
    return (D - B) / ((A - C) + (D - B))

out["S1_threshold_by_lambda"] = {str(l): round(pstar(l), 3) for l in [1.0, 1.5, 2.25, 3.0, 4.0]}
out["S1_threshold_by_delta"] = {str(d): round(pstar(2.25, F=1.0, delta=d), 3) for d in [0.0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95]}

# ---------- S2: Bayesian value of repeated reassurance ----------
# Prior P(L)=0.6. Loving partner reassures w.p. 0.95.
# Non-loving partner reassures w.p. q_n that rises with ask number k (reassurance becomes expected/cheap):
# q_n(k) = 0.95 - (0.95-0.30)*exp(-gamma*(k-1))
def post(prior, qL, qN):
    return qL * prior / (qL * prior + qN * (1 - prior))

def entropy(p):
    return 0 if p in (0, 1) else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))

rows = []
for gamma in [0.0, 0.35]:
    for k in range(1, 9):
        qN = 0.95 - (0.95 - 0.30) * math.exp(-gamma * (k - 1))
        # one-shot informativeness from the 60% prior: posterior after "yes"
        pp = post(0.6, 0.95, qN)
        # expected info gain (bits) of asking from the 60% prior
        pr_yes = 0.95 * 0.6 + qN * 0.4
        pn = (0.05 * 0.6) / (1 - pr_yes) if pr_yes < 1 else 0
        ig = entropy(0.6) - (pr_yes * entropy(pp) + (1 - pr_yes) * entropy(pn))
        rows.append({"gamma": gamma, "ask": k, "qN": round(qN, 3), "posterior": round(pp, 3), "bits": round(ig, 3)})
out["S2_reassurance"] = rows

# ---------- S3: agent-based dynamic model ----------
# Monthly periods, 4 weeks each -> weekly steps. Couple state:
#  P = stock of unresolved problems (arrive Poisson 0.5/wk)
#  F = receiver fatigue (each talk adds 1, decays 30%/wk); tolerance tau
#  U = initiator uncertainty (grows 0.15/wk, a productive talk cuts it)
# Each talk resolves each problem w.p. r0 * max(0, 1 - F/tau_cap) (fatigued partners engage less)
# and cuts U by 60% * credibility, credibility = exp(-0.15 * talks in last 4 wks beyond 2).
# Satisfaction (each partner, weekly): S = 10 - 0.8 P - wU*U - wF*F (receiver) / - 0.5*cost of talk
rng = np.random.default_rng(42)

def run(c_month, weeks=104, n=400, tau=3.0, wU_init=1.2, wF_recv=1.0, comfort=0.0, policy="fixed", thresh=None):
    Si, Sr = np.zeros(n), np.zeros(n)
    end_P, end_F, end_U = 0, 0, 0
    for j in range(n):
        P, F, U = 0.0, 0.0, 0.5
        hist = []
        si = sr = 0.0
        for t in range(weeks):
            P += rng.poisson(0.5)
            P -= rng.binomial(int(P), 0.05) if P >= 1 else 0  # some problems fade
            U += 0.15
            if policy == "fixed":
                talks = rng.poisson(c_month / 4.0)
            else:  # anxious threshold policy: ask whenever U > thresh (up to 3/wk)
                talks = 0
                while U > thresh and talks < 3:
                    talks += 1
                    U *= 0.75  # weaker relief, computed below too
            for _ in range(talks if policy == "fixed" else talks):
                engage = max(0.0, 1 - F / (tau * 2))
                resolved = rng.binomial(int(P), 0.35 * engage) if P >= 1 else 0
                P -= resolved
                recent = sum(hist[-4:]) + talks
                cred = math.exp(-0.15 * max(0, recent - 2))
                if policy == "fixed":
                    U *= (1 - 0.6 * cred * engage)
                F += 1.0
            F *= 0.7
            hist.append(talks)
            fatigue_pain = max(0.0, F - tau) ** 1.5
            si += 10 - 0.8 * P - wU_init * U + (comfort - 0.2) * talks
            sr += 10 - 0.8 * P - wF_recv * fatigue_pain - 0.4 * talks
        Si[j], Sr[j] = si / weeks, sr / weeks
        end_P += P; end_F += F; end_U += U
    return dict(init=float(Si.mean()), recv=float(Sr.mean()), joint=float((Si + Sr).mean() / 2),
                P=end_P / n, F=end_F / n, U=end_U / n)

grid = list(range(0, 21, 1))
curve = []
for c in grid:
    r = run(c)
    curve.append({"c": c, **{k: round(v_, 3) for k, v_ in r.items()}})
out["S3_curve"] = curve
best_joint = max(curve, key=lambda r: r["joint"])
best_init = max(curve, key=lambda r: r["init"])
best_recv = max(curve, key=lambda r: r["recv"])
out["S3_optima"] = {"joint": best_joint["c"], "initiator": best_init["c"], "receiver": best_recv["c"]}
# anxious initiator: values uncertainty more + gets comfort from each talk
acurve = []
for c in grid:
    r = run(c, wU_init=2.0, comfort=0.9)
    acurve.append({"c": c, **{k: round(v_, 3) for k, v_ in r.items()}})
out["S3b_anxious_curve"] = acurve
out["S3b_optima"] = {"joint": max(acurve, key=lambda r: r["joint"])["c"], "initiator": max(acurve, key=lambda r: r["init"])["c"], "receiver": max(acurve, key=lambda r: r["recv"])["c"]}

# ---------- S4: traps (heterogeneous couples) ----------
traps = {}
for name, c, tau in [("avoidant pair (1/mo)", 1, 3.0), ("matched (joint optimum)", best_joint["c"], 3.0),
                     ("anxious asker, low-tolerance partner", 10, 1.5), ("anxious asker, high-tolerance partner", 10, 5.0)]:
    r = run(c, tau=tau)
    traps[name] = {k: round(v_, 2) for k, v_ in r.items()}
out["S4_traps"] = traps

json.dump(out, open("/home/claude/sims/results.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "S3_curve"}, indent=1))
for r in curve: print(r)
print('anxious')
for r in acurve: print(r)

# ---------- S5: horizon / present bias ----------
hz = {}
for wk in [4, 8, 26, 104]:
    res = [(c, run(c, weeks=wk, n=600, wU_init=2.0, comfort=0.9)) for c in range(0, 21)]
    hz[wk] = {"initiator_opt": max(res, key=lambda x: x[1]["init"])[0],
              "joint_opt": max(res, key=lambda x: x[1]["joint"])[0]}
out["S5_horizon"] = hz
json.dump(out, open("/home/claude/sims/results.json", "w"), indent=1)
print("S5", hz)
