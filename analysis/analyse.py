import json, numpy as np, pandas as pd
d = json.load(open("results/parsed.json"))

FED = "FedAvg (no defence)"
rows = []
for a, k, s, v in d["partB"]:
    rows.append((FED, a, k, s, v))
for r in d["partC"]:
    rows.append(tuple(r))
for r in d["extra"]:
    rows.append(tuple(r))
df = pd.DataFrame(rows, columns=["defence", "attack", "k", "seed", "acc"])
# FedAvg from Part B and Part C duplicates? Part C log only has FedAvg k=6 (seed 0)
dup = df.duplicated(["defence", "attack", "k", "seed"], keep=False)
assert not dup.any(), df[dup]
df.to_csv("results/defence_results_rebuilt.csv", index=False)

ni = pd.DataFrame(d["noniid"], columns=["defence", "attack", "k", "seed", "acc"])
ni.to_csv("results/noniid_results_rebuilt.csv", index=False)
print("rows:", len(df), "| noniid:", len(ni))

DEF = [FED, "trimmed mean (b=3)", "median", "norm clipping", "Krum (f=3)"]
ATT = ["label shift", "sign flip (-1)", "sign flip (-5)"]
KS = [0, 1, 2, 3, 4, 5, 6]

def vals(name, attack, k):
    attack = "none" if k == 0 else attack
    s = df[(df.defence == name) & (df.attack == attack) & (df.k == k)]
    return s.acc.values

base = vals(FED, "none", 0)
baseline = base.mean()
print("honest FedAvg seeds:", base, "baseline mean %.3f" % baseline)

def tol(name, attack, margin):
    best = 0
    for k in KS[1:]:
        v = vals(name, attack, k)
        if len(v) == 0 or v.mean() < baseline - margin:
            break
        best = k
    return best

print("\nTOLERANCE strict (2) / usable (5)")
for n in DEF:
    print(f"{n:22s}", [tol(n, a, 2.0) for a in ATT], [tol(n, a, 5.0) for a in ATT])

print("\nMEANS (n seeds in brackets)")
for a in ATT:
    print("==", a)
    for k in KS:
        print(k, "  ".join(f"{vals(n, a, k).mean():6.2f}({len(vals(n, a, k))})" if len(vals(n, a, k)) else "   n/a   " for n in DEF))

print("\nno-attack accuracy")
for n in DEF:
    v = vals(n, "none", 0)
    print(f"{n:22s} {v.mean():.2f}  diff {v.mean() - baseline:+.2f}  n={len(v)}")

print("\nspread across seeds where >1 seed (min, max)")
for n in DEF:
    for a in ATT:
        for k in KS[1:]:
            v = vals(n, a, k)
            if len(v) > 1:
                print(f"{n:22s} {a:15s} k={k} {v.min():.2f}-{v.max():.2f}  mean {v.mean():.2f}")

print("\nPART B (FedAvg, 3 seeds) honest per seed", base)
for a in ATT:
    print(a, [f"{vals(FED, a, k).mean():.1f} ({vals(FED, a, k).min():.1f}-{vals(FED, a, k).max():.1f})" if len(vals(FED, a, k)) > 1 else f"{vals(FED, a, k)[0]:.1f}" for k in KS[1:]])

print("\nNON-IID (seed 0)")
def nv(name, attack, k):
    attack = "none" if k == 0 else attack
    s = ni[(ni.defence == name) & (ni.attack == attack) & (ni.k == k)]
    return s.acc.values[0]
for a in ["label shift", "sign flip (-1)"]:
    print("==", a)
    for k in [0, 1, 2, 3, 4]:
        print(k, "  ".join(f"{nv(n, a, k):6.2f}" for n in DEF))

print("\nPART A last rounds:", d["fl"][-3:], "| central:", d["central"][-3:])
