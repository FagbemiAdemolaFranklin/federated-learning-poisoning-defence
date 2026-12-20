import json, re, sys
nb = json.load(open("notebooks/03_robust_defences.ipynb"))

def stream(c):
    return "".join("".join(o["text"]) for o in c.get("outputs", []) if o.get("output_type") == "stream")

fl_rounds, central, partB, partC, extra, noniid = [], [], [], [], [], []
re_round = re.compile(r"round\s+(\d+)\s+\|\s+test loss ([\d.]+)\s+\|\s+test acc ([\d.]+)%")
re_cent  = re.compile(r"epoch\s+(\d+)\s+\|\s+test loss ([\d.]+)\s+\|\s+test acc ([\d.]+)%")
re_B     = re.compile(r"\[\s*\d+/\d+\]\s+(none|label shift|sign flip \(-[15]\))\s+k=(\d)\s+seed=(\d)\s+->\s+acc\s+([\d.]+)%")
re_C     = re.compile(r"\[\s*\d+/\d+\]\s+(FedAvg \(no defence\)|trimmed mean \(b=3\)|median|norm clipping|Krum \(f=3\))\s+(none|label shift|sign flip \(-[15]\))\s+k=(\d)\s+seed=(\d)\s+->\s+acc\s+([\d.]+)%")

for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    t = stream(c)
    if "fl_model, fl_history = run_federated" in src:
        fl_rounds = [(int(a), float(b), float(d)) for a, b, d in re_round.findall(t)]
    elif "central_model, central_history" in src and "def run_centralized" in src:
        central = [(int(a), float(b), float(d)) for a, b, d in re_cent.findall(t)]
    elif "runs.append((\"none\"" in src or "total runs:" in src:
        partB = [(a, int(k), int(s), float(v)) for a, k, s, v in re_B.findall(t)]
    elif "all_jobs = make_jobs" in src:
        partC = [(d, a, int(k), int(s), float(v)) for d, a, k, s, v in re_C.findall(t)]
    elif "extra = [(d, a, k, s)" in src:
        extra = [(d, a, int(k), int(s), float(v)) for d, a, k, s, v in re_C.findall(t)]
    elif "run_experiment_noniid(attack, k, seed" in src and "ni_todo" in src:
        noniid = [(d, a, int(k), int(s), float(v)) for d, a, k, s, v in re_C.findall(t)]

print("A rounds", len(fl_rounds), "| central", len(central), "| B", len(partB), "| C", len(partC), "| extra", len(extra), "| noniid", len(noniid))
json.dump(dict(fl=fl_rounds, central=central, partB=partB, partC=partC, extra=extra, noniid=noniid),
          open("results/parsed.json", "w"))
