"""
P12: smältningens räkning i kärnan (`tarm_karna._smalt`, 0446) mot
`Agent._digest` på slumpade måltider, bitvis: assimilerad massa, energi och
kväve, och världsanropen (exkrementets massa och strukturandel, kväveresten).
Ytterfallen är med: tom måltid, energi över och under vad massan kan bära,
kadaver (ej jäsbart), fullt vapen, och måltider så små att exkrementet
faller under tröskeln.

    REPO=<träd> smaltkoll.py ANTAL [FRÖ]
"""
import os, struct, sys, types
R = os.environ.get("REPO", "/home/joc/code/nep-process"); sys.path.insert(0, R); os.chdir(R)
n = int(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
import numpy as np, agent as AG, population as P, tarm_karna as tk
rng = np.random.default_rng(seed)
C = P._efter_konstanter()
b = lambda v: struct.pack("<d", float(v))
stat = {"fel": 0, "tom": 0, "exkrement": 0, "rest_utan_exkrement": 0, "rest_efter": 0, "kadaver": 0}
for i in range(n):
    u = rng.random(8)
    m = [0.0, 1e-15, 10.0 ** rng.uniform(-15, -14.5), 10.0 ** rng.uniform(-14.5, -9), 10.0 ** rng.uniform(-6, 1)][int(u[0] * 12.5) if u[0] < 0.4 else 4]
    e_lab = 9.302e6 * (0.5 + u[1])
    andel = [0.0, 1.0, 1.3, -0.2, u[2]][int(u[3] * 5) if u[3] < 0.3 else 4]
    energi = m * e_lab * andel
    eff = [0.0, 1.0, 1.4, u[4]][int(u[5] * 4) if u[5] < 0.3 else 3]
    tau = [0.0, -1.0, 10.0 ** rng.uniform(0, 2.5)][int(u[6] * 3) if u[6] < 0.15 else 2]
    pred = [0.0, 1.0, 1.2, u[7]][int(rng.random() * 4)]
    jasbar = bool(rng.random() < 0.6)
    anrop = []
    varld = types.SimpleNamespace(excrete_at=lambda x, y, kg, s: anrop.append(("exk", kg, s)))
    jag = types.SimpleNamespace(AP=types.SimpleNamespace(E_labile_J_per_kg=e_lab),
                                pheno=types.SimpleNamespace(predation=pred), x=0.0, y=0.0,
                                out_nutrient_kg_pending=lambda w, kg: anrop.append(("rest", kg)) if kg != 0.0 else None)
    ref = AG.Agent._digest(jag, varld, m, energi, eff, tau, fermentable=jasbar)
    a, E, N, exk, s_ut, rest = tk._smalt(m, energi, eff, tau, jasbar, e_lab, pred, C)
    mina = []
    if exk > 0.0: mina.append(("exk", exk, s_ut))
    if rest != 0.0: mina.append(("rest", rest))
    lika = (b(a), b(E), b(N)) == tuple(b(v) for v in ref) and \
        [tuple(x[:1]) + tuple(b(v) for v in x[1:]) for x in mina] == \
        [tuple(x[:1]) + tuple(b(v) for v in x[1:]) for x in anrop]
    stat["fel"] += not lika
    if not lika and stat["fel"] <= 5:
        print("FEL", (m, energi, eff, tau, jasbar, pred), ref, (a, E, N), anrop, mina)
    stat["tom"] += m <= 1e-15
    stat["kadaver"] += not jasbar
    stat["exkrement"] += exk > 0.0
    stat["rest_utan_exkrement"] += exk == 0.0 and rest != 0.0
    stat["rest_efter"] += exk > 0.0 and rest != 0.0
print(f"{n} måltider frö {seed}: " + ", ".join(f"{k} {v}" for k, v in stat.items()))
