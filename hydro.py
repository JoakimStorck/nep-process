"""
Hydrologin: jämvikt per tick, inte transient.

Tidssteget är 0,02 månader, ungefär femton timmar. Faunan rör sig 0,74
cellbredder på den tiden; vatten i en fåra hinner korsa hela världen. Ett
explicit grannflöde håller informationshastigheten under ungefär en cell per
tick och skulle därför låta en flod behöva tio simulerade månader på att nå
havet — en fördröjning som är numerik utan biologisk motsvarighet. Hydro löser
i stället stationärt tillstånd varje tick längs `drainage.flow_order`. Fysiken
är oförändrat lokal, gradientdriven och kontinuitetsbevarande; det är
lösningsmetoden som skiljer. Se `docs/geologin-och-vattnet.md`.

**Tre lager med tre kadenser.**

`soil_water` är tätt dynamiskt men **punktvis** — ingen grannkoppling alls, så
ett svep utan minnestrafik mellan celler. Det är fältet biologin läser som
markfuktighet.

`discharge` är nätverksdynamiskt: ett svep över den topologiska ordningen där
varje cell rörs exakt en gång. Det är ingen av de fyra kadensklasser
`docs/arkiv/varldens-kadensmodell.md` beskrev, utan en femte — tät men riktad.

`lake_storage` är per bassäng, inte per cell. Nivån slås upp ur hypsometrin med
ett `searchsorted`. Det gör sjöar exakt bevarande och exakt stabila: en sjö kan
inte darra kring en tröskel om den inte har ett per-cell-tillstånd att darra i.

**Vattenbalansen är exakt av strukturella skäl.** Routing är en ren överföring,
reservoaren en ren omfördelning mellan magasin och spill. Stocken är
`soil_water` plus sjömagasinen; kanalvatten är i transit och lagras inte, vilket
följer av jämviktsantagandet. In är nederbörd, ut är avdunstning plus det som
når havet.

**Nederbörden följer temperaturen.** Varm luft bär mer fukt, ungefär en
fördubbling per tio grader, och temperaturen bär årstiden. Det ger en
regnperiod på sommaren och en torr vinter utan att någon av dem kodas som en
regel — och det kostar ingenting, eftersom nederbörden är ett tal. Den rumsliga
fördelningen — våta tropiker, torra poler — föll med latituden; kvar är det
orografiska lyftet.

**Vad som inte finns här.** Ingen regnskugga: den kräver en förhärskande
vindriktning, och den orografiska modifieraren är tills vidare bara höjdlyft.
Ingen erosion, ingen transient översvämning — båda följer av att terrängen och
nätet är statiska.
"""

from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit as _njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - beror på miljön
    HAVE_NUMBA = False

    def _njit(*a, **k):  # type: ignore[misc]
        def deco(f):
            return f

        return deco


@_njit(cache=True, fastmath=True)
def _ur_tabell(tab, j, x, n_pt):
    """Linjär uppslagning i en tabell `[jordart, punkt]` över x i [0, 1] (0539)."""
    if x < 0.0:
        x = 0.0
    elif x > 1.0:
        x = 1.0
    xi = x * n_pt
    q = int(xi)
    if q >= n_pt:
        return tab[j, n_pt]
    r = xi - q
    return tab[j, q] * (1.0 - r) + tab[j, q + 1] * r


@_njit(cache=True, fastmath=True)
def soil_pass(soil, rain_dt, oro, e_pot_dt, jord_id, taw_j, tew_j, rew_j,
              krinv_j, gw_frac, sea, lake_id, water, submerged_thr, runoff,
              acc, deficit, cover, gw, tr_pot_dt, inv_et0, b_klyv, tr_norm,
              lag, taw_y_j, lag_taw_j, rotvikt,
              rot_start, rot_planta, rot_egen, rot_andel, rot_G, rot_tr, rot_u,
              phi_yta_j, phi_lag_j, gk, rot_s, inv_dphi_j, inv_psi_j, rot_wp):
    """
    Markvattnet, punktvis. Returnerar via `runoff` och två summor i `acc`.

    Forcingen räknas **inne i** kärnan. Att bygga nederbörds- och
    avdunstningsfälten i numpy först kostade fem täta temporärer per tick och
    stod för sju av åtta millisekunder vid 262 144 celler — samma
    representationsfel som `docs/arkiv/varldens-kadensmodell.md` hittade i
    temperaturen. Nederbörd och lufttemperatur är skalärer sedan latituden
    föll; det rumsliga bärs av `oro` och `T_off`.

    **Avdunstningsbehovet ur klimatet (0278).** `e_pot_dt` är den bara
    markens avdunstning med våt yta under ticken, mm: `Kc_max · ET₀ · dygn`,
    med ET₀ ur Penman–Monteith (`klimat.et0_dygn`, `World.et0_mm_dygn`). Den
    ersätter `g(T) · et_max`, där grinden var tillväxtens temperaturgrind per
    cell och `et_max` en omräknad konstant. ET₀ bär temperaturen,
    strålningen och luftens torrhet själv. Höjdens modifierare (högst 0,2 °C
    i f6-256) faller bort ur avdunstningen.

    Ordningen är nederbörd, avdunstning, mättnadsöverskott, basflöde. Att lägga
    avdunstningen före överskottet gör att ett regn som ändå avdunstar aldrig
    blir avrinning, vilket är skillnaden mellan en torr och en våt regim vid
    samma årsnederbörd.

    acc[0] = tillförd nederbörd, acc[1] = avdunstat, acc[2] = transpirerat.
    Alla över land; havet har inget markvatten och räknas i sitt eget lager.

    **Transpirationen i markpassets takt (0511, docs/vaxternas-livscykel.md
    10.12 steg 1).** Bladen transpirerar `Kcb · ET₀ · dygn · cover · Ks`,
    med `Ks = markvatten / ((1 − p) · TAW)` högst 1 (FAO-56 ekv. 84,
    refs/allen-1998.pdf), efter avdunstningen och före perkolationen, som i
    FAO-56:s dagliga balans (ekv. 85). `tr_pot_dt` är `Kcb · ET₀ · dygn` för
    passet. Fram till 0511 drog floran sin transpiration en gång i veckan med
    veckans första ET₀ och Ks. Sedan 0515 räknas stressen per lager efter
    Feddes, och `tr_norm[lager, cell]` är den löpande summan av
    `Tr / ET₀` per lager och cell (lager 0 är ytan), i dygn: AquaCrops normerade transpiration, ur vilken
    biomassan är `WP* · Σ Tr/ET₀` (Steduto m.fl. 2012, refs/steduto-2012.pdf,
    ekv. 5). Den nollställs aldrig; floran läser skillnaden mot sitt förra
    värde och delar cellens del mellan plantorna efter blad och skugga.

    **Två lager (0512, docs/geologin-och-vattnet.md 4 "Två lager i
    rotzonen").** Rotzonen är ytan, ytskiktet Ze, och djupet under den.
    Ytans tillstånd är FAO-56:s underskott `deficit` (D, 0 till TEW): det
    avdunstningsbara vattnet är `TEW − D`, och växterna når `TAW_yta − D`
    av det, ned till vissningsgränsen. Djupet `deep` är växttillgängligt
    vatten, 0 till `TAW − TAW_yta`. Sedan 0514 är lagren under ytan en lista,
    `lag[k, cell]` med kapaciteten `lag_taw_j[jordart, k]`
    (`jordar.lagrens_taw`); med en enda är det djupet ovan. Regnet fyller
    ytan först, och det som ytan inte rymmer går till djupet. Avdunstningen tar bara ur ytan.
    Transpirationen tar ur båda lagren efter deras tillgängliga vatten (ED2.2
    ekv. 96, refs/longo-2019a.pdf), och Ks räknas över båda tillsammans,
    eftersom alla plantor ännu når båda fullt (steg 2). Perkolationen sker ur
    djupet. `soil` är summan av det växttillgängliga, `deep + max(0, TAW_yta
    − D)`, och skrivs här för läsarna (nedbrytningen, urlakningen,
    rapporten, bilden). Det som bara avdunstningen når, mellan vissningen och
    TEW i ytan, ingår inte i `soil` men i vattnets lager (`World.water_stock`).

    **Upptaget per planta och Gardners tak (0539, docs/vaxternas-livscykel.md
    10.12, beslut 12 (a)).** Transpirationen räknas per planta. Florans
    veckoutdrag har en post per planta och cell där plantan har rötter
    (sedan 0540, rötterna i sidled), sorterade efter cell; cellens poster
    är `rot_start[i]` till `rot_start[i + 1]`. Postens efterfrågan ur lager
    k är plantans egen cells Feddes-efterfrågan (`cover` och `rotvikt` i
    `rot_egen`, där bladen står) med lagrets α i cellen där posten ligger,
    gånger `rot_andel[e, k]`: plantans andel av lagret i den egna cellen
    gånger andelen av dess rötter i posten. Utan rötter i sidled är posten
    plantan, och räkningen är den från 0539. Postens tak är Gardners
    `G_jk · (Φ(Ψ_k) − Φ(Ψ_min))`, där `rot_G = 2π L_jk / ln(r_s,k / r_r)`
    räknas en gång i veckan av floran, ΔΦ slås upp i `phi_yta_j` och
    `phi_lag_j` (jordar.gardners_tabeller) ur lagrets fyllnad, och `gk`
    räknar m³/s över passet till mm över cellen. Det som överstiger taket i
    ett lager flyttas till postens lager med marginal, i proportion till
    marginalen, så att postens upptag blir `min(Σ efterfrågan, Σ tak)`.
    Omfördelningen sker inom posten, inte mellan plantans celler.
    Räcker lagrets vatten inte till plantornas summa skrivs alla ned i samma
    proportion. Upptaget summeras per planta och lager i `rot_tr`
    (`rot_planta[e]`), som `Tr / ET₀` (dygn), och floran läser plantans
    eget kol ur det. `rot_u` är kärnans mellanlager per post.

    **Stressen ur plantans Ψ (0547, beslut 13, docs/vaxternas-livscykel.md
    10.12).** Feddes α per lager är borttagen. Före svepet räknas varje
    plantas Ψ i gryningen, `Ψ_p`, som jämvikten mellan dess lager:
    `Φ(Ψ_p) = Σ G_ek Φ(Ψ_k) / Σ G_ek` över plantans poster och lager, med
    lagrens läge vid passets början, innan dygnets regn (gryningen kommer
    före dygnet). ΔΦ vägs, eftersom Φ_min tar ut sig, och Ψ_p slås upp ur
    `inv_dphi_j`/`inv_psi_j` (jordar.gardners_invers) med den egna cellens
    jordart. Plantans efterfrågan skrivs ned med `f = exp(b_klyv · Ψ_p)`
    (De Kauwe m.fl. 2015 ekv. 3, b 0,82 MPa⁻¹). Lager i en dränkt sjöcell
    räknas inte. Saknar plantan rotlängd är f = 1; den tar ändå inget,
    eftersom taket är noll. `rot_s[planta]` är mellanlagret
    (Σ G ΔΦ, Σ G, Ψ_p, f). Efterfrågan delas på lagren efter rotandelen som
    förut, och det ett torrt lager inte kan ge flyttar taket till lager
    med marginal.

    **Vattnet per post (0552).** `rot_wp[post]` summerar postens upptag i mm
    över cellen, alla lager, från utdraget till nästa. Floran läser det som
    massflödet: vattnet gånger näringens koncentration (beslut 14).

    **Jordarten per cell (P13 J1).** Hinkens tal slås upp per cell ur
    `jord_id` i tabellerna per jordart: `taw_j` (fältkapaciteten i hinken),
    `tew_j`, `rew_j` och `krinv_j = 1/(tew − rew)` (jordar.py,
    docs/geologin-och-vattnet.md 7.11). Inversen är förräknad i tabellen och
    inte räknad i kärnan: med skalära tew och rew lyfte fastmath ut den ur
    loopen och multiplicerade, och det är de bitarna banan har. Räknad i
    kärnan per cell viker LLVM ihop `x · (1/y)` till `x / y`, också med
    `reassoc` utan `arcp`, och den sista biten flyttar sig (uppmätt i
    oppen6, tick 72). En byte per cell i stället för tre tal.

    **Avdunstningen ur ytskiktet (0276).** Markavdunstningen tog ur hela
    rotzonen med `g · et_max · s / kapacitet` och tog 81 % av regnet
    (docs/geologin-och-vattnet.md 7.1a). Nu följer den FAO-56:s ytskikt
    (refs/allen-1998.pdf, ekv. 71–74 och tabell 19, s. 144): `deficit` är
    ytskiktets uttorkning i mm. Regnet väter ytan och minskar uttorkningen.
    Avdunstningen sker med full takt så länge uttorkningen är under `rew`
    (det lättavdunstade) och avtar sedan linjärt till noll vid `tew` (det
    som alls kan avdunsta ur ytskiktet), `Kr = (tew − D)/(tew − rew)`. Den sker
    bara från den bara marken, `1 − cover`, där `cover` är bladens ljusfångst
    `1 − exp(−k Λ)` som floran skriver (förra ticken). Vattnet tas ur
    rotzonens förråd `soil`, som ytskiktet är en del av.

    **Seriell sedan 0204.** Kärnan var kompilerad med `parallel=True`. Uppmätt
    vid f6-256 i jämvikt, 65 536 celler, ledig maskin: hydro_pass 0,65 ms med
    en tråd mot 6,2–7,2 ms med standardens 24 — trådstarten kostar mer än
    svepet, och trådarna höll dessutom ~6 kärnor sysselsatta i väntan. Bitarna
    berodde också på trådantalet: med `fastmath` avrundas cellerna olika i
    vektorkroppen och i den skalära svansen, och var gränserna hamnar beror på
    hur loopen delas mellan trådarna. Banan skilde sig därför i sista biten
    mellan maskiner med olika kärnantal.
    """
    n = soil.shape[0]
    L = lag.shape[0]
    n_pt = phi_lag_j.shape[1] - 1
    p_tot = 0.0
    e_tot = 0.0
    t_tot = 0.0
    dphi = np.zeros(L + 1)
    tot = np.zeros(L + 1)
    marg = np.zeros(L + 1)
    fak = np.zeros(L + 1)

    # Gryningen: plantans Ψ ur jämvikten mellan dess lager (0547).
    for pl in range(rot_s.shape[0]):
        rot_s[pl, 0] = 0.0
        rot_s[pl, 1] = 0.0
        rot_s[pl, 2] = 0.0
        rot_s[pl, 3] = 1.0
    if tr_pot_dt > 0.0:
        for i in range(n):
            p0 = rot_start[i]
            p1 = rot_start[i + 1]
            if p1 <= p0 or sea[i] or (lake_id[i] >= 0 and water[i] > submerged_thr):
                continue
            j = jord_id[i]
            tew_i = tew_j[j]
            dphi[0] = _ur_tabell(phi_yta_j, j, deficit[i] / tew_i if tew_i > 0.0 else 1.0, n_pt)
            for k in range(L):
                cap_k = lag_taw_j[j, k]
                dphi[k + 1] = _ur_tabell(phi_lag_j, j, lag[k, i] / cap_k if cap_k > 0.0 else 0.0, n_pt)
            for pj in range(p0, p1):
                pl = rot_planta[pj]
                for k in range(L + 1):
                    g = rot_G[pj, k]
                    rot_s[pl, 0] += g * dphi[k]
                    rot_s[pl, 1] += g
        n_inv = inv_dphi_j.shape[1]
        # Varje post slår upp sin plantas Ψ med den egna cellens jordart;
        # en planta med flera poster får samma tal flera gånger.
        for pj in range(rot_planta.shape[0]):
            pl = rot_planta[pj]
            sg = rot_s[pl, 1]
            if sg > 0.0:
                jj = jord_id[rot_egen[pj]]
                v = rot_s[pl, 0] / sg
                q = np.searchsorted(inv_dphi_j[jj], v)
                if q <= 0:
                    ps = inv_psi_j[jj, 0]
                elif q >= n_inv:
                    ps = inv_psi_j[jj, n_inv - 1]
                else:
                    a0 = inv_dphi_j[jj, q - 1]
                    a1 = inv_dphi_j[jj, q]
                    r = (v - a0) / (a1 - a0) if a1 > a0 else 0.0
                    ps = inv_psi_j[jj, q - 1] * (1.0 - r) + inv_psi_j[jj, q] * r
                rot_s[pl, 2] = ps
                rot_s[pl, 3] = math.exp(b_klyv * ps)
            else:
                rot_s[pl, 2] = 0.0
                rot_s[pl, 3] = 1.0

    for i in range(n):
        # En cell under vatten har ingen mark att lagra fukt i. Havet gäller
        # alltid; en sjöcell gäller när magasinets yta faktiskt står över den,
        # så att en strand blir bar mark när nivån sjunker i stället för att
        # vara permanent dränkt av sjöns största utbredning.
        #
        # Det som fanns kvar blir avrinning i stället för att försvinna, så att
        # övergången mellan de två regimerna bevarar massa.
        j = jord_id[i]
        tew_i = tew_j[j]
        if sea[i] or (lake_id[i] >= 0 and water[i] > submerged_thr):
            # Under vatten: allt i marken blir avrinning, och ytan står som
            # torr (D = TEW), så att en strand som blottas börjar utan vatten.
            w = 0.0
            for k in range(L):
                w += lag[k, i]
                lag[k, i] = 0.0
            runoff[i] = w + (tew_i - deficit[i]) + gw[i]
            deficit[i] = tew_i
            soil[i] = 0.0
            gw[i] = 0.0
            continue
        p = rain_dt * oro[i]
        p_tot += p
        rew_i = rew_j[j]
        ty_i = taw_y_j[j]

        # Regnet fyller ytan först (0512); det ytan inte rymmer går till
        # lagret under. Det som ett lager inte rymmer går vidare nedåt efter
        # transpirationen, i slutet av dygnet (FAO-56 ekv. 88).
        D = deficit[i] - p
        if D < 0.0:
            lag[0, i] -= D
            D = 0.0

        # Avdunstningens Kr och transpirationens Ks ur samma läge, dygnets
        # början efter regnet (0513; FAO-56 exempel 35–36, kolumnerna 9–10 och
        # 5, refs/allen-1998.pdf). Ingen av dem går före den andra.
        #
        # Ytskiktet (0276): avdunstningen avtar när ytan torkat förbi det
        # lättavdunstade, och tar bara ur ytan.
        if D <= rew_i:
            kr = 1.0
        elif D >= tew_i:
            kr = 0.0
        else:
            kr = (tew_i - D) * krinv_j[j]
        bar = 1.0 - cover[i]
        if bar < 0.0:
            bar = 0.0
        e = e_pot_dt * kr * bar
        if e < 0.0:
            e = 0.0

        # Bladens transpiration (0285; i markpasset sedan 0511) per lager
        # efter Feddes (0515; refs/feddes-2001.pdf ekv. 4–5, s. 2799–2800):
        # den potentiella `Kcb · ET₀ · dygn · cover` fördelas på lagren efter
        # cellens rotvikt `rotvikt[k]` (plantornas efterfrågan gånger
        # rotandel, skriven av floran en gång i veckan), och varje lager
        # skrevs ned med sin egen stressfaktor, FAO-56:s Ks på lagrets vatten,
        # `α = W / ((1 − p) · TAW_lager)` högst 1 (ekv. 84). Sedan 0539 delas
        # lagrets efterfrågan på plantorna, och var och en tar högst sitt
        # Gardnertak (se ovan). Sedan 0547 är α borta: plantans efterfrågan
        # skrivs ned med `exp(b Ψ_p)` ur gryningens Ψ, och taket flyttar det
        # ett torrt lager inte kan ge.
        y = ty_i - D
        if y < 0.0:
            y = 0.0
        ty = 0.0
        tsub = 0.0
        cv = cover[i]
        tp = tr_pot_dt * cv
        p0 = rot_start[i]
        p1 = rot_start[i + 1]
        har = tr_pot_dt > 0.0 and p1 > p0
        if har:
            # Lagrens ΔΦ för taket, ur samma läge som Kr: dygnets början
            # efter regnet. Efterfrågan tas per post ur dess egen cell och
            # skrivs ned med plantans stress ur gryningens Ψ (0547).
            dphi[0] = _ur_tabell(phi_yta_j, j, D / tew_i if tew_i > 0.0 else 1.0, n_pt)
            for k in range(L):
                cap_k = lag_taw_j[j, k]
                dphi[k + 1] = _ur_tabell(phi_lag_j, j, lag[k, i] / cap_k if cap_k > 0.0 else 0.0, n_pt)
            # Plantornas upptag: efterfrågan, taket, och det som inte fick
            # plats flyttat till lagren med marginal.
            for k in range(L + 1):
                tot[k] = 0.0
            for pj in range(p0, p1):
                over = 0.0
                mg = 0.0
                eg = rot_egen[pj]
                tpe = tr_pot_dt * cover[eg] * rot_s[rot_planta[pj], 3]
                if tpe < 0.0:
                    tpe = 0.0
                for k in range(L + 1):
                    d = tpe * rotvikt[k, eg] * rot_andel[pj, k]
                    c = rot_G[pj, k] * dphi[k] * gk
                    if d > c:
                        rot_u[pj, k] = c
                        over += d - c
                        marg[k] = 0.0
                    else:
                        rot_u[pj, k] = d
                        marg[k] = c - d
                        mg += c - d
                if over > 0.0 and mg > 0.0:
                    f = over / mg if over < mg else 1.0
                    for k in range(L + 1):
                        rot_u[pj, k] += marg[k] * f
                for k in range(L + 1):
                    tot[k] += rot_u[pj, k]
            ty = tot[0]
            fak[0] = 1.0
            if ty > y:
                fak[0] = y / ty if ty > 0.0 else 0.0
                ty = y

        # Ytan räcker inte alltid till både avdunstningen och rötterna där:
        # då delas den i proportion.
        ut_y = tew_i - D
        if e + ty > ut_y:
            f = ut_y / (e + ty) if e + ty > 0.0 else 0.0
            e *= f
            ty *= f
            fak[0] *= f
        e_tot += e
        D += e + ty
        if ty > 0.0:
            tr_norm[0, i] += ty * inv_et0

        if har:
            for k in range(L):
                tk = tot[k + 1]
                W = lag[k, i]
                fak[k + 1] = 1.0
                if tk > W:
                    fak[k + 1] = W / tk if W > 0.0 else 0.0
                    tk = W if W > 0.0 else 0.0
                if tk > 0.0:
                    lag[k, i] = W - tk
                    tsub += tk
                    tr_norm[k + 1, i] += tk * inv_et0
            for pj in range(p0, p1):
                pl = rot_planta[pj]
                for k in range(L + 1):
                    rot_tr[pl, k] += rot_u[pj, k] * fak[k] * inv_et0
                    rot_wp[pj] += rot_u[pj, k] * fak[k]
        t_tot += ty + tsub
        if D > tew_i:
            D = tew_i
        deficit[i] = D

        # Vatten över ett lagers fältkapacitet går till lagret under, och
        # ur det understa perkolerar det till grundvattnet (FAO-56: ingen
        # dränering under fältkapaciteten). Grundvattnet är ett linjärt
        # magasin, Q = κ · G (Beck m.fl. 2013 ekv. 1), som håller fårorna
        # rinnande mellan regnen; `gw_frac = 1 − exp(−κ · dygn)` är tickens
        # andel, exakt för magasinet och oberoende av dt (0286).
        for k in range(L - 1):
            cap_k = lag_taw_j[j, k]
            if lag[k, i] > cap_k:
                lag[k + 1, i] += lag[k, i] - cap_k
                lag[k, i] = cap_k
            if lag[k, i] < 0.0:
                lag[k, i] = 0.0
        perk = 0.0
        cap_k = lag_taw_j[j, L - 1]
        d = lag[L - 1, i]
        if d > cap_k:
            perk = d - cap_k
            d = cap_k
        if d < 0.0:
            d = 0.0
        lag[L - 1, i] = d
        g = gw[i] + perk
        q = g * gw_frac
        gw[i] = g - q

        w = 0.0
        for k in range(L):
            w += lag[k, i]
        y = ty_i - D
        if y < 0.0:
            y = 0.0
        soil[i] = w + y
        runoff[i] = q
    acc[0] = p_tot
    acc[1] = e_tot
    acc[2] = t_tot


@_njit(cache=True, fastmath=True)
def route_reservoirs(supply, flow_to, flow_order, outlet_lake, lake_id,
                     storage, capacity, sea, soil, soil_cap, reinf_max,
                     discharge, acc, mynning, deficit, lag, taw_yta, lag_taw):
    """
    Ett svep nedströms med sjöarna som magasin och marken som mottagare.

    Sjöns celler dränerar till sin utloppscell längs grannrelationen, så när
    svepet når utloppet har hela bassängens tillflöde samlats där. Där går det
    in i magasinet, och bara spillet fortsätter nedströms. Bassängen kan därmed
    fyllas under torrår och tömmas under blöta utan att någon cell bär
    tillståndet.

    **Återinfiltrationen är inte en detalj.** Utan den är markvattnet rent
    punktvis: två celler med samma klimat blir lika våta oavsett var i
    landskapet de ligger, dalar blir inte blötare än ryggar, och den
    topografiska fuktgradienten — hela skälet att bygga hydro — uppstår aldrig.
    Marken tar därför upp det som passerar, begränsat av två tak: cellens
    omättade utrymme och en infiltrationstakt. Vattnet flyttar från transit
    till lager och balansen är exakt.

    **Taket är absolut, inte en andel.** Som andel — tjugofem procent per cell —
    var det kvar 0,3 procent av flödet efter tjugo steg, och fåror kunde inte
    bildas alls: uppmätt noll procent av landet vid regn 0,5. Med ett absolut
    tak sugs en liten bäck upp av marken medan en stor flod korsar en torka
    med försumbar förlust, vilket också är hur efemära vattendrag faktiskt
    beter sig.

    **Två lager (0512).** Det som infiltrerar fyller ytan först (underskottet
    `deficit`) och därefter lagren under uppifrån (`lag`, upp till
    `lag_taw`), som regnet i `soil_pass`. Cellens utrymme är summan av båda. `soil` är
    det växttillgängliga och räknas om efteråt.

    acc[0] = summa som nådde havet, acc[1] = summa som återinfiltrerade,
    acc[2] = summa som lämnade regionen genom en mynning (P10; noll på torusen).
    """
    n = discharge.shape[0]
    for i in range(n):
        discharge[i] = supply[i]

    out_sea = 0.0
    out_rand = 0.0
    reinf = 0.0
    for m in range(flow_order.shape[0]):
        c = flow_order[m]
        L = outlet_lake[c]
        if L >= 0:
            storage[L] += discharge[c]
            spill = storage[L] - capacity[L]
            if spill > 0.0:
                storage[L] = capacity[L]
            else:
                spill = 0.0
            discharge[c] = spill
        elif lake_id[c] < 0 and not sea[c] and discharge[c] > 0.0:
            L = lag.shape[0]
            D = deficit[c]
            rum = 0.0
            for k in range(L):
                rum += lag_taw[k, c] - lag[k, c]
            room = D + rum
            if room > 0.0:
                take = reinf_max
                if take > room:
                    take = room
                if take > discharge[c]:
                    take = discharge[c]
                if take <= D:
                    D -= take
                else:
                    rest = take - D
                    D = 0.0
                    for k in range(L - 1):
                        r_k = lag_taw[k, c] - lag[k, c]
                        if r_k > 0.0:
                            a_k = rest if rest < r_k else r_k
                            lag[k, c] += a_k
                            rest -= a_k
                    lag[L - 1, c] += rest
                deficit[c] = D
                y = taw_yta[c] - D
                if y < 0.0:
                    y = 0.0
                w = 0.0
                for k in range(L):
                    w += lag[k, c]
                soil[c] = w + y
                discharge[c] -= take
                reinf += take
        t = flow_to[c]
        if t >= 0:
            discharge[t] += discharge[c]
        elif sea[c]:
            # Den topologiska ordningen garanterar att allt uppströms redan
            # räknats när cellen nås, så summan kan tas här i stället för i ett
            # andra svep över hela världen.
            out_sea += discharge[c]
        elif mynning[c]:
            out_rand += discharge[c]
    acc[0] = out_sea
    acc[1] = reinf
    acc[2] = out_rand


@_njit(cache=True, fastmath=True)
def leach_pass(nutrient, soil, runoff, flow_to, flow_order, lake_id, sea,
               efficiency, acc, mynning):
    """
    Urlakning: löst näring följer vattnet ett steg nedströms per tick.

    **Takten kommer ur vattnets egen budget och inte ur en ny parameter.**
    Näringen är löst i markvattnet, så den andel av vattnet som lämnar cellen
    bär med sig samma andel av det lösta:

        andel = avrinning / (markvatten + avrinning)

    Det ger utan kalibrering det man vill ha: en brant cell med mycket
    avrinning och lite kvarhållet vatten lakas ur snabbt, en flack dalbotten
    långsamt. `efficiency` under ett svarar mot att en del av näringen är
    bunden till partiklar och inte följer med i lösning.

    **Gradienten kommer ur routingen, inte ur takten.** Varje cell skickar sin
    urlakning ett steg nedåt, så en cell långt ned i nätet tar emot allt som
    passerat ovanför. Att takten är densamma överallt hindrar alltså inte att
    stocken blir monotont växande nedströms — det är ackumulationen som gör
    lågland bördigt, precis som i en verklig flodslätt.

    Havet är sänka. Näring som når det lämnar modellen; ingenting återförs.
    Budgeten är vittring in mot urlakning ut, vilket är hur en landekologi
    faktiskt hushållar.

    acc[0] = summa som nådde havet, acc[1] = summa som flyttades,
    acc[2] = summa som lämnade regionen genom en mynning (P10).
    """
    n = nutrient.shape[0]
    out_sea = 0.0
    out_rand = 0.0
    moved = 0.0

    # Havet töms först. Näring når det inte bara genom urlakning: diffusionen i
    # `transport_pass` trycker in den över kustlinjen, och flora som dör i en
    # havscell mineraliserar där. Uppmätt 9,88 kg efter 500 tick i en värld
    # utan biologi alls, enbart från diffusionen. Utan den här raden blir havet
    # en pool som växer monotont och som ingenting kan nå — samma sorts tyst
    # ansamling som den låsta reproduktionsreserven en gång var.
    for i in range(n):
        if sea[i] and nutrient[i] > 0.0:
            out_sea += nutrient[i]
            nutrient[i] = 0.0

    for m in range(flow_order.shape[0]):
        c = flow_order[m]
        if sea[c]:
            continue
        q = runoff[c]
        if q <= 0.0:
            continue
        avail = nutrient[c]
        if avail <= 0.0:
            continue
        denom = soil[c] + q
        if denom <= 0.0:
            continue
        frac = efficiency * q / denom
        if frac > 1.0:
            frac = 1.0
        take = avail * frac
        nutrient[c] = avail - take
        moved += take
        t = flow_to[c]
        if t < 0:
            if mynning[c]:
                out_rand += take
            else:
                # Ändstation utan väg ut — lägg tillbaka hellre än att tappa
                # den tyst. Kan bara inträffa i en sänka utan utlopp.
                nutrient[c] = avail
                moved -= take
        elif sea[t]:
            out_sea += take
        else:
            nutrient[t] += take
    acc[0] = out_sea
    acc[1] = moved
    acc[2] = out_rand


@_njit(cache=True, fastmath=True)
def sediment_pass(detritus, structure, slope, flow_to, flow_order,
                  sea, rate, slope_ref, struct_mobility, eps,
                  in_lab, in_str, acc, dn, in_nlab, n_struct, mynning):
    """
    Partikulär transport: förna följer vattnet nedströms och avsätts där
    flödet saktar.

    **Skillnaden mot löst näring är att partiklar måste ryckas med.** Löst
    material följer vattnet ovillkorligt; partiklar rör sig när skjuvningen
    räcker och sjunker när den avtar — Hjulströms samband. Takten skalas därför
    med lutningen, normerad mot `slope_ref`. En sjöcell har lutning noll och
    blir en perfekt fälla utan att det behöver kodas som en regel: bassängen
    samlar det som spolas dit och släpper det inte vidare.

    **Takten skalar med lutningen ensam, inte också med avrinningens andel.**
    Första formen multiplicerade två per-tick-storheter och blev därmed
    proportionell mot `dt²` — modellens beteende hade hängt på tidsstegets
    storlek, samma klass av fel som `water_extract_frac` var per tick i stället
    för per månad. Den gav dessutom en takt fem tiopotenser för låg: uppmätt
    2,5 procent av förnan i vatten både med och utan transport.

    **Fraktionerna rör sig olika fort**, men sorteringen syns inte i utfallet.
    Avsikten var att fint labilt material skulle transporteras lättare och ge
    vattnet lägre strukturandel. Uppmätt blir den i stället högre — 0,965 mot
    landets 0,956 — eftersom det labila bryts ned långt snabbare än det
    transporteras och material som blir liggande åldras till struktur oavsett
    var. Vattnet får mer föda, inte bättre. Mekanismen är fysiskt riktig och
    behålls, men den är i praktiken vilande.

    Ett steg per tick. Materialet samlas i `in_lab` och `in_str` och läggs på
    efter svepet, så att det som flyttats inte flyttas igen samma tick.

    Havet är sänka: det som når det lämnar modellen och bokförs som förlust.

    acc[0] = massa till havet, acc[1] = strukturmassa till havet,
    acc[2] = flyttad massa, acc[3] = kväve till havet; acc[4], acc[5] och
    acc[6] samma tre för det som lämnade regionen genom en mynning (P10).

    **Kvävet** (0289): `dn` är cellens kväve. Strukturfraktionen har den fasta
    halten `n_struct`, den labila resten; det flyttade bär sin fraktions
    halt. `in_nlab` samlar det labila kväve som läggs på nedströms.
    """
    n = detritus.shape[0]
    for i in range(n):
        in_lab[i] = 0.0
        in_str[i] = 0.0
        in_nlab[i] = 0.0

    to_sea = 0.0
    to_sea_str = 0.0
    to_sea_n = 0.0
    to_rand = 0.0
    to_rand_str = 0.0
    to_rand_n = 0.0
    moved = 0.0
    for m in range(flow_order.shape[0]):
        c = flow_order[m]
        if sea[c]:
            continue
        d = detritus[c]
        if d <= eps:
            continue
        sl = slope[c] / slope_ref
        if sl > 1.0:
            sl = 1.0
        base = rate * sl
        if base <= 0.0:
            continue

        st = structure[c]
        lab = d * (1.0 - st)
        stru = d * st
        f_lab = base
        if f_lab > 1.0:
            f_lab = 1.0
        f_str = base * struct_mobility
        if f_str > 1.0:
            f_str = 1.0
        d_lab = lab * f_lab
        d_str = stru * f_str
        if d_lab + d_str <= 0.0:
            continue

        n0 = dn[c]
        n_lab = n0 - stru * n_struct
        if n_lab < 0.0:
            n_lab = 0.0
        dn_lab = n_lab * (d_lab / lab) if lab > 0.0 else 0.0
        dn_mov = dn_lab + d_str * n_struct
        if dn_mov > n0:
            dn_mov = n0

        new = (lab - d_lab) + (stru - d_str)
        detritus[c] = new
        dn[c] = n0 - dn_mov
        if new > 0.0:
            structure[c] = (stru - d_str) / new
        else:
            structure[c] = 0.0
        moved += d_lab + d_str

        t = flow_to[c]
        if t < 0:
            if mynning[c]:
                to_rand += d_lab + d_str
                to_rand_str += d_str
                to_rand_n += dn_mov
            else:
                # Ändstation utan väg ut: lägg tillbaka hellre än att tappa tyst.
                detritus[c] = d
                structure[c] = st
                dn[c] = n0
                moved -= d_lab + d_str
        elif sea[t]:
            to_sea += d_lab + d_str
            to_sea_str += d_str
            to_sea_n += dn_mov
        else:
            in_lab[t] += d_lab
            in_str[t] += d_str
            in_nlab[t] += dn_mov - d_str * n_struct

    acc[0] = to_sea
    acc[1] = to_sea_str
    acc[2] = moved
    acc[3] = to_sea_n
    acc[4] = to_rand
    acc[5] = to_rand_str
    acc[6] = to_rand_n


@_njit(cache=True, fastmath=True)
def sediment_deposit(detritus, structure, in_lab, in_str, eps, changed,
                     dn, in_nlab, n_struct):
    """
    Lägg på det transporterade materialet och blanda strukturandelen
    massviktat. Skilt från svepet så att ett steg per tick verkligen blir ett
    steg. `changed` markerar celler vars medlemskap kan ha ändrats.
    """
    n = detritus.shape[0]
    for i in range(n):
        changed[i] = False
        a = in_lab[i]
        b = in_str[i]
        if a <= 0.0 and b <= 0.0:
            continue
        d = detritus[i]
        st = structure[i]
        lab = d * (1.0 - st) + a
        stru = d * st + b
        new = lab + stru
        detritus[i] = new
        dn[i] = dn[i] + in_nlab[i] + b * n_struct
        structure[i] = stru / new if new > 0.0 else 0.0
        changed[i] = True


@_njit(cache=True, fastmath=True)
def lake_levels(storage, lake_start, lake_cells, lake_vol, elev, level, area,
                mm_per_enhet):
    """
    Nivå och yta ur magasinet, per sjö. `searchsorted` för hand, eftersom
    hypsometrin ligger packad i en enda array.

    Magasinet och hypsometrin är i mm · celler (0275), höjden i längdenheter.
    Restvolymen över den sista dränkta tröskeln är därför mm och räknas om
    till längdenheter med `mm_per_enhet` innan den läggs till höjden. Utan
    omräkningen stod sjöarna 10 000 gånger för högt över tröskeln (funnen med
    bilden i 0309, rättad i 0313). Talet skickas in i stället för att
    importeras, eftersom numba-cachen bakar in importerade konstanter.
    """
    nl = lake_start.shape[0] - 1
    for L in range(nl):
        a = lake_start[L]
        b = lake_start[L + 1]
        V = storage[L]
        m = b - a
        if m <= 0 or V <= 0.0:
            level[L] = elev[lake_cells[a]] if m > 0 else 0.0
            area[L] = 0.0
            continue
        # Största i med lake_vol[a+i] <= V
        lo = 0
        hi = m - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if lake_vol[a + mid] <= V:
                lo = mid
            else:
                hi = mid - 1
        k = lo + 1  # antal dränkta celler
        z = elev[lake_cells[a + lo]]
        level[L] = z + (V - lake_vol[a + lo]) / k / mm_per_enhet
        area[L] = k


@_njit(cache=True, fastmath=True)
def derive_water(elev, sea, lake_id, lake_level, discharge, slope,
                 channel_k, channel_exp, slope_floor, q_min, water):
    """
    Stående vattendjup per cell. Härlett varje tick ur de tre lagren.

    Havet står vid nivå noll, sjön vid sin magasinsnivå, och en fåra bär ett
    djup som växer med genomströmningen och avtar med lutningen — formen är
    Mannings, förenklad till en potenslag eftersom bredden inte modelleras.

    `q_min` skiljer fåra från sluttning. Det är inte en optimering utan en
    modellutsaga: avrinning under tröskeln är ytavrinning och markflöde, inte
    stående vatten, och en organism möter ingen vattenyta där. Att räkna
    potenslagen för varje landcell kostade fem av åtta millisekunder vid
    262 144 celler, eftersom `pow` med bruten exponent är dyr — och nio
    tiondelar av dem var sluttning.

    Seriell sedan 0204, av samma skäl som `soil_pass`.
    """
    n = water.shape[0]
    for i in range(n):
        if sea[i]:
            water[i] = -elev[i]
            continue
        L = lake_id[i]
        if L >= 0:
            d = lake_level[L] - elev[i]
            water[i] = d if d > 0.0 else 0.0
            continue
        q = discharge[i]
        if q <= q_min:
            water[i] = 0.0
            continue
        s = slope[i]
        if s < slope_floor:
            s = slope_floor
        water[i] = channel_k * (q / math.sqrt(s)) ** channel_exp


@_njit(cache=True, fastmath=False)
def groningens_summor(deficit, jord_id, tew_j, psi_tab, T_air, T_off, Tb, TL,
                      psi_k, dygn, sea, lake_id, water, submerged_thr,
                      theta_sum, mognad_sum, dl_h, Tb_blom, csdl, cldl,
                      blom_a, blom_b):
    """
    Groningens och efterkantsmognadens löpande summor per cell (P13 G1,
    docs/vaxternas-livscykel.md 10.13, "F2 och G1", steg 1).

    För varje tröskel ψ_k i rutnätet summeras Bradfords hydrotermiska
    progress för ett frö med just den tröskeln (Bradford 2002 ekv. 9):

        theta_sum[k, i] += (Ψ_yta − ψ_k) · (T − Tb) · dygn   när Ψ_yta > ψ_k och T > Tb

    och mognadens termiska tid `mognad_sum[i] += max(0, T − TL) · dygn`.

    Ψ_yta är ytskiktets vattenpotential ur underskottet D, uppslagen i
    jordartens tabell över D/TEW (`jordar.ytans_psi_tabell`). T är cellens
    lufttemperatur, årstiden plus höjdens modifierare.

    I hav och under sjöns yta gror inget frö (0502): cellen får ingen
    progress, bara mognad. Fröna där ligger kvar i banken och dör med dess
    dödlighet; sjunker vattnet under `submerged_thr` kan de gro.

    Blomningens två summor (P13 B1, 0505; Wilczek m.fl. 2009 ekv. 4–5,
    refs/wilczek-2009-som.pdf) räknas i samma svep, för varje
    cell:

        blom_a[i] += (T − Tb_blom)⁺ · (dl/24) · dygn
        blom_b[i] += (T − Tb_blom)⁺ · h(dl) · (dl/24) · dygn

    Graddygn dagtid: Wilczeks gradtimmar räknas bara under dagens timmar,
    och modellens temperatur har ingen dygnsrytm, så dagens andel av dygnet
    är dl/24. h är dagslängdens brutna linje, 0 under `csdl`, 1 över `cldl`
    och linjär mellan. En plantas framsteg är `D_SD · ΔA + (1 − D_SD) · ΔB`.

    Summorna nollställs aldrig; fröbanken och blomningen läser skillnaden
    mot sina egna förra värden. Världen är enda skrivaren.
    """
    n = deficit.shape[0]
    K = psi_k.shape[0]
    m = psi_tab.shape[1] - 1
    dag = dl_h / 24.0
    h = (dl_h - csdl) / (cldl - csdl)
    if h < 0.0:
        h = 0.0
    elif h > 1.0:
        h = 1.0
    for i in range(n):
        T = T_air + T_off[i]
        if T > Tb_blom:
            wb = (T - Tb_blom) * dag * dygn
            blom_a[i] += wb
            blom_b[i] += wb * h
        if T > TL:
            mognad_sum[i] += (T - TL) * dygn
        if T <= Tb:
            continue
        if sea[i] or (lake_id[i] >= 0 and water[i] > submerged_thr):
            continue
        j = jord_id[i]
        u = deficit[i] / tew_j[j]
        if u < 0.0:
            u = 0.0
        elif u > 1.0:
            u = 1.0
        x = u * m
        q = int(x)
        if q >= m:
            psi = psi_tab[j, m]
        else:
            f = x - q
            psi = psi_tab[j, q] + f * (psi_tab[j, q + 1] - psi_tab[j, q])
        w = (T - Tb) * dygn
        # Trösklarna står i fallande ordning; den lägsta får progress först.
        for k in range(K - 1, -1, -1):
            if psi > psi_k[k]:
                theta_sum[k, i] += (psi - psi_k[k]) * w
            else:
                break

