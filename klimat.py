"""
Klimatet ur världens position på planeten.

**Det här är fysiklager, inte världslager.** Modulen äger inget tillstånd och
rör inga cellfält. Den definierar en regel — givet var världen ligger, vilket
klimat råder där — och världslagret tillämpar den en gång vid världens
tillkomst.

**Varför en position och inte fyra tal.** Världen är åtta tusen till en miljon
celler, alltså ett landskap på någon kilometer till några mil. Planeten
fortsätter utanför randen, och det som kommer därifrån — solens gång,
årstidens djup, luftmassornas tröghet — kan inte simuleras inifrån. Att ange
`latitud` och `kontinentalitet` är att beskriva randvillkoret i stället för
att gissa dess följder. Ett experiment blir då en flyttning, inte fyra nya
parametrar.

**Det är motsatsen till den latitudgradient modellen en gång hade.** Världen
ligger *på* en breddgrad — den spänner inte över flera. Vid tio meters celler
ger även 4096 rader 0,11 graders meridionell gradient, mot de trettio modellen
kodade. Latituden är därför en skalär i fysiklagret och inte ett fält över
celler. Se `docs/varldens-skala.md`.

**Vad som är exakt och vad som är anpassat.**

Dagslängd och insolation följer ur latitud och solens deklination som ren
astronomi, utan en enda kalibrerad konstant. Dagslängden läses av sömnen
(solens upp- och nedgång, 0391) och av blomningsklockan (`World.dagslangd_h`,
0505); florans ljusbudget läser den ännu inte (7022).

Temperaturen går inte att härleda ur latitud allena. Köpenhamn och Moskva
ligger båda på 55–56 grader nord och skiljer 9 mot 5,8 grader i årsmedel och
8 mot 14,5 i årsamplitud; skillnaden är havets termiska tröghet och inte
solen. Därför två variabler, och därför en **anpassning mot mätdata i stället
för en härledning**. Det står här i klartext eftersom manifestet kräver att en
kalibrerad fri parameter ska vara utmärkt som sådan.

**Underlaget** är sjutton stationer med känd klimatnormal, spridda från
Singapore till Jakutsk och från Azorerna till Ulan Bator. Varje station är
höjdkorrigerad till havsnivå med 6,5 grader per kilometer innan anpassningen,
eftersom modellens egen lapse rate lägger på höjden separat — utan den
korrigeringen skulle Ulan Bators tolvhundra meter räknas två gånger.
Residualen är 1,96 grader i årsmedel och 2,13 i amplitud, vilket är storleken
på det en position inte kan veta: havsströmmar, molnighet och regnskuggor.

**Kända svagheter**, som inte ska upptäckas på nytt:

- Maritim amplitud på hög latitud underskattas. Bergen har 6,8 där formeln ger
  3,9. Det är anpassningens tunnaste hörn — få stationer är både kustnära och
  nordliga.
- `kontinentalitet` nära 1 vid ekvatorn extrapolerar utanför underlaget.
  Manaus och Kinshasa håller emot men är bara två punkter.
- Nederbörden härleds **inte**. Sahara och monsun-Indien ligger båda kring
  tjugo grader nord och skiljer tre tusen millimeter — spridningen inom en
  breddgrad är större än signalen mellan breddgrader, och nederbörden förblir
  därför världens egen parameter.
"""

from __future__ import annotations

import math

# Jordens axellutning. Deklinationen i `extraterrestrisk_stralning` läser den;
# FAO-56 ekv. 24 skriver samma amplitud som 0,409 rad.
OBLIQUITY_DEG: float = 23.44

# Solkonstanten, MJ per m² och minut (FAO-56 ekv. 21, s. 46, `refs/allen-1998.pdf`).
SOLKONSTANT_MJ_M2_MIN: float = 0.0820

# Ångström–Prescott (FAO-56 ekv. 35): `Rs = (a_s + b_s · n/N) · Ra`. FAO
# rekommenderar 0,25 och 0,50 där inga kalibrerade värden finns.
ANGSTROM_A: float = 0.25
ANGSTROM_B: float = 0.50

# PAR-andelen av globalstrålningen i energienheter: 0,433 ± 0,044 ur åtta års
# spektralmätningar vid Lindenberg, 52°N (Moreno-Cuenca m.fl. 2025,
# `refs/morenocuenca-2025.pdf`, sammanfattningen). Proutsos m.fl. 2022 ger
# 0,446 i Grekland och översikten Noriega Gardea m.fl. 2021 0,40–0,55.
PAR_ANDEL: float = 0.433

# Solskenskvoten n/N ur läget — **anpassad mot mätdata**, inte härledd.
# Underlaget är CRU CL 2.0 (New m.fl. 2002, `refs/new-2002.pdf`), normaler
# 1961–90 på 427 698 landrutor mellan 15° och 70°, viktade efter area; varje
# rutas kontinentalitet är klimat.py:s amplitudformel inverterad, så att `k`
# betyder samma sak här som i temperaturen. Mätningen och valet av form står i
# docs/vaxternas-livscykel.md 10.2c; skripten i runs/solsken.
#
#   n/N(t) = m + A cos(ωt) + B sin(ωt),   t i månader från lokal vårdagjämning
#   m: termer [1, x, k, kx] med x = (φ/100)², samma form som temperaturens medel
#   A, B: termer [1, p, p², k, kp, kp²] med p = |φ|/100
#
# Restfelet i årsmedlet är 0,092 (latituden förklarar 60 %, k ytterligare 9);
# i månadsvärdena 0,117 mot 0,137 utan årstid. Svagheter som inte ska upptäckas
# på nytt: årstidens amplitud underskattas i maritimt klimat på mellanbredd
# (±0,11 mot ±0,2 vid 48°, k 0,55), och vid 25–35° tar monsunens molniga och
# Medelhavets klara sommar ut varandra, så årstiden blir svag där. Utanför
# 15–70° hålls latituden vid gränsen.
_SOL_M: tuple = (0.6055, -0.9416, 0.2307, -0.2089)
_SOL_A: tuple = (0.2601, -1.2092, 1.2026, -0.0509, -0.1189, 0.5985)
_SOL_B: tuple = (-0.5582, 2.8802, -2.8763, 0.4186, -2.4795, 2.9847)

# Dygnets temperaturspann Tmax − Tmin, °C, ur läget — **anpassat mot
# mätdata**, inte härlett (0278). Samma underlag och form som solskenskvoten:
# CRU CL 2.0 `dtr` (New m.fl. 2002), 15–70°, viktat efter area; skriptet i
# runs/dtr/anpassa.py.
#
#   DTR(t) = m + A cos(ωt) + B sin(ωt),   t i månader från lokal vårdagjämning
#   m: termer [1, p², k, k p²];  A, B: termer [1, p, p², k, k p, k p²];  p = |φ|/100
#
# Restfelet i årsmedlet är 2,0 °C mot spridningen 2,8 (R² 0,48); i
# månadsvärdena 2,4 °C. Torrhet och höjd, som styr spannet mest, finns inte i
# läget. Vid 48°, k 0,55 ger formen 8,8–12,5 °C mot CRU:s 6,7–13,0: årstiden
# blir för svag, vintern för bred och sensommaren för smal.
_DTR_M: tuple = (11.8939, -16.9969, 3.9443, 4.0027)
_DTR_A: tuple = (7.2669, -33.5465, 34.414, -3.1976, 12.2161, -6.905)
_DTR_B: tuple = (-9.8129, 52.3232, -56.1591, 6.6878, -36.8365, 43.7163)

# Penman–Monteith (FAO-56 kap. 3, `refs/allen-1998.pdf`): referensgräsets
# albedo 0,23 (ekv. 38), Stefan–Boltzmann per dygn 4,903e-9 MJ K⁻⁴ m⁻² (ekv.
# 39), vinden 2 m/s när mätning saknas ("as a temporary measure", s. 63).
_PM_ALBEDO: float = 0.23
_PM_SIGMA: float = 4.903e-9
VIND_2M: float = 2.0
# Vindens höjdomräkning från 10 m till 2 m, FAO-56 ekv. 47:
# 4,87 / ln(67,8 · 10 − 5,42) = 0,748.
VIND_10M_TILL_2M: float = 4.87 / math.log(67.8 * 10.0 - 5.42)

# Vårdagjämningen som dag på året i FAO:s räkning: ekv. 24 har sin nollgång vid
# `J = 1,39 · 365 / 2π`. Modellens t = 0 är vårdagjämningen (world.py), så
# kalendern knyts här och ingen annanstans.
_VARDAGJAMNING_J: float = 1.39 * 365.0 / (2.0 * math.pi)

# --- Anpassade koefficienter -------------------------------------------------
#
# T_mean = T0 + T1*(phi/100)^2 + k*(T2 + T3*(phi/100)^2)
#
# Kvadraten i latituden är den vanliga formen för jordens meridionella
# temperaturprofil. Kontinentalitetens bidrag är också kvadratiskt, och med
# motsatt tecken vid hög latitud: inlandet är varmare än kusten vid ekvatorn
# och kallare vid polen, vilket är samma sak sett från två håll — havet dämpar,
# och det som dämpas är avvikelsen från medlet.
_T_MEAN_C0: float = 25.93
_T_MEAN_C1: float = -49.20
_T_MEAN_K0: float = 4.83
_T_MEAN_K1: float = -50.35

# T_amp = (A0 + A1*k) * sin|phi|
#
# Sinusformen framför kvadraten: amplituden växer snabbt redan vid låga
# latituder och planar av mot polen, vilket är vad stationerna visar.
_T_AMP_A0: float = 4.51
_T_AMP_A1: float = 21.73

# Termisk eftersläpning i månader mellan sol och temperatur — **anpassad mot
# mätdata** (0280). Den var ansatt till två månader vid kusten och en i
# inlandet. CRU CL 2.0 `tmp` (New m.fl. 2002) visar något annat: på 410 213
# landrutor mellan 15° och 70°, viktade efter area, är eftersläpningen ur en
# harmonisk anpassning 0,83–0,96 månader i alla k-band, och k förklarar
# ingenting (R² 0,00). Latituden förklarar en fjärdedel. Formen är
#
#   lag = L0 + L1 k + L2 p + L3 k p,   p = |φ|/100 (15–70°)
#
# och restfelet är 0,28 månader, mot 0,62 för den gamla formeln, som låg 0,47
# månader för sent i medel. Vid 48° och k 0,55 ger formen 1,01 mot CRU:s
# 0,97 (förut 1,45). Skriptet ligger i runs/tfas/anpassa.py. Havets tröghet
# syns i amplituden men knappt i fasen över land.
_LAG: tuple = (0.172, 0.502, 2.093, -1.690)


def arsmedeltemperatur(latitud: float, kontinentalitet: float) -> float:
    """Årsmedeltemperatur vid havsnivå, grader Celsius."""
    p2 = (abs(float(latitud)) / 100.0) ** 2
    k = _klamp01(kontinentalitet)
    return _T_MEAN_C0 + _T_MEAN_C1 * p2 + k * (_T_MEAN_K0 + _T_MEAN_K1 * p2)


def arsamplitud(latitud: float, kontinentalitet: float) -> float:
    """
    Halva skillnaden mellan varmaste och kallaste månad, grader.

    Noll vid ekvatorn oavsett kontinentalitet, vilket är riktigt: utan
    årstidsväxling i solhöjd finns ingenting för trögheten att dämpa.
    """
    k = _klamp01(kontinentalitet)
    return (_T_AMP_A0 + _T_AMP_A1 * k) * math.sin(math.radians(abs(float(latitud))))


def faseftersläpning(latitud: float, kontinentalitet: float) -> float:
    """Termisk eftersläpning i månader, mellan sol och temperatur (anpassning
    mot CRU CL 2.0; se `_LAG`)."""
    k = _klamp01(kontinentalitet)
    p = min(0.70, max(0.15, abs(float(latitud)) / 100.0))
    return _LAG[0] + _LAG[1] * k + _LAG[2] * p + _LAG[3] * k * p


def halvklotstecken(latitud: float) -> float:
    """
    +1 på norra halvklotet, -1 på det södra.

    Årstiden inverteras söder om ekvatorn — det är hela skillnaden, eftersom
    både medel och amplitud beror på latitudens belopp. Vid exakt noll är
    amplituden ändå noll, så tecknet saknar verkan där.
    """
    return -1.0 if float(latitud) < 0.0 else 1.0


def beskriv(latitud: float, kontinentalitet: float) -> str:
    """En rad för startutskriften. Positionen och vad den ger."""
    Tm = arsmedeltemperatur(latitud, kontinentalitet)
    Ta = arsamplitud(latitud, kontinentalitet)
    return (
        f"latitud {float(latitud):+.1f}° kontinentalitet {_klamp01(kontinentalitet):.2f}"
        f"  ->  årsmedel {Tm:.1f} °C  amplitud ±{Ta:.1f}"
        f"  (kallast {Tm - Ta:.1f}, varmast {Tm + Ta:.1f})"
        f"  eftersläpning {faseftersläpning(latitud, kontinentalitet):.1f} mån"
    )


def solens_deklination(t_manad: float, year_len: float = 12.0) -> float:
    """
    Solens deklination, radianer, FAO-56 ekv. 24 (`refs/allen-1998.pdf`, s.
    46), med axellutningen som amplitud och t = 0 vid vårdagjämningen. Läses av
    `extraterrestrisk_stralning` och av bilden (0306), som ritar solen ur den.
    """
    yl = float(year_len) if float(year_len) > 1e-9 else 12.0
    frac = (float(t_manad) % yl) / yl
    return math.radians(OBLIQUITY_DEG) * math.sin(2.0 * math.pi * frac)


def solnedgangsvinkel(latitud: float, deklination: float) -> float:
    """Timvinkeln vid solnedgången, radianer, FAO-56 ekv. 25; kläms vid polarnatt och midnattssol."""
    x = -math.tan(math.radians(float(latitud))) * math.tan(float(deklination))
    return math.acos(max(-1.0, min(1.0, x)))


def solens_upp_och_nedgang(latitud: float, t_manad: float, year_len: float = 12.0) -> tuple[float, float]:
    """
    Soluppgången och solnedgången i timmar soltid, (upp, ned), ur dagslängden
    `N = 24 · ωs / π` (FAO-56 ekv. 34, `refs/allen-1998.pdf`) kring
    middagen klockan 12. Polarnatt ger (12, 12) och midnattssol (0, 24).
    Läses av sömnen (0391, `docs/varldens-skala.md` 2.3).
    """
    yl = float(year_len) if float(year_len) > 1e-9 else 12.0
    ws = solnedgangsvinkel(latitud, solens_deklination(t_manad, yl))
    N = 24.0 * ws / math.pi
    return 12.0 - 0.5 * N, 12.0 + 0.5 * N


def extraterrestrisk_stralning(latitud: float, t_manad: float, year_len: float = 12.0) -> float:
    """
    Strålningen vid atmosfärens topp, MJ per m² och dygn, FAO-56 ekv. 21–25
    (`refs/allen-1998.pdf`, s. 46). Ren astronomi: latitud och dag.

    `t_manad` är modellens tid; t = 0 är vårdagjämningen. Deklinationen har
    axellutningen som amplitud. Söder om ekvatorn vänds årstiden av latitudens
    tecken i formeln, utan särfall. Polarnatt ger noll och midnattssol full
    dag via klämningen av solnedgångsvinkeln.
    """
    yl = float(year_len) if float(year_len) > 1e-9 else 12.0
    frac = (float(t_manad) % yl) / yl
    J = _VARDAGJAMNING_J + 365.0 * frac
    phi = math.radians(float(latitud))
    dr = 1.0 + 0.033 * math.cos(2.0 * math.pi * J / 365.0)           # ekv. 23
    delta = solens_deklination(t_manad, yl)                           # ekv. 24
    ws = solnedgangsvinkel(latitud, delta)                            # ekv. 25
    ra = (24.0 * 60.0 / math.pi) * SOLKONSTANT_MJ_M2_MIN * dr * (
        ws * math.sin(phi) * math.sin(delta)
        + math.cos(phi) * math.cos(delta) * math.sin(ws))             # ekv. 21
    return max(0.0, ra)


def globalstralning(latitud: float, t_manad: float, solskenskvot: float,
                    year_len: float = 12.0) -> float:
    """Strålningen vid marken, MJ per m² och dygn, Ångström (FAO-56 ekv. 35)."""
    nN = _klamp01(solskenskvot)
    return (ANGSTROM_A + ANGSTROM_B * nN) * extraterrestrisk_stralning(latitud, t_manad, year_len)


def solskenskvot(latitud: float, kontinentalitet: float, t_manad: float,
                 year_len: float = 12.0) -> float:
    """
    Andelen möjliga soltimmar, n/N, ur läget och årstiden (anpassning mot
    CRU CL 2.0; se konstanterna `_SOL_*`). Söder om ekvatorn räknas årstiden
    från den lokala vårdagjämningen, sex månader efter modellens t = 0.
    """
    yl = float(year_len) if float(year_len) > 1e-9 else 12.0
    p = min(0.70, max(0.15, abs(float(latitud)) / 100.0))
    k = _klamp01(kontinentalitet)
    t_lok = float(t_manad) if float(latitud) >= 0.0 else float(t_manad) - 0.5 * yl
    w = 2.0 * math.pi * (t_lok % yl) / yl
    x = p * p
    m = _SOL_M[0] + _SOL_M[1] * x + k * (_SOL_M[2] + _SOL_M[3] * x)
    f = (1.0, p, p * p, k, k * p, k * p * p)
    a = sum(c * v for c, v in zip(_SOL_A, f))
    b = sum(c * v for c, v in zip(_SOL_B, f))
    return _klamp01(m + a * math.cos(w) + b * math.sin(w))


def dygnsspann(latitud: float, kontinentalitet: float, t_manad: float,
               year_len: float = 12.0) -> float:
    """
    Dygnets temperaturspann Tmax − Tmin, °C, ur läget och årstiden
    (anpassning mot CRU CL 2.0; se `_DTR_*`). Minst 2 °C.
    """
    yl = float(year_len) if float(year_len) > 1e-9 else 12.0
    p = min(0.70, max(0.15, abs(float(latitud)) / 100.0))
    k = _klamp01(kontinentalitet)
    t_lok = float(t_manad) if float(latitud) >= 0.0 else float(t_manad) - 0.5 * yl
    w = 2.0 * math.pi * (t_lok % yl) / yl
    m = _DTR_M[0] + _DTR_M[1] * p * p + k * (_DTR_M[2] + _DTR_M[3] * p * p)
    f = (1.0, p, p * p, k, k * p, k * p * p)
    a = sum(c * v for c, v in zip(_DTR_A, f))
    b = sum(c * v for c, v in zip(_DTR_B, f))
    return max(2.0, m + a * math.cos(w) + b * math.sin(w))


def _mattnadstryck(T: float) -> float:
    """Mättnadsångtrycket, kPa (FAO-56 ekv. 11)."""
    return 0.6108 * math.exp(17.27 * T / (T + 237.3))


def et0_dygn(latitud: float, kontinentalitet: float, t_manad: float, T_medel: float,
             hojd_m: float = 0.0, year_len: float = 12.0,
             ea_kpa: float | None = None, dtr: float | None = None,
             rh_procent: float | None = None, u2: float | None = None) -> float:
    """
    Referensavdunstningen ET₀, mm per dygn, FAO-56 Penman–Monteith (ekv. 6)
    med de ersättningar boken anvisar när mätningar saknas (0278):

    - Tmax och Tmin är `T_medel ± spann/2`, med spannet ur `dygnsspann`.
    - Ångtrycket ur den relativa luftfuktigheten, `ea = RH/100 · es` (ekv. 19
      med RHmedel), när `rh_procent` ges (0284); annars mättnadstrycket vid
      Tmin (ekv. 48), om inte `ea_kpa` ges.
    - Vinden på 2 m höjd är `u2` (0284), annars 2 m/s (s. 63).
    - Strålningen är globalstrålningen ur Ångström (ekv. 35), med
      klarvädersstrålningen enligt ekv. 37 och nettot enligt ekv. 38–40.
    - Markvärmeflödet per dygn är noll (ekv. 42).
    - Trycket och psykrometerkonstanten tas ur höjden (ekv. 7–8).

    Termerna `es − ea` och Rnl tar Tmax och Tmin var för sig, som boken
    föreskriver (ekv. 12 och 39). Resultatet kläms till ≥ 0.
    """
    T = float(T_medel)
    spann = dygnsspann(latitud, kontinentalitet, t_manad, year_len) if dtr is None else float(dtr)
    tmax, tmin = T + 0.5 * spann, T - 0.5 * spann
    delta = 4098.0 * _mattnadstryck(T) / (T + 237.3) ** 2                 # ekv. 13
    P = 101.3 * ((293.0 - 0.0065 * float(hojd_m)) / 293.0) ** 5.26       # ekv. 7
    gamma = 0.665e-3 * P                                                 # ekv. 8
    es = 0.5 * (_mattnadstryck(tmax) + _mattnadstryck(tmin))            # ekv. 12
    if ea_kpa is not None:
        ea = float(ea_kpa)
    elif rh_procent is not None:
        ea = max(0.0, min(100.0, float(rh_procent))) / 100.0 * es       # ekv. 19
    else:
        ea = _mattnadstryck(tmin)                                        # ekv. 48
    ra = extraterrestrisk_stralning(latitud, t_manad, year_len)
    rs = globalstralning(latitud, t_manad,
                         solskenskvot(latitud, kontinentalitet, t_manad, year_len), year_len)
    rso = (0.75 + 2e-5 * float(hojd_m)) * ra                             # ekv. 37
    kvot = min(1.0, rs / rso) if rso > 1e-9 else 0.5
    rnl = (_PM_SIGMA * 0.5 * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4)
           * (0.34 - 0.14 * math.sqrt(max(0.0, ea)))
           * (1.35 * kvot - 0.35))                                       # ekv. 39
    rn = (1.0 - _PM_ALBEDO) * rs - rnl                                   # ekv. 38, 40
    u2 = VIND_2M if u2 is None else max(0.5, float(u2))                 # FAO: u2 ≥ 0,5
    et0 = ((0.408 * delta * rn + gamma * 900.0 / (T + 273.0) * u2 * max(0.0, es - ea))
           / (delta + gamma * (1.0 + 0.34 * u2)))                        # ekv. 6
    return max(0.0, et0)


def par_dygn(latitud: float, kontinentalitet: float, t_manad: float,
             year_len: float = 12.0) -> float:
    """Fotosyntetiskt aktiv strålning vid marken, MJ per m² och dygn."""
    nN = solskenskvot(latitud, kontinentalitet, t_manad, year_len)
    return PAR_ANDEL * globalstralning(latitud, t_manad, nN, year_len)


def _klamp01(x: float) -> float:
    v = float(x)
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v
