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
astronomi, utan en enda kalibrerad konstant. De hör hemma här men införs
först när de har en läsare — fotoperioden kommer med florans ljusbudget.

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

# Termisk eftersläpning i månader. Havet lagrar värme och släpper den sent, så
# den varmaste månaden ligger efter solståndet — två månader vid kusten, en i
# inlandet. Det är samma tröghet som styr amplituden, sedd i tidsdomänen.
_LAG_MARITIME: float = 2.0
_LAG_CONTINENTAL: float = 1.0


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


def faseftersläpning(kontinentalitet: float) -> float:
    """Termisk eftersläpning i månader, mellan sol och temperatur."""
    k = _klamp01(kontinentalitet)
    return _LAG_MARITIME + (_LAG_CONTINENTAL - _LAG_MARITIME) * k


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
        f"  eftersläpning {faseftersläpning(kontinentalitet):.1f} mån"
    )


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
    delta = math.radians(OBLIQUITY_DEG) * math.sin(2.0 * math.pi * frac)  # ekv. 24
    x = -math.tan(phi) * math.tan(delta)
    ws = math.acos(max(-1.0, min(1.0, x)))                            # ekv. 25
    ra = (24.0 * 60.0 / math.pi) * SOLKONSTANT_MJ_M2_MIN * dr * (
        ws * math.sin(phi) * math.sin(delta)
        + math.cos(phi) * math.cos(delta) * math.sin(ws))             # ekv. 21
    return max(0.0, ra)


def globalstralning(latitud: float, t_manad: float, solskenskvot: float,
                    year_len: float = 12.0) -> float:
    """Strålningen vid marken, MJ per m² och dygn, Ångström (FAO-56 ekv. 35)."""
    nN = _klamp01(solskenskvot)
    return (ANGSTROM_A + ANGSTROM_B * nN) * extraterrestrisk_stralning(latitud, t_manad, year_len)


def _klamp01(x: float) -> float:
    v = float(x)
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v
