# phenotype.py
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def _sigmoid(x: float) -> float:
    """
    Logistisk funktion på en skalär.

    Ren python och inte numpy: `np.clip` plus `np.exp` på ett enda tal kostar
    4,42 µs mot 0,116 µs, alltså trettioåtta gånger mer, och funktionen anropas
    tio gånger per floraetablering via `_init_flora_slot`. Vid trettiotusen
    plantor stod den för 6,6 procent av hela ticken. Resultatet är bitidentiskt
    — båda vägar går till libm:s exp.
    """
    v = float(x)
    if v < -8.0:
        v = -8.0
    elif v > 8.0:
        v = 8.0
    return 1.0 / (1.0 + math.exp(-v))


def _lerp(a: float, b: float, u: float) -> float:
    return float(a) + (float(b) - float(a)) * float(u)


def _get_trait(traits: np.ndarray | None, i: int, default: float = 0.0) -> float:
    if traits is None:
        return float(default)
    if i < 0 or i >= int(traits.shape[0]):
        return float(default)
    return float(traits[i])


@dataclass(frozen=True)
class Phenotype:
    # Life history (A)
    A_mature: float
    repro_rate: float
    E_repro_min: float
    repro_cost: float
    M_repro_min: float

    # Metabolism + aging via damage (no internal clock)
    metabolism_scale: float
    susceptibility: float
    stress_per_drain: float
    repair_capacity: float
    reserve_cap: float
    fast_frac: float
    n_pool_cap_frac: float
    frailty_gain: float
    E_rep_min: float

    # Children
    child_E_fast: float
    child_E_slow: float
    child_Fg: float
    child_M: float   # kullens TOTALA massa; massa per unge är child_M / litter
    litter: float    # antal ungar kullen delas på; se _T_LITTER

    # Genetiskt tillväxtprogram
    M_target: float

    # Kostpreferens: 0=herbivore, 0.5=generalist, 1=scavenger
    diet: float

    # Predation: benägenhet att attackera levande byten (0=fredsam, 1=rovdjur)
    predation: float

    # Nätverksarkitektur — dolda lagrets bredder (diskreta steg, genetiskt bestämda)
    # Evolution väljer kapacitet mot energikostnad: small=billig+snabb, large=dyr+kraftfull
    hidden_1: int   # bredd på lager 1
    hidden_2: int   # bredd på lager 2

    # Placeholders / later
    sociability: float
    mobility: float
    cold_aversion: float
    breed_phase: float
    breed_sync: float
    breed_pull: float
    sense_strength: float

    # Vävnadens strukturandel. Body behöver den för katabolismens utbyte och
    # för kadavrets sammansättning; utan den skulle fysiologin få gissa sin
    # egen komposition ur en konstant.
    structure: float = 0.25
    # Härledd ur strukturandelen, inte ett eget locus. Se
    # `buoyancy_from_structure`.
    buoyancy: float = 0.0


# ---- Fixed trait indices (explicit + stable) ----
_T_A_MATURE        = 0
_T_P_REPRO         = 1
_T_E_REPRO_MIN     = 2
_T_REPRO_COST      = 3

_T_METAB           = 4
_T_SUSC            = 5
_T_STRESS_PER_D    = 6
_T_REPAIR_CAP      = 7
_T_FRAILTY_GAIN    = 8

_T_RISK_AV         = 9   # locus utan läsare; fenotypens `risk_aversion` togs bort i 0480
_T_SOC             = 10
_T_MOB             = 11

_T_CHILD_E_FAST    = 12
_T_CHILD_E_SLOW    = 13
_T_CHILD_FG        = 14
_T_COLD_AV         = 15

_T_E_REP_MIN       = 16
_T_SENSE           = 17

_T_CHILD_M         = 18
_T_M_REPRO_MIN     = 19
_T_M_TARGET        = 20   # genetiskt bestämd vuxenmassa
_T_DIET            = 21   # 0=ren herbivore, 1=ren scavenger
_T_PREDATION       = 22   # vapnet: storlek och skärpa; bärs som vävnad sedan 0240
_T_HIDDEN_1        = 23   # bredd på första dolda lagret
_T_HIDDEN_2        = 24   # bredd på andra dolda lagret

# ---- Shared organism trait block (phase 2+) ----
# Dessa loci är avsedda att vara gemensamma på organismnivå.
# Alla system behöver inte använda alla loci.
_T_AUTOTROPHY      = 25
_T_GROWTH          = 26
_T_ADULT_MASS      = 27
_T_TEMP_OPT        = 28
_T_TEMP_WIDTH      = 29
_T_SEXUAL_MODE     = 30
_T_DISPERSAL       = 31

# Gemensamt för flora och fauna: andel av vävnaden som är segt bärande material
# — lignin och cellulosa hos växter, kitin och ben hos djur — mot lättomsatt
# protein, socker och fett. Samma tal beskriver båda ontologierna.
_T_STRUCTURE       = 32

# Näringsupptagets effektivitet. Eget locus, inte härlett ur autotrofin.
# Neutralt locus sedan 0553. Det bar näringsupptagets effektivitet
# (`uptake_capacity`), som skalade rotareans tak; sedan 0552 sätter
# rötternas längd och vattnet upptaget (beslut 14), och egenskapen har
# ingen läsare. Locuset står kvar, initierat som förut, så att genomets
# layout och såddens slumptal är oförändrade.
_T_UPTAKE          = 33

# Reservkapacitet: hur mycket energi organismen kan bära som mobiliserbar
# reserv, i joule per kilo kroppsmassa. Var konstanten AP.E_cap_per_M.
_T_RESERVE         = 34

# Propagulmassa i absoluta tal. Var tidigare en fast andel av moderns
# vuxenmassa, vilket är både orimligt — ett träd på 44 kg gav ett frö på 4,4 —
# och skalfritt, så att storleksaxeln bara kunde falla. Det här är det enda
# locus som tillkommer i serien; `_T_DISPERSAL` och `_T_GROWTH` bytte jobb.
_T_SEED_MASS       = 35

# Rotandel: hur stor del av tillväxten som går till rot i stället för skott.
# Den enda mekanism som kan uttrycka balansen mellan två begränsande resurser,
# och två begränsande resurser existerar först sedan 0061. Båda ändarna är
# dödliga — ingen rot ger ingen kväveupptagning, inget skott ingen kolfixering
# — så ett inre optimum följer av mekaniken och inte av parametrarna.
# Funktionell jämvikt: Brouwer 1963; Bloom, Chapin & Mooney 1985.
_T_ROOT_ALLOC      = 36

# Mognadströskel: vid vilken andel av sin vuxenmassa plantan börjar reproducera
# sig. Den enda mekanism som kan uttrycka generationstid. Tidskostnaden faller
# ut ur tillväxthastighet och målstorlek och kodas inte: örten når sin lilla
# tröskel på månader, det vedartade sin stora på decennier.
#
# Evolverbar och inte konstant, av ett skäl utöver flexibilitet: en hårdkodad
# tröskel kan sterilisera en population, vilket den gjorde i w1 där
# medianplantan låg på en sjundedel av `0,20 · vuxenmassa`. En linje som inte
# kan reproducera sig försvinner omedelbart, så felläget blir strukturellt
# omöjligt.
_T_MATURITY        = 37

# Säsongsbunden parning. Två loci: när på året och hur snävt.
#
# Beredskapen är i dag asynkron — varje individ blir redo på sin egen
# tidtabell. Uppmätt i p97 var 14,8 procent av agenttickarna reproduktivt
# klara, och två djur måste vara det *samtidigt*: 0,148² = 2,2 procent, innan
# de ens ska hitta varandra. Det är kvadreringen som dödar reproduktionen.
#
# Grindas beredskapen till en period blir alla redo samtidigt. Ett
# tvåmånadersfönster ger 1,0² × 2 = 2,0 månadsekvivalenter per år mot dagens
# 0,148² × 12 = 0,26 — ungefär åtta gånger fler tillfällen.
#
# `breed_phase` är fasen i årscykeln, `breed_sync` skärpan. Vid skärpa noll är
# grinden konstant ett, alltså dagens asynkrona beteende — nuvarande läge är en
# punkt i rummet snarare än något som tas bort.
#
# Avvägningen är verklig: en strikt säsongsparare som missar fönstret väntar
# ett år. Ju snävare synkronisering, desto större vinst i mötesfrekvens och
# desto större risk att individen inte är i kondition just då.
_T_BREED_PHASE     = 38
_T_BREED_SYNC      = 39

# Social synkronisering av häckningsfasen.
#
# Spridningen i `breed_phase` är ±0,19 år mot ett fönster på 2,7 månader vid
# skärpa 3 — spridningen är alltså **större än fönstret**, och bara halva
# överlappningen återstår: 10,9 procent mot de 22 som identiska faser skulle
# ge. Att stänga glappet genom smalare spridning eller bredare fönster är
# kalibrering.
#
# Social synkronisering av brunst är väldokumenterad hos får, getter, möss och
# flera flockdjur: kemisk signalering mellan individer som ofta är nära drar
# gruppens honor mot en gemensam cykel. Affinitetsmatrisen är precis den
# viktning det ska ske över — ett djur drar sin fas mot dem det verkligen
# umgås med, inte mot vem som helst som passerar.
#
# Locus behåller individens *anlag*; det som styr grinden är anlaget plus
# flockdragningen. Tre saker som kalibrering inte kan ge: synkroniseringen
# blir lokal, så varje flock konvergerar mot sin egen fas och två flockar i
# olika delar av världen får reproduktiv isolering; slingan är
# självförstärkande, eftersom de som synkroniserar får fler parningar och
# avkomman ärver dragningen; och avvägningen finns inbyggd, eftersom stark
# dragning betyder att man följer flocken även när dess fas är dålig för den
# egna konditionen — och en ensam individ med hög dragning har ingen att dra
# mot.
_T_BREED_PULL      = 40

# Andelen av assimilerad massa som går till den snabba reserven. Resten blir
# späck.
#
# Poolerna fick olika egenskaper i 0157 och 0158 — `M_slow` mobiliseras med tak
# och isolerar — och först då finns en avvägning att selektera på. Axeln är
# självbegränsande åt båda håll: för mycket snabbt ger ingen vinterbuffert och
# ingen isolering, för mycket långsamt ger en varm kropp som är trög att växa
# och föröka sig, eftersom både tillväxt och dräktighet drar ur reserven och
# `M_slow` bara släpper `slow_mobil_frac · dt` per steg.
#
# Därför behövs inget tak: överdriften straffar sig själv i båda riktningarna.
_T_FAST_FRAC       = 41

# **Kullstorleken.** Den saknades helt, och det gjorde reproduktionen till en
# axel med bara en sida: en förälder kunde välja hur mycket den investerade,
# aldrig hur investeringen delades.
#
# Följden var ett demografiskt tak. En unge per parning och en parning per
# avsvalning gav två till tre kullar per liv, alltså ett strukturellt tak på
# **en till tre avkommor**. Uppmätt utfall var 0,25 per individ mot 1,0 som
# krävs för att hålla ett bestånd — tre fjärdedelar förlorade per generation,
# i varje version som mätts.
#
# **`child_M` blir kullens totala massa, och `litter` delar den.** Massan per
# unge är `child_M / litter`. Det är den viktiga skillnaden mot att låta antalet
# multiplicera en fast ungmassa: totalen är oförändrad, så dräktighetens längd,
# energikostnaden och avsvalningen ligger kvar där 0178 satte dem. Den andra
# formen prövades och gav en total fetal massa på 1,02 kg i en 1,2-kilos kropp,
# dräktighet på tolv månader och **noll födslar i tre frön av tre**.
#
# Uppmätt blir massan per unge då 0,095 kg mot en vuxenmassa på 1,93, alltså
# **4,9 procent** — mitt i vad en nyfödd hos ett litet däggdjur väger, två till
# sex procent. Det är första gången talet ligger rätt: med en unge per kull var
# den 16 procent i median och över halva vuxenmassan för åtta procent av
# populationen.
#
# **Avvägningen är verklig åt båda hållen.** Fler ungar kostar ingenting extra i
# massa, energi eller tid — men var och en föds mindre, och en liten unge har
# högre massspecifik ämnesomsättning, mindre reserv och längre väg till
# vuxenmassa via `growth_curve_mass`. r och K blir ett val där kostnaden ligger
# i ungdödligheten och inte i investeringen.
_T_LITTER          = 42

# **Index 43: frönas groningströskel (P13 G1).** Floran uttrycker locuset som
# Ψb50, medianen av den basvattenpotential under vilken ett moget frö inte gror
# (Bradford 2002, refs/bradford-2002.pdf, ekv. 9). Faunan läser det
# inte. Locuset bar `bearer_p` till 0239 och var sedan reserverat; ingen
# läsare fanns, så genomets längd och grundarnas dragningar är oförändrade.
# Floran initierar det med standardintervallet, likformigt över hela
# skalan med medel −1,2 MPa (`GROBAS_MIN`, `GROBAS_MAX`).
_T_GROBAS          = 43

# **Kväveförrådets storlek.** Hur mycket kväve kroppen kan bära mellan
# måltider, som andel av den magra torrsubstansen.
#
# Förrådet var konstanten `N_POOL_CAP_FRAC = 0,02`, alltså bara den fria
# aminosyrapoolen. Uppmätt rymde den **två tick**, och 58–80 procent av det
# intagna kvävet deaminerades bort samma steg som det åts — ett djur kunde
# inte bära kväve från en proteinrik måltid till nästa, medan energin gick att
# lagra i veckor. De två valutorna hade alltså helt olika tidshorisont utan att
# något i fysiologin sa att de skulle ha det.
#
# Verkliga djur har två kvävelager. Den fria poolen är liten, ~1–2 procent av
# kroppsproteinet, men **labilt kroppsprotein** — lever, tarmslemhinna,
# plasmaproteiner — omsätts snabbt och mobiliseras vid kvävebrist utan att
# funktionen tar skada. Storleksordningen är fem till tio procent av
# kroppsproteinet. Locus spänner därför från den fria poolen ensam till fri
# pool plus en labil depå.
#
# **Avvägningen ligger i att depån är vävnad.** Labilt protein är hydratiserat
# som all annan mager vävnad och bärs därför i `M_wet`: det kostar basal,
# rörelse och värmeförlust som vilken kropp som helst. Vid taket 0,10 är
# kroppen tio procent tyngre och basalmetabolismen sju procent högre, varje
# tick, mot en buffert som räcker tio gånger längre. Ett djur i en kväverik
# nisch vinner på en liten depå, ett i en kvävefattig på en stor — och det är
# floran som avgör vilken nisch det är, inte en konstant.
_T_N_POOL          = 44

# Skottets höjd (0344, docs/vaxternas-livscykel.md 10.11b–c). Bara floran
# uttrycker den: höjden ett skott byggs för, log-likformigt mellan
# `SKOTT_HOJD_MIN` och `SKOTT_HOJD_MAX`. Florans strukturandel följer av den
# (`skott_struktur`) och läses inte längre ur `_T_STRUCTURE`, som floran bär
# neutralt.
_T_SKOTT_HOJD      = 45

# **Blomningen (P13 B1, 0505; docs/vaxternas-livscykel.md 4.2).** Tre loci som
# bara floran uttrycker. Plantans utvecklingsklocka är Wilczeks fototermiska
# klocka (Wilczek m.fl. 2009, refs/wilczek-2009.pdf och
# -som.pdf, ekv. 3–5): gradtimmar dagtid gånger dagslängdens brutna linje.
# - 46: `D_SD`, takten under kort dag relativt lång dag. 1 är okänslig för
#   dagslängden, under 1 en långdagsväxt (Wilczek: 0,63–0,69), över 1 en
#   kortdagsväxt.
# - 47: tröskeln, graddygn dagtid till blomningen, log-likformigt.
# - 48: blomningsfönstrets längd i dygn.
# Genomet växte från 46 till 49; grundarna drar alla tre likformigt.
_T_BLOM_DSD        = 46
_T_BLOM_TROSKEL    = 47
_T_BLOM_FONSTER    = 48
# Blomningens vattengrind (P13 B2, beslut 9a, 0559; docs/vaxternas-livscykel.md
# 4.2): genomet växte från 49 till 51.
# - 49: vikten w, 0–1, sannolikheten att en anlagd knopp väntar på vattnet.
#   Grundarna dras kring 0 (`BLOM_VATTENVIKT_INIT`).
# - 50: torrgränsen S i MPa, −1,5 till −0,2, linjärt.
_T_BLOM_VATTENVIKT = 49
_T_BLOM_TORRGRANS  = 50

@dataclass(frozen=True)
class PhenoRanges:
    # maturity
    # Säsongsparning. `breed_phase` är en **förskjutning** mot årets
    # temperaturtopp, inte en absolut fas i cykeln.
    #
    # Som absolut fas var locus fritt och pekade var som helst i året. Två djur
    # fick därmed oberoende fönster, och grinden blev ett filter i stället för
    # en synkronisering: om var och en är i säsong en fjärdedel av året och
    # faserna är oberoende är sannolikheten att två är det samtidigt en
    # sextondel — sämre än den asynkrona utgångspunkten den skulle förbättra.
    # Uppmätt i p108: 75 födslar mot p96:s 211-862, med allt annat lika eller
    # bättre.
    #
    # I naturen är häckningstiden inte en godtycklig fas utan låst till att
    # ungarna ska födas när fodret är rikligt, och djuret läser en signal —
    # dagslängd eller temperatur — som är gemensam för alla i samma trakt.
    # Synkroniseringen uppstår då gratis: alla läser samma värld, och ingen
    # delad genetik behövs. Två djur på samma latitud får samma säsong även om
    # de aldrig träffats; två på olika latitud får olika, vilket är biologiskt
    # riktigt och ger rumslig struktur på köpet.
    #
    # Kvar att evolvera är förskjutningen: rätt läge beror på dräktighetstid
    # och på när floran faktiskt producerar, vilket djuret inte vet i förväg.
    # Intervallet spänner en fjärdedels år åt vardera hållet kring toppen.
    breed_offset_min: float = -0.25
    breed_offset_max: float = 0.25

    # Andel av avståndet till flockens fas som stängs per observation.
    breed_pull_min: float = 0.0
    breed_pull_max: float = 0.20

    breed_sync_min: float = 0.0
    breed_sync_max: float = 6.0    # von Mises-liknande skärpa; 0 = ingen säsong

    A_mature_min: float = 5.0
    A_mature_max: float = 20.0   # var 40.0 — kortare mognadsperiod relativt livslängden

    # reproduction
    repro_rate_min: float = 1.00
    repro_rate_max: float = 2.50

    # reproduction
    E_repro_min_min: float = 0.05   # var 0.10
    E_repro_min_max: float = 0.25   # var 0.40 — sänkt så att mean_R≈0.33 räcker
    
    repro_cost_min: float = 0.01
    repro_cost_max: float = 0.05    # sänkt tak — extra cost vid födseln (var 0.08)

    # metabolism + damage/repair
    metabolism_min: float = 0.85
    metabolism_max: float = 1.15

    susceptibility_min: float = 0.70
    susceptibility_max: float = 1.40

    stress_per_drain_min: float = 0.01
    stress_per_drain_max: float = 0.05

    # Reservkapacitet i J/kg kroppsmassa. 0,5e6 är ungefär 5 % av
    # kroppsmassan som mobiliserbar reserv, 4,0e6 är drygt 40 % — magert
    # respektive vinterfett. Att bära reserven kostar, eftersom den räknas
    # in i M_carry och därmed i basal, rörelse och värmeförlust.
    # Spännvidden runt det gamla hårdkodade 0,85. Nedre änden gör späcket till
    # huvudpoolen, övre nästan renodlar den snabba.
    fast_frac_min: float = 0.50
    fast_frac_max: float = 0.95

    # **Reservens tak, i joule per kilo stomme.** `M` innehåller inte reserven,
    # så talet är fett i förhållande till kroppens ram och inte till hela
    # kroppen. Omräknat med `E_labile_J_per_kg = 9,302e6`:
    #
    #     reserve_cap   kg reserv per kg stomme   andel av hela kroppen
    #     0,5e6              0,054                      5,1 %
    #     4,0e6              0,430                     30,1 %
    #     1,1e7              1,183                     54,2 %
    #
    # Verkliga tal: en liten icke-dvalande gnagare bär fem till femton procent
    # fett, en jordekorre före dvala omkring fyrtio, och en sjusovare eller en
    # flyttfågel före resan femtio till sextio. Taket sätts därför vid
    # **femtiofyra procent** — den fetaste vilda kroppen, med lite marginal —
    # så att en dvalande strategi är nåbar utan att vara påbjuden. Golvet lämnas
    # där det är: fem procent är en mager gnagare, och det är rätt undre ände.
    #
    # Det gamla taket, 30 procent, motsvarar en jordekorre. Det hade räckt om
    # det gällt — men **taket enforcerades bara en gång per tick**, i
    # `Body.step`, och aptiten tog ingen hänsyn till återstående utrymme.
    # Uppmätt bar djuren i praktiken 1,3 till 3,7 gånger sitt nominella tak
    # mellan passen, alltså upp till 61 procent av kroppen som fett, och
    # `Body.step` slängde överskottet. Nominellt tak och verklig kapacitet var
    # två olika tal.
    #
    # När aptiten begränsas till det som får plats faller den dolda
    # kapaciteten bort, och taket måste bära vad det säger att det bär. Vid
    # 1,1e7 räcker reserven 45 tick, alltså **28 dygn** av underhåll, mot
    # tio vid det gamla.
    reserve_cap_min: float = 0.5e6
    reserve_cap_max: float = 1.1e7

    # Kväveförrådet som andel av den magra torrsubstansen; se `_T_N_POOL`.
    # Golvet är den fria aminosyrapoolen ensam, taket fri pool plus en labil
    # proteindepå på nio procent.
    n_pool_cap_min: float = 0.01
    n_pool_cap_max: float = 0.10

    # **Omsättningskapaciteten, andel av behovet (0227).**
    #
    # Locus bytte innebörd i 0226: det var en absolut reparationstakt i enheter
    # `D` per månad, och är nu **andelen av den proteinomsättning kroppen
    # behöver**. Intervallet 0,10–1,50 följde med oförändrat och betydde därför
    # plötsligt något annat — ett värde under ett är ett djur som kroniskt
    # underhåller sig själv för lite.
    #
    # Uppmätt i 0226 slog det igenom direkt: i `liten6`, med fyrtio grundare,
    # dog beståndet ut inom 22 respektive 28 månader i två frön av tre, eftersom
    # halva grundaruppsättningen drogs under 0,9 och alltså var icke-livsduglig
    # från början. I `f6-256` med åttio grundare hann selektionen arbeta.
    #
    # Golvet härleds ur livscykeln. Åldrandeklockan vid kapaciteten `c < 1` är
    # `1 / (Φ · (1 − c·(1 − f_irr)))`, och den måste räcka till mognad plus en
    # dräktighet för att genotypen ska kunna föra sig vidare alls:
    #
    #     kapacitet   tid till A = 1
    #       0,85          6,9 mån      hinner inte mogna
    #       0,90         10,3          knappt, bara för den tidigast mogna
    #       0,95         20,0          mognad (median 12) plus dräktighet (2)
    #       0,97         32,1
    #
    # 0,95 är alltså den snabbaste åldrandeklocka som fortfarande låter
    # medianindividen reproducera sig — under den är genotypen inte en strategi
    # utan ett dödfall.
    #
    # Taket sätts över det uppmätta optimumet. Ovanför ett äts kapaciteten upp
    # av slitaget i stället, och `ln(c)/(repair_W_decay · wear_a0)` ger antalet
    # månader innan nedgången börjar: 13,8 vid 1,281 och 26,1 vid 1,60. 0226
    # mätte jämvikten till **1,281**, som därmed ligger mitt i det nya
    # intervallet i stället för i nedre tredjedelen av det gamla.
    repair_capacity_min: float = 0.95
    repair_capacity_max: float = 1.60

    frailty_gain_min: float = 0.0
    frailty_gain_max: float = 3.0

    E_rep_min_min: float = 0.00
    E_rep_min_max: float = 0.35

    # children
    # Energi till barnet: fraktion av barnets Ecap som föräldern betalar.
    child_E_fast_min: float = 0.05   # var 0.10
    child_E_fast_max: float = 0.40   # var 0.70 — sänkt tak
    child_E_slow_min: float = 0.05   # var 0.10
    child_E_slow_max: float = 0.40   # var 0.70 — sänkt tak
    child_Fg_min: float = 0.00
    child_Fg_max: float = 0.40

    # Barnets massa vid födseln.
    # Kompromiss: litet nog att kosta föräldern rimligt, stort nog att överleva.
    # Kullens totala massa som **andel av vuxenmassan** — reproduktiv
    # ansträngning. Vid `M_target = 2,0` ger spannet 0,16–0,40 kg, alltså exakt
    # de absoluta talen som stod här. Ett verkligt litet däggdjur investerar tio
    # till tjugofem procent per kull; åtta till tjugo ligger i det spannet.
    child_frac_min: float = 0.08
    child_frac_max: float = 0.20

    # Kullstorlekens spann. Nedre änden är en unge, alltså dagens beteende som
    # specialfall och inte som borttaget. Vid övre änden och minsta investering
    # blir massan per unge 0,16/6 = 0,027 kg, vilket är 1,4 procent av en
    # medelvuxen — under det verkliga spannet och därmed en unge som knappt
    # klarar sig. Det är avsikten: taket ska hållas tillbaka av ungdödlighet och
    # inte av en gräns.
    #
    # Talet är kontinuerligt i genomet och avrundas stokastiskt vid befruktning,
    # så att selektionen kan finjustera mellan heltalen. Se
    # `Population._kullstorlek`.
    litter_min: float = 1.0
    litter_max: float = 6.0

    cold_aversion_min: float = 0.0
    cold_aversion_max: float = 1.0

    # Reproduktions-mass-tröskel.
    # Genetiskt bestämd vuxenmassa
    # Brett intervall — evolution hittar r- och K-strateger
    M_target_min: float = 0.20
    M_target_max: float = 4.00

    # Kostpreferens — brett intervall för maximal nischuppdelning
    diet_min: float = 0.0
    diet_max: float = 1.0

    # Predation — brett för att ge evolution chans att hitta rovdjur
    predation_min: float = 0.0
    predation_max: float = 1.0

    # Fortplantningsmassa som **andel av vuxenmassan**. Vid `M_target = 2,0`
    # ger spannet 0,30–0,90 kg, alltså exakt de absoluta talen som stod här.
    M_repro_frac_min: float = 0.15
    M_repro_frac_max: float = 0.45

    # Nätverksarkitektur — tillåtna bredder för dolda lager.
    # Diskreta steg via snap-funktion i derive_pheno.
    # sigmoid(0)=0.5 → lerp(8,40)=24 → snap=24 (logisk default/mittenvärde).
    # Med logit-initialisering täcks hela spannet 8-40 uniformt.
    # Min 8 → mycket litet och billigt; max 40 → kraftfullt men metabolt dyrt.
    hidden_min: int = 8
    hidden_max: int = 40

def derive_pheno(traits: np.ndarray | None, R: PhenoRanges = PhenoRanges()) -> Phenotype:
    u_mature   = _sigmoid(_get_trait(traits, _T_A_MATURE))
    u_prepro   = _sigmoid(_get_trait(traits, _T_P_REPRO))
    u_emin     = _sigmoid(_get_trait(traits, _T_E_REPRO_MIN))
    u_cost     = _sigmoid(_get_trait(traits, _T_REPRO_COST))

    u_metab    = _sigmoid(_get_trait(traits, _T_METAB))
    u_susc     = _sigmoid(_get_trait(traits, _T_SUSC))
    u_spd      = _sigmoid(_get_trait(traits, _T_STRESS_PER_D))
    u_rep      = _sigmoid(_get_trait(traits, _T_REPAIR_CAP))
    u_frail    = _sigmoid(_get_trait(traits, _T_FRAILTY_GAIN))

    u_soc      = _sigmoid(_get_trait(traits, _T_SOC))
    u_mob      = _sigmoid(_get_trait(traits, _T_MOB))

    u_cef      = _sigmoid(_get_trait(traits, _T_CHILD_E_FAST))
    u_ces      = _sigmoid(_get_trait(traits, _T_CHILD_E_SLOW))
    u_cfg      = _sigmoid(_get_trait(traits, _T_CHILD_FG))

    u_cold     = _sigmoid(_get_trait(traits, _T_COLD_AV))
    u_erep     = _sigmoid(_get_trait(traits, _T_E_REP_MIN))
    u_sense    = _sigmoid(_get_trait(traits, _T_SENSE))

    # NEW
    u_childM   = _sigmoid(_get_trait(traits, _T_CHILD_M))

    u_mrepro   = _sigmoid(_get_trait(traits, _T_M_REPRO_MIN))
    u_Mtarget  = _sigmoid(_get_trait(traits, _T_M_TARGET))
    u_diet       = _sigmoid(_get_trait(traits, _T_DIET))
    u_predation  = _sigmoid(_get_trait(traits, _T_PREDATION))

    # Arkitektur-traits: kontinuerligt u → diskret bredd med steg om 4.
    # round-till-närmaste-4 ger jämna storlekar och begränsar antalet
    # unika ParamBank-nycklar (viktigt för batch-prestanda).
    u_h1 = _sigmoid(_get_trait(traits, _T_HIDDEN_1, default=0.0))
    u_h2 = _sigmoid(_get_trait(traits, _T_HIDDEN_2, default=0.0))

    def _snap_hidden(u: float, lo: int, hi: int) -> int:
        raw = _lerp(float(lo), float(hi), u)
        snapped = int(round(raw / 4.0)) * 4
        return max(lo, min(hi, snapped))

    hidden_1 = _snap_hidden(u_h1, int(R.hidden_min), int(R.hidden_max))
    hidden_2 = _snap_hidden(u_h2, int(R.hidden_min), int(R.hidden_max))

    # **Livshistoriens massor är andelar av vuxenmassan, inte absoluta tal.**
    #
    # `M_target` spänner 0,2–4,0 kg, alltså tjugo gångers skillnad i kroppsstorlek.
    # `child_M` och `M_repro_min` var absoluta och oberoende av den:
    #
    #   en kropp med `M_target = 0,20` skulle investera 0,16–0,40 kg i en kull,
    #   alltså upp till **tvåhundra procent av sin egen vuxenmassa**, och nå
    #   fortplantningsmassan 0,3–0,9 kg först efter att ha passerat den. Den kan
    #   aldrig reproducera sig.
    #
    #   en kropp med `M_target = 4,00` investerar fyra till tio procent och
    #   mognar vid åtta till tjugotvå. Den har det för lätt.
    #
    # Uppmätt investerade åtta procent av populationen mer än halva sin egen
    # vuxenmassa i en kull. Kroppsstorleken var därmed inte en livshistorie-
    # strategi utan bara en underhållskostnad — den gav ingen billigare
    # reproduktion tillbaka.
    #
    # Andelarna är valda så att medianen ligger kvar där de absoluta talen låg
    # vid `M_target ≈ 2,0`, alltså **bevarad storlek, rättad form**. Vad de
    # faktiskt bör vara är en egen fråga: ett verkligt däggdjur föder vid sextio
    # till åttio procent av vuxenmassan, inte vid tjugofem.
    M_target = float(_lerp(R.M_target_min, R.M_target_max, u_Mtarget))

    return Phenotype(
        A_mature=float(_lerp(R.A_mature_min, R.A_mature_max, u_mature)),
        repro_rate=float(_lerp(R.repro_rate_min, R.repro_rate_max, u_prepro)),
        E_repro_min=float(_lerp(R.E_repro_min_min, R.E_repro_min_max, u_emin)),
        repro_cost=float(_lerp(R.repro_cost_min, R.repro_cost_max, u_cost)),
    
        # NEW
        M_repro_min=float(M_target * _lerp(R.M_repro_frac_min, R.M_repro_frac_max, u_mrepro)),
        M_target=M_target,
    
        metabolism_scale=float(_lerp(R.metabolism_min, R.metabolism_max, u_metab)),
        susceptibility=float(_lerp(R.susceptibility_min, R.susceptibility_max, u_susc)),
        stress_per_drain=float(_lerp(R.stress_per_drain_min, R.stress_per_drain_max, u_spd)),
        repair_capacity=float(_lerp(R.repair_capacity_min, R.repair_capacity_max, u_rep)),
        reserve_cap=float(_lerp(R.reserve_cap_min, R.reserve_cap_max,
                                _sigmoid(_get_trait(traits, _T_RESERVE)))),
        fast_frac=float(_lerp(R.fast_frac_min, R.fast_frac_max,
                              _sigmoid(_get_trait(traits, _T_FAST_FRAC)))),
        n_pool_cap_frac=float(_lerp(R.n_pool_cap_min, R.n_pool_cap_max,
                                    _sigmoid(_get_trait(traits, _T_N_POOL)))),
        litter=float(_lerp(R.litter_min, R.litter_max,
                           _sigmoid(_get_trait(traits, _T_LITTER)))),
        frailty_gain=float(_lerp(R.frailty_gain_min, R.frailty_gain_max, u_frail)),
        E_rep_min=float(_lerp(R.E_rep_min_min, R.E_rep_min_max, u_erep)),
    
        child_E_fast=float(_lerp(R.child_E_fast_min, R.child_E_fast_max, u_cef)),
        child_E_slow=float(_lerp(R.child_E_slow_min, R.child_E_slow_max, u_ces)),
        child_Fg=float(_lerp(R.child_Fg_min, R.child_Fg_max, u_cfg)),
        child_M=float(M_target * _lerp(R.child_frac_min, R.child_frac_max, u_childM)),
    
        sociability=float(u_soc),
        mobility=float(u_mob),
        cold_aversion=float(_lerp(R.cold_aversion_min, R.cold_aversion_max, u_cold)),
        breed_phase=float(_lerp(R.breed_offset_min, R.breed_offset_max,
                                _sigmoid(_get_trait(traits, _T_BREED_PHASE)))),
        breed_pull=float(_lerp(R.breed_pull_min, R.breed_pull_max,
                               _sigmoid(_get_trait(traits, _T_BREED_PULL)))),
        breed_sync=float(_lerp(R.breed_sync_min, R.breed_sync_max,
                               _sigmoid(_get_trait(traits, _T_BREED_SYNC)))),
        sense_strength=float(u_sense),
        diet=float(_lerp(R.diet_min, R.diet_max, u_diet)),
        predation=float(_lerp(R.predation_min, R.predation_max, u_predation)),
        hidden_1=int(hidden_1),
        hidden_2=int(hidden_2),
        structure=float(structure_fraction(traits)),
        buoyancy=float(buoyancy_from_structure(structure_fraction(traits))),
    )


def phenotype_summary(p: Phenotype) -> dict[str, float]:
    return {
        "A_mature": float(p.A_mature),
        "repro_rate": float(p.repro_rate),
        "E_repro_min": float(p.E_repro_min),
        "repro_cost": float(p.repro_cost),
        "M_repro_min": float(p.M_repro_min),
        "M_target": float(p.M_target),
        "diet": float(p.diet),
        "predation": float(p.predation),
        "E_rep_min": float(p.E_rep_min),

        "metabolism_scale": float(p.metabolism_scale),
        "susceptibility": float(p.susceptibility),
        "stress_per_drain": float(p.stress_per_drain),
        "repair_capacity": float(p.repair_capacity),
        "reserve_cap": float(p.reserve_cap),
        "n_pool_cap_frac": float(p.n_pool_cap_frac),
        "frailty_gain": float(p.frailty_gain),

        "child_E_fast": float(p.child_E_fast),
        "child_E_slow": float(p.child_E_slow),
        "child_Fg": float(p.child_Fg),
        "child_M": float(p.child_M),   # NEW

        "sociability": float(p.sociability),
        "mobility": float(p.mobility),
        "cold_aversion": float(p.cold_aversion),
        "breed_phase": float(p.breed_phase),
        "breed_sync": float(p.breed_sync),
        "breed_pull": float(p.breed_pull),
        "sense_strength": float(p.sense_strength),
        "hidden_1": int(p.hidden_1),
        "hidden_2": int(p.hidden_2),
    }

def trait_unit(traits: np.ndarray | None, i: int, default: float = 0.0) -> float:
    return _sigmoid(_get_trait(traits, i, default))


def trait_lerp(
    traits: np.ndarray | None,
    i: int,
    lo: float,
    hi: float,
    default: float = 0.0,
) -> float:
    return _lerp(lo, hi, trait_unit(traits, i, default))


# ---------------------------------------------------------------------------
# Locusaccessorer — normaliserat uttryck i [0, 1]
# ---------------------------------------------------------------------------
# Dessa mappar locus -> normaliserat uttryck. De känner till locuskartan men
# inga skalor. Skalning till fysiska storheter sker i lagret nedanför.

def autotrophy_from_traits(traits: np.ndarray | None, default: float = 0.0) -> float:
    return trait_unit(traits, _T_AUTOTROPHY, default=default)


def growth_from_traits(traits: np.ndarray | None, default: float = 0.0) -> float:
    return trait_unit(traits, _T_GROWTH, default=default)


def adult_mass_from_traits(traits: np.ndarray | None, default: float = 0.0) -> float:
    return trait_unit(traits, _T_ADULT_MASS, default=default)


def temp_opt_from_traits(traits: np.ndarray | None, default: float = 0.0) -> float:
    return trait_unit(traits, _T_TEMP_OPT, default=default)


def temp_width_from_traits(traits: np.ndarray | None, default: float = 0.0) -> float:
    return trait_unit(traits, _T_TEMP_WIDTH, default=default)


def sexual_mode_from_traits(traits: np.ndarray | None, default: float = 0.0) -> float:
    return trait_unit(traits, _T_SEXUAL_MODE, default=default)


def dispersal_from_traits(traits: np.ndarray | None, default: float = 0.0) -> float:
    return trait_unit(traits, _T_DISPERSAL, default=default)


def maturity_from_traits(traits: np.ndarray | None, default: float = 0.3) -> float:
    return trait_unit(traits, _T_MATURITY, default=default)


def root_alloc_from_traits(traits: np.ndarray | None, default: float = 0.5) -> float:
    return trait_unit(traits, _T_ROOT_ALLOC, default=default)


def seed_mass_from_traits(traits: np.ndarray | None, default: float = 0.5) -> float:
    return trait_unit(traits, _T_SEED_MASS, default=default)


def structure_from_traits(traits: np.ndarray | None, default: float = 0.0) -> float:
    return trait_unit(traits, _T_STRUCTURE, default=default)


# ---------------------------------------------------------------------------
# Strukturandel — gemensam för alla organismer
# ---------------------------------------------------------------------------

# --- Djurkroppens sammansättning ------------------------------------------
# Se docs/arkiv/sammansattning-och-vatten.md. Kroppens tillstånd är torrsubstans per
# komponent; den våta massan härleds med vattenhalterna nedan tills vattnet
# blir ett eget tillstånd (steg 4 i serien).
LEAN_DM_FRAC = 0.27            # mager vävnads torrsubstans (hydratisering 73 %)
GLYCOGEN_WATER_PER_KG = 3.0    # kg vatten per kg glykogen
ADIPOSE_LIPID_FRAC = 0.85      # lipidandel i fettväv
FETUS_DM_FRAC = 0.20           # fostrets torrsubstans
# Metaboliserbar energi per kg torrsubstans (Atwater; protein brutto 23,6 —
# skillnaden är urean och dess värme).
E_GLYCOGEN_J_PER_KG = 17.2e6
E_LIPID_J_PER_KG = 37.7e6
E_PROTEIN_J_PER_KG = 17.2e6
# Kväve per kg protein (Jones faktor 6,25). Fett och glykogen bär inget.
N_PER_KG_PROTEIN = 0.16
# Obligatorisk kväveförlust: Brodys ~2 mg N per kcal basalmetabolism.
ENDOGENOUS_N_PER_J = 4.8e-10
# Fria aminosyror som andel av den magra torrsubstansen. Verkliga djur bär
# ~1–2 % av kroppsproteinet som fri pool. Talet är förvalet för en kropp utan
# locus; storleken är ärftlig sedan 0222, se `n_pool_cap_frac` och `_T_N_POOL`.
N_POOL_CAP_FRAC = 0.02

# --- Laktationen ----------------------------------------------------------
# Mjölkens sammansättning är förbestämd och satt efter kaninmjölk, som är den
# koncentrerade typ ett litet däggdjur har: ~30 % torrsubstans, och av den
# 40 % protein, 45 % fett och 15 % laktos. Det ger 26,4 MJ per kg torrsubstans
# och ~7,9 MJ per kg färsk mjölk, vilket är kaninens uppmätta ~8.
MILK_DM_PROTEIN = 0.40
MILK_DM_FAT = 0.45
MILK_DM_CARB = 0.15
# Verkningsgrad från moderns reserv till mjölk (ARC: kl ≈ 0,6–0,7).
MILK_EFF = 0.65
# Mjölkens energiutbyte som mest, i gånger moderns basalmetabolism. Laktationen
# är den dyraste fasen hos ett litet däggdjur: 2–4 × basal på toppen.
MILK_MAX_X_BASAL = 2.0
# Honan mjölkar inte under den här andelen av sitt reservtak: modern töms inte
# på sin sista buffert för kullens skull.
MILK_MOTHER_FLOOR = 0.10
# **Avvänjningen är massbaserad.** Uppmätt med ett rent tidskriterium
# (0,15 · `A_mature`) avvandes ungen vid ~5 % av vuxenmassan och svalt sedan
# ihjäl: ett så litet djur sveper för liten yta för att försörja sig, och dog
# vid 4–6 månaders ålder med tom reserv. Verklig avvänjningsvikt hos
# smådäggdjur är 20–40 % av vuxenvikten, och modern avvänjer när ungen klarar
# sig själv — inte när klockan går ut. Tidstaket finns kvar som spärr, så att
# ett par som aldrig når massan inte diar i evighet.
WEAN_MASS_FRAC = 0.25
WEAN_FRAC_OF_A_MATURE = 0.60
# Mjölkradien i cellbredder. Ungen måste hålla sig hos modern under början av
# sitt liv; kommer den utanför upphör mjölken.
MILK_RADIUS_CELLS = 1.0


# --- Födans sammansättning och matsmältning (steg 2) ----------------------
# Se docs/arkiv/sammansattning-och-vatten.md. Växtens torrsubstans delas i labilt,
# jäsbar fiber (cellulosa och hemicellulosa) och lignin.
#
# Ligninandelen härleds ur strukturandelen: graden av vedartad struktur *är*
# lignininnehållet. Andelen av strukturen växer linjärt med `s`, så
# lignin = LIGNIN_SHARE_MAX·s². Vid `s` = 0,05 ger det 0,1 % av
# torrsubstansen (ungt gräs), vid 0,57 elva procent, och vid 0,85 tjugofem —
# ved ligger på 25–30 %.
LIGNIN_SHARE_MAX = 0.35
# Metaboliserbar energi i labil växtsubstans: socker, stärkelse och protein
# ligger alla kring 17 MJ/kg (Atwater).
E_FOOD_LABILE_J_PER_KG = 17.2e6
# Cellulosans förbränningsvärme. Jäsningen förlorar metan och jäsningsvärme.
E_FIBER_J_PER_KG = 17.5e6
FERMENTATION_LOSS = 0.20
# Uppehållstiden i tarmen för partiklar, MRT = 22,8 · M^0,297 h (M i kg).
# Källa: Müller m.fl. 2013, Comp. Biochem. Physiol. A 164: 129–140, tabell 5,
# OLS för arter under 10 kg (n = 36; exponentens 95 %-intervall 0,22–0,37),
# `refs/muller-2013.pdf`. Modellens djur väger 0,05–5 kg. Över hela
# materialet (77 arter, upp till elefant) är exponenten 0,16, så formeln ska
# inte förlängas till stora djur. Den ersätter 20 h · (M/2)^0,25 (0258), som
# var 25–30 % för kort.
RETENTION_H_COEF = 22.8
RETENTION_EXP = 0.297
# Jäsningens takt. **Kalibrerad**, inte uppmätt: satt så att jäst andel av
# fibern vid 2 kg blir 26 %, mot kaninens uppmätta 15–25 %. Det är samma mål
# som före 0258 (då 0,015/h vid 20 h); bara uppehållstiden bytte värde.
# 1 − exp(−k · 28,05 h) = 0,259  ->  k = 0,3 / 28,05 h.
FERM_RATE_PER_H = 0.3 / (RETENTION_H_COEF * 2.0 ** RETENTION_EXP)
# Tarmens torrsubstans, DMC = 0,028 · M^0,909 kg; se `tarm_torrsubstans_kg`.
TARM_DMC_COEF = 0.028
TARM_DMC_EXP = 0.909


def milk_energy_per_kg_dm() -> float:
    """Metaboliserbar energi per kg mjölktorrsubstans."""
    return (MILK_DM_PROTEIN * E_PROTEIN_J_PER_KG
            + MILK_DM_FAT * E_LIPID_J_PER_KG
            + MILK_DM_CARB * E_GLYCOGEN_J_PER_KG)


def milk_reserve_energy_per_kg_dm() -> float:
    """Den del av mjölkens energi som hamnar i ungens reserv (fett och laktos)."""
    return (MILK_DM_FAT * E_LIPID_J_PER_KG
            + MILK_DM_CARB * E_GLYCOGEN_J_PER_KG)


def lignin_fraction(structure: float) -> float:
    """Ligninets andel av torrsubstansen, härledd ur strukturandelen."""
    s = min(1.0, max(0.0, float(structure)))
    return LIGNIN_SHARE_MAX * s * s


def fiber_fraction(structure: float) -> float:
    """Jäsbar fiber som andel av torrsubstansen."""
    s = min(1.0, max(0.0, float(structure)))
    return max(0.0, s - lignin_fraction(s))


def retention_time_h(M_wet: float) -> float:
    """Uppehållstid i tarmen för partiklar, timmar (Müller m.fl. 2013)."""
    m = max(1e-9, float(M_wet))
    return RETENTION_H_COEF * m ** RETENTION_EXP


def tarm_torrsubstans_kg(M_wet):
    """
    Tarmens innehåll av torrsubstans, kg. Skalär eller array.

    DMC = 0,028 · M^0,909 (M i kg). Källa: Müller m.fl. 2013, tabell 5, OLS
    för arter under 10 kg (n = 36, exponentens 95 %-intervall 0,83–0,98),
    `refs/muller-2013.pdf`. Avläsningen ur Clauss m.fl. 2013 figur 6 ger
    samma nivå, 0,02–0,04 kg vid 1 kg.
    """
    return TARM_DMC_COEF * np.maximum(1e-9, M_wet) ** TARM_DMC_EXP


def tarmens_genomflode_kg(M_wet, dt_h, aD):
    """
    Taket på intaget av torrsubstans under `dt_h` timmar, kg.

    Müllers ekvation 7, `DMC = DMI · MRT · (aID + aD/2)`, löst för intaget:
    den smälta delen `aD` försvinner längs tarmen och ligger där i halva
    uppehållstiden, den osmälta `aID = 1 − aD` hela. Lättsmält föda ger
    därför ett högre tak. Kvasistatiskt: gäller när ticken inte är kortare än
    uppehållstiden (ett dygn mot 12–30 h för modellens djur).
    """
    M = np.maximum(1e-9, M_wet)
    tau = RETENTION_H_COEF * M ** RETENTION_EXP
    a = np.clip(aD, 0.0, 1.0)
    return tarm_torrsubstans_kg(M) * dt_h / (tau * (1.0 - 0.5 * a))


def fermented_fraction(tau_h: float) -> float:
    """Andel av fibern som hinner jäsas under uppehållstiden."""
    return 1.0 - math.exp(-FERM_RATE_PER_H * max(0.0, float(tau_h)))


STRUCTURE_MIN = 0.05
STRUCTURE_MAX = 0.85


def structure_fraction(traits: np.ndarray | None) -> float:
    """
    Andel strukturmaterial i vävnaden, i [STRUCTURE_MIN, STRUCTURE_MAX].

    Intervallet är öppet i båda ändar med avsikt. Vid noll vore organismen ren
    reserv utan bärande vävnad; vid ett vore den ren struktur utan energi, och
    då skulle både dess egen katabolism och dess värde som föda vara noll. Båda
    ändarna är degenererade snarare än extrema strategier.
    """
    u = structure_from_traits(traits, default=0.5)
    return STRUCTURE_MIN + (STRUCTURE_MAX - STRUCTURE_MIN) * float(u)


def energy_density(traits: np.ndarray | None, e_labile_per_kg: float) -> float:
    """
    Användbar energi per kilo vävnad.

    Energin sitter i den labila fraktionen; strukturmaterial lagrar ingen
    användbar energi. Därmed följer betningsutbytet av samma tal som organismens
    egen reserv — den som är seg att äta har också mindre att tära på när maten
    tryter.
    """
    return float(e_labile_per_kg) * (1.0 - structure_fraction(traits))


def decay_rate_scale(structure: float) -> float:
    """
    Faktor på nedbrytningstakten som funktion av strukturandel.

    Högstrukturerat material bryts ner långsammare. Skalan är linjär mellan
    full takt vid ren labil vävnad och DECAY_MIN_SCALE vid ren struktur.
    """
    s = min(1.0, max(0.0, float(structure)))
    return DECAY_MIN_SCALE + (1.0 - DECAY_MIN_SCALE) * (1.0 - s)


# Nedbrytningstakt per fraktion, som andel av WorldParams.detritus_decay.
# Labilt material bryts ner i full takt, strukturellt betydligt långsammare.
# Ersätter den tidigare decay_rate_scale(), som approximerade samma sak genom
# att sakta ner hela massan i stället för dess delar — och som därför lät
# strukturandelen skena mot ett, eftersom bara det labila försvann.
DECAY_SCALE_LABILE = 1.00
DECAY_SCALE_STRUCT = 0.15

# Kväve per kilo torrsubstans, per fraktion (näringen är kväve, 0269).
#
# Labil vävnad: 2,0 % (0290). Gröna blad hos örter 2,12 % och gräs 1,94 % av
# torrsubstansen (Vergutz m.fl. 2012, refs/vergutz-2012.pdf, tabell 2 s. 210;
# alla 1,84 %). Var 1/30 = 3,3 %, motiverat som "C:N 30:1" men tillämpat på
# torrsubstansen; med 44 % kol ger C:N 30 bara 1,5 %. Fina rötter har 1,1 %
# (Gordon & Jackson 2000, refs/gordon-2000.pdf); att ge rot och skott var sin
# halt är en egen ändring (docs/geologin-och-vattnet.md 7.10 steg 2).
#
# Struktur: 1/500 = 0,2 %, "ved kring 500:1". Källa saknas; grova rötter (2–5
# mm) har 0,65 % (Gordon & Jackson).
#
# Samma tal används i båda riktningarna: det som frisätts när materialet bryts
# ner är det som kostade att bygga det. Därav byggkostnadens inversion — seg
# vävnad är billig i näring men fattig på energi. Faunans vävnad har ett eget
# kväve (protein, 0216); talet här gäller växtvävnad, förna och det faunan
# äter av den.
#
# **Numba-cachen:** flora_growth.py:s kärna bakar in talen när den kompileras,
# och cachen ogiltigförklaras inte när den här filen ändras. Ta bort
# __pycache__/flora_growth*.nbi och *.nbc efter en ändring här.
NUTRIENT_PER_KG_LABILE = 0.020
NUTRIENT_PER_KG_STRUCT = 1.0 / 500.0


def nutrient_content(structure: float) -> float:
    """Kilo näring per kilo vävnad vid given strukturandel."""
    s = min(1.0, max(0.0, float(structure)))
    return NUTRIENT_PER_KG_LABILE * (1.0 - s) + NUTRIENT_PER_KG_STRUCT * s


# Vävnadens täthet relativt vatten. Ben och kitin är tunga, fett och muskel
# nära neutrala — 1,9 respektive 0,97 är rimliga tal för de två ändarna.
#
# **Tätheten är härledd, inte ett eget locus.** Samma disciplin som florans
# livslängd och som att dess höjd är `m · s`: en egenskap som faller ut ur
# kroppens sammansättning ska inte också gå att mutera oberoende av den.
#
# Och den ger `structure` sin sjätte konsument — på den ände som saknat
# motkraft. En vattenaxel behöver ingen egen nedsida när den ärver en
# avvägning som redan är kalibrerad: seg vävnad ger seghet, lång livslängd,
# låg nedbrytningstakt och billig näring, men gör kroppen tung i vatten.
DENSITY_LABILE = 0.95
DENSITY_STRUCT = 1.35

# Täthetsavvikelse som ger flytförmåga noll.
#
# Talen är satta mot faunans **uppmätta** strukturspann, inte mot dess
# nominella. Uppmätt vid 64x128 efter 2 000 tick: p5 0,211, median 0,567, p95
# 0,684. Över det spannet går tätheten från 1,03 till 1,23 och flytförmågan
# från 0,90 till 0,23 — en levande gradient över hela den fördelning som
# faktiskt finns.
#
# Ett första försök hade ändpunkterna 0,97 och 1,90, alltså ren benmineral i
# den ena änden. Det gav flytförmåga exakt noll för varje strukturandel över
# 0,5, alltså en död halva av axeln och samma klippta tak som mutationsklippet
# en gång skapade. Verkliga ryggradsdjur ligger mellan 0,95 och 1,10 i
# helkroppstäthet; 1,35 för ren stödjevävnad är en sammansättning av ben,
# kitin och kollagen snarare än mineralet ensamt.
DENSITY_DEV_REF = 0.30


def body_density(structure: float) -> float:
    """Kroppens täthet relativt vatten vid given strukturandel."""
    s = min(1.0, max(0.0, float(structure)))
    return DENSITY_LABILE * (1.0 - s) + DENSITY_STRUCT * s


def body_density_array(structure):
    s = np.clip(np.asarray(structure, dtype=np.float64), 0.0, 1.0)
    return DENSITY_LABILE * (1.0 - s) + DENSITY_STRUCT * s


def buoyancy_from_structure(structure):
    """
    Flytförmåga i [0, 1]: ett vid neutral täthet, noll vid full avvikelse.

    `buoyancy` i manifestet är den kapacitet som styr hur en organism förhåller
    sig till vatten. Här får den äntligen en skrivare — härledd ur kroppen — och
    därmed en betydelse som inte kan glida isär från fysiologin.

    Avvikelsen mäts åt båda håll. En kropp som är för lätt är inte bättre än en
    som är för tung: den ligger i ytan och drivs med strömmen i stället för att
    ta sig dit den vill. Att formen är tvåsidig är vad som gör ett inre optimum
    möjligt i stället för en ände att kollapsa mot.
    """
    rho = body_density_array(structure)
    return np.clip(1.0 - np.abs(rho - 1.0) / DENSITY_DEV_REF, 0.0, 1.0)


# --- Kroppens djupmått -----------------------------------------------------
#
# Längdenheten i meter. En cell har arean 100 m² enligt
# `docs/varldens-skala.md`, alltså är längdenheten 10 m och centrumavståndet
# 10,746. Talet har funnits som text i dokumentet och som underförstådd
# omräkning i kommentarer; här får det ett namn, eftersom en storhet utan enhet
# inte är en fysisk storhet.
LENGTH_UNIT_M = 10.0

# Vattnets täthet i kg/m³. `body_density` är relativ mot den.
WATER_DENSITY = 1000.0


def body_depth(mass, structure):
    """
    Kroppens karaktäristiska djup, i längdenheter.

    Ett djur står i vattnet med sin egen kropp som måttstock: `L = (M/ρ)^(1/3)`
    är den linjära skalan hos en kropp med massan M och tätheten ρ. Vid den
    djupleken är kroppen täckt, under den vadar den.

    Det är den enda djupskala i modellen som inte är vald. Den följer ur massa
    och täthet, som båda redan finns, och den skalar rätt: ett åtta gånger
    tyngre djur behöver dubbelt så djupt vatten.

    Uppmätt för modellens median — 2 kg vid strukturandel 0,567, alltså relativ
    täthet 1,177 — blir djupet 0,0119 längdenheter, eller tolv centimeter. Det
    kan jämföras med vad `water_drag_depth_ref` stod på: 0,20, alltså **två
    meter**, vilket är den djuplek där en tvåkilos organism först skulle räknas
    som helt nedsänkt. Skillnaden är sjutton gånger, och den är skälet att
    vattnet aldrig kostade något: fårorna är sjutton centimeter djupa.
    """
    rho = body_density(structure) * WATER_DENSITY
    m = max(1e-9, float(mass))
    return float((m / rho) ** (1.0 / 3.0) / LENGTH_UNIT_M)


DECAY_MIN_SCALE = 0.15

# Matsmältningens verkningsgrad som funktion av substratets strukturandel.
# Ersätter de tidigare kategoriska konstanterna digest_eff_plant och
# digest_eff_carcass: skillnaden mellan växt och kadaver var aldrig två sorters
# mage, utan samma mage mot olika segt material.
#
# Lutningen är tills vidare densamma för alla. I Steg 6 blir den en kapacitet
# med egen underhållskostnad, och då blir specialisering på segt material ett
# verkligt val i stället för en universell nackdel.
DIGEST_EFF_LABILE = 0.80
DIGEST_EFF_STRUCT = 0.45


def digestion_efficiency(structure: float) -> float:
    """
    Hela substratets smältbarhet: `0,80·(1−s) + 0,45·s`.

    Den fullständigare formen, och den som ska ersätta `assimilated_fraction`
    när reserven fått en strukturandel. Läs den där innan den används här — den
    kan inte tas i bruk förrän upptaget får innehålla strukturmaterial utan att
    näringsbalansen driver.
    """
    s = min(1.0, max(0.0, float(structure)))
    return DIGEST_EFF_LABILE - (DIGEST_EFF_LABILE - DIGEST_EFF_STRUCT) * s


# Kostpreferensens verkningsgrad. herb_eff och scav_eff är negativt
# korrelerade — generalisten på 0,5 är sämre på båda än en specialist.
DIET_EFF_EXP = 0.7


def nutrient_content_array(structure):
    """Vektoriserad `nutrient_content`. Samma uttryck, elementvis."""
    import numpy as _np
    s = np.clip(np.asarray(structure, dtype=np.float64), 0.0, 1.0)
    return NUTRIENT_PER_KG_LABILE * (1.0 - s) + NUTRIENT_PER_KG_STRUCT * s


# **Vapnets förstärkning (0245).** Hur många gånger mer skada per joule ett
# fullt vapen ger än en knuff med samma kraft. Förankrad, inte härledd: kraften
# koncentreras i förhållande till kontaktytorna, en faktor 100–1000 mellan en
# panna och en hörntands spets, men vävnad brister först över en tröskel, så
# ytförhållandet ger bara en övre gräns. Förankringen är beteendet: knuffkamper
# mellan hovdjur leder sällan till skador, bett mellan rovdjur ofta. Vid 9 gör
# en knuff en tiondel av vad ett fullt vapen gör.
VAPEN_FORSTARKNING = 9.0


def skada_per_anfall(vapen: float, M_angripare: float, M_mottagare: float,
                     D_max: float = 1.0) -> float:
    """
    Skadan ett djur tillfogar ett annat i ett anfall (0242, 0245).

    Arbetet i en stöt är ∝ angriparens massa: muskelkraften ∝ M^(2/3) gånger
    slaglängden ∝ M^(1/3). Skadan `D` är en andel av mottagarens vävnad, så
    arbetet delas med mottagarens massa.

    **Knuffen är grunden och vapnet en förstärkning.** Utan vapen överförs
    arbetet över en stor yta och verkan är 1; vapnet koncentrerar samma arbete
    och ger verkan `1 + k · vapen`. Normeringen `1 / (1 + k)` behåller
    förankringen från 0242: ett fullt vapen dödar ett jämstort djur i ett
    anfall. En knuff mellan jämstora gör då `1 / (1 + k)` av det.

        dD = D_max · (1 + k · vapen) / (1 + k) · M_angripare / M_mottagare
    """
    k = VAPEN_FORSTARKNING
    w = min(1.0, max(0.0, float(vapen)))
    return (float(D_max) * (1.0 + k * w) / (1.0 + k)
            * float(M_angripare) / max(1e-9, float(M_mottagare)))


def diet_efficiency(diet: float) -> tuple[float, float]:
    """(herb_eff, scav_eff) för given kostpreferens; 0 = herbivor, 1 = asätare."""
    d = min(1.0, max(0.0, float(diet)))
    return (1.0 - d) ** DIET_EFF_EXP, d ** DIET_EFF_EXP


def diet_vaxtatargrans() -> float:
    """
    Kostpreferensen där växtföda och kadaver tas upp lika bra, alltså där
    `herb_eff = scav_eff` i `diet_efficiency`. Under gränsen ger växtföda
    mest, och djuret är en växtätare. Löses ur funktionen i stället för att
    skrivas som 0,5, så att gränsen följer med om verkningsgradernas form
    ändras. Med dagens symmetriska form blir den 0,5.
    """
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        h, s = diet_efficiency(mid)
        if h > s:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def u_diet_for(diet: float, R: PhenoRanges = PhenoRanges()) -> float:
    """
    Traitens u (sigmoidens värde) som ger kostpreferensen `diet`; inversen
    av `_lerp(R.diet_min, R.diet_max, u)` i `derive_pheno`.
    """
    span = float(R.diet_max) - float(R.diet_min)
    return min(1.0, max(0.0, (float(diet) - float(R.diet_min)) / span)) if span > 0 else 0.5


def assimilated_fraction(structure: float, diet_eff: float) -> float:
    """
    Andel av ingesterad massa som passerar tarmväggen.

    Tre faktorer, alla på massan: strukturmaterialet passerar orört, av det
    labila tas matsmältningens andel upp, och kostpreferensen avgör hur väl
    konsumenten är rustad för just det substratet.

    **Mellanfaktorn var `digestion_efficiency(s)` och straffade segheten två
    gånger.** `(1 − s)` har redan tagit bort strukturmaterialet; att sedan sänka
    verkningsgraden på det som återstår *därför att substratet var segt* är samma
    påstående en gång till. De två sade dessutom oförenliga saker om samma
    material: `(1 − s)` att strukturmaterial ger noll, `digestion_efficiency(s)`
    att rent strukturmaterial ger 0,45.

        s        (1−s)·dig(s)   (1−s)·0,80
        0,000       0,800         0,800
        0,500       0,313         0,400
        0,567       0,260         0,346      <- florans uppmätta median
        0,750       0,134         0,200

    Följden var att en herbivor tillgodogjorde sig **16 procent** av det den åt,
    mot 45–70 procent för ett verkligt betesdjur på gräs. Behovet blev 0,54 kg
    per tick, alltså sjuttiotre procent av kroppsvikten per dygn, och hela
    födobudgeten — aptit, funktionell respons, betesyta — kalibrerades mot det.

    Det som återstår är det labila materialets verkningsgrad, en konstant. Den
    beror inte på hur segt det *omgivande* materialet var.

    **Varför inte hela blandningen.** `digestion_efficiency(s)` är i själva
    verket redan tvåpoolsformen — `0,80·(1−s) + 0,45·s` är exakt "av det labila
    tas 80 procent, av det strukturella 45" — och den vore den fullständigare
    modellen. Den kan inte användas här, och skälet är en premiss någon
    annanstans: **reserven är modellerad som ren labil massa** och bokförs med
    `NUTRIENT_PER_KG_LABILE` per kilo. Så snart upptaget får innehålla
    strukturmaterial stämmer inte det, och näringsbalansen driver — uppmätt
    2,1e-03 relativt mot invariantens 1e-06. Att låta magen komma åt segt
    material kräver att reserven får en strukturandel, och det hör till Steg 6
    där matsmältningen blir en kapacitet med egen underhållskostnad.

    Att kostpreferensen sitter på massan och inte på energin är oförändrat: som
    separat multiplikator på energin försvann skillnaden ur bokföringen — massan
    var varken kropp eller exkrement.
    """
    s = min(1.0, max(0.0, float(structure)))
    d = min(1.0, max(0.0, float(diet_eff)))
    return (1.0 - s) * DIGEST_EFF_LABILE * d


# Initieringsintervall för strukturlocus, i logit-rymdens enhetsskala. Bara
# faunan uttrycker locus sedan 0344; florans strukturandel följer av skottets
# höjd (`SKOTT_HOJD_INIT_FLORA`).
STRUCTURE_INIT_FAUNA = (0.05, 0.45)

# Det neutrala locus 33 (`_T_UPTAKE`, neutralt sedan 0553) initieras som när
# det bar upptaget, så att såddens slumptal är oförändrade.
UPTAKE_INIT = (0.05, 0.95)


# ---------------------------------------------------------------------------
# Floras traituttryck — skalade storheter
# ---------------------------------------------------------------------------
# Manifestet: traitsemantiken ägs av phenotype.py. Skalningsintervallen hör
# därför hit och inte till Population. Locus refereras via _T_*-konstanterna,
# aldrig via råa heltal, så att en ändring i locuskartan slår igenom överallt
# i stället för att gå sönder tyst hos en anropare.


# ---------------------------------------------------------------------------
# Florans omsättning och livslängd — härledda ur strukturandelen
# ---------------------------------------------------------------------------
# Bladekonomispektrumet: tunna billiga blad omsätts fort och ger hög tillväxt,
# seg vävnad omsätts långsamt och lever länge. Samma tal styr båda, vilket är
# vad som gör `structure` till en långsam–snabb-axel i stället för en
# näringsrabatt. Se docs/vaxternas-livscykel.md.

# Omsättningstakt per månad: andel av massan som fälls som förna.
FLORA_TURNOVER_LABILE = 0.083    # ren labil vävnad, uppehållstid ~12 månader
FLORA_TURNOVER_STRUCT = 0.0083   # ren struktur, uppehållstid ~120 månader

# Röterisken (0295, docs/vaxternas-livscykel.md 10.9). Ersätter livslängden
# som klocka, `6 · 40^s` månader, som saknade källa.
#
# Plantan dör av röta och skada med en konstant risk per tid, utan åldrande,
# vilket är formen för växter med obestämd tillväxt (Jones m.fl. 2014,
# refs/jones-2014.pdf, manus s. 6). Risken följer vävnadens nedbrytbarhet,
# samma som förnans: `(1 − s) · DECAY_SCALE_LABILE + s · DECAY_SCALE_STRUCT`.
# Lignin och försvarsämnen som bromsar nedbrytarna i förnan bromsar dem i den
# levande plantan (Loehle 1988, refs/loehle-1988.pdf, s. 209). Klimatet
# skalar risken som nedbrytningen (World._nedbrytningens_klimat).
#
# Nivån: 0,5 % per år för en vedartad planta (s = 0,85), medianen av 21
# trädarters årliga dödlighet vid 20 cm stamdiameter i artens eget klimat
# (Lines m.fl. 2010, refs/lines-2010.pdf, tabell 1 s. 7; spann 0,05–4 % per
# år). Det ger 1,7 % per år för ren labil vävnad (s = 0,05). Förbehåll: Lines
# mäter träd, och storleksberoendet (den stigande änden av U-formen, s. 6)
# saknar källa för lutningen och finns inte med.
ROT_RISK_VED_PER_AR = 0.005
ROT_S_VED = 0.85


def flora_turnover_rate(structure):
    """Förnafall per månad som andel av massan. Skalär eller array."""
    s = np.clip(structure, 0.0, 1.0)
    return FLORA_TURNOVER_LABILE * (1.0 - s) + FLORA_TURNOVER_STRUCT * s


def flora_nedbrytbarhet(structure):
    """Vävnadens nedbrytbarhet relativt ren labil vävnad (som förnans)."""
    s = np.clip(structure, 0.0, 1.0)
    return DECAY_SCALE_LABILE * (1.0 - s) + DECAY_SCALE_STRUCT * s


def flora_lifespan(structure):
    """
    Förväntad livslängd i månader vid referensklimatet (10 °C, fuktig mark),
    alltså inversen av röterisken (0295). Skalär eller array.
    """
    risk_ar = ROT_RISK_VED_PER_AR * flora_nedbrytbarhet(structure) / flora_nedbrytbarhet(ROT_S_VED)
    return 12.0 / np.maximum(1e-12, risk_ar)


# Skottets höjd och stödandelen ur den (0344, docs/vaxternas-livscykel.md
# 10.11b–c). Ersätter 0341:s pelare, där hela plantans strukturmassa blev en
# enda stjälk som bara bar sig själv.
#
# **Skottet är den mekaniska enheten** (Givnish 1982, refs/givnish-1982.pdf,
# ekv. 1 och bilaga A). En planta är n skott. Ett skott är en stjälk av höjden
# h som bär sina blad P i toppen och de nerver V som håller ut bladen.
# Plantan växer genom fler skott, inte genom att bli högre. Höjden `h` är ett
# ärftligt drag (`_T_SKOTT_HOJD`), och strukturandelen `s` följer av den.
#
# **Stjälken bär bladen och sig själv.** Givnishs ekv. A8 kombinerar lasterna
# linjärt: bladen i toppen knäcker en stjälk vid Eulers `π²/4 · EI/L²`,
# egenvikten vid Greenhills `7,837 · EI/L²` (Niklas 1995, refs/niklas-1995.pdf,
# eqn 1). Den kritiska längden är `f · h`, med säkerhetsfaktorn `f` = 1
# (se nedan). Med tvärsnittet A, `I = A²/(4π)` och `E = (E/ρg) · ρ_f · g`:
#
#     (E/ρg)·ρ_f/(4π) · A² − (f h)³·ρ_f/7,837 · A − φ·P·(f h)²/(π²/4) = 0
#
# och stjälkens torrmassa är `S = ρ_d · A · h`. Lasten är bladens färskvikt,
# `φ · P · g`, med `φ = ρ_f/ρ_d` = 2,4: bladen antas ha stjälkens kvot mellan
# färsk- och torrvikt, eftersom modellen bara har torrvikt. Bladens egen
# torrhalt saknar källa här.
#
# **Nerverna** håller ut bladen. Elastiskt likformiga bladskivor kräver
# `V = Ω · P^(7/4)` (Givnish ekv. A13, efter McMahon & Kronauer 1976).
# **Ω = 82 kg^(−3/4) är kalibrerad** mot bladmassan per skott hos Givnishs
# 18 försommarörter (fig. 3, avläst ur figur; runs/c2/skott_optimum.py).
# Oberoende skattad ur stödvävnaden som mekaniken inte förklarar blir den 65.
#
# **Skottets storlek är ett optimum.** Utan nerverna lönar det sig att samla
# alla blad på ett skott (stjälken ∝ P^½), och plantan blir en pelare igen.
# Med nerverna (∝ P^(7/4)) finns ett P* som ger störst bladandel (Givnish ekv.
# 2). Stödandelen är `s(h) = (S + V)/(P* + S + V)` och skottets massa
# `M(h) = P*/(1 − s)`. Styvheten följer förvedningen `VF = 100 s` (Niklas
# 1995, `stjalk_styvhet`), så `s` löses som en fixpunkt.
#
# **Kontroll mot Givnish** (inte anpassning; Ω anpassades bara mot
# bladmassan): bladandelen blir `0,874 − 0,0093·h` mot uppmätta
# `0,832 − 0,0082·h` (h i cm, ekv. 5), och P* ∝ h^1,41 mot uppmätta 1,39.
# Exempel: 0,2 m ger s 0,34 och M 0,5 g; 1 m ger s 0,75 och M 17 g; 5 m ger
# s 0,97 och M 3,3 kg.
#
# **Förbehåll för träd.** Ω kommer ur örternas nerver, inte ur trädens grenar.
# Vid 20 m blir bladandelen 0,4 % mot 2–5 % i verkliga träd, så höga skott
# blir för dyra. Det drar mot låga plantor.
#
# **En planta under ett skotts massa** når inte sin höjd. Den står på den höjd
# vars skott väger lika mycket som plantans skottmassa:
# `H = min(h, M⁻¹(skott))`, med stödandelen satt vid födseln.
#
# Säkerhetsfaktorn `f` är 1 (0343, docs/vaxternas-livscykel.md 10.11c):
# plantan står på den kritiska längden. Skälet:
#
# - Säkerhetsfaktorn är ingen mekanism utan ett uppmätt förhållande. Riktiga
#   stammar står på en bråkdel av den höjd där de knäcks av sin egen vikt:
#   omkring 4 i träd (McMahon 1973; Niklas 1992, refs/niklas-1992.txt rad
#   638) och 5,6 i medel i örtstjälkar (Niklas 1995 s. 139). Niklas 1992
#   skriver att överskottet troligen är barlast mot dynamiska vindlaster.
#   Faktorn står alltså för laster som modellen inte har: vinden mot
#   bladen, regn och snö på dem, skador.
# - Den är inte konstant. Hos örterna faller den som `H^−0,34` (Niklas 1995
#   tabell 1, 76 arter; samma exponent i Givnish 1982 fig. 3), medan träd
#   håller omkring 4. Ett tal som står för en saknad process beter sig så.
# - Modellens värld har bara tyngdkraften, och där är den mekaniska gränsen
#   `f` = 1. Ett annat tal vore en kalibrering mot laster som inte finns.
# - Med `f` = 1 och bladen som last i toppen ger mekaniken Givnishs örter;
#   med 4 krävdes 2,7 gånger för mycket stjälk (10.11c,
#   runs/c2/givnish_kontroll.py).
#
# Förbehåll: höjden blir billigare än i naturen. Örterna har omkring 1,5
# gånger den stjälk som gränsen kräver. Den marginalen ska komma ur vindlasten
# när den byggs, inte tillbaka som ett tal här.
#
# Torrdensiteten 500 kg/m³ är tempererad veds medel (Chave 2009,
# refs/chave-2009.pdf, tabell 2). Örtstjälkens torrdensitet saknas i
# källorna; med 200–250 kg/m³ blir Givnish och Niklas samstämmiga (10.11c).
# Den färska densiteten 1 206 kg/m³ är medianen för Niklas 1995 tabell 1.
STJALK_EULER_K = math.pi ** 2 / 4.0   # topplast, fast nedtill och fri upptill
STJALK_GREENHILL_K = 7.837            # egenvikt: L³ = 7,837 · EI/w
STJALK_STYVHET_LOG_BETA = 3.67        # log10 E/ρg i m vid VF = 1 %
STJALK_STYVHET_EXP = 0.98
STJALK_SAKERHET = 1.0                 # den mekaniska gränsen; se ovan (0343)
STJALK_TORRDENSITET = 500.0           # kg/m³
STJALK_FARSKDENSITET = 1206.0         # kg/m³
NERV_OMEGA = 82.0                     # kg^(−3/4), kalibrerad (se ovan)

# Höjdlocus: log-likformigt mellan 1 cm och 10 m.
SKOTT_HOJD_MIN = 0.01                 # m
SKOTT_HOJD_MAX = 10.0                 # m
# Startintervall i u-rymden: 0,20–1,6 m, alltså de höjder vars stödandel
# täcker strukturandelarna 0,33–0,81 som strukturlocus startade med före 0344.
SKOTT_HOJD_INIT_FLORA = (0.433, 0.735)


def stjalk_styvhet(structure):
    """E/ρg i meter ur förvedningen VF = s (Niklas 1995 tabell 2)."""
    s = np.clip(np.asarray(structure, dtype=np.float64), 1e-6, 1.0)
    return 10.0 ** STJALK_STYVHET_LOG_BETA * (100.0 * s) ** STJALK_STYVHET_EXP


def skott_stod(h, P, n_iter: int = 80):
    """
    Stödmassan `S + V` (kg) och stödandelen `s` för skott med höjden `h` (m)
    och bladmassan `P` (kg torr). Arrayer; fixpunkten i `s` dämpas till hälften.
    """
    h = np.asarray(h, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    V = NERV_OMEGA * P ** 1.75
    L = STJALK_SAKERHET * h
    phi = STJALK_FARSKDENSITET / STJALK_TORRDENSITET
    b = L ** 3 * STJALK_FARSKDENSITET / STJALK_GREENHILL_K
    c = phi * P * L ** 2 / STJALK_EULER_K
    s = np.full(np.broadcast(h, P).shape, 0.5)
    S = np.zeros_like(s)
    for _ in range(n_iter):
        a = stjalk_styvhet(s) * STJALK_FARSKDENSITET / (4.0 * math.pi)
        A = (b + np.sqrt(b * b + 4.0 * a * c)) / (2.0 * a)
        S = STJALK_TORRDENSITET * A * h
        s = 0.5 * s + 0.5 * (S + V) / (S + V + P)
    return S + V, s


_SKOTT_TABELL = None


def skott_tabell():
    """
    `(ln h, s, ln M)` på ett rutnät i höjden, 1 mm–10 m, med skottets optimum
    per höjd. Räknas en gång och cachas; både numpy-vägen och tillväxtkärnan
    läser samma tabell.
    """
    global _SKOTT_TABELL
    if _SKOTT_TABELL is None:
        ln_h = np.linspace(math.log(1e-3), math.log(SKOTT_HOJD_MAX), 241)
        ln_P = np.linspace(math.log(1e-12), math.log(1e3), 500)
        H, LP = np.meshgrid(np.exp(ln_h), ln_P, indexing="ij")
        _, s = skott_stod(H, np.exp(LP))
        i = np.clip(np.argmin(s, axis=1), 1, ln_P.size - 2)
        r = np.arange(ln_h.size)
        y0, y1, y2 = s[r, i - 1], s[r, i], s[r, i + 1]
        den = y0 - 2.0 * y1 + y2
        d = np.where(den > 0.0, 0.5 * (y0 - y2) / np.where(den > 0.0, den, 1.0), 0.0)
        P = np.exp(ln_P[i] + np.clip(d, -1.0, 1.0) * (ln_P[1] - ln_P[0]))
        _, s_opt = skott_stod(np.exp(ln_h), P)
        ln_M = np.log(P / (1.0 - s_opt))
        assert np.all(np.diff(s_opt) > 0) and np.all(np.diff(ln_M) > 0)
        _SKOTT_TABELL = (ln_h, s_opt, ln_M)
    return _SKOTT_TABELL


def skott_struktur_ln(ln_hojd):
    """Stödandelen `s` för skottets höjd, given som ln h (m). Skalär eller array."""
    ln_h, s_tab, _ = skott_tabell()
    return np.interp(ln_hojd, ln_h, s_tab)


# --- Rötterna (0515, docs/vaxternas-livscykel.md 10.12 "Modellen" punkt 2–3) ---
# Målet för rotdjupet ur skottets höjd: log10 D = 0,04 + 0,34 · log10 H, D och H
# i meter, sambandet för alla livsformer (Tumber-Dávila m.fl. 2022,
# refs/tumberdavila-2022.pdf, tabell 3, s. 8; R² 0,29). Modellen saknar
# livsformer som kategorier.
ROTDJUP_A = 10.0 ** 0.04
ROTDJUP_B = 0.34
# Rotens djupväxt mot målet, m per dygn. Valt inom källornas 3–6 mm/dygn för
# groddplantor (Reader m.fl. 1993, refs/reader-1993.pdf, fig. 1, räknat;
# Hanslin m.fl. 2019, refs/hanslin-2019.pdf, fig. 1b, avläst). Inte ärftligt.
ROTDJUP_TAKT_M_DYGN = 0.004
# Rotprofilen Y(d) = 1 − β^d, d i cm (Gale & Grigal), med det globala β
# (Jackson m.fl. 1996, refs/jackson-1996.pdf, tabell 1, s. 391).
ROTPROFIL_BETA = 0.966


def rotdjup_mal(hojd_m):
    """Rotdjupets mål i meter ur skottets höjd (0515). Array."""
    h = np.maximum(np.asarray(hojd_m, dtype=np.float64), 0.0)
    return np.where(h > 0.0, ROTDJUP_A * np.power(h, ROTDJUP_B), 0.0)


# Rötternas största radie ur skottets höjd: log10 LR = 0,07 + 0,68 · log10 H,
# LR och H i meter, samma tabell och rad som rotdjupet (Tumber-Dávila m.fl.
# 2022, tabell 3, s. 8; R² 0,45). Den verksamma zonen är omkring en tredjedel
# av den största radien (Casper m.fl. 2003, refs/casper-2003.pdf, s. 2318).
# Beslutat i 0535 (tal 1), byggt i 0540.
ROTRADIE_A = 10.0 ** 0.07
ROTRADIE_B = 0.68
ROTRADIE_VERKSAM = 1.0 / 3.0


# Klyvöppningarnas stress ur plantans Ψ i gryningen, `exp(b Ψ_p)` (beslut
# 13, 0545; byggt i 0547): b i MPa⁻¹, De Kauwes medelkänslighet (De Kauwe
# m.fl. 2015, refs/dekauwe-2015.pdf, ekv. 3 och tabell 1, s. 7506; 1,55 och
# 0,46 för hög och låg). Samma för alla plantor.
KLYV_B_MPA = 0.82


def rotternas_radie_m(hojd_m):
    """Rotzonens verksamma radie i meter, `LR/3`, ur skottets höjd (0540). Array."""
    h = np.maximum(np.asarray(hojd_m, dtype=np.float64), 0.0)
    return np.where(h > 0.0, ROTRADIE_VERKSAM * ROTRADIE_A * np.power(h, ROTRADIE_B), 0.0)


def rotprofil(djup_m, granser_m):
    """
    Rotandelen per lager för plantor med rotdjupet `djup_m` (0515): Gale &
    Grigals `Y(z) = 1 − β^(100 z)` avkortad vid djupet. `granser_m` är lagrens
    gränser under markytan, stigande, med Ze först; det sista lagret går
    ned till rotdjupet. Ett rotdjup på noll ger allt i ytan. Returnerar
    `[planta, lager]`, raderna summerar till 1.
    """
    D = np.maximum(np.asarray(djup_m, dtype=np.float64), 0.0)
    b = np.asarray(granser_m, dtype=np.float64)
    ln_b = math.log(ROTPROFIL_BETA) * 100.0

    def Y(z):
        return -np.expm1(ln_b * z)

    ovre = np.concatenate(([0.0], b))
    undre = np.concatenate((b, [np.inf]))
    zo = np.minimum(ovre[None, :], D[:, None])
    zu = np.minimum(undre[None, :], D[:, None])
    yd = Y(D)
    ut = (Y(zu) - Y(zo)) / np.where(yd > 0.0, yd, 1.0)[:, None]
    ut[yd <= 0.0, :] = 0.0
    ut[yd <= 0.0, 0] = 1.0
    return ut


# Rotlängden (0539, docs/vaxternas-livscykel.md 10.12 "Byggets tal för (a)",
# beslutat i 0535). Plantans finrötter är en andel av rotmassan, och deras
# längd är finrotsmassan gånger den specifika rotlängden. Talen
# interpoleras i stödandelen s mellan gräs (s = 0) och träd (s = 1).
# Modellen har ingen livsform. SRL och diametern interpoleras geometriskt,
# eftersom de spänner en tiopotens; finrotsandelen linjärt.
#   - finrotsandelen f_fin = 0,68 − 0,60·s: levande finrot (Jackson m.fl.
#     1997, refs/jackson-1997.pdf, tabell 1, s. 7363) delad med total
#     rotmassa (Jackson m.fl. 1996, refs/jackson-1996.pdf, tabell 1, s. 391),
#     0,68 i tempererad gräsmark och 0,07–0,11 i skogarna;
#   - SRL 118 m/g för gräs och 12,2 m/g för träd (Jackson 1997, s. 7363);
#   - diametern 0,22 mm för gräs och 0,58 mm för träd (samma ställe).
FINROT_ANDEL_ORT = 0.68
FINROT_ANDEL_LUTNING = 0.60
SRL_ORT_M_PER_G = 118.0
SRL_VED_M_PER_G = 12.2
ROTDIAM_ORT_MM = 0.22
ROTDIAM_VED_MM = 0.58


def finrotslangd_m(rotmassa_kg, struktur):
    """
    Plantans finrotslängd i meter (0539): `f_fin(s) · rotmassa · SRL(s)`,
    med rotmassan i kg omräknad till gram. Skalär eller array.
    """
    s = np.clip(np.asarray(struktur, dtype=np.float64), 0.0, 1.0)
    f_fin = FINROT_ANDEL_ORT - FINROT_ANDEL_LUTNING * s
    srl = SRL_ORT_M_PER_G ** (1.0 - s) * SRL_VED_M_PER_G ** s
    return f_fin * np.asarray(rotmassa_kg, dtype=np.float64) * 1000.0 * srl


def rotradie_m(struktur):
    """Finrotens radie r_r i meter (0539): halva diametern, interpolerad i s."""
    s = np.clip(np.asarray(struktur, dtype=np.float64), 0.0, 1.0)
    return 0.5e-3 * ROTDIAM_ORT_MM ** (1.0 - s) * ROTDIAM_VED_MM ** s


def skott_hojd(shoot_mass, structure):
    """
    Plantans höjd i meter: skottets höjd, som läses tillbaka ur stödandelen,
    eller lägre om plantans skottmassa (kg) inte räcker till ett helt skott.
    Skalär eller array.
    """
    ln_h, s_tab, ln_M = skott_tabell()
    s = np.asarray(structure, dtype=np.float64)
    m = np.maximum(1e-30, np.asarray(shoot_mass, dtype=np.float64))
    return np.exp(np.minimum(np.interp(s, s_tab, ln_h), np.interp(np.log(m), ln_M, ln_h)))


# ---------------------------------------------------------------------------
# Rörelsens riktningspersistens — härledd ur `mobility`
# ---------------------------------------------------------------------------
# `_T_MOB` bar `pheno.mobility` utan en enda läsare. Den äger nu hur långa
# raksträckor organismen håller **i färdregimen** — kringgående sök på fläcken
# har en gemensam och mycket kortare tid, satt av `AgentParams.dir_tau_local`.
# Axeln är alltså inte "hur rakt djuret rör sig" utan "hur långt det förflyttar
# sig när det har bestämt sig för att förflytta sig".
#
# Log-linjär av samma skäl som florans livslängd: axeln spänner en tiopotens
# och en linjär skala hade lagt merparten av intervallet i den övre änden.
#
# **Avvägningen är tunn i det här läget och det är avsiktligt redovisat.** En
# lång färdsträcka kostar ingenting så länge farten är oberoende av axeln, och
# den enda nedsidan är att en organism som mislläser sin omgivning — percepten
# bär brus — färdas längre bort från en god fläck innan den vänder. Den
# verkliga motkraften är energisk och kommer när farten kopplas till regimen:
# att färdas ska vara snabbt och därmed dyrt, att söka lokalt ska vara
# långsamt och billigt. Se docs/arkiv/rorelsens-arkitektur.md, Del 1.


def direction_tau(mobility, tau_min: float = 1.5, tau_max: float = 15.0):
    """Färdregimens riktningspersistens i månader. Skalär eller array."""
    u = np.clip(mobility, 0.0, 1.0)
    return float(tau_min) * (float(tau_max) / float(tau_min)) ** u


@dataclass(frozen=True)
class FloraRanges:
    # Andel av inkomsten som går till reproduktion i stället för till kropp.
    # Övre änden är avsiktligt hög: den som lägger nästan allt på frön kan inte
    # betala sitt förnafall, krymper och dör. Semelpari är ytterligheten av
    # axeln, inte ett specialfall.
    repro_alloc_min: float = 0.0
    repro_alloc_max: float = 0.9

    # Vuxenmassa uttrycks som multipel av världens massaskala (WorldParams.B_K)
    # och skalas därför vid anropet, inte här.
    adult_mass_k_min: float = 0.25
    adult_mass_k_max: float = 4.0

    temp_opt_min: float = -5.0
    temp_opt_max: float = 35.0

    temp_width_min: float = 4.0
    temp_width_max: float = 18.0


# ---------------------------------------------------------------------------
# Fröet: storlek, apparat och etablering
# ---------------------------------------------------------------------------
# Propagulmassan spänner fyra tiopotenser och skalas logaritmiskt: verkliga
# kvoter frö mot vuxen spänner sex, och en linjär skala skulle lägga nästan
# hela intervallet i den grova änden.
SEED_MASS_MIN = 1.0e-4
SEED_MASS_MAX = 0.5

# Apparatandel: den del av propagulen som ligger i vinge eller pappus i stället
# för i näringsförrådet. Ökar avståndet, minskar etableringen.
APPARATUS_MAX = 0.5

# Etableringens halvmättnad i kg förråd, i en tom cell.
#
# Formen är inte fri. Fitness går som antal gånger etableringssannolikhet,
# alltså f(m)/m, och en vanlig mättande funktion har inget inre optimum — då
# vinner alltid det minsta fröet. Villkoret för inre optimum är f'(m) = f(m)/m,
# vilket kräver inflexion. Med Hillexponent 2 hamnar optimum exakt på h.
# Smith, C. C. & Fretwell, S. D. 1974. The optimal balance between size and
# number of offspring. The American Naturalist 108: 499–506.
ESTABLISH_HALF = 5.0e-2

# Trängselns effekt på halvmättnaden. Utan den konvergerar fröaxeln mot ett
# enda optimum i stället för att differentiera: stort frö ska vinna där det är
# trångt, många små där det är öppet.
#
# Formen är exponentiell och inte linjär. Det är Beer–Lambert: ljuset som når
# marken avtar exponentiellt med arealindexet ovanför, och förrådet måste
# kompensera för underskottet. Den linjära termen med koefficient 1,0 var
# uppmätt verkningslös — vid den observerade tätheten ΣA = 1,44 etablerade sig
# ett frö med 0,15 kg förråd fortfarande med sextio procents sannolikhet, och
# beståndet fylldes med plantor som ingen näring räckte till.
#
# Talet är kalibrerat, inte härlett: 2,0 ger fri etablering på öppen mark,
# omkring hälften vid halvt sluten och några procent vid sluten.
ESTABLISH_CROWD = 2.0

# Hur många gånger sin egen propagulmassa en planta måste väga för att kunna
# reproducera sig. Ersätter grinden `m >= 0,20 · vuxenmassa`, som var skalfri
# och därför samma fälla som den 70-procentströskel 0056 tog bort: i ett hämmat
# bestånd låg medianplantan på en sjundedel av tröskeln, floran blev steril —
# 160 frön per månad från 344 000 individer — och 944 kg näring låstes i
# reproduktionspooler som aldrig kunde tömmas.
#
# Villkoret är nu absolut i båda leden och biologiskt enkelt: man måste vara
# flera gånger större än sin egen avkomma. Poolgrinden gör det mesta av
# arbetet ändå, eftersom poolen fylls ur inkomsten och inkomsten följer arean.
FLORA_REPRO_MASS_MULT = 3.0

# Skalfaktor för spridningsavståndet i cellbredder. Formen är
# L = L0 · M_vuxen^(1/3) · a^(1/3) / m_frö^(1/6): frigöringshöjd ur vuxenmassan,
# och en apparat vars massa växer brantare än sin area.
#
# Den sista termen är svag, och den är svag i verkligheten också — att stora
# frön faller nära är ett syndrom selektionen byggt, inte en fysisk
# nödvändighet. Korrelationen kodas därför inte in.
DISPERSAL_SCALE = 0.6


# Fröets egen strukturandel. Ett frö är inte gjort av moderns vävnad — det är
# näringsrikt förråd oavsett om föräldern är vedartad. Att räkna kostnaden ur
# moderns struktur gav en vedartad mor 4,5 gångers rabatt på varje frö, vilket
# är precis fel håll: den snabba strategin betalade mest i just den valuta
# reproduktionen drogs ur.
SEED_STRUCTURE = 0.15


# Rotandelens intervall. Ändarna är inte nåbara i praktiken — mutationens clip
# vid ±2,5 i logit-rymden ger 0,076 till 0,924 i normerad skala — men de ska
# ändå vara dödliga, så att optimum är inre och inte en gräns.
ROOT_ALLOC_MIN = 0.02
ROOT_ALLOC_MAX = 0.98


# Mognadströskelns intervall, som andel av vuxenmassan. Övre änden ska rymma en
# strategi som växer färdigt först; nedre en som blommar nästan direkt.
MATURITY_MIN = 0.01
MATURITY_MAX = 0.50


def flora_maturity_frac(traits: np.ndarray | None) -> float:
    """Andel av vuxenmassan vid vilken plantan blir reproduktionsklar."""
    return _lerp(MATURITY_MIN, MATURITY_MAX, maturity_from_traits(traits))


def flora_root_alloc(traits: np.ndarray | None) -> float:
    """Andel av tillväxten som går till rot i stället för skott."""
    return _lerp(ROOT_ALLOC_MIN, ROOT_ALLOC_MAX, root_alloc_from_traits(traits))


def flora_seed_mass(traits: np.ndarray | None) -> float:
    """Propagulmassa i kg, logaritmiskt skalad."""
    u = seed_mass_from_traits(traits)
    lo, hi = np.log(SEED_MASS_MIN), np.log(SEED_MASS_MAX)
    return float(np.exp(lo + (hi - lo) * float(u)))


def flora_apparatus(traits: np.ndarray | None) -> float:
    """Andel av propagulen som är spridningsapparat. Tar över `_T_DISPERSAL`."""
    return float(APPARATUS_MAX * dispersal_from_traits(traits, default=0.5))


# Groningströskelns intervall i MPa (P13 G1, docs/vaxternas-livscykel.md
# 10.13): tionde och nittionde percentilen av Ψb över 37 vilda arter, träd och
# foderväxter i Dürr m.fl. 2015 (öppna data, PANGAEA 829536; −2,0 och −0,5),
# med övre änden −0,4. Mogna frön av *Bromus tectorum* ligger på −0,81 till
# −1,27 (Meyer & Allen 2009, refs/meyer-2009.pdf, tabell 1).
GROBAS_MIN = -2.0
GROBAS_MAX = -0.4


# Blomningens klocka (P13 B1, 0505). Fasta tal ur Wilczek m.fl. 2009, tillägget
# (refs/wilczek-2009-som.pdf), som inte rörs av rättelsen 2012:
# - Tb = 3 °C för gradtimmarna (s. 6, tabell S3; Granier m.fl. 2002);
# - dagslängdens brutna linje mellan CSDL 10 h och CLDL 14 h (s. 6, fig. S5,
#   tabell S3), med takten 1 vid lång dag.
BLOM_TB = 3.0
BLOM_CSDL = 10.0
BLOM_CLDL = 14.0
# Ärftliga intervall:
# - D_SD 0–2. Wilczeks Col och Ler 0,63 och 0,69, mutanterna co och gi
#   okänsliga (1). Över 1 är takten högre vid kort dag, en kortdagsväxt.
# - Tröskeln 100–8000 graddygn dagtid, log. Undre gränsen är Wilczeks
#   2392–2604 gradtimmar (tabell S3), alltså omkring 100 graddygn; den övre är
#   två års summa vid 30° (3 500 per år ur modellens klimat vid havsnivån).
# - Fönstret 7–84 dygn. Eriksson & Ehrlén 1991 (refs/
#   eriksson-1991.pdf, s. 465): blomningen varade 28,6 dygn i medel, sd 10,8,
#   hos 34 arter.
BLOM_DSD_MIN = 0.0
BLOM_DSD_MAX = 2.0
BLOM_TROSKEL_MIN = 100.0
BLOM_TROSKEL_MAX = 8000.0
BLOM_FONSTER_MIN_DYGN = 7.0
BLOM_FONSTER_MAX_DYGN = 84.0
# Frömognaden: graddygn dagtid från fönstrets slut till fröfallet. Kalibrerad
# konstant: Eriksson & Ehrléns median 73 dygn från blomma till mogen frukt
# (bilagan s. 468–469; 31 arter, 36–118 dygn) omräknad med modellens klimat
# vid studieplatsens 59° N från 10 juni, Tb = 3 °C, bara dagens timmar: 610.
# Värme kortar mognaden (Rathcke & Lacey 1985 s. 196). Fröets vikt förklarar
# 17 % av variationen (Eriksson & Ehrlén); det kodas inte in.
MOGNAD_GRADDYGN = 610.0
# Vattengrinden (B2, beslut 9a, 0559). Knoppen är vilande tills plantans Ψ i
# gryningen (Ψ_p, 0547) har legat under torrgränsen S och sedan stigit över
# −0,2 MPa (Borchert 1994, floran 10.13 del 5). S kan bara ligga mellan
# vissningsgränsen, där lagren slutar bokföra vatten, och släppgränsen.
BLOM_SLAPP_MPA = -0.2
BLOM_TORRGRANS_MIN = -1.5
BLOM_TORRGRANS_MAX = -0.2
# Grundarnas vikt kring 0 (beslut 9a): urvalet får driva den uppåt där
# vattnet bär en säsong.
BLOM_VATTENVIKT_INIT = (0.02, 0.20)


def flora_blom_cols(traits2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(D_SD, tröskeln i graddygn dagtid, fönstret i dygn) per rad i `traits2d`."""
    t = np.asarray(traits2d, dtype=np.float32)
    dsd = _lerp_cols(BLOM_DSD_MIN, BLOM_DSD_MAX, _trait_unit_cols(t, _T_BLOM_DSD, 0.5))
    lo, hi = math.log(BLOM_TROSKEL_MIN), math.log(BLOM_TROSKEL_MAX)
    tr = np.exp(lo + (hi - lo) * _trait_unit_cols(t, _T_BLOM_TROSKEL, 0.5))
    fo = _lerp_cols(BLOM_FONSTER_MIN_DYGN, BLOM_FONSTER_MAX_DYGN,
                    _trait_unit_cols(t, _T_BLOM_FONSTER, 0.5))
    return dsd, tr, fo


def flora_vattengrind_cols(traits2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(vikten w, torrgränsen S i MPa) per rad i `traits2d` (B2, 0559)."""
    t = np.asarray(traits2d, dtype=np.float32)
    w = _trait_unit_cols(t, _T_BLOM_VATTENVIKT, 0.0).astype(np.float64)
    S = _lerp_cols(BLOM_TORRGRANS_MIN, BLOM_TORRGRANS_MAX,
                   _trait_unit_cols(t, _T_BLOM_TORRGRANS, 0.5))
    return w, S


def flora_grobas_cols(traits2d: np.ndarray) -> np.ndarray:
    """Ψb50 i MPa för mogna frön, en per rad i `traits2d`."""
    t = np.asarray(traits2d, dtype=np.float32)
    return _lerp_cols(GROBAS_MIN, GROBAS_MAX, _trait_unit_cols(t, _T_GROBAS, 0.5))


# Fröbankens årliga överlevnad (P13 F2, beslut 3b, docs/vaxternas-livscykel.md
# 10.13). Formen följer fröets form och massa: platta och avlånga frön blir
# inte bestående (Thompson m.fl. 1993, refs/thompson-1993.pdf,
# s. 237–238), och vingandelen (`apparatus`) står för formen. Massan har ett
# svagt samband, r = −0,27 mot log massa i Saatkamps bilaga.
#
# `logit(s_år) = L0 − B_APP · (a − A_REF) − B_LNM · (ln m − LNM_REF)`.
#
# **Kalibrerade konstanter.** Nivån och spridningen är Saatkamp m.fl. 2009
# (refs/saatkamp-2009.pdf, bilagan, 35 arter): median 0,85,
# tionde percentilen 0,58 och nittionde 0,96, alltså logit 1,735 och en
# standardavvikelse i logit på 1,11. Den fördelas efter Saatkamps r: massan
# bär 0,27² = 7 % av variansen och vingandelen resten. Lutningarna är
# kalibrerade mot grundarnas spridning i `oppen6-256-utan-fauna` efter ett
# halvår (runs/p13-f1, k4-f1: vingandel p10–p90 0,068–0,43, frömassa
# 0,00036–0,153 kg): B_APP = 1,073 / 0,141 och B_LNM = 0,30 / 2,36.
FROBANK_LOGIT_S0 = 1.735
FROBANK_B_APP = 7.6
FROBANK_A_REF = 0.245
FROBANK_B_LNM = 0.127
FROBANK_LNM_REF = -4.58


def frobank_overlevnad_ar(apparatus, seed_mass):
    """Fröets årliga överlevnad i banken, ur vingandel och massa (kg). Array."""
    a = np.asarray(apparatus, dtype=np.float64)
    lnm = np.log(np.maximum(1e-12, np.asarray(seed_mass, dtype=np.float64)))
    x = FROBANK_LOGIT_S0 - FROBANK_B_APP * (a - FROBANK_A_REF) - FROBANK_B_LNM * (lnm - FROBANK_LNM_REF)
    return 1.0 / (1.0 + np.exp(-x))


def establish_p(provision, crowd):
    """
    Etableringssannolikhet ur fröets förråd. Hillfunktion med exponent 2, så
    att optimum finns och ligger på halvmättnaden. Skalär eller array.
    """
    return establish_p_ur_halv(provision, establish_halv(crowd))


def establish_halv(crowd):
    """
    Etableringens halvmättnad i målcellen, ur cellens anspråkade area. Beror
    bara på cellen, så spridningen räknar den en gång per cell (0475).
    """
    return ESTABLISH_HALF * np.exp(ESTABLISH_CROWD * np.maximum(0.0, crowd))


def establish_p_ur_halv(provision, h):
    """`establish_p` med halvmättnaden `h` (`establish_halv`) given."""
    pr = np.maximum(0.0, provision)
    return (pr * pr) / (pr * pr + h * h)


def dispersal_scale(adult_mass, apparatus, seed_mass):
    """Avståndskärnans skala i cellbredder. Skalär eller array."""
    a = np.maximum(1e-6, apparatus)
    return (DISPERSAL_SCALE
            * np.maximum(1e-9, adult_mass) ** (1.0 / 3.0)
            * a ** (1.0 / 3.0)
            / np.maximum(1e-9, seed_mass) ** (1.0 / 6.0))


def flora_repro_alloc(traits: np.ndarray | None, R: FloraRanges = FloraRanges()) -> float:
    """
    Andel av näringsinkomsten som avsätts till reproduktion.

    Tar över `_T_GROWTH`, som blev ledigt när tillväxten blev inkomstbegränsad.
    Locuset kodade en logistisk takt vars `regen · dt` låg mellan 260 och 2 600
    och därför saturerade mot vuxenmassetaket varje tick — det hade i praktiken
    ingen konsekvens. Genomet växer alltså inte.
    """
    return _lerp(R.repro_alloc_min, R.repro_alloc_max, growth_from_traits(traits, default=0.5))


def flora_adult_mass(
    traits: np.ndarray | None,
    mass_scale: float,
    R: FloraRanges = FloraRanges(),
) -> float:
    """Vuxenmassa i kg. `mass_scale` är världens massaskala, WorldParams.B_K."""
    k = _lerp(R.adult_mass_k_min, R.adult_mass_k_max, adult_mass_from_traits(traits, default=0.5))
    return float(k) * float(mass_scale)


def flora_temp_opt(traits: np.ndarray | None, R: FloraRanges = FloraRanges()) -> float:
    return _lerp(R.temp_opt_min, R.temp_opt_max, temp_opt_from_traits(traits, default=0.5))


def flora_temp_width(traits: np.ndarray | None, R: FloraRanges = FloraRanges()) -> float:
    return _lerp(R.temp_width_min, R.temp_width_max, temp_width_from_traits(traits, default=0.5))


def flora_repro_capacity(traits: np.ndarray | None) -> float:
    """
    sexual_mode nära 0 ger asexuell flora med hög lokal reproduktionsbenägenhet.
    Skalfritt mått i [0, 1] — ingen range behövs.
    """
    sexual = sexual_mode_from_traits(traits, default=0.0)
    return float(max(0.0, 1.0 - sexual))


def flora_skott_ln_hojd(traits: np.ndarray | None) -> float:
    """ln av skottets höjd i meter ur `_T_SKOTT_HOJD` (0344), linjär i locus."""
    u = trait_unit(traits, _T_SKOTT_HOJD, default=0.5)
    return math.log(SKOTT_HOJD_MIN) + float(u) * math.log(SKOTT_HOJD_MAX / SKOTT_HOJD_MIN)


def flora_struktur(traits: np.ndarray | None) -> float:
    """
    Florans strukturandel: skottets stödandel vid den ärvda höjden (0344).
    Ersätter `structure_fraction` för floran.
    """
    return float(skott_struktur_ln(flora_skott_ln_hojd(traits)))


def _trait_unit_cols(traits2d: np.ndarray, i: int, default: float) -> np.ndarray:
    """
    `trait_unit` för en kolumn, bit för bit lika den skalära.

    Exponentialfunktionen tas med `math.exp` element för element. numpy:s
    `exp` kan på den här maskinen gå genom en egen SIMD-rutin som inte
    garanterat ger libm:s sista bit, och då vore sådden inte längre samma
    sådd. Resten är elementvis aritmetik med samma operationer i samma
    ordning som `_sigmoid`.
    """
    n = int(traits2d.shape[0])
    if i < 0 or i >= int(traits2d.shape[1]):
        return np.full(n, _sigmoid(default), dtype=np.float64)
    v = np.clip(traits2d[:, i].astype(np.float64), -8.0, 8.0)
    e = np.fromiter(map(math.exp, (-v).tolist()), dtype=np.float64, count=n)
    return 1.0 / (1.0 + e)


def _lerp_cols(a: float, b: float, u: np.ndarray) -> np.ndarray:
    return float(a) + (float(b) - float(a)) * u


def flora_fenotyp_batch(
    traits2d: np.ndarray,
    mass_scale: float,
    e_labile_per_kg: float,
    R: FloraRanges = FloraRanges(),
) -> dict[str, np.ndarray]:
    """
    Florans fenotyp för många plantor på en gång, som float64-arrayer.

    Varje fält är bit för bit vad den skalära funktionen med samma namn ger
    för samma traitvektor (0300); de skalära funktionerna ovan äger
    semantiken, och den här följer dem uttryck för uttryck. Används av
    sådden, där plantorna är miljoner och den skalära vägen tog 93 % av
    uppstarten vid 1024².
    """
    t = np.asarray(traits2d, dtype=np.float32)
    # Höjden som `flora_skott_ln_hojd`, med samma operationer i samma ordning.
    ln_hojd = (math.log(SKOTT_HOJD_MIN)
               + _trait_unit_cols(t, _T_SKOTT_HOJD, 0.5) * math.log(SKOTT_HOJD_MAX / SKOTT_HOJD_MIN))
    struct = skott_struktur_ln(ln_hojd)
    lo, hi = np.log(SEED_MASS_MIN), np.log(SEED_MASS_MAX)
    seed_u = _trait_unit_cols(t, _T_SEED_MASS, 0.5)
    sexual = _trait_unit_cols(t, _T_SEXUAL_MODE, 0.0)
    rho = DENSITY_LABILE * (1.0 - np.clip(struct, 0.0, 1.0)) + DENSITY_STRUCT * np.clip(struct, 0.0, 1.0)
    return {
        "structure": struct,
        "energy_density": float(e_labile_per_kg) * (1.0 - struct),
        "repro_alloc": _lerp_cols(R.repro_alloc_min, R.repro_alloc_max,
                                  _trait_unit_cols(t, _T_GROWTH, 0.5)),
        "root_alloc": _lerp_cols(ROOT_ALLOC_MIN, ROOT_ALLOC_MAX,
                                 _trait_unit_cols(t, _T_ROOT_ALLOC, 0.5)),
        "maturity": _lerp_cols(MATURITY_MIN, MATURITY_MAX,
                               _trait_unit_cols(t, _T_MATURITY, 0.3)),
        "adult_mass": _lerp_cols(R.adult_mass_k_min, R.adult_mass_k_max,
                                 _trait_unit_cols(t, _T_ADULT_MASS, 0.5)) * float(mass_scale),
        "temp_opt": _lerp_cols(R.temp_opt_min, R.temp_opt_max,
                               _trait_unit_cols(t, _T_TEMP_OPT, 0.5)),
        "temp_width": _lerp_cols(R.temp_width_min, R.temp_width_max,
                                 _trait_unit_cols(t, _T_TEMP_WIDTH, 0.5)),
        "apparatus": APPARATUS_MAX * _trait_unit_cols(t, _T_DISPERSAL, 0.5),
        "seed_mass": np.exp(lo + (hi - lo) * seed_u),
        "repro_capacity": np.maximum(0.0, 1.0 - sexual),
        "buoyancy": np.clip(1.0 - np.abs(rho - 1.0) / DENSITY_DEV_REF, 0.0, 1.0),
        **dict(zip(("blom_dsd", "blom_troskel", "blom_fonster"), flora_blom_cols(t))),
        **dict(zip(("blom_vikt", "blom_torrgrans"), flora_vattengrind_cols(t))),
    }

# ---------------------------------------------------------------------------
# Tidsbudgetens storheter (0252)
# ---------------------------------------------------------------------------
#
# Dygnet delas i sömn, bete, färd och vila (`docs/synens-axlar.md` §10b). I
# 0252 läses storheterna bara av budgeten i skugga, som räknar fram budgeten
# utan att tillämpa den. Massan är den magra våta massan i kg, som i övrig
# allometri. Varje konstant har källa; de svagt förankrade är markerade.

# Sömn i timmar per dygn, växtätare: 9,47 · M^−0,159. Anpassad till msleep-
# datasetet (Allison & Cicchetti 1976; Savage & West 2007), 32 växtätare,
# r = −0,88. Värdena är mest mätta i fångenskap.
SOMN_H_REF = 9.47
SOMN_EXP = -0.159

# Sömntryckets tidskonstanter, tvåprocessmodellen (0393, `docs/varldens-skala.md`
# 2.3). Mus: Franken, Chollet & Tafti 2001, J. Neurosci. 21: 2610, tabell 1,
# medel av sex inavlade stammar: uppbyggnaden τ_i 8,3 h (5,3–12,6), avklingningen
# τ_d 1,7 h (1,5–1,9, lika över stammarna); `refs/franken-2001.pdf`. Musens
# massa 0,029 kg: försök 1 vägde 24–35 g, försök 2 29,3 ± 1,1 g (Methods,
# s. 2611). Människa: Daan, Beersma & Borbély 1984, Am. J. Physiol. 246: R161,
# avsnitt IIA: avklingningen 0,238 per timme och uppbyggnaden 0,055 per timme,
# alltså 4,2 h och 18,2 h; massan 70 kg är antagen; `refs/daan-1984.pdf`.
# Exponenterna är tvåpunktsallometri mellan dem, svagt förankrade (två arter,
# två mätmetoder).
SOMN_M_MUS_KG = 0.029
SOMN_TAU_V_MUS_H = 8.3
SOMN_TAU_S_MUS_H = 1.7
SOMN_TAU_V_EXP = math.log(18.2 / 8.3) / math.log(70.0 / SOMN_M_MUS_KG)    # 0,101
SOMN_TAU_S_EXP = math.log(4.2 / 1.7) / math.log(70.0 / SOMN_M_MUS_KG)     # 0,116

# Munnens bredd, framtändernas bredd hos betare: 8,6 · M^0,36 mm
# (Illius & Gordon 1987, J. Anim. Ecol. 56: 989, 32 arter av idisslare).
MUN_MM_REF = 8.6
MUN_EXP = 0.36

# Huvudets räckvidd från ståplatsen. Skalar som M^⅓ (långa ben nära geometrisk
# likformighet, Alexander m.fl. 1979). **Svagt förankrad:** mjölkgetters
# foderplatser upp till 0,5 m från mitten, getens vikt antagen till 60 kg.
RACKVIDD_M_REF = 0.5
RACKVIDD_M_REF_KG = 60.0

# Ätplatsens halvvinkel. **Antagande** (användaren, 25 september): djuret betar
# tio grader åt vardera sidan. Vinkeln ändrar inte intaget, bara strövfarten.
ATPLATS_HALVVINKEL_RAD = math.radians(10.0)

# Tiden att bita av en tugga, oberoende av massan: 0,015 min (Shipley m.fl.
# 1994, Am. Nat. 143: 1055).
T_BIT_MIN = 0.015

# Tackor på rörsvingel (PMC7366922): 61,9 kg, högsta intagstakt 5,61 g/min vid
# tuggmassan 91,5 mg. Tuggans tak skalar som M^0,72 och tuggningen som M^0,70
# (Shipley m.fl. 1994). Tuggningstakten löses ur tiden per tugga,
# 91,5 mg / (0,0163 − 0,015) min ≈ 70 g/min — **känslig**, eftersom den kommer
# ur en liten skillnad.
TACKA_KG = 61.9
TUGG_TAK_KG_REF = 91.5e-6
TUGG_TAK_EXP = 0.72
TUGGNING_KG_MIN_REF = 0.070
TUGGNING_EXP = 0.70

# Föredragen travfart 1,09 · M^0,222 m/s (Heglund & Taylor 1988, J. Exp. Biol.
# 138: 301, 16 arter 30 g–200 kg).
FARD_M_S_REF = 1.09
FARD_EXP = 0.222


def somn_h_per_dygn(M_kg):
    """Sömn i timmar per dygn. Skalär eller array."""
    return SOMN_H_REF * np.maximum(1e-6, M_kg) ** SOMN_EXP


def somn_tau_h(M_kg):
    """
    Sömntryckets tidskonstanter i timmar, `(τ_v, τ_s)`: uppbyggnaden när
    djuret är vaket och avklingningen när det sover. Tvåpunktsallometri
    mellan mus och människa, se `SOMN_TAU_V_MUS_H`. Vid 1,2 kg 12,2 h och
    2,64 h. Skalär eller array.
    """
    m = np.maximum(1e-6, M_kg) / SOMN_M_MUS_KG
    return SOMN_TAU_V_MUS_H * m ** SOMN_TAU_V_EXP, SOMN_TAU_S_MUS_H * m ** SOMN_TAU_S_EXP


def somn_troskel(T_h, tau_v, tau_s):
    """
    Tröskeln H för att somna (0393, `docs/varldens-skala.md` 2.3), vald så att
    ett ostört djur i jämvikt sover `T_h` timmar per dygn: trycket går från
    `H · e^(−T/τ_s)` till H under de vakna `W = 24 − T` timmarna.
    `H = (1 − e^(−W/τ_v)) / (1 − e^(−T/τ_s − W/τ_v))`. Kalibrerad mot
    `somn_h_per_dygn`, alltså inte fri.
    """
    T = np.asarray(T_h, dtype=np.float64)
    W = 24.0 - T
    return (1.0 - np.exp(-W / tau_v)) / (1.0 - np.exp(-T / tau_s - W / tau_v))


def somn_jamvikt(t_sedan_upp_h, dag_h, T_h, tau_v, tau_s, H):
    """
    Sömntrycket och sömnen för ett ostört djur i jämvikt, `t_sedan_upp_h`
    timmar efter soluppgången (0393). Startvärde för ett djur som träder in
    i världen. Djuret vaknar i gryningen med `H · e^(−T/τ_s)`, somnar när
    trycket når H men inte före solnedgången (`dag_h` efter
    soluppgången), och sover sedan. Returnerar `(S, sover)`.
    """
    t = np.asarray(t_sedan_upp_h, dtype=np.float64)
    S_w = H * np.exp(-np.asarray(T_h) / tau_s)
    t_in = np.maximum(24.0 - np.asarray(T_h), float(dag_h))
    S_in = 1.0 - (1.0 - S_w) * np.exp(-t_in / tau_v)
    sover = t >= t_in
    S = np.where(sover,
                 S_in * np.exp(-np.maximum(0.0, t - t_in) / tau_s),
                 1.0 - (1.0 - S_w) * np.exp(-t / tau_v))
    return S, sover


def somn_steg(S, sov_forra, vackt, natt, dt_h, tau_v, tau_s, H):
    """
    Ett steg av tvåprocessmodellen (0393, användarens beslut 5 december,
    `docs/varldens-skala.md` 2.3; Borbély 1982, Daan m.fl. 1984).

    Först trycket under den förra ticken: det klingar av med `τ_s` för den
    som sov och inte väcktes, och stiger mot 1 med `τ_v` för alla andra
    (Franken m.fl. 2001, ekv. 1–2). Sedan övergångarna vid den här tickens
    början: på natten somnar djuret när `S ≥ H` och vaknar inte av sig
    självt; på dagen somnar det inte, och den som sover vaknar när `S < H`.
    Ett djur som väcktes av hot, kyla eller svält lämnar inte
    sömntillståndet.

    Arrayer per djur; `natt` och `dt_h` gäller alla. Returnerar `(S, sover)`.
    """
    sov_forra = np.asarray(sov_forra, dtype=bool)
    sov_t = sov_forra & ~np.asarray(vackt, dtype=bool)
    S = np.where(sov_t,
                 S * np.exp(-dt_h / tau_s),
                 1.0 - (1.0 - S) * np.exp(-dt_h / tau_v))
    if natt:
        sover = sov_forra | (S >= H)
    else:
        sover = sov_forra & (S >= H)
    return S, sover


def munbredd_m(M_kg):
    """Munnens bredd i meter."""
    return MUN_MM_REF * 1e-3 * np.maximum(1e-6, M_kg) ** MUN_EXP


def rackvidd_m(M_kg):
    """Huvudets räckvidd från ståplatsen i meter."""
    return RACKVIDD_M_REF * (np.maximum(1e-6, M_kg) / RACKVIDD_M_REF_KG) ** (1.0 / 3.0)


def atplats_yta_m2(M_kg):
    """Sektorn framför djuret, ±halvvinkeln ut till räckvidden."""
    r = rackvidd_m(M_kg)
    return ATPLATS_HALVVINKEL_RAD * r * r


def tuggans_matt(M_kg):
    """
    Det i tuggan som bara beror på massan: munnens bredd `b` (m), tuggans
    tak `tak` (kg) och tuggningens takt `R` (kg per minut). Bruten ur
    `tugga_kg` och `intagstakt_kg_min` (0431), så att betet över alla djur
    kan räkna dem en gång per djur och tick.
    """
    b = munbredd_m(M_kg)
    tak = TUGG_TAK_KG_REF * (np.maximum(1e-6, M_kg) / TACKA_KG) ** TUGG_TAK_EXP
    R = TUGGNING_KG_MIN_REF * (np.maximum(1e-6, M_kg) / TACKA_KG) ** TUGGNING_EXP
    return b, tak, R


def tugga_kg(M_kg, rho_kg_m2):
    """
    Tuggans massa: det som står under munnen i glest bete, munnens tak i tätt.
    `rho_kg_m2` är den åtkomliga biomassan per ytenhet.
    """
    b, tak, _ = tuggans_matt(M_kg)
    return np.minimum(np.maximum(0.0, rho_kg_m2) * b * b, tak)


def intagstakt_kg_min(M_kg, rho_kg_m2):
    """Shipleys form: tuggan delad med tiden att bita och tugga den."""
    s = tugga_kg(M_kg, rho_kg_m2)
    _, _, R = tuggans_matt(M_kg)
    return s / (T_BIT_MIN + s / R)


def strovfart_m_min(M_kg, rho_kg_m2):
    """
    Betets strövfart: ett kliv om räckvidden när ätplatsens tuggor är tagna.
    Tuggorna per plats är ätplatsens yta genom munnens yta.
    """
    b = munbredd_m(M_kg)
    s = tugga_kg(M_kg, rho_kg_m2)
    R = TUGGNING_KG_MIN_REF * (np.maximum(1e-6, M_kg) / TACKA_KG) ** TUGGNING_EXP
    t_plats = (atplats_yta_m2(M_kg) / (b * b)) * (T_BIT_MIN + s / R)
    return rackvidd_m(M_kg) / np.maximum(1e-12, t_plats)


# Kontaktropet (0376, `docs/synens-axlar.md` 4). Källnivån och tröskeln ur
# Green m.fl. 2020 (`refs/green-2020.pdf`): ropet 85,7 dB SPL på 1 m (3.1),
# hörseltröskeln 28,3 dB vid 10 kHz (3.2). Nivån är densamma för alla
# storlekar (Jakobsen m.fl. 2021, `refs/jakobsen-2021.pdf` figur 3B).
# Överdämpningen nära marken utöver sfärisk spridning, källa och mottagare
# 9 cm över marken, *avläst ur figur 2* hos Green: mätt nivå 83 / 57 / 45 /
# 36 dB vid 1 / 5 / 10 / 20 m mot sfäriskt 85,7 / 71,7 / 65,7 / 59,7 dB.
# Bortom 20 m närmar sig mätningen bruset (26,3 dB) och läses inte; dämpningen
# hålls där på 24 dB. Ropet hörs då till 47 m, nära Greens aktiva rymd om
# omkring 50 m.
ROP_L0_DB = 85.7
HORSEL_TROSKEL_DB = 28.3
_ROP_R_M = np.array([1.0, 5.0, 10.0, 20.0])
_ROP_A_DB = np.array([0.0, 14.0, 20.0, 24.0])


# Kontaktropets högsta takt, rop per dygn, för ett djur med soc_bias = 1 som
# inte ser någon artfrände (0383, `docs/synens-axlar.md` 4). Takten är
# `soc_bias · ROP_TAKT_PER_DYGN`, och sannolikheten att djuret ropat sedan
# sin förra synrunda `1 − exp(−takt · Δt)`. *Kalibrerad* mot ropet före 0383
# (sannolikheten soc_bias per synrunda): vid den uppmätta synrundan, medel
# 1,9–2,2 dygn (0379), ger soc_bias 0,7 sannolikheten 0,75 mot 0,70. Ingen
# källa: för små däggdjur fanns ingen uppmätt takt, för får bara att
# isolerade djur bräker oftare (sökt 4 december).
ROP_TAKT_PER_DYGN = 1.0


def rop_niva_db(r_m):
    """Ropets nivå i dB SPL på avståndet `r_m` meter. Skalär eller array."""
    r = np.maximum(1.0, np.asarray(r_m, dtype=np.float64))
    A = np.interp(np.log(r), np.log(_ROP_R_M), _ROP_A_DB)
    return ROP_L0_DB - 20.0 * np.log10(r) - A


_OGA_TAB = None


def ogonhojd_m(M_kg, spanar=False):
    """
    Ögats höjd över marken i meter (0375, `docs/synens-axlar.md` 4). Stående:
    huvudets mitt i förlagans stående hållning (`djurets_forlaga.hallning`).
    Spanande, rest på bakbenen: höftens höjd plus avståndet från höften till
    huvudet längs ryggen och halsen. 0,08 / 0,13 / 0,19 m stående och
    0,20 / 0,32 / 0,43 m spanande vid 0,3 / 1 / 2 kg (höften ur Pontzer sedan 0380). Förlagan är en ritkonvention
    med beslutade mått (`docs/djurens-anatomi.md` 4.3); tabellen räknas en
    gång och interpoleras i ln M. Skalär eller array.
    """
    global _OGA_TAB
    if _OGA_TAB is None:
        import djurets_forlaga as F
        Ms = np.exp(np.linspace(np.log(0.01), np.log(50.0), 40))
        st = np.empty(Ms.size); sp = np.empty(Ms.size)
        for i, M in enumerate(Ms):
            p_ = F.hallning(F.kropp(M=float(M)), "star")
            st[i] = p_["C"][1]
            sp[i] = p_["hoft"][1] + abs(p_["C"][0] - p_["hoft"][0])
        _OGA_TAB = (np.log(Ms), st, sp)
    lnM, st, sp = _OGA_TAB
    x = np.log(np.maximum(1e-3, np.asarray(M_kg, dtype=np.float64)))
    return np.where(np.asarray(spanar, dtype=bool), np.interp(x, lnM, sp), np.interp(x, lnM, st))


_BAL_TAB = None


def balens_langd_m(M_kg):
    """
    Bålens längd i meter ur förlagan (`djurets_forlaga.kropp`,
    `docs/djurens-anatomi.md` 4.3): 74 % av den magra volymen plus fettet vid
    referensfettet, proportionerna 1 : 0,40 : 0,36. 16 / 27 cm vid 0,4 / 2 kg.
    Flockens kollisionsgräns (0381). Tabell över 0,01–50 kg, interpolerad i
    ln M. Skalär eller array.
    """
    global _BAL_TAB
    if _BAL_TAB is None:
        import djurets_forlaga as F
        Ms = np.exp(np.linspace(np.log(0.01), np.log(50.0), 40))
        _BAL_TAB = (np.log(Ms), np.array([F.kropp(M=float(M))["L_bal"] for M in Ms]))
    lnM, L = _BAL_TAB
    x = np.log(np.maximum(1e-3, np.asarray(M_kg, dtype=np.float64)))
    return np.interp(x, lnM, L)


def fardfart_m_min(M_kg):
    """Föredragen travfart i meter per minut."""
    return FARD_M_S_REF * 60.0 * np.maximum(1e-6, M_kg) ** FARD_EXP
