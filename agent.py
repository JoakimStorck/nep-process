# agent.py
from __future__ import annotations


import math, random
from dataclasses import dataclass, field, replace
from typing import ClassVar, Iterable, Optional, Tuple

import numpy as np

from world import World, clamp, DYGN
from mlp import MLPGenome
from phenotype import (
    Phenotype,
    derive_pheno,
    phenotype_summary,
    diet_efficiency,
    assimilated_fraction,
    nutrient_content,
    direction_tau,
    body_depth,
    balens_langd_m,
    fardfart_m_min,
    LENGTH_UNIT_M,
    NUTRIENT_PER_KG_LABILE,
    NUTRIENT_PER_KG_STRUCT,
    E_FOOD_LABILE_J_PER_KG,
    E_FIBER_J_PER_KG,
    FERMENTATION_LOSS,
    fiber_fraction,
    retention_time_h,
    fermented_fraction,
    tarmens_genomflode_kg,
    tarm_torrsubstans_kg,
    LEAN_DM_FRAC,
    WEAN_MASS_FRAC,
    GLYCOGEN_WATER_PER_KG,
    ADIPOSE_LIPID_FRAC,
    FETUS_DM_FRAC,
    E_GLYCOGEN_J_PER_KG,
    E_LIPID_J_PER_KG,
    E_PROTEIN_J_PER_KG,
    N_PER_KG_PROTEIN,
    ENDOGENOUS_N_PER_J,
    N_POOL_CAP_FRAC,
)

from grid import Grid
from organism_store import next_organism_id
import styrning


# -------------------------
# Agent ids
# -------------------------
# Agent-ID hämtas ur den gemensamma organism-id-rymden i organism_store.
# Fauna och flora får aldrig ha egna räknare: id ska vara unikt över alla
# organismer, oavsett kapacitetsprofil. Se organism_store.next_organism_id().


def _new_agent_id() -> int:
    return next_organism_id()


# -------------------------
# Sensing helpers
# -------------------------
def _sense_level(u: float) -> int:
    # u in [0,1] -> 0..3
    if u < 0.25:
        return 0
    if u < 0.50:
        return 1
    if u < 0.75:
        return 2
    return 3


def _apply_sense_to_AP(AP: "AgentParams", level: int) -> None:
    # Basnivå (level 0) = default.
    # Höj stegvis: fler strålar + längre räckvidd + mindre brus.
    if level <= 0:
        AP.n_rays = 12
        AP.ray_len_front = 7.0
        AP.noise_sigma = 0.06
    elif level == 1:
        AP.n_rays = 16
        AP.ray_len_front = 8.0
        AP.noise_sigma = 0.055
    elif level == 2:
        AP.n_rays = 24
        AP.ray_len_front = 10.0
        AP.noise_sigma = 0.050
    else:  # level 3
        AP.n_rays = 32
        AP.ray_len_front = 12.0
        AP.noise_sigma = 0.045


# Provtagningen per nivå — strålar gånger räckvidd — och varje nivås tillägg
# över nivå 0 som andel av nivå 3:s tillägg. Sinnenas kostnad skalar med den
# här tabellen; se `AgentParams.SENSE_SHARE_L3` för härledningen. Tabellen
# räknas ur samma tal som `_apply_sense_to_AP` sätter, så de kan inte glida
# isär.
_SENSE_PROV = {0: 12 * 7.0, 1: 16 * 8.0, 2: 24 * 10.0, 3: 32 * 12.0}
_SENSE_ANDEL = {
    L: (_SENSE_PROV[L] - _SENSE_PROV[0]) / (_SENSE_PROV[3] - _SENSE_PROV[0])
    for L in _SENSE_PROV
}

# reproduction helpers

def sigmoid(x: float) -> float:
    # clamp för numerisk stabilitet
    if x < -60.0:
        return 0.0
    if x > 60.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))

from fauna_karnor import kostnad_vag_kernel
import fauna_tabell as _ft

# Generic helpers
def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x
    
# Modellens tidsenhet är månaden (dt = 0,02 ger 50 tick per månad). Omräkning
# för förlopp som anges i minuter, som ett anfall (0243).
MINUTER_PER_MANAD = 60.0 * 24.0 * 365.25 / 12.0   # 43 830

# Markören för ett djur som inte äter under ticken, när betet tagits för alla
# djur på en gång (`Population._bete_alla`, 0431).
BETE_INGEN = ("ingen tugga",)

# -------------------------
# Params
# -------------------------

# Anspråken som väcker ett lugnt eller sovande djur (0391, användarens
# beslut 5 december): hot inom syn eller hörhåll, kyla och svält över sina
# trösklar. Inte kontaktropet.
NATTENS_VACKARE = frozenset(("flykt", "nedkylning", "svält"))

# Instrumentens krok efter valet (0432). `EFTER_VALET(agent, namn)` anropas
# när djurets val är gjort: `_sittande`, `_bunden_*` och `_dir_prof` gäller
# den här ticken, `_vackt`, `_dir_food` och `_dir_vinnare` ännu den förra.
# `None` utan instrument. Bara mätning: kroken får inte skriva i djuret.
EFTER_VALET = None
# Instrumentens krokar efter anspråken (0456). Varje funktion i listan
# anropas `krok(agent, world, anspråk)` en gång per levande djur och tick,
# när djurets anspråk är samlade, med listan av anspråk som
# `_samla_anspravk` lämnar den. Instrumenten lindade förut den metoden;
# kroken följer med när anspråken räknas på annat håll än där.
ANSPRAKENS_KROKAR: list = []

@dataclass
class AgentParams:
    # ------------------------
    # Time discretization
    # ------------------------
    dt: float = DYGN   # ett dygn (0250)

    def tick_av(self, dygn: float) -> int:
        """
        En tid i dygn som ett antal tick vid `dt` (0378,
        `docs/varldens-skala.md` 2.3). Vid dygnstick är det samma tal.
        """
        return int(round(float(dygn) * DYGN / float(self.dt)))

    # ------------------------
    # Steering / policy kinematics
    # ------------------------

    # --- Styrningens kinematik -------------------------------------------
    #
    # `turn_rate` var 300 rad/månad, vilket vid dt = 0,02 ger 6,0 rad per tick
    # mot ett helt varv på 6,28. Riktningen kunde alltså slumpas om helt på ett
    # tick, och gjorde det: uppmätt rakhet — nettoförflyttning genom bansträcka
    # över livet — var 0,069, alltså 1 563 cellbredders bana för 85 cellbredders
    # förflyttning. Se docs/arkiv/rorelsens-arkitektur.md, Del 1.
    #
    # Taket på vridhastigheten, i rad per månad. Vid 25 vänder en organism 180°
    # på ungefär åtta tick i stället för på ett.
    # `turn_rate_max` borttagen i 0220: kursen sätts direkt varje tick.

    # Relaxationstakt mot önskad riktning, 1/månad. Styrningen är analytisk
    # relaxation och inte proportionell förstärkning per tick: den gamla formen
    # hade förstärkningen 1,54 per tick, alltså översläng med teckenbyte varje
    # tick. Formen nedan kan inte slå över vid något dt.
    # `turn_gain` borttagen i 0220, av samma skäl.

    # Lateral acceleration i cellbredder per månad². Svängradien följer av
    # centripetalvillkoret: ω ≤ a_lat / v, alltså r = v²/a_lat. Fart köper
    # räckvidd och kostar manöverförmåga, vilket är mekanism och inte
    # kostnadsparameter. Talet är satt så att svängradien vid uppmätt marschfart
    # (37 cellbredder per månad) blir omkring 1,5 cellbredder — en organism ska
    # kunna vända inom sitt eget synfält, annars går födostyrningen sönder.
    # `lat_accel_max` borttagen i 0220: svängradien hörde till den gamla
    # kursrelaxationen.

    # --- Riktningens persistens: områdessökning mot färd -------------------
    #
    # Rotationsdiffusionen uttrycks som en persistenstid och inte som en
    # brusamplitud, och bruset skalar med √dt så att diffusionen blir
    # tidsstegsinvariant. Den gamla formen skalade med dt och halverades därför
    # när tidssteget halverades.
    #
    # Persistensen är **tillståndsberoende**, inte konstant. Kringgående sök i
    # ett område är rätt beteende när födan är riklig — det finns ingen
    # anledning att färdas då, och den slingrande banan håller organismen kvar
    # på fläcken. Rak färd är rätt när det finns ett incitament att ta sig
    # någon annanstans. Det är områdesbegränsad sökning, och den är en av de
    # bäst belagda rörelsemönstren i naturen.
    #
    # `explore_drive` byter därmed roll: den höjde tidigare bruset, alltså gav
    # mer utforskning *mindre* effektiv förflyttning. Nu väljer den regim.
    dir_tau_local: float = 0.35   # månader; kringgående sök på fläcken
    dir_tau_min: float = 1.5      # månader; färdregim vid mobility = 0
    dir_tau_max: float = 15.0     # månader; färdregim vid mobility = 1

    # ------------------------
    # Sensing / perception
    # ------------------------
    n_rays: int = 12
    ray_len_front: float = 7.0    # max räckvidd framåt (ellipsens långa halva)
    # Artfrändesynens form. Sedan 0084 läser världskanalerna sitt grannskap
    # isotropt via sektoraggregat; ellipsen styr numera bara var en artfrände
    # kan upptäckas.
    #
    # Vid 0,7 gav r(θ) = r_front(1−e)/(1−e·cos θ) tio enheter rakt fram, tre
    # åt sidan och 1,8 rakt bak. En flockkamrat som färdas jämsides på fyra
    # enheters avstånd var alltså osynlig — och det är just där en flockkamrat
    # befinner sig. Visuellt syntes det som att djur upptäckte varandra
    # frontalt, gjorde en ömsesidig riktningsändring och sedan fortsatte i
    # tangentens riktning, eftersom motparten försvann ur perceptionen i samma
    # ögonblick som de passerade.
    #
    # Vid 0,3 blir det tio fram, sju åt sidan och 5,4 bak. Framåtriktningen är
    # kvar men sidosynen räcker för att hålla sällskap. Samma ändring bör också
    # höja parningsfrekvensen, som legat på sex till sju procent av alla
    # tillfällen då en partner setts.
    # Kvar bara som historik: synfältet är cirkulärt och delat mellan aggregat
    # och identitet sedan 0101, och ingen kod läser detta värde.
    ray_eccentricity: float = 0.0  # oanvänd sedan 0101
    # Hur många dygn en sedd artfrände minns efter att den lämnat synfältet
    # (i tick före 0378, då en tick redan var ett dygn). 0 = av. Sensingen körs var tionde tick i vila, och djuret förflyttar sig
    # 7,4 enheter däremellan — nästan hela synfältets längd. Utan minne finns
    # grannen bara de tick då den råkar synas, och alignment hinner ett enda
    # samplingstillfälle per möte. Minnet dödräknar grannens position framåt
    # längs dess senast sedda kurs, så att den inte tappas mellan sensingar
    # eller när den glider åt sidan. Styr aldrig parning eller predation —
    # bara styrningen.
    social_memory_dygn: float = 12.0
                                   # r(θ) = r_front×(1-e)/(1-e×cos(θ))
                                   # sida(90°)=r_front×(1-e)≈2.1, bak(180°)≈1.2
    ray_step: float = 1.0
    noise_sigma: float = 0.06

    # Adaptiv sensing-rate (fladdermus-modell):
    # Agenter scannar omgivningen lågfrekvent i frånvaro av stimuli,
    # och växlar till hög frekvens + kortare räckvidd när mat eller grannar detekteras.
    # sense_idle_dygn:     dygn mellan fullständiga skanningar i frånvaro av stimuli
    # sense_alert_dygn:    dygn mellan skanningar när stimuli detekteras
    # Räknade i tick före 0378 och satta när en tick var 14,6 timmar; sedan
    # 0250 är en tick ett dygn, så talen är dygn (`AgentParams.tick_av`).
    # Pingtakten binder inte vid dygnstick (docs/synens-axlar.md 5).
    # sense_alert_thresh:  u-signal som räknas som "detekterad" (0=ingenting, 1=max)
    sense_idle_dygn: float = 10.0
    sense_alert_dygn: float = 3.0
    # Sällskapsbehovets tidskonstant (0382, `docs/synens-axlar.md` 11, steg
    # b): behovet närmar sig underskottet av kontakt med kamraterna med den
    # här takten, åt båda hållen. *Storleksordning ur källa, svag:* gnagare som
    # isolerats 2–48 timmar ägnar mer tid åt socialt beteende (Matthews & Tye
    # 2019, s. 6, refs/matthews-2019.pdf); Matthews m.fl. 2016 prövar bara 24
    # timmar och visar ökningen hos kontrollerna bara som en trend (fig. 6E).
    # Ett dygn är valt därefter, och märks som storleksordning.
    sallskapsbehov_tau_dygn: float = 1.0
    sense_alert_thresh: float = 0.15

    # **Sinnenas kostnad som andel av basalen (0232).**
    #
    # Var `sense_cost_L1..L3 = 0,2 / 0,5 / 1,0` i J per kilo och tidsenhet, mot
    # en basal på 9e6 J per kg^0,75. Uppmätt kostade nivå 3 därmed **0,000013
    # procent av basalomsättningen** — ett enhetsfel på sju tiopotenser, och
    # sinnena var i praktiken gratis. `sense_strength` gjorde vad en kostnadsfri
    # trait alltid gör: medianen gick 0,462 -> 0,958 och nålades mot nivå 3.
    #
    # **Härledningen.** Sinnesapparaten är nervvävnad, och nervvävnad är dyr:
    # den massaspecifika ämnesomsättningen ligger omkring tjugo gånger kroppens
    # genomsnitt. En uppgradering som fyrdubblar provtagningen motsvarar i
    # storleksordningen en fjärdedels hjärna extra, alltså ~0,25 procent av
    # kroppsmassan, och `0,25 % · 20 = 5 %` av basalen. Det är ankaret för
    # nivå 3.
    #
    # Nivåerna emellan skalar med vad de faktiskt köper, alltså antalet prov
    # per skanning — strålar gånger räckvidd — räknat som tillägg över nivå 0:
    #
    #     nivå 0   12 strålar x  7,0 celler =  84 prov    tillägg     0   0,0 %
    #     nivå 1   16 x  8,0                = 128         tillägg    44   0,7 %
    #     nivå 2   24 x 10,0                = 240         tillägg   156   2,6 %
    #     nivå 3   32 x 12,0                = 384         tillägg   300   5,0 %
    #
    # Att uttrycka kostnaden som en **andel av basalen** i stället för som ett
    # tal per kilo rättar också massberoendet: nervvävnad skalar som `M^0,75`
    # (Jerison), inte som `M^1`. Den gamla formen gjorde sinnena relativt dyrare
    # för stora kroppar, vilket är fel håll.
    SENSE_SHARE_L3: float = 0.05

    # **Vapnets massandel vid fullt vapen (0240).** `predation` är vapnets
    # storlek och skärpa i [0, 1]; vid 1 bär kroppen den här andelen av sin
    # magra massa som vapenvävnad: käkmuskler, förstärkt skalle, tänder och
    # klor. Se `docs/design-regleringen.md`, mekanism 1.
    #
    # **Förankrad, inte härledd.** Käkmuskulaturen hos katt- och hunddjur är i
    # storleksordningen en till två procent av kroppsmassan; med den förstärkta
    # skallen, tänderna och de gripande frambenens extra muskulatur uppskattas
    # hela vapnet till tre procent. Talet är osäkert på en faktor två åt båda
    # hållen.
    #
    # Vävnaden bärs som fostret och de diande ungarna i `M_carry`, så dess
    # kostnad faller ut ur fysiologin som redan finns: underhåll via Kleiber på
    # den burna summan och värmeförlust via samma massa. Ingen egen
    # kostnadskonstant behövs.
    vapen_massandel: float = 0.03

    # ------------------------
    # Feeding: world pool units -> internal energy units
    # ------------------------
    # `eat_rate` (90 kg/mån, massfri) utgick i 0260: taket på intaget är
    # tarmens genomflöde, `phenotype.tarmens_genomflode_kg`.

    # Energy densities (J/kg)
    # E_bio_J_per_kg behålls som bakåtkompatibelt alias för växtbiomassa.
    E_bio_J_per_kg: float = 4.0e6
    # Energi per kilo labil vävnad, gemensam för allt organiskt material.
    # Materialets strukturandel avgör hur stor den labila fraktionen är; se
    # docs/arkiv/substratets-struktur.md.
    E_labile_J_per_kg: float = 9.302e6
    # `E_body_J_per_kg = 7,0e6` är borttagen. Den var kroppens energiinnehåll per
    # kilo vid en antagen strukturandel 0,25, och 0175 ersatte den med
    # `(1 − s)·E_labile`, alltså individens egen sammansättning. Efter det hade
    # den två läsare kvar: det aldrig lästa `_build_E_kg` och en diagnostikpost i
    # pop-loggen som överskattade kroppsenergin drygt två gånger vid den
    # strukturandel populationen faktiskt bär. Båda är rättade i 0191.

    # Conversion efficiencies
    # Matsmältningens verkningsgrad härleds ur substratets strukturandel via
    # phenotype.digestion_efficiency(). De tidigare skilda konstanterna för
    # växt och kadaver kodade som typskillnad det som är en materialegenskap.
    # **Anabolismens verkningsgrad.** Andelen av den reservmassa som binds i ett
    # bygge som faktiskt blir vävnad; resten dissiperas som syntesarbete. Sedan
    # 0191 är den den enda källan till byggkostnaden för både somatisk tillväxt
    # och foster — se `Body.step`, avsnitt (0C). Verkligt intervall hos däggdjur
    # är 0,5 till 0,75.
    anabolism_eff: float = 0.70
    catabolism_eff: float = 0.90

    # Energy storage capacity (J/kg)
    E_cap_per_M: float = 1.4e6

    # ------------------------
    # Energy ledger diagnostics
    # ------------------------
    ledger_eps_abs: float = 1e-8   # NEW: absolute drift tolerance
    ledger_eps_rel: float = 1e-12  # NEW: relative drift tolerance
    assert_ledger: bool = False    # NEW: raise if drift exceeds tolerances    

    # ------------------------
    # Initial physiological state
    # ------------------------
    M0: float = 2.0   # initial body mass
    E0: float = 1.4e6 # initial energy (J)

    # ------------------------
    # Basal metabolism (allometric)
    # ------------------------
    k_basal: float = 9.0e6  # [W]

    # Activity-related metabolic costs (non-locomotor)
    compute_cost: float = 1.5e6  # [W/kg] — skalas upp proportionellt mot n_params vid agentens start

    # Referens-nätverksstorlek för compute_cost-skalning.
    # Baseline = 23-24-24-5 = 1301 parametrar.
    # En agent med ett bredare/djupare nätverk betalar mer metabolt per sekund.
    # compute_cost_eff = compute_cost × (n_params / compute_cost_ref_params)
    compute_cost_ref_params: int = 1301

    # ------------------------
    # Thermoregulation (simple)
    # ------------------------
    Tb_init: float = 37.0
    Tb_set: float = 37.0
    Tb_min: float = 35.0

    heatcap_J_per_kgC: float = 3500.0   # thermal inertia ~ M
    thermo_k_W_per_C: float = 3.0e5       # heat loss coefficient ~ M^(2/3)
    thermo_mass_exp: float = 2.0 / 3.0
    thermo_Pmax_per_kg: float = 5.0e7    # max heat generation (W/kg)
    cold_damage_gain: float = 0.03      # damage per second at severe cold

    # ------------------------
    # Locomotion mechanics
    # ------------------------
    # Kraftbalansen sätter **farten**. Efter 0174 sätter den inte längre
    # energin; se `cot_k`.
    # --- Marschfarten, biomekanisk (0219) --------------------------------
    #
    # Farten löstes tidigare ur en kraftbalans `F_prop = c₁v + c₂v²` med
    # `F_prop ∝ M^(2/3)` och dragkonstanter som inte berodde på massan. Uppmätt
    # gav det `fart ∝ M^0,95` mot verklighetens M^0,17–0,24 — en unge på 0,1 kg
    # rörde sig en fyrtiondel så fort som en vuxen på 2 kg i stället för
    # hälften — och skalan låg fyrtio gånger under den bansträcka
    # energimodellen redan betalade för. `v_max = 100` var, med
    # `docs/arkiv/rorelsens-arkitektur.md`s egna ord, "en klampningsgräns och ingen
    # biologisk fart".
    #
    # Nu sätts marschfarten av kroppsstorleken och energin ligger kvar på
    # Taylors transportkostnad, så de två sidorna talar samma språk.
    #
    # `v_travel_ref` är **riktad** förflyttning vid full gas för ett djur på
    # `v_ref_mass_kg`. Energimodellens bansträcka är 4 340 cellbredder per
    # månad, alltså 1,4 km/dygn, vilket är rätt för en liten växtätare. En
    # födosökande bana är slingrande, så nettoförflyttningen är omkring en
    # tredjedel: 1 200 cellbredder per månad, 0,4 km/dygn.
    v_travel_ref: float = 1200.0
    v_ref_mass_kg: float = 2.0
    v_mass_exp: float = 0.2
    # Kraftbalansens konstanter — `F0`, `force_mass_exp`, `drag_lin`,
    # `drag_quad` och `v_max` — är borttagna i 0220. De hade inga läsare kvar
    # sedan marschfarten härleds biomekaniskt (0219).

    # --- Rörelsens energikostnad ------------------------------------------
    #
    # **Transportkostnad, inte dragdissipation.**
    #
    # `E_move` var `dt · F_prop · v / η`, alltså den effekt kraftbalansen
    # dissiperar. Det är rätt mekanik för en kropp som rör sig genom en vätska
    # vid terminalfart och fel fysiologi för ett djur som går. Ett gående djurs
    # kostnad domineras av inre arbete — extremiteternas acceleration,
    # muskelaktivering, markreaktion — inte av luftmotstånd, och den är därför
    # i god approximation **proportionell mot massa gånger sträcka** och nästan
    # oberoende av farten.
    #
    # Formen hade dessutom fel tecken för allt som hindrar rörelse. Höjt
    # motstånd sänker farten och därmed energin: att vada blev **billigare** än
    # att gå. Vadandet fick därför ett eget additivt tillägg med kommentaren
    # *"den metabola kostnaden för rörelse sätts av muskelarbetet, inte av
    # sträckan man faktiskt tillryggalägger"* — vilket är precis den här
    # principen, men bara tillämpad på symptomet. **Lutningen hade samma fel och
    # fick aldrig något tillägg: att gå uppför var billigare än att gå på
    # platt mark**, eftersom `climb_gain` höjer draget och sänker farten.
    #
    # Här är formen i stället Taylor, Heglund och Maloiy (1982):
    #
    #     E = COT(M) · M · sträcka          COT = cot_k · M^(-0.316)  J/(kg·m)
    #
    # och motståndet **höjer COT** i stället för att sänka farten. Kraftbalansen
    # är orörd och sätter fortfarande farten, så `fartskala`, `water_drag_gain`
    # och lutningstermerna fungerar som förut för rörelsen — de har bara slutat
    # bestämma energin.
    #
    # Sträckan är **bansträckan** och inte förflyttningen: födosökets vandring
    # plus den riktade färden. Samma storhet som betesytan läser i 0172, och
    # därmed skalar bägge med `dt` på samma sätt.
    #
    # Uppmätt gav den gamla formen 34 450 J per agenttick, alltså 10,9 % av
    # underhållet, för en förflyttning på fem meter. Den nya ger 10,6 kJ, alltså
    # 3,4 % — och för en bansträcka på 873 meter. Fem meters gång för en
    # tvåkilos kropp kostar omkring 60 J i verkligheten; modellen tog 34 450.
    #
    # Talen är metabola och inte mekaniska, så de ska **inte** divideras med
    # `locomotion_eff` en gång till. Den konstanten och `wade_cost` har därmed
    # inga läsare kvar och är borttagna.
    cot_k: float = 10.7
    cot_mass_exp: float = -0.316

    # --- Vattnet som medium --------------------------------------------------
    #
    # Draget i vatten multipliceras med `1 + water_drag_gain · (1 − buoyancy) ·
    # min(1, djup / kroppens djup)`. En kropp med neutral täthet möter
    # alltså inget extra motstånd; en tät kropp som måste hålla sig uppe möter
    # mycket.
    #
    # Tätheten är härledd ur strukturandelen och inte ett eget locus, så
    # vattenaxeln ärver `structure`s befintliga avvägning i stället för att
    # behöva en påhittad kostnad. Se phenotype.body_density.
    water_drag_gain: float = 6.0
    # Djupreferensen är **inte längre en parameter**. Den var 0,20, alltså två
    # meter — den djuplek där en tvåkilos organism först räknades som helt
    # nedsänkt. Fårorna i modellen är sjutton centimeter djupa, så mättnaden
    # nåddes aldrig och vattnet kostade i praktiken ingenting: styrningens
    # kostnadsterm flyttade riktningsfördelningen 0,5 procent (1013), och
    # kustkontrollen rörde toppandelen en halv procentenhet (1015).
    #
    # Referensen är nu kroppens eget djup, `phenotype.body_depth`, härlett ur
    # massa och täthet. Se `Agent._body_depth`. Talet är kvar som **golv** för
    # numerisk säkerhet och inte som skala.
    water_depth_floor: float = 1e-4
    # Termisk kostnad vid nedsänkning. Vatten leder värme omkring tjugofem
    # gånger snabbare än luft, och det är det verkliga skälet att nedsänkning
    # är farligt för en jämnvarm organism — inte drunkning. Multiplikator på
    # värmeförlusten, skalad på samma sätt som draget.
    water_heatloss_gain: float = 3.0

    # --- Lutningen som framkomlighet ----------------------------------------
    #
    # Uppför kostar, nedför är billigt men inte gratis. Draget multipliceras
    # med `1 + climb_gain · lutning` uppför och `1 − descend_gain · |lutning|`
    # nedför, båda mättade mot `slope_ref`.
    #
    # Att de två inte är lika stora är fysiologi och inte en avvägning:
    # koncentriskt muskelarbete uppför kostar ungefär tre gånger så mycket som
    # excentriskt arbete nedför. Kvoten mellan de två talen bär den
    # asymmetrin.
    #
    # Uppmätt lutning på land vid 64x128: p10 0,018, median 0,041, p90 0,079,
    # max 0,43. `slope_ref` är satt vid p90, så medianterrängen ligger halvvägs
    # in i skalan och de brantaste sluttningarna mättar.
    # Passiv drift. `drift_gain` är en **dimensionslös** skala på den tidsbudget
    # en flytande kropp har för att följa strömmen: 1,0 är fysisk, 0 stänger av.
    #
    # Den var 12,0 och skulle enligt sin egen kommentar räkna om cellbredder per
    # månad till per tick — en omräkning som inte behövdes, eftersom
    # `discharge` redan är en volym per tick. Tillsammans med `drift_max`,
    # också 12,0, gav den upp till 144 cellbredder på ett tidssteg mot en egen
    # förflyttning på 0,5.
    #
    # **`drift_max` är borttagen.** Den höll tillbaka en singularitet, och ett
    # tak som gör det är inte en parameter utan en förbindelse. Sedan driften
    # räknas som uppehållstid finns ingen obegränsad storhet kvar: vandringen
    # slutar där strömmen slutar. Se `Population._drift_system`.
    drift_gain: float = 1.0

    climb_gain: float = 1.5
    descend_gain: float = 0.5
    slope_ref: float = 0.08

    # ------------------------
    # Starvation / weakness dynamics
    # ------------------------
    # `M_crit` är borttagen i 0230: se `Body.weakness`.
    # **Dödströskeln vid avmagring**, som andel av kroppens egen toppmassa.
    #
    # Villkoret var `M <= M_min` med `M_min = 0.14` — en absolut massa. Det
    # fungerade så länge en kull var en unge och `child_M` alltid låg över den.
    # Med `litter` delas investeringen och en unge kan födas på 0,095 kg, alltså
    # **under dödströskeln**: uppmätt dog trettionio av trettionio ungar av
    # svält vid ålder 0,0 månader.
    #
    # Absolutformen var dessutom fel även för vuxna. En kropp med `M_target`
    # 0,20 kg och en med 4,00 kg dog vid samma 0,14 — den ena vid sjuttio
    # procent av sin vuxenmassa, den andra vid tre och en halv.
    #
    # **Referensen är toppmassan och inte den förväntade.** 0180–0182 bytte till
    # `_M_peak` sedan en tröskel mot ett tillväxtlöfte visat sig vara
    # evolutionärt självmord: `A_mature` föll till sitt golv i varje lång
    # körning. Uppmätt lever populationen stadigt på 0,86 av `expected_mass` i
    # median och 0,35 vid p10 — en tröskel vid 0,65 mot den storheten hade dödat
    # en fjärdedel av alla levande agenttick, mot tolv procent mot toppen. Att
    # vara liten är inte att svälta.
    #
    # **Talet 0,075 var det gamla absoluta villkoret omskrivet, inte fysiologi.**
    # 0,14 kg mot en `M_target` kring 2 kg ger 0,07, och andelen bevarade
    # magnituden i stället för att införa den riktiga storheten. Uppmätt på
    # `f6-256-mager` innebar det att djuren dog vid 6,9 procent av sin toppmassa,
    # alltså efter **93 procents massförlust**. Inget däggdjur når i närheten.
    #
    # Verkligheten: förlust av mager vävnad vid svältdöd ligger på 30–40 procent
    # av utgångsvärdet. Modellens `M` *är* mager vävnad — reserven ligger
    # utanför — så 0,65 svarar mot 35 procents förlust och är den storhet
    # litteraturen mäter. Totalmassans 30–50 procent går inte att använda som
    # ankare här, eftersom modellens reservtak tillåter upp till 74 procent fett
    # av `M` mot däggdjurens 5–15.
    #
    # Tröskeln dödar inte överlevare. Uppmätt över 144 individer dippade 119
    # under 0,65 av sin topp; **åtta kom tillbaka över 0,85, och fyra av dem dog
    # ändå**. Nedgången är i praktiken enkelriktad, så flytten avbryter en
    # självförbränning som inte har någon motsvarighet i biologin snarare än att
    # den avbryter en återhämtning.
    #
    # Hänger ihop med `starve_mass_crit_frac` av konstruktion: se den.
    M_waste_frac: float = 0.65

    # Tidskonstant för toppmassans avklingning, i månader. Lång mot en säsong
    # och kort mot ett liv: en vinter ska inte skriva om vad kroppen är, men ett
    # år av tillbakagång ska göra det. Se `Body._uppdatera_topp`.
    M_peak_tau: float = 12.0
    # Absolut golv, bara för att en massa mot noll inte är en kropp.
    M_min: float = 0.01

    # **Nyföddas livskraftsgolv**, skilt från `M_min` ovan.
    #
    # `M_min` bar två roller: golv för tillväxtkurvan och för en levande kropp,
    # och samtidigt golv för en nyfödd. Så länge en kull var en unge sammanföll
    # de, eftersom `child_M` var hela investeringen. Med `litter` delas
    # investeringen och massan per unge kan bli 0,027 kg — och `M_min` klämde
    # då upp den till 0,14, vilket **skapade massa ur ingenting** och samtidigt
    # dolde hela avvägningen: stora kullar hade blivit gratis.
    #
    # Golvet här är därför lågt och finns bara för att en massa på noll inte är
    # en kropp. Vad som faktiskt är livskraftigt avgörs av fysiologin — en liten
    # unge har högre massspecifik ämnesomsättning, mindre reserv och längre väg
    # till vuxenmassa — och inte av en gräns.
    M_birth_min: float = 0.02
    v_weak_min: float = 0.25
    rep_weak_min: float = 0.20
    starve_stress_gain: float = 1.0

    # ------------------------
    # Fatigue dynamics
    # ------------------------
    fatigue_recover: float = 0.020
    fatigue_effort: float = 0.050

    # ------------------------
    # Damage / frailty (Body.step uses these)
    # ------------------------
    D_max: float = 1.0
    frailty_gain_cap: float = 1.0  # NEW: clamp for pheno.frailty_gain

    # `k_age0`, `k_age1` och `k_ageD` är borttagna i 0228. De bar den
    # kalenderdrivna åldrandeklockan `dD_age`, som utgick i 0226 när åldrandet
    # flyttades till `A` — den irreparabla andelen av omsättningsflödet, som går
    # i takt med ämnesomsättningen per kilo i stället för med tiden.

    # Skadehastighet — grundterm i dD_eff.
    # Kalibrerat så att ung frisk agent har dD << reparationskapacitet (D ≈ 0),
    # men gammal agent (W ≈ 12-15) får D att stiga mot 1.0 → biologisk åldersdöd.
    # Analytisk kalibrering (normal aktivitet, repair_capacity = 0.055, wear_a0 = 0.04):
    #   dD_eff ≈ 0.00130/steg  →  kritisk W ≈ 12  →  naturlig livslängd ≈ 300s
    k_damage: float = 0.06     # var 0.15 → sänkt: grundskadehastigheten var för dominant mot reparation

    # ------------------------
    # Repair / pain homeostasis
    # ------------------------
    # pain
    pain_k_dD: float = 1.0
    pain_k_D: float = 0.2
    pain_k_hunger: float = 0.0
    pain_tau: float = 0.5

    # repair (energy -> D reduction)
    repair_gain: float = 50.0
    # `repair_E_per_D` är borttagen. Den var 2,0e6 J per enhet `D`, oberoende av
    # kroppsmassan, och uttryckligen fittad — kommentaren löd "var 0.02 → sänkt:
    # billigare reparation gör det evolutionärt lönsamt". Sedan 0196 är
    # kostnaden `M · E_labile · (1/anabolism_eff − 1)`: att laga andelen `R` av
    # en kropp är att bygga om `R · M` kilo vävnad, till samma syntesarbete per
    # kilo som tillväxten betalar. Se `Body.step_pain_and_repair`.
    repair_W_decay: float = 0.15   # var 0.3 — mjukare degradering av reparation med ålder
    repair_eta0: float = 1.0
    repair_eta_W: float = 0.1     # var 0.2

    # Legacy / currently unused (kan tas bort när du städat klart)

    # Wear / slitageackumulering (W-dynamik) — driver för åldrande.
    # W växer långsamt hela livet och försämrar reparationskapaciteten exponentiellt.
    #   R_max = repair_capacity × exp(-repair_W_decay × W)
    #
    # Tidsskaleproblem: wear_a0=0.04 gav W=4 vid t=100s (en generation) →
    # reparationen halverades redan i generation 1 → populationskollaps.
    # Mål: W-systemet ska verka på MÅNGA generationers tidsskala.
    #   wear_a0=0.004 → W=0.4 vid t=100s, W=4 vid t=1000s (10 generationer)
    #   repair_W_decay=0.15 → mjukare degradering (var 0.3)
    # Slitagets åldersterm — den enda posten som tickar för ett oskadat djur.
    #
    # Var 0.008, ett tal från sekundskalan (kommentarerna ovan räknar i "t=100s"
    # och "t=350s"). Uppmätt konsekvens: medianskadan i en matt population är
    # exakt noll vid varje mätpunkt, och 97 procent av alla dödsfall är svält.
    # Ett djur med repair_capacity 0,80 dog aldrig av ålder över 600 månader.
    #
    # Slitaget matar både reparationstaket, exp(-0,15·W), och verkningsgraden,
    # exp(-0,10·W). Ett djur som aldrig skadas slits därför aldrig, och ett som
    # aldrig slits reparerar för evigt — åldrandet fanns som inflöde men aldrig
    # som ackumulation. Ålderstermen är det som bryter den loopen.
    #
    # 0,12 är härlett, inte fittat: det placerar åldersdöden på 121, 134 och
    # 153 månader vid repair_capacity 0,15, 0,30 och 0,80. Ingen är odödlig,
    # och axeln köper uppskjuten död i stället för ingenting — vilket är
    # anledningen till att den selekterades nedåt, 0,554 till 0,312, i den
    # uppmätta körningen.
    # --- Betets tak ----------------------------------------------------------
    #
    # Hollings typ II med en svept yta (`graze_take_frac`, `graze_handle_h`,
    # `_svept_yta`, 0171–0172) utgick i 0424. Intaget under ticken är Shipleys
    # intagstakt vid den åtkomliga tätheten där djuret står, gånger den tid
    # av ticken som inte gick åt till att gå (`Agent._perform_feeding`,
    # `Population._consume_flora_from_store`, `docs/synens-axlar.md` 10).

    # Betesgrannskapets radie i celler: de celler tuggan tas ur, närmaste
    # plantan först (0418). Radie 1 mätte bäst i 0171 och är oförändrad.
    graze_reach_cells: int = 1

    # **Bansträckan under födosök**, i längdenheter per månad.
    #
    # Det här är den storhet 0170 saknade och som hela den utredningen ledde
    # fram till. Bansträcka och nettoförflyttning är olika saker: ett betesdjur
    # går ett par kilometer på ett dygn och hamnar några hundra meter bort.
    # Modellen känner bara förflyttningen — `path_len` summerar per-tick-steg,
    # så rakheten inom ett tick är 1,0 per konstruktion medan den uppmätta över
    # ett liv är 0,069.
    #
    # Allt som skalar med **sträcka** var därför underprissatt: betesytan,
    # mötesfrekvensen, och rörelsearbetet. Allt som skalar med **förflyttning**
    # var rätt: positionen, hemområdet, spridningen. Det är därför felet kunnat
    # sitta osynligt — halva modellen är korrekt.
    #
    # 4 340 längdenheter per månad är 868 m per tick, alltså **1,4 km per
    # dygn** — mitt i vad ett litet betesdjur faktiskt går. Talet är valt så att
    # den svepta ytan blir 7,0 cellareor för den **uppmätta medianmassan
    # 1,2 kg**, och därmed reproducerar 0171:s regim; det som ändras är att ytan
    # nu **följer av `dt`** i stället för att vara ett cellantal. Vid ett
    # dygnstick växer den av sig själv.
    #
    # Att kalibrera mot 1,2 kg och inte mot startmassan 2,0 kg är avsiktligt:
    # ytan är kroppsskalad, så det är den massa populationen faktiskt bär som
    # avgör om regimen bevaras. Mot 2,0 kg blev ytan 5,9 för medianindividen.
    #
    # Den implicerade rakheten blir 0,0055, alltså en riktningspersistens på
    # knappt en sekund under betandet. Det är en rimlig storhet för ett djur som
    # tar ett tugg och flyttar nosen. Notera att `direction_tau` är 1,5–15
    # *månader* — det är färdregimens persistens mellan tick och en helt annan
    # sak. Två persistenstider på två skalor: vart man går väljs sällan, vart
    # man sätter nosen ofta.
    #
    # **Rörelsearbetet får inte samma behandling, och det är avsiktligt.**
    # Uppmätt är `E_move` redan 10,9 % av underhållet vid en förflyttning på
    # 0,476 cellbredder per tick. Skalat med bansträckans faktor 154 skulle det
    # bli tiodubbla hela budgeten. Formen är alltså fel — `dt · F_prop · speed`
    # är förflyttningens arbete — men storleken ligger rätt för ett aktivt
    # födosökande djur, som lägger fem till tjugofem procent av sin budget på
    # rörelse. Rätt storlek, fel form. Att rätta formen kräver att dragets
    # konstanter prövas mot en verklig transportkostnad, och det är ett eget
    # arbete. Gjort i 0219; se raden om ticklängd, synvidd och fart i TODO.md.
    forage_path_rate: float = 4340.0

    # **Bansträckan skalar med kroppen (0223).**
    #
    # Talet ovan var massfritt: en fyrtiogramsunge vandrade lika långt per
    # månad som en tvåkilos vuxen. Det gjorde betesytan till `2·r·L + π·r²`
    # med `r ∝ M^⅓` och `L ∝ M⁰`, alltså yta `∝ M^⅓` mot ett behov som växer
    # som `M^¾`. Betesyta per enhet underhåll gick därmed som **M^−0,42**, och
    # ett fyrtiogramsdjur fick 4,9 gånger mer bete per joule underhåll än
    # medianindividen. Det var inte biologi utan en konstant kalibrerad vid en
    # kroppsstorlek — se `docs/arkiv/revision-storleksskalningen.md`.
    #
    # Motsägelsen var dessutom intern: 0219 härledde marschfarten till
    # `M^0,2` med motiveringen att farten ska följa kroppen, men lämnade den
    # **större** av modellens två sträckor — födosökets bana, 3,6 gånger den
    # riktade färden — som ett tal.
    #
    # Dagsvandringen hos växtätare skalar som `M^0,25` (Garland 1983, *Am.
    # Nat.* 121: 571 — "Scaling the ecological cost of transport"). Formen är
    #
    #     L(M) = forage_path_rate · dt · (M_mager_våt / M_ref)^0,25
    #
    # Referensmassan är den `forage_path_rate` en gång kalibrerades vid: den
    # uppmätta medianmassan 1,2 kg, där den svepta ytan blir 7,0 cellareor.
    # Vid den massan är banan alltså oförändrad, och allt annat följer kroppen.
    # Betesytan går då som `M^0,58` och gradienten från M^−0,42 till M^−0,17.
    #
    # Storheten läste på två ställen, betesytan i `_svept_yta` och
    # rörelsearbetet i `_integrate_motion`. Betesytan utgick i 0424; kvar är
    # rörelsearbetet, genom `Agent._bansträcka`.
    forage_ref_mass_kg: float = 1.2
    forage_mass_exp: float = 0.25

    wear_a0: float = 0.12
    wear_aE: float = 0.0
    wear_aR: float = 0.0
    wear_aD: float = 0.002

    # ------------------------
    # Reproduction (Population)
    # ------------------------
    # **Avsvalningen härleds nu; se `Population._avsvalning`.** Konstanten är
    # kvar bara som golv och som av-brytare för scenarier som vill låsa den.
    #
    # Den var 8,0 månader — 244 dygn — och bar **tre olika storheter**:
    #
    #   *ålder vid könsmognad*, satt på den nyfödda. Den band mot `A_mature`,
    #   som spänner 5–20 månader, så **hela den nedre halvan av den ärftliga
    #   mognadsaxeln var död**: ett genotypiskt värde på 5 gav mognad vid 8 ändå.
    #
    #   *intervall mellan kullar*, satt på den dräktiga föräldern vid födsel.
    #   Dräktighet plus laktation för en tvåkilos kropp är två till tre månader,
    #   inte åtta.
    #
    #   *återhämtning efter parning*, satt på den andra föräldern. Åtta månader
    #   för en part som inte bär fostret har ingen fysiologisk motsvarighet.
    #
    # Följden var ett demografiskt tak: med en livslängd på trettio månader och
    # mognad vid åtta blev fönstret 10–25 reproduktiva månader, alltså **en till
    # tre kullar per liv à en unge**. Uppmätt uppnåddes 0,25 avkommor per
    # individ mot 1,0 som krävs för att hålla ett bestånd — tre fjärdedelar
    # förlorade per generation, i varje version vi kört.
    repro_cooldown_s: float = 8.0

    # Laktationens längd som multipel av dräktighetens. För små däggdjur ligger
    # de två i samma storleksordning; 1,0 är den utgångspunkten.
    #
    # Dräktigheten är redan en härledd storhet i modellen —
    # `child_M / gestation_growth_kg_per_s` — så avsvalningen behöver ingen egen
    # tidsskala. Den blir en följd av hur stor unge föräldern bygger, vilket är
    # ärftligt via `child_M`, och därmed en verklig avvägning: en större unge
    # kostar inte bara massa utan också tid.
    lactation_k: float = 1.0

    # **Motivationens tidskonstant, i månader.** Skild från avsvalningstiden
    # ovan, som den tidigare lånade.
    #
    # `parningsdrift` bygger upp sig som `t/(t+τ)` där `t` är tiden sedan
    # beredskapen inföll. Med `τ = repro_cooldown_s = 8 månader` når ett djur
    # halv drivkraft först när det gått oparat lika länge som hela
    # avsvalningen. Uppmätt blev tidsfaktorns median **0,188** — och eftersom
    # kapacitetstermen har medianen 1,000 är det tiden, och bara tiden, som
    # håller nere anspråket.
    #
    # Följden är aritmetisk. Vid `λ = 2` och nivå 5 mot vardagens 6 måste
    # parningen ha styrkan 0,305 för att slå födosökets uppmätta 0,611. Den
    # uppmätta medianen är **0,044**, alltså sju gånger under tröskeln.
    # Anspråket kan inte vinna, och det förklarar 3 586 tillfällen då ett djur
    # såg en partner och betade i stället.
    #
    # De två är olika storheter. Avsvalningen är fysiologisk — hur länge efter
    # en dräktighet kroppen behöver innan nästa. Motivationen är beteendemässig
    # och byggs upp över brunstcykeln, som för ett litet däggdjur är ett par
    # veckor. `0,5 månader` är den storheten.
    #
    # **`repro_cooldown_s` bär fortfarande två storheter till**, och de rättas
    # inte här: den sätts både vid födsel, där den betyder *ålder vid
    # könsmognad*, och efter parning, där den betyder *intervall mellan kullar*.
    # Åtta månader är rimligt för det första och omkring fyra gånger för långt
    # för det andra — dräktighet plus laktation för en tvåkilos kropp är två
    # till tre månader. Se `TODO.md`.
    repro_motivation_tau: float = 0.5
    M_repro_soft: float = 0.03
    E_repro_soft: float = 0.05

    # ------------------------
    # Predation
    # ------------------------
    attack_range: float = 1.5        # rutnätsenheter — max avstånd för attack

    # **Anfallet är en rusning (0243).** Kostnaden är rusningens effekt gånger
    # dess längd, räknad på angriparens egen basal:
    #
    #     E_anfall = anfall_effektfaktor · basal · anfall_minuter
    #
    # Båda talen är **förankrade, inte härledda.** Däggdjurs maximala aeroba
    # effekt ligger omkring tio gånger basalen (Weibel och Hoppeler); en rusning
    # mot ett byte varar några minuter. Den gamla kostnaden,
    # `attack_cost_per_s = 5,0` gånger energitaket och dt, gav ungefär tio
    # procent av energitaket per anfall, alltså i storleksordningen en veckas
    # basal för några minuters jakt.
    anfall_effektfaktor: float = 10.0
    anfall_minuter: float = 5.0

    # Selektiv predator-prey-logik
    predator_trait_min: float = 0.20

    # Diet/predation-koppling: jaktförmåga kräver animalisk diet.
    # hunt_eff = predation × diet^hunt_diet_exp
    # En herbivore (diet=0) får hunt_eff=0 oavsett predation-trait.
    # En generalist (diet=0.5) får hunt_eff = predation × 0.5^1.5 ≈ 0.35×predation.
    # En karnivor (diet=1.0) får hunt_eff = predation (fullt utbyte).
    hunt_diet_exp: float = 1.5       # exponent för diet-skalning av jaktförmåga
    threat_predation_min: float = 0.35
    hunt_score_min: float = 0.12
    attack_score_min: float = 0.18

    # Flyktens egen tröskel. Den hade samma värde som `hunt_score_min` för att
    # den delade konstant med jaktbeslutet — två olika beslut med en ratt,
    # utan skäl. Defaultvärdet är oförändrat.
    #
    # Någon `flee_score_sat` finns inte. Flyktstyrkans mättnad *är*
    # `attack_score_min`: den punkt där motparten kan anfalla. Se
    # `styrning.styrka_flykt`.
    # Den långsamma reservpoolens mobiliseringstak, uttryckt som en multipel av
    # basalomsättningen.
    #
    # `M_fast` och `M_slow` fanns men uttaget fördelades efter poolernas
    # *storlek* och inte efter takt, med fast insättning 85/15. De töms i takt
    # och håller alltid samma proportion — en pool med två namn. Organismen
    # saknade därmed fysiologins mellansteg: glykogen på timmar, fett på
    # veckor, protein sist. Modellen hade det första och det tredje, så svälten
    # var abrupt.
    #
    # **Talet var först 0,25 och blandade ihop en uttagstakt med en varaktighet.**
    # Motiveringen löd att fettet då räcker fyra månader vid full mobilisering.
    # Men 0,25 per månad betyder inte att poolen varar fyra månader — det
    # betyder att högst en fjärdedel av den får tas ut per månad. 0189 höjde det
    # till 1,5 och mätte att taket då täcker 136 procent av underhållet vid ett
    # fullt reservtak på 1,18 kg.
    #
    # **Formen var ändå fel, och 0193 bytte den.** Taket var proportionellt mot
    # `M_slow`, alltså mot det fett som är *kvar*. En sådan takt kollapsar
    # precis när den behövs: ju tommare tanken blir, desto långsammare rinner
    # den, och den sista fjärdedelen är asymptotiskt oåtkomlig. Uppmätt på
    # `f6-256-mager` över 48 181 agenttick:
    #
    #     M_slow 0,00–0,05 kg   taket täckte   6,9 % av behovet
    #     M_slow 0,05–0,20 kg                 18,8 %
    #     M_slow 0,20–0,50 kg                 31,7 %
    #     M_slow 0,50–2,00 kg                 50,0 %
    #     M_slow över 2,00 kg                 68,3 %
    #
    # Taket band **i 83 procent av agenttickarna trots att fettet fanns kvar**.
    # 0189:s 136 procent räknades mot reservtaket 1,18 kg; populationen lever på
    # medianen 0,33 kg, alltså en dryg fjärdedel av det. Deklarerat tak är inte
    # realiserat innehåll.
    #
    # Fysiologin har ingen sådan proportionalitet. Lipolysens takt sätts av
    # enzymatisk kapacitet, som skalar med ämnesomsättningen och inte med
    # depåns storlek, och ett svältande däggdjur tömmer sitt fett nästan helt.
    # Maximal fettoxidation hos däggdjur når 3–4 gånger basalomsättningen; två
    # är den försiktiga änden och innebär att ett djur i vila kan täcka hela sin
    # dränering ur fettet — uppmätt ligger dräneringen på 1,58 basalomsättningar
    # i median och 1,93 vid p90 — medan ett kallt eller mycket aktivt djur inte
    # kan det. Det är där svälten hör hemma.
    #
    # Gradvisheten ligger kvar, men i depåns *storlek* i stället för i en
    # avtagande takt: reserven räcker så länge den räcker.
    mobil_max_x_basal: float = 2.0

    # Späckets isolerande verkan: den andel av värmeledningen `K` som faller
    # bort vid full späckandel.
    #
    # Härledd ur vad vattennischen kräver. Nedsänkt växer `K` fyra gånger
    # (`water_heatloss_gain` 3,0) och temperaturgapet från 27 till 32 grader,
    # alltså en faktor 4,7. Termoregleringen låg på 23,6 procent av intaget i
    # luft (p148), så nedsänkt skulle den kosta 113 procent — djuret betalar
    # mer än det tjänar varje tick och svälter medan det håller värmen.
    #
    # Värmegenereringens tak binder inte: `P_need / P_max` är 0,67 vid M = 1,5
    # i fem grader vatten. Det går att hålla värmen, det är priset som dödar.
    # För att termon ska tillbaka till ungefär halva intaget krävs att `K`
    # sänks med drygt hälften.
    #
    # 0,55 är alltså vad som krävs för att nischen ska bära, inte ett trimmat
    # tal. Ett djur utan späck är oförändrat; ett med maximal andel har knappt
    # halva värmeledningen.
    isolering_max: float = 0.55

    # Späckandelen som ger halva den maximala isoleringen.
    #
    # Formen var linjär i andelen, alltså `i_max · f`. Den härledningen antog
    # implicit att `f = 1` går att nå, men ett djur kan inte bestå av fett:
    # `reserve_cap` spänner 8 till 42 procent av kroppsmassan, och uppmätt låg
    # `M_slow / M_carry` på 0,169 i median. Verklig isolering blev därmed
    # 0,55 · 0,17 ≈ 9 procent, vilket sparar ungefär 2,5 procent av intaget —
    # andra ordningen mot den strypta mobiliseringens kostnad, som är omedelbar.
    #
    # p159 visade följden: `fast_frac` gick till mutationsklippets tak både vid
    # 48 och 60 grader, alltså även när termoregleringen kostade 28 procent av
    # intaget. Axeln optimerade korrekt — fett lönade sig inte — och det var en
    # självförstärkande fälla, eftersom isoleringen kräver en stor pool medan
    # en stor pool är dyr just nu.
    #
    # Mättande form mot en uppnåelig andel i stället för mot en omöjlig:
    #
    #     isolering = i_max · f / (f + f_halv)
    #
    # `f_halv = 0,15` ligger strax under den uppmätta medianen, så en normal
    # späckandel ger drygt halva effekten: 0,169 → 29 procent i stället för 9,
    # och reservtakets 0,42 → 40 procent. `i_max` behåller sin härledning ur vad
    # nedsänkning kräver, men den gäller nu vid andelar som går att uppnå.
    isolering_halv: float = 0.15

    flee_score_min: float = 0.12

    # Andel av underhållet som måste betalas ur egen vävnad för att djuret ska
    # räknas vara i energiunderskott. Se `Body._i_underskott_last_step`.
    underskott_min: float = 0.01
    # Vikten på rörelsekostnaden när riktningen väljs.
    #
    # Härledd, inte trimmad. Uttrycket är `styrka · cos(Δ) − vikt · kostnad`,
    # och kravet är att ett **maximalt** anspråk ska kunna gå i vattnet medan
    # ett **typiskt** inte gör det: ett jagat djur väljer mellan två faror, ett
    # betande gör det inte. En riktning med full vattenkostnad mot en torr med
    # halva projektionen vinner om `vikt < styrka/2`. Med flyktens styrka nära
    # 1 och födosökets median 0,3 ligger gränsen mellan 0,15 och 0,50.
    #
    # Höjd från 0,40 sedan kostnaden blev värsta provet i stället för
    # medelvärdet. Härledningen är densamma, men den räknade med att kostnaden
    # når 1,0 vid vatten i vägen — vilket den gör först nu. Vid 0,70 avstår ett
    # födoanspråk med medianstyrkan 0,63 från en våt väg så snart ett
    # alternativ finns inom nittio grader, medan en flykt med styrkan nära 1
    # fortfarande går i.
    kostnad_vikt: float = 0.70

    # Marginalen som krävs för att överge en bunden bäring, som andel av
    # anspråkets styrka.
    #
    # Bäringen härleds om från grunden varje tick ur brusig sensing.
    # Födoprofilen är platt till 96–97 procent, så `argmax` hoppar mellan
    # likvärdiga grannsektorer stup i kvarten, och vinnaren växlar i 17–18
    # procent av tickarna. Relaxationen dolde det: kursen tog elva procent av
    # varje hopp och djuret rörde sig i den *genomsnittliga* riktningen över
    # tio tick. När den togs bort i 0165 utfördes varje hopp till fullo, och
    # djuren blev stationära — en slumpvandring på stället i stället för
    # förflyttning genom landskapet.
    #
    # Intentionen fanns alltså aldrig i besluten. Den fanns i kroppens tröghet,
    # som en bieffekt, och när trögheten var fel på halvdygnsskala försvann
    # båda. Filtret hör hemma i anspråket och inte i kinematiken: den valda
    # riktningen binds och behålls tills något ändras meningsfullt.
    #
    # 0,15 av styrkan betyder att ett alternativ måste vara mätbart bättre —
    # inte likvärdigt — för att djuret ska byta väg. Mönstret finns sedan
    # tidigare i `_follow_id` och `neighbour_memory`, fast bara för en drift.
    baring_marginal: float = 0.15

    # Hur långt kostnaden integreras, i cellbredder, och med hur många prov.
    #
    # **Integration, inte punktprov.** Ett tidigare försök samplade två celler
    # fram och fick max-kostnaden 0,114 i median vid vatten i sikte — mot vikten
    # 0,40 blev avdraget 0,046, alltså under två procent av beslutet, och
    # djuren gick rakt i havet utan att väja. Skälet är att strandzonen är
    # grund: djupet där är 0,025 mot kroppens djup 0,012, och ett enda
    # prov ser strandkanten i stället för havet bakom.
    #
    # Integrationen skiljer också en flod från ett hav utan att någon celltyp
    # kodas: en flod är ett smalt band kostnad med mat bortom, havet är kostnad
    # hela vägen. Ett landdjur kan därför korsa en flod för att komma åt bete
    # på andra sidan men simmar inte ut i havet.
    kostnad_rackvidd: float = 6.0
    kostnad_prov: int = 6



    prey_search_radius: float = 6.0
    mate_search_radius: float = 5.0

    birth_E0: float = 0.0
    birth_k_E_per_M: float = 7.0e4
    birth_energy_eff: float = 0.70

    # Aktiv tillväxt mot M_target.
    # Juvenil somatisk tillväxt mot M_target.
    # Viktigt efter energikonsolideringen: tillväxt får bara ske hos omogna
    # individer och bara när reservgraden är tillräckligt hög. Annars driver
    # modellen in i en growth→catabolism-spiral direkt från warm start.
    # `growth_rate_per_s` är borta. Takten härleds nu per individ ur
    # `child_M`, `M_target` och `A_mature`; se `growth_rate()`.
    growth_R_min: float = 0.30   # ingen aktiv tillväxt under denna reservgrad
    growth_R_full: float = 0.60  # full tillväxthastighet först här

    # --- Omsättningen och den irreparabla skadan (0226) ---------------------
    #
    # Se `docs/arkiv/aldrandet.md`. Kroppen bär två flöden, inte ett.
    #
    # **Omsättningen ligger inom basalen, inte ovanpå.** `k_basal` är Kleibers
    # helkroppsmetabolism och innehåller redan proteinomsättningen; att dra
    # omsättningen som en egen post vore samma dubbelbokföring som 0212 rättade
    # i termoregleringen. Andelen sätts därför som en del *av* basalen, och den
    # som utför mindre omsättning betalar mindre basal — sänkt proteinomsättning
    # är en verklig energisparstrategi.
    #
    # **Andelen har två oberoende ankare som möts.** Energiandelen av BMR och
    # den uppmätta fraktionella syntestakten är mätningar av samma sak:
    #
    #     andel av BMR   flöde Φ (kroppar/mån)   %/dygn    uppmätt FSR
    #        10 %              0,72               2,4      2–3 %/dygn
    #        15 %              1,08               3,6
    #        20 %              1,43               4,8
    #
    # De skär varandra vid omkring elva procent, och ingenting justerades för
    # att få dem dit.
    TURNOVER_SHARE_BMR: float = 0.11

    # **Allometrin faller ut gratis.** Flödet per kilo är
    # `Φ = andel · k_basal · M_våt^0,75 / (M · E_synt) ∝ M^−0,25`, alltså
    # exakt fria-radikal-teorins takt: klockan går i takt med ämnesomsättningen
    # per kilo, och livslängden blir `∝ M^0,25` utan att någon exponent skrivs
    # någonstans. Därmed utgår rättelse 3 ur storleksrevisionen som egen patch.
    #
    # **Kalibrerad konstant.** Den irreparabla andelen av omsättningen är det
    # enda talet i mekanismen som inte är härlett. Ankaret är maxlivslängd: en
    # växtätare på två kilo blir tio till tolv år, och 0,31 procent ger
    # `A = 0,5` vid 150 månader för referenskroppen. Den är alltså satt mot en
    # uppmätt livslängd och **inte** mot ett önskat populationsutfall.
    IRREPARABLE_FRAC: float = 0.0031

    # Gestationstillväxthastighet (kg fetal torrsubstans per tidsenhet).
    # Föräldern kataboliserar ~0,2 kg kroppsmassa under gestationen.
    gestation_growth_kg_per_s: float = 0.085

    # **Fosterbygget skalar med moderns ämnesomsättning (0224).**
    #
    # Takten ovan var massfri, och dräktighetens längd är `M_foster / takt`.
    # Fostermassan följer `child_M`, som skalar med moderns storlek, så
    # dräktigheten gick som **M^1**: halverad kropp gav halverad dräktighet.
    # Hos däggdjur går dräktigheten som ungefär `M^0,25` — halverad kropp ger
    # sexton procents förkortning, inte femtio. Se
    # `docs/arkiv/revision-storleksskalningen.md`, rättelse 2 av 4.
    #
    # Det är den term som betyder mest för kullintervallet. Uppmätt föll
    # intervallet mellan kullar från 10,72 till 1,44 månader i 0222, när kvävet
    # slutade strypa bygget och den här konstanten blev det som band — och en
    # konstant som binder ger det lilla djuret en reproduktionstakt som ingen
    # biologi ger det.
    #
    # Fosterbygget är anabolt arbete och betalas ur moderns budget, så takten
    # ska följa den budgeten:
    #
    #     takt(M) = gestation_growth_kg_per_s · (M_mager_våt / M_ref)^0,75
    #
    # Med fostermassa `∝ M` blir dräktigheten då `∝ M^0,25`, vilket är
    # allometrin. Referensmassan är densamma som 0223 gav bansträckan — den
    # uppmätta mediankroppen — så att dräktigheten är oförändrad där och bara
    # skalningen tillkommer.
    #
    # Storheten läses på två ställen: fosterbygget i `Body.step` och
    # avsvalningens längd i `Population._avsvalning`. Båda går genom
    # `Body.gest_rate()`.
    gest_ref_mass_kg: float = 1.2
    gest_mass_exp: float = 0.75

    # `gestation_E_per_kg` och `growth_E_per_kg` är borttagna. Båda stod på
    # 10 000 J/kg, alltså en tusendel av det labila innehållet i det som byggdes,
    # och båda är sedan 0191 härledda ur `anabolism_eff` i stället — se
    # `Body.step`, avsnitt (0C), för härledningen och för varför talet 10 000
    # var ärvt från en referens som flyttat.
    # Skada per relativ massförlust via katabolism. Var 1,0, vilket innebar
    # att varje mobilisering av egen vävnad kostade skada i proportion till
    # sin storlek — att bränna en procent av kroppen tog en procent av hela
    # skadebudgeten, oåterkalleligt.
    #
    # Det är dubbelräkning. Utmärgling modelleras redan av dD_starve, som
    # utgår från massan relativt förväntad massa för åldern och alltså mäter
    # *utfallet*. k_cat_dmg straffade dessutom *mekanismen*. En organism som
    # tär på reserven under en svacka och äter upp sig igen är inte skadad,
    # och uppmätt kataboliserade agenterna varje tick trots positiv
    # energibalans — vilket ensamt räckte för att nå D_max på fem månader.
    k_cat_dmg:          float = 0.05

    # Svältskadans ramp, mot **toppmassan** och inte mot den förväntade — samma
    # referens som dödströskeln sedan 0180–0182. Kommentaren här talade om
    # `M_expected` långt efter att `Body.step` bytt storhet; se
    # `styrning.massunderskott`.
    #
    # **`starve_mass_crit_frac` låg under dödströskeln.** Rampen gick 0,85 → 0,55
    # medan döden inträffade vid 0,075, alltså full svårighetsgrad i ett spann
    # som djuret passerade och sedan levde vidare i under hela sin nedgång.
    # Med dödströskeln på 0,65 blev det motsatta problemet: rampens botten hade
    # legat *under* döden och aldrig kunnat nås. Ett deklarerat spann som inte
    # går att befinna sig i är samma fel som `traits_clip` gav fenotypen.
    #
    # De två sätts därför ihop: full svårighetsgrad sammanfaller nu exakt med
    # döden, och rampen 0,85 → 0,65 spänner precis det överlevbara intervallet.
    # Uppmätt ligger 19,1 procent av levande agenttick under 0,85 och 11,9
    # procent under 0,65, så rampen har ett verkligt dynamiskt omfång.
    #
    # `starve_damage_gain` rörs inte, men den bär en kanal som inte kan döda:
    # 0,025 per månad mot `D_max = 1` betyder fyrtio månader vid full svält, och
    # ingen individ har någonsin nått `D_max`. Svältskadan står för en femtedel
    # av skadebudgeten vid dödsögonblicket. Se `TODO.md`.
    starve_mass_ok_frac:   float = 0.85   # ingen svältskada om M >= 85% av M_peak
    starve_mass_crit_frac: float = 0.65   # maximal svältskada vid dödströskeln
    starve_damage_gain:    float = 0.025  # max extra D/s vid full svält (var 0.08 — för aggressivt)

    # Stokastisk dödsrisk — liten och tillståndsberoende ("olyckor").
    # Biologisk princip: friska agenter har låg olycksrisk; skadade har hög.
    # death_h_base = 0.0 → ingen konstant bakgrundshazard (sätt > 0 för att aktivera).
    # death_h_D    → D-beroende hazard: skadade agenter är mer sårbara för yttre hot.
    # OBS: median_age_s används INTE längre som fallback när death_h_base = 0.
    #      Livslängd emergerar ur W/D/M-systemet, inte ur en parameter.
    median_age_s: float = 50.0   # behålls för bakåtkompatibilitet men används ej som default
    death_h_base: float = 0.0    # konstant hazard (av som default)
    death_h_age: float = 0.0
    death_h_D: float = 0.01      # D-beroende hazard (var 0.0)

# -------------------------
# Body: energy + mass (unbounded) + damage/fatigue (bounded)
# -------------------------


# --- Somatisk tillväxt: von Bertalanffy -----------------------------------
#
# Tillväxten var en konstant absolut takt utan ålders- eller storleksterm — en
# rak linje som tog tvärt slut vid `M_target`. Det är varken snabb
# ungdomstillväxt eller avklingning, och den var densamma för alla genotyper,
# så en stor genotyp behövde 17,4 månader där en liten behövde 6,8.
#
# Von Bertalanffy är standardformen och ger båda egenskaperna gratis. I
# längdmått `u = (M/M_∞)^⅓` avtar kvarvarande gap exponentiellt:
#
#     u(t) = 1 − (1 − u₀)·e^(−k·t)          M(t) = M_∞ · u(t)³
#     dM/dt = 3k · M^⅔ · (M_∞^⅓ − M^⅓)
#
# `k` härleds per individ ur `A_mature` i stället för att vara en global ratt:
# **vid `A_mature` har djuret 95 procent av sin målmassa.** Det är hela
# kalibreringen, och den gör `A_mature` till ett tal med innebörd i stället för
# en horisont fysiologin ändå inte kunde hålla.
GROWTH_MATURE_FRAC = 0.95


def growth_k(child_M: float, M_target: float, A_mature: float) -> float:
    """Von Bertalanffys `k` per individ, ur kravet att `M(A_mature)` är
    `GROWTH_MATURE_FRAC` av `M_target`."""
    if M_target <= 0.0 or A_mature <= 1e-9:
        return 0.0
    u0 = min(0.999999, max(0.0, (max(0.0, child_M) / M_target) ** (1.0 / 3.0)))
    uA = GROWTH_MATURE_FRAC ** (1.0 / 3.0)
    if uA <= u0:
        return 0.0
    return -math.log((1.0 - uA) / (1.0 - u0)) / A_mature


def growth_curve_mass(child_M: float, M_target: float, A_mature: float,
                      age: float) -> float:
    """Kurvans massa vid en ålder. Monoton, når `M_target` asymptotiskt."""
    if M_target <= child_M:
        return M_target
    k = growth_k(child_M, M_target, A_mature)
    if k <= 0.0:
        return M_target
    u0 = (max(0.0, child_M) / M_target) ** (1.0 / 3.0)
    u = 1.0 - (1.0 - u0) * math.exp(-k * max(0.0, age))
    return M_target * (u * u * u)


def growth_rate(child_M: float, M_target: float, A_mature: float,
                M: float) -> float:
    """Momentan tillväxthastighet i kg per tidsenhet vid massan `M`."""
    if M <= 0.0 or M >= M_target:
        return 0.0
    k = growth_k(child_M, M_target, A_mature)
    if k <= 0.0:
        return 0.0
    return 3.0 * k * (M ** (2.0 / 3.0)) * (M_target ** (1.0 / 3.0) - M ** (1.0 / 3.0))


# **Kroppens diagnostik som rader (0405).** Steget bygger fyra ordböcker per
# djur och tick, omkring nittio nycklar, men i den heta vägen läses bara
# energiflödenas 25 tal, och resten vid loggtillfället. Steget lagrar därför
# värdena som en tupel i nycklarnas ordning, och ordboken byggs först när
# någon läser `last_ledger`, `last_flux`, `last_damage_terms`,
# `last_repair_terms` eller `ledger_worst`. Läsaren ser samma ordbok som
# förut. Poploggens energiflöden läser tupeln direkt (`DIAG_FLUX_INDEX`).
DIAG_DAMAGE_KEYS = (
    "dD_eff", "dD_met", "dD_age", "dD_starve", "dD_cold", "dA", "flode_oms",
    "u_oms", "effort", "rest", "speed_n",
)
DIAG_REPAIR_KEYS = (
    "R_onskad", "R_max_dt", "R_gjord", "E_behov", "E_betald", "tak_band",
    "skada_band",
)
DIAG_LEDGER_KEYS = (
    "ok", "eps_abs", "eps_rel", "scale", "drift", "drift_abs", "drift_rel",
    "E_before", "E_in", "E_in_bio", "E_in_carcass", "E_in_gross_bio",
    "E_in_gross_carcass", "E_loss_digest_bio", "E_loss_digest_carcass",
    "E_store", "E_to_M", "E_material", "E_overflow",
    "E_out_basal", "E_out_compute", "E_out_sense", "E_out_loco",
    "E_out_thermo", "E_out_gest_overhead", "E_out_gest_build",
    "E_out_growth", "E_out_drain",
    "E_out_repair", "E_from_M", "deficit", "E_after",
    "M_before", "dM_growth", "dM_cat", "M_after",
    "gestating", "gest_M", "gest_M_target", "gest_E_J", "dM_gest",
    "dM_cat_gest", "M_expected", "m_rel_expected", "dD_starve",
)
DIAG_FLUX_KEYS = (
    "food_bio_kg", "food_carcass_kg", "E_in_bio", "E_in_carcass",
    "E_in_total", "E_loss_digest_bio", "E_loss_digest_carcass",
    "E_loss_basal", "E_loss_compute", "E_loss_sense", "E_loss_loco",
    "E_loss_thermo", "E_loss_gest_overhead", "E_build_growth",
    "E_build_gestation", "E_loss_repair", "E_from_catabolism",
    "E_loss_catabolism", "dM_growth", "M_expected", "m_rel_expected",
    "dD_starve", "reserve_frac", "growth_gate", "dM_gestation",
    "dM_catabolism",
)
DIAG_FLUX_INDEX = {k: i for i, k in enumerate(DIAG_FLUX_KEYS)}
DIAG_LEDGER_INDEX = {k: i for i, k in enumerate(DIAG_LEDGER_KEYS)}


def _lat_diagnostik(nycklar: tuple, namn: str) -> property:
    """
    En egenskap vars värde lagras som tupel och blir ordbok vid första
    läsningen (0405). Tilldelning av en ordbok eller `None` lagras som den är.
    """
    falt = "_d_" + namn

    def _las(self):
        v = getattr(self, falt)
        if isinstance(v, tuple):
            v = dict(zip(nycklar, v))
            setattr(self, falt, v)
        return v

    def _satt(self, v):
        setattr(self, falt, v)

    return property(_las, _satt)


@dataclass
class Body:
    # Fälten i `fauna_tabell.KROPPENS` ägs av faunans tabell och är
    # egenskaper här (P12 E5, 0437; egenskaperna sätts sist i filen). En
    # kropp utan djur har en egen lös rad; `Agent.__post_init__` knyter den
    # till djurets rad.
    def __new__(cls, *args, **kwargs):
        o = object.__new__(cls)
        o._T = _ft.los_rad()
        o._rad = -1
        return o

    def __copy__(self):
        # En grund kopia får en egen rad med samma värden, så att den inte
        # skriver i originalets (`runs/takter/kroppkoll.py`).
        ny = object.__new__(type(self))
        ny.__dict__.update(self.__dict__)
        ny._T = self._T[self._rad].reshape(1, -1).copy()
        ny._rad = -1
        return ny

    AP: "AgentParams"  # <-- var tidigare P: AgentParams (namnkrock)

    # homeostatic / damage state
    D: float = 0.0        # acute damage
    W: float = 0.0        # wear/frailty
    P: float = 0.0        # pain/drive
    _D_prev: float = 0.0  # for dD/dt

    # energy buffers (weighted in E_total)
    # Reservmassa i kilo, uppdelad i en snabbt och en långsamt tillgänglig pool.
    # Tidigare låg de i viktade energienheter, vilket gjorde att energi kunde
    # skapas och förstöras utan att någon massa rörde sig. Med massa som enhet
    # följer näringen med, och energin härleds ur E_labile.
    M_fast: float = 0.0
    M_slow: float = 0.0

    # Utflöden till cellen, ackumulerade sedan senaste tömning av body-passet.
    out_excreta_kg: float = 0.0          # massa till detritus
    out_excreta_struct_kg: float = 0.0   # dess massviktade strukturandel, i kg
    out_nutrient_kg: float = 0.0         # fri näring till cellen

    # Sant om organismen var i verkligt energiunderskott under senaste steget,
    # alltså tvingades betala en märkbar del av underhållet ur egen vävnad.
    #
    # Hette `_catabolized_last_step` och sattes av `dM_cat > 0.0` utan epsilon.
    # Uppmätt avfyrade den i 4,0 procent av kroppsstegen med medianen
    # `dM_cat = 1,7e-17 kg` — flyttalsdamm i subtraktionen `E_out_drain − paid`,
    # inte katabolism. Eftersom `hunger()` returnerar 1,0 så snart flaggan är
    # sann gick aptiten till full styrka i var tjugofemte kroppssteg utan
    # biologisk grund.
    _i_underskott_last_step: bool = False

    # Andelen av steget underhåll som reserven inte räckte till. Flaggan ovan
    # räcker för aptiten, som bara behöver veta *om*; svältstyrkan behöver veta
    # *hur mycket*. Rent additivt fält — ingen läsare i den heta loopen.
    _svalt_andel: float = 0.0
    # Förväntad massa för åldern, cachad i step() så hunger() kan läsa den.
    _M_expected: float = 0.0
    # Kroppens högsta uppnådda massa, med långsam avklingning. Referensen för
    # avmagring; se `Body._uppdatera_topp`.
    _M_peak: float = 0.0
    # Förra tickens totala utflöde, i kilo labil massa. Aptitens behovsterm; se
    # `Agent._perform_feeding`.
    _kg_ut_forra: float = 0.0
    # Reservkapacitet per kilo, cachad från fenotypen så E_cap() kan läsa den.
    _reserve_cap: float = 0.0
    # Kväveförrådets tak som andel av `M`, cachad från fenotypen på samma sätt
    # (0222). Förvalet är den fria aminosyrapoolen ensam, för en kropp som inte
    # fått sin fenotyp än.
    _n_pool_cap_frac: float = N_POOL_CAP_FRAC

    # **Irreversibel skada (0226).** Den andel av omsättningsflödet som inte
    # lagas: det som `D` aldrig var. `D` är akut, reparerbar skada — ansträngning,
    # svält, kyla — och återställs. `A` återställs aldrig, och det är åldrandet.
    # Dödströskeln läser summan.
    A: float = 0.0

    # structural state
    M: float = 0.0        # body mass
    Fg: float = 0.15      # fatigue level
    Tb: float = 37.0      # Target body temperature

    alive: bool = True

    # Fria aminosyror i proteinekvivalent torrsubstans (0216). Tillväxt och
    # foster bygger protein ur den; födans kväve fyller den; överskott
    # deamineras och kvävet går ut som urea.
    N_pool: float = 0.0

    # Hur mycket av `M_slow` som mobiliserats strypt sedan tickens början
    # (0213). Taket är en takt per tick och delas av alla strypta uttag i
    # ticken; nollställs i början av `step`.
    _slow_mobil_used: float = 0.0

    # energy ledger diagnostics (per-individual)
    # `last_ledger`, `last_flux`, `last_damage_terms`, `last_repair_terms`
    # och `ledger_worst` är egenskaper sedan 0405 (se `_lat_diagnostik`);
    # värdet ligger här som tupel eller ordbok.
    _d_ledger: object = None
    _d_flux: object = None

    # Skadeinflödets termer från senaste steget, för aggregering i pop-loggen.
    _d_damage: object = None
    # Reparationens termer från senaste steget (0225). Samma roll: rent
    # additiv diagnostik, ingen läsare i den heta vägen.
    _d_repair: object = None
    ledger_steps: int = 0
    ledger_bad_steps: int = 0
    ledger_max_abs: float = 0.0
    ledger_max_rel: float = 0.0
    _d_ledger_worst: object = None

    # numerical guard diagnostics (per-individual)
    guard_steps: int = 0
    guard_killed: int = 0
    guard_clamp_steps: int = 0
    guard_last: dict | None = None

    # --- gestation buffer (netto-delta method) ---
    gestating: bool = False
    gest_n: int = 1              # antal ungar i den pågående kullen
    gest_M: float = 0.0          # ackumulerad fetal massa för HELA kullen
    gest_E_J: float = 0.0        # accumulated fetal energy in J (weighted space)
    # Varför individen dog. Sätts vid varje dödsväg och läses av death_record.
    # Utan den går de fem vägarna inte att skilja åt i efterhand, och vi har
    # gissat fel på dödsorsak tre gånger i rad.
    death_cause: str = ""
    gest_M_target: float = 0.0   # target fetal mass
    

    last_ledger = _lat_diagnostik(DIAG_LEDGER_KEYS, "ledger")
    last_flux = _lat_diagnostik(DIAG_FLUX_KEYS, "flux")
    last_damage_terms = _lat_diagnostik(DIAG_DAMAGE_KEYS, "damage")
    last_repair_terms = _lat_diagnostik(DIAG_REPAIR_KEYS, "repair")
    ledger_worst = _lat_diagnostik(DIAG_LEDGER_KEYS, "ledger_worst")

    def N_pool_cap(self) -> float:
        """
        Kväveförrådets tak, i proteinekvivalent torrsubstans (0216).

        Andelen är ärftlig sedan 0222 och cachas ur fenotypen i
        `Agent.apply_traits`; se `_T_N_POOL`.
        """
        return float(self._n_pool_cap_frac) * max(0.0, float(self.M))

    def gest_rate(self) -> float:
        """
        Fosterbyggets takt i kg torrsubstans per tidsenhet (0224).

        Allometrisk mot moderns ämnesomsättning: `M^0,75`. Med en fostermassa
        som skalar med moderns storlek ger det dräktighet `∝ M^0,25`. Se
        `AgentParams.gest_mass_exp`. Enda ägaren av storheten.
        """
        M = max(1e-9, self.M_lean_wet())
        M_ref = max(1e-9, float(self.AP.gest_ref_mass_kg))
        return (float(self.AP.gestation_growth_kg_per_s)
                * (M / M_ref) ** float(self.AP.gest_mass_exp))

    def M_pool_wet(self) -> float:
        """
        Kväveförrådets våta massa (0222).

        Depån är labilt kroppsprotein och hydratiseras som mager vävnad, så
        den bärs i `M_wet` och belastar basal, rörelse och värmeförlust. Det
        är avvägningen mot ett större förråd.
        """
        return float(self.N_pool) / LEAN_DM_FRAC

    def E_pool(self) -> float:
        """Energin i kvävepoolens aminosyror (0216)."""
        return float(self.N_pool) * E_PROTEIN_J_PER_KG

    def E_store_total(self) -> float:
        """Reserven plus kvävepoolen — den storhet ledgern stänger mot."""
        return self.E_total() + self.E_pool()

    def marschfart(self) -> float:
        """
        Kroppens marschfart i cellbredder per månad (0219).

        Biomekanisk allometri: `v = v_travel_ref · (M/M_ref)^0,2`, mätt på den
        magra våta massan — kroppens storlek och inte dess hull sätter
        steglängden. Ersätter kraftbalansen, vars dragkonstanter inte berodde
        på massan och som gav `fart ∝ M^0,95`.
        """
        AP = self.AP
        M = max(1e-9, self.M_lean_wet())
        return (float(AP.v_travel_ref)
                * (M / max(1e-9, float(AP.v_ref_mass_kg))) ** float(AP.v_mass_exp))

    def M_lean_wet(self) -> float:
        """
        Den magra vävnadens **våta** massa (1a).

        Serien i `docs/arkiv/sammansattning-och-vatten.md` gör `M`, `M_fast`,
        `M_slow` och `gest_M` till torrsubstans och härleder den våta massan
        med fasta vattenhalter. De tre accessorerna här markerar var fysiken
        läser massan — Kleiber, värmeledning, rörelse, räckvidd, predation,
        kadaver — till skillnad från kemin, som räknar på torrsubstansen.
        Tillstånden är torrsubstans sedan 0216; vattenhalterna står i
        `phenotype.py`.

        **Reserven ingår inte överallt i dag.** `M_carry` i steget räknar med
        den — basal, värmeledning och termoreglering bär den — men
        rörelsekostnaden, kroppsdjupet, betesräckvidden och predationens
        massjämförelse läser `M` ensam. De använder därför `M_lean_wet` här,
        så att 1a blir bitidentisk. Att de säger emot varandra är en egen
        fråga; se raden i TODO.md.
        """
        return float(self.M) / LEAN_DM_FRAC

    def M_reserve_wet(self) -> float:
        """Reservens våta massa: glykogen med sitt vatten plus fettväv."""
        return (float(self.M_fast) * (1.0 + GLYCOGEN_WATER_PER_KG)
                + float(self.M_slow) / ADIPOSE_LIPID_FRAC)

    def M_fetus_wet(self) -> float:
        """Fostrets våta massa."""
        return float(self.gest_M) / FETUS_DM_FRAC

    def M_wet(self) -> float:
        """
        Kroppens våta massa utan foster: mager vävnad, reserv och
        kväveförråd (1a; förrådet tillkom i 0222).
        """
        return self.M_lean_wet() + self.M_reserve_wet() + self.M_pool_wet()

    def M_reserve(self) -> float:
        """Total mobiliserbar reservmassa i kilo."""
        return float(self.M_fast) + float(self.M_slow)

    def M_body(self) -> float:
        """
        Hela kroppens massa: strukturell och funktionell vävnad plus reserv.

        `M` bär den committade vävnaden och reservpoolerna det mobiliserbara.
        Den bevarade storheten är summan — det är den som kadavret bär och som
        näringsbokföringen räknar på.
        """
        return float(self.M) + self.M_reserve()

    # --- utflöden till världen, ackumulerade per tick ---------------------
    # Body har ingen världsreferens och ska inte få en. Den bokför i stället
    # vad som lämnat kroppen, och body-passet tömmer posterna till rätt cell.

    def _void(self, kg: float, structure: float) -> None:
        """Materia som lämnar kroppen som exkrement, alltså till detritus."""
        m = float(kg)
        if m <= 0.0:
            return
        self.out_excreta_kg += m
        self.out_excreta_struct_kg += m * min(1.0, max(0.0, float(structure)))

    def _burn(self, kg: float) -> None:
        """
        Reservmassa som oxideras för energi.

        Kolet går till atmosfären och lämnar modellen — massa är aldrig en
        sluten storhet här. **Reserven bär inget kväve** sedan 0216: glykogen
        och fett är kvävefria, och det enda kväve som lämnar kroppen kommer
        från protein, via `_add_N`, den endogena förlusten och katabolismen.
        Metoden finns kvar som markering av att massan oxiderats.
        """
        return

    def _release_nutrient(self, kg: float) -> None:
        """Fri näring rakt ut, utan att någon massa lämnar kroppen."""
        n = float(kg)
        if n > 0.0:
            self.out_nutrient_kg += n

    def _take_reserve_energy(self, amount_J: float, dt: float = 1.0,
                             *, strypt: bool = True) -> float:
        """
        Ta energi ur reserven: glykogen först, fett med tak. Returnerar J.

        Poolerna har olika täthet sedan 0216 — glykogen 17,2 MJ/kg, fett
        37,7 — så uttaget räknas i joule och massan följer av vilken pool som
        lämnade ifrån sig energin. Ingen näringsbokföring här: reserven är
        kvävefri, och anroparen avgör om massan oxiderades eller överfördes.

        `dt` styr hur mycket av fettet som får mobiliseras. Utan det blir
        taket beroende av hur ofta metoden råkar anropas i stället för av tid.

        **`strypt=False` för anabolism och överföring.** Taket gäller löpande
        förbrukning, inte byggande: fett mobiliseras långsamt när det bränns,
        men en organism som bygger vävnad omsätter reserver i den takt
        byggandet kräver, och en dräktig hona snabbast av alla. Taket delas av
        alla strypta uttag i samma tick (0213).
        """
        want = float(amount_J)
        if want <= 0.0:
            return 0.0

        E_fast = float(self.M_fast) * E_GLYCOGEN_J_PER_KG
        d_fast = want if want < E_fast else E_fast
        if d_fast > 0.0:
            self.M_fast = max(0.0, float(self.M_fast) - d_fast / E_GLYCOGEN_J_PER_KG)
        rest = want - d_fast

        d_slow = 0.0
        E_slow = float(self.M_slow) * E_LIPID_J_PER_KG
        if rest > 0.0 and E_slow > 0.0:
            if strypt:
                AP = self.AP
                M_carry = self.M_lean_wet() + self.M_reserve_wet()
                P_basal = float(AP.k_basal) * (M_carry ** 0.75)
                tak = float(AP.mobil_max_x_basal) * P_basal * float(dt)
                kvar = tak - float(self._slow_mobil_used)
                if kvar < 0.0:
                    kvar = 0.0
                d_slow = min(rest, E_slow, kvar)
                self._slow_mobil_used = float(self._slow_mobil_used) + d_slow
            else:
                d_slow = min(rest, E_slow)
            if d_slow > 0.0:
                self.M_slow = max(0.0, float(self.M_slow) - d_slow / E_LIPID_J_PER_KG)
        return float(d_fast + d_slow)

    def _catabolize(self, dM_cat: float, structure: float) -> float:
        """
        Bryt ned `dM_cat` kg mager torrsubstans. Returnerar frigjord energi.

        Sammansättningen avgör (0216): proteinandelen `1 − s` oxideras med
        katabolismens verkningsgrad och energin läggs i glykogenpoolen,
        proteinets kväve lämnar kroppen som urea till cellen, och askan `s` —
        ben och mineral — passerar ut som exkrement. Kvävet återvinns inte
        till kvävepoolen: en svältande kropp utsöndrar det, och att låta det
        gå tillbaka vore att räkna proteinets energi två gånger.
        """
        dM = float(dM_cat)
        if dM <= 0.0:
            return 0.0
        s = min(1.0, max(0.0, float(structure)))
        cat_eff = max(0.0, float(getattr(self.AP, "catabolism_eff", 1.0)))

        protein = dM * (1.0 - s)
        ash = dM - protein
        self.M = float(self.M) - dM

        E_yield = protein * E_PROTEIN_J_PER_KG * cat_eff
        if E_yield > 0.0:
            self.M_fast = float(self.M_fast) + E_yield / E_GLYCOGEN_J_PER_KG
        if protein > 0.0:
            self.out_nutrient_kg += protein * N_PER_KG_PROTEIN
        # **Askan lämnar modellen (0216).** Den bär inget kväve, och att lägga
        # den i förnan hade gett den växtkonstanternas strukturkväve, alltså
        # kväve ur ingenting. Mineraler är ingen valuta här — massa är inte en
        # sluten storhet, kväve är. Se docs/arkiv/sammansattning-och-vatten.md.

        return float(E_yield)

    def E_total(self) -> float:
        """
        Reservens energi: glykogen och fett med sina egna tätheter (0216).

        Kvävepoolen räknas inte hit — den är material för vävnad, inte
        löpande bränsle. Ledgern stänger mot `E_store_total`.
        """
        return (float(self.M_fast) * E_GLYCOGEN_J_PER_KG
                + float(self.M_slow) * E_LIPID_J_PER_KG)

    def E_cap(self) -> float:
        """
        Reservens tak i joule.

        Kapaciteten per kilo är en genetisk axel, cachad från fenotypen i
        step(). Ett fast tak gjorde upplagring omöjlig: en vuxen individ vid
        M_target kunde varken växa eller lagra, så allt överskott
        exkreterades medan varje svacka kostade massa — ett tak uppåt utan
        golv nedåt, vilket ger en långsam nedgång oavsett hur god
        försörjningen är.

        Med säsonger som verkar över fyra vintrar per liv är förmågan att
        lägga på hull dessutom det som avgör om vintern går att överleva.

        **Taket är J per kg våt mager massa sedan 0216.** `M` är torrsubstans,
        och ett tak per torr kilo hade betytt något annat än den axel som
        selekterats. Med fettets verkliga täthet svarar dagens intervall,
        0,5e6–1,1e7 J per kg, mot 1,5–25 procent kroppsfett.
        """
        M = self.M_lean_wet()
        cap = float(getattr(self, "_reserve_cap", 0.0)) or float(self.AP.E_cap_per_M)
        return cap * (M if M > 1e-9 else 1e-9)

    def hunger(self) -> float:
        """
        Aptit, 0 till 1.

        Reservmåttet ensamt duger inte, av två skäl.

        Reserven läses i födosöket, alltså efter förra tickens intag och före
        den här tickens dräneringar, medan den bara rymmer några få ticks
        underhåll. En organism kunde därför avläsa en halvfull reserv, äta på
        halv kapacitet, och ändå stå på noll när ticken var slut. Katabolism är
        ett entydigt underskottsbesked: den som bryter ner sin egen vävnad för
        att betala underhållet är hungrig oavsett ögonblicksbilden.

        Och Ecap = reserve_cap · M, så när organismen magrar krymper både
        reserven och taket och kvoten står nästan still. Uppmätt rapporterade
        ett djur på väg mot M_min hunger 0,33 — lägre än ett välmatat djur
        borde ligga över. Aptiten måste därför också mätas mot vad organismen
        *borde* väga, inte bara mot vad den råkar rymma.
        """
        if bool(getattr(self, "_i_underskott_last_step", False)):
            return 1.0

        Et   = self.E_total()
        Ecap = self.E_cap()
        h    = (Ecap - Et) / (Ecap if Ecap > 1e-9 else 1e-9)
        h    = 0.0 if h < 0.0 else 1.0 if h > 1.0 else h

        # Hungerns andra term mäter mot kroppens egen topp av samma skäl som
        # svältskadan gör det: en juvenil som växer långsamt är liten, inte
        # hungrig, och ska inte rapportera full hunger för att den ligger under
        # ett löfte. Se `_uppdatera_topp`.
        M_exp = float(getattr(self, "_M_peak", 0.0))
        if M_exp > 1e-9:
            span = max(1e-9, M_exp - float(self.AP.M_min))
            hm = (M_exp - float(self.M)) / span
            hm = 0.0 if hm < 0.0 else 1.0 if hm > 1.0 else hm
            if hm > h:
                h = hm
        return h

    def weakness(self) -> float:
        """
        Konditionen, 0–1: massan mot kroppens **egen** topp (0230).

        Var `M / M_crit` med `M_crit = 0,50` — en absolut konstant, och därmed
        inget konditionsmått utan ett dolt **storleksmått**. Varje kropp under
        tröskeln var permanent "svag" oavsett hur välnärd den var, så en frisk
        nyfödd på 25 gram gick i 28,7 procent av full fart medan en utsvulten
        vuxen på 1,9 kg gick i full. Funnet i 0229, när bansträckan kopplades
        till `move_factor` och medianlivslängden föll till en månad.

        Konstanten bar dessutom ett **enhetsfel** sedan 0216: `AgentParams`
        massor är våt levande massa, men jämförelsen gjordes mot `self.M`, som
        är torrsubstans. Tröskeln var alltså i praktiken 0,50 kg torrt,
        alltså 1,85 kg vått — nära fyra gånger det avsedda.

        Referensen är nu kroppens egen topp, samma som svältskadan använder
        sedan p179, och samma ramp: full kondition vid och över
        `starve_mass_ok_frac`, noll vid och under `starve_mass_crit_frac`.
        Formen ägs av `styrning.massunderskott`, så de två kan inte glida isär.

        Att magra ihjäl sig är att ha förlorat mot sig själv — det gäller
        konditionen lika mycket som skadan.
        """
        peak = float(getattr(self, "_M_peak", 0.0))
        if peak <= 1e-9:
            return 1.0
        m_rel = float(self.M) / peak
        return 1.0 - styrning.massunderskott(
            m_rel,
            float(getattr(self.AP, "starve_mass_ok_frac", 0.85)),
            float(getattr(self.AP, "starve_mass_crit_frac", 0.65)),
        )

    def _syntesarbete_per_kg(self) -> float:
        """
        Syntesarbetet per kilo ombyggd vävnad — samma storhet som tillväxtens,
        härledd ur `anabolism_eff`. Se `Body.step`, avsnitt (0C).
        """
        AP = self.AP
        _ana_eff = max(1e-9, float(getattr(AP, "anabolism_eff", 1.0)))
        return float(AP.E_labile_J_per_kg) * (1.0 / _ana_eff - 1.0)

    def _reparationens_verkningsgrad(self) -> float:
        """Hur mycket skada en enhet reparation tar bort; avtar med slitaget."""
        AP = self.AP
        return float(AP.repair_eta0) * math.exp(-float(AP.repair_eta_W) * float(self.W))

    def reparationskostnad_per_D(self) -> float:
        """
        Energin det kostar att laga en enhet skada, i joule (0246).

        Att laga andelen `R` av kroppen är att bygga om `R · M` kilo vävnad till
        syntesarbetet per kilo, och en enhet reparation tar bort `η` enheter
        skada. Samma tal som reparationen i `step_pain_and_repair` betalar.
        """
        return (max(1e-9, float(self.M)) * self._syntesarbete_per_kg()
                / max(self._reparationens_verkningsgrad(), 1e-9))

    def step_pain_and_repair(self, ctx, pheno, *, D_before: float) -> float:    
        """
        Updates pain P and converts energy -> repair (reduces D).
        Returns repair energy spent (for logging/aging accounting).
        """
        AP = self.AP
        dt = float(ctx.dt)
        _E_synt = self._syntesarbete_per_kg()
        dD = (float(self.D) - float(D_before)) / max(1e-9, dt)
        dD_pos = dD if dD > 0.0 else 0.0
    
        hunger = float(self.hunger())
    
        P_target = (
            float(AP.pain_k_dD) * dD_pos +
            float(AP.pain_k_D)  * float(self.D) +
            float(AP.pain_k_hunger) * hunger
        )
    
        alpha = dt / max(1e-9, float(AP.pain_tau))
        alpha = _clamp01(alpha)
        self.P = float(self.P) + (P_target - float(self.P)) * alpha
    
        # R_max styrs av pheno.repair_capacity, inte AP
        R_max = float(pheno.repair_capacity) * math.exp(-float(AP.repair_W_decay) * float(self.W))
        # Reparationen saknade dt och var därmed per *tick* medan skadan är
        # per tidsenhet. Modellens beteende berodde på tidsstegets storlek:
        # halverad dt halverade skadan men lämnade reparationen orörd.
        # Med dt är R_max och repair_gain takter, som allt annat.
        R_des = max(0.0, float(AP.repair_gain) * float(self.P))
        _R_onskad = R_des * dt          # före kapning; instrument (0225)
        R_des = min(R_des, R_max) * dt

        eta = self._reparationens_verkningsgrad()

        # **Man kan inte laga mer än som är trasigt.** Efterfrågan sattes av
        # kapaciteten och smärtan och tog aldrig hänsyn till hur mycket skada som
        # faktiskt fanns. Uppmätt band `R_max` i 99,2 procent av tickarna medan
        # `D` hade medianen 0,0000 i varje massakvintil: djuret betalade full
        # kapacitet varje tick för att laga skada det inte hade. Av 375 enheter
        # köpt reparationsförmåga användes 81, alltså **77 procent av energin
        # köpte ingenting**.
        _R_fore_skada = R_des           # instrument (0225)
        R_des = min(R_des, float(self.D) / max(eta, 1e-9))
        _R_kapad_av_skada = R_des < _R_fore_skada - 1e-18

        # **Reparation är anabolism av skadad vävnad.** Att laga andelen `R` av
        # en kropp på `M` kilo är att bygga om `R · M` kilo vävnad, till samma
        # syntesarbete per kilo som tillväxten betalar sedan 0191. Det ger
        # kostnaden en härledning i stället för ett tal, och det ger den rätt
        # storleksberoende.
        #
        # `repair_E_per_D = 2,0e6 J` per enhet `D` var **oberoende av
        # kroppsmassan** medan allt annat underhåll skalar som `M^0,75`. Uppmätt
        # kostade reparationen 41,5 procent av basalomsättningen för den minsta
        # massakvintilen och 3,5 för den största — en faktor tolv över
        # massaspannet, åt fel håll. Talet var dessutom uttryckligen fittat:
        # kommentaren löd *"var 0.02 → sänkt: billigare reparation gör det
        # evolutionärt lönsamt"*.
        E_per_D = max(1e-9, float(self.M)) * _E_synt
        E_need = R_des * E_per_D
        E_paid = float(self.take_energy(E_need, dt=dt))
        R = E_paid / E_per_D

        self.D = max(0.0, float(self.D) - eta * R)

        # **Reparationens diagnostik (0225).** Rent additiv; ingen läsare i
        # steget. Mätningen efter 0224 visade att `D` har medianen 0,0000 genom
        # 150 månader, men inte *varför*: begärs ingen reparation, binder taket,
        # eller räcker inte energin? De tre talen skiljer fallen åt.
        # `R_bunden` är efterfrågan före kapningen mot `R_max` och mot
        # `D/eta` — "man kan inte laga mer än som är trasigt".
        self._d_repair = (
            float(_R_onskad),
            float(R_max * dt),
            float(R),
            float(E_need),
            float(E_paid),
            1.0 if _R_onskad > R_max * dt + 1e-15 else 0.0,
            1.0 if _R_kapad_av_skada else 0.0,
        )

        self._D_prev = float(self.D)   # om du fortfarande vill ha den som debug/state
        return E_paid

    def step_aging(
        self,
        ctx,
        *,
        E_spent_total: float,
        repro_cost_paid: float,
        dD_pos: float,
    ) -> None:
        AP = self.AP
        dt = float(ctx.dt)
        self.W = float(self.W) + dt * (
            float(AP.wear_a0) +
            float(AP.wear_aE) * float(E_spent_total) +
            float(AP.wear_aR) * float(repro_cost_paid) +
            float(AP.wear_aD) * float(dD_pos)
        )    
        
    def funktionell_andel(self) -> float:
        """
        Andelen av vävnaden som fortfarande fungerar (0229).

        `D` är akut skada och `A` irreversibel; summan är den andel av kroppen
        som inte gör sitt jobb, och `D_max` är per definition den andel som är
        oförenlig med liv. Prestandan skalar därför med `1 − (D + A)/D_max`.

        Härledd och inte kalibrerad: formen följer av vad `D` och `A` betyder.
        Vid dödströskeln är faktorn noll, vilket är samma villkor som
        dödsvillkoret läser — de två kan inte glida isär.
        """
        d = (float(self.D) + float(self.A)) / max(1e-9, float(self.AP.D_max))
        return clamp(1.0 - d, 0.0, 1.0)

    def move_factor(self) -> float:
        """
        Rörelsens nedsättning: avmagring gånger skada (0229).

        Avmagringsdelen är oförändrad. Skadedelen är steg 3 i
        `docs/arkiv/aldrandet.md`: **åldrandet dödar inte, det gör djuret sämre.**
        Vilda djur dör nästan aldrig av ålderdom — de dör av svält eller
        predation, för att åldrandet gjorde dem sämre på att undvika det. Efter
        0226 bar `A` åldrandet men rörde ingenting utom dödströskeln, alltså
        just den väg verkliga djur inte tar.

        Sedan 0223 sätter samma faktor både marschfarten och födosökets
        bansträcka, och bansträckan sätter betesytan. Kedjan går därmed hela
        vägen i den kanal som redan bär nästan alla dödsfall:

            skada upp -> fart ned -> bansträcka ned -> betesyta ned -> svält

        Gompertz-kurvan blir ett utfall i stället för en inmatad formel.
        """
        w = float(self.weakness())
        avmagring = float(self.AP.v_weak_min + (1.0 - float(self.AP.v_weak_min)) * w)
        return avmagring * self.funktionell_andel()

    def repair_factor(self) -> float:
        w = float(self.weakness())
        return float(self.AP.rep_weak_min + (1.0 - float(self.AP.rep_weak_min)) * w)

    def clamp_energy_to_cap(self) -> None:
        Et = float(self.E_total())
        Ecap = float(self.E_cap())
        if Et <= Ecap:
            return
        k = Ecap / max(Et, 1e-12)
        self.scale_energy(k)

    def scale_energy(self, factor: float) -> None:
        f = max(0.0, float(factor))
        self.M_fast = float(self.M_fast) * f
        self.M_slow = float(self.M_slow) * f

    def take_energy(self, amount: float, *, burn: bool = True,
                    dt: float = 1.0, strypt: bool = True) -> float:
        """
        Ta ut energi ur reserven. Returnerar faktiskt uttag i joule.

        Uttaget tar `M_fast` först och `M_slow` med tak — se
        `_take_reserve_mass`. Det ger fettets tidsskala mellan glykogenets tick
        och strukturens sista utväg.

        `burn=True` betyder att massan oxideras och att dess näring utsöndras.
        `burn=False` används när massan i stället överförs någon annanstans —
        till en avkomma — och alltså inte lämnar systemet.

        `strypt=False` för överföring och byggande, av samma skäl som i
        `_take_reserve_mass`: taket gäller löpande förbrukning. **`dt` är inte
        valfritt.** Utan det får anroparen ett tak som är `1/dt` gånger för
        generöst — vid dagens kadens femtio gånger — och betalarna möter då
        olika tak för samma pool. Reparationen, trimningen och reproduktionen
        anropade utan `dt` fram till 0193 och stryptes därför aldrig.
        """
        amt = float(max(0.0, amount))
        if amt <= 0.0:
            return 0.0

        return float(self._take_reserve_energy(amt, dt, strypt=strypt))
        
    def start_gestation(self, M_target: float, n: int = 1) -> bool:
        """`M_target` är kullens totala fetala massa, `n` antalet ungar."""
        Mt = max(0.0, float(M_target))
        if Mt <= 0.0:
            return False
        if self.gestating:
            return False
        self.gestating = True
        self.gest_n = max(1, int(n))
        self.gest_M = 0.0
        self.gest_E_J = 0.0
        self.gest_M_target = Mt
        return True
    
    def abort_gestation(self) -> None:
        # Nothing to refund because buffers were taken from net deltas (already removed from parent)
        self.gestating = False
        self.gest_n = 1
        self.gest_M = 0.0
        self.gest_E_J = 0.0
        self.gest_M_target = 0.0
    
    def gestation_ready(self) -> bool:
        return bool(self.gestating and (float(self.gest_M) >= float(self.gest_M_target) > 0.0))

    def reserve_frac(self) -> float:
        Ecap = self.E_cap()
        if Ecap <= 1e-9:
            return 0.0
        r = self.E_total() / Ecap
        return 0.0 if r < 0.0 else 1.0 if r > 1.0 else r

    def _finite(self, x: float) -> bool:
        # Behålls för bakåtkompatibilitet men används ej internt längre.
        return math.isfinite(float(x))

    def _guard_snapshot(self, where: str) -> dict:
        return {
            "where": where,
            "M_fast": float(self.M_fast),
            "M_slow": float(self.M_slow),
            "M": float(self.M),
            "D": float(self.D),
            "Fg": float(self.Fg),
            "alive": bool(self.alive),
        }
        
    def _sense_cost(self, pheno: Phenotype) -> float:
        level = _sense_level(float(getattr(pheno, "sense_strength", 0.0)))
        if level == 1:
            return _SENSE_ANDEL[1] * float(self.AP.SENSE_SHARE_L3)
        if level == 2:
            return _SENSE_ANDEL[2] * float(self.AP.SENSE_SHARE_L3)
        if level >= 3:
            return _SENSE_ANDEL[3] * float(self.AP.SENSE_SHARE_L3)
        return 0.0

    def _uppdatera_topp(self, dt: float) -> float:
        """
        Kroppens egen topp: den högsta massa den nått, med långsam avklingning.

        **Referensen för avmagring var tidigare `expected_mass(age)`**, alltså
        vad genomet hade *lovat* att kroppen skulle väga. Svältskadan mättes som
        `M / M_expected` mot 0,55, och dödströskeln som en andel av samma tal.

        Det gjorde tillväxtkurvan till ett löfte som fenotypen straffades för
        att bryta — medan vinsten av att lova mycket betalades ut först. Sänkt
        `A_mature` ger tidigare mognad och därmed tidigare reproduktion
        omedelbart; skadan kommer efter att genen är vidarebefordrad.

        Selektionen tog den affären. Uppmätt i p179 föll `A_mature` från 12,1
        till 6,8 månader mot golvet 5,0 medan `M_target` steg från 2,07 till
        3,28, så att den krävda tillväxttakten gick från 0,165 till 0,475 kg per
        månad — utan att världens födotillgång ändrats. Alla tre frön dog ut,
        med nittio procent svält och en dödsålder som sjönk mot den nya
        mognadsåldern.

        Att magra ihjäl sig är att ha förlorat **mot sig själv**, inte att ha
        misslyckats med en plan. Toppen är därför referensen:

          * ett löfte kan inte längre löna sig, eftersom ingen mäter mot det
          * straffet för långsam tillväxt blir det riktiga — senare mognad och
            därmed färre kullar per liv, automatiskt och utan konstant
          * en juvenil straffas inte längre hårdast av alla för att växa
            långsamt

        Avklingningen behövs för att en kropp som verkligen krympt ska kunna
        etablera en ny normal; utan den blir en gammal topp en permanent
        dödsdom. Tidskonstanten är lång mot en säsong och kort mot ett liv, så
        att en vinter inte skriver om vad kroppen är men ett år av tillbakagång
        gör det.

        För en vuxen i jämvikt sammanfaller topp och förväntan, så
        `starve_mass_ok_frac` och `starve_mass_crit_frac` behåller sin
        innebörd. Skillnaden ligger nästan helt hos de unga.
        """
        M = float(self.M)
        peak = float(getattr(self, "_M_peak", 0.0))
        if M >= peak:
            self._M_peak = M
            return M
        tau = max(1e-9, float(self.AP.M_peak_tau))
        peak += (M - peak) * (1.0 - math.exp(-float(dt) / tau))
        if peak < M:
            peak = M
        self._M_peak = float(peak)
        return float(peak)

    def expected_mass(self, pheno: Phenotype, age_s: float) -> float:
        """
        Förväntad kroppsmassa givet ålder — **lösningen till tillväxt-
        ekvationen**, inte en oberoende gissning.

        Tidigare var den linjär från `child_M` till `M_target` över
        `A_mature`, medan fysiologin växte med en konstant `0,19 kg/månad`
        gatad på reserven. De två kurvorna hade inget med varandra att göra,
        och för mediangenotypen begärde förväntan **1,8 gånger** den snabbaste
        tillväxt kroppen kunde leverera: 2,643 kg på 7,77 månader kräver 0,340
        kg/månad, taket var 0,190. Ett djur med full reserv, obegränsat med mat
        och noll underskott låg alltså efter kurvan hela sin uppväxt, och
        `dD_starve` blev en konstant skatt på alla juveniler — hårdare på stora
        genotyper, vilket är ett selektionstryck ingen valt.

        Nu är kurvan och takten samma sak, uttryckt två gånger: här som funktion
        av åldern, i `(3B)` som momentan hastighet. Ändras den ena måste den
        andra följa med.
        """
        child_M = max(float(self.AP.M_birth_min), float(getattr(pheno, "child_M", self.AP.M_birth_min)))
        M_target = max(child_M, float(getattr(pheno, "M_target", float(self.AP.M0))))
        A_mature = max(1e-9, float(getattr(pheno, "A_mature", 1.0)))
        # Kurvan är i våt levande massa; tillståndet är torrsubstans (0216).
        return growth_curve_mass(child_M, M_target, A_mature,
                                 float(age_s)) * LEAN_DM_FRAC

    def step(
        self,
        ctx: "StepCtx",
        *,
        speed: float,
        activity: float,
        food_bio_kg: float,
        food_carcass_kg: float,
        food_bio_J: float,
        food_carcass_J: float,
        assim_bio_kg: float = 0.0,
        assim_carcass_kg: float = 0.0,
        assim_bio_J: float = 0.0,
        assim_carcass_J: float = 0.0,
        assim_bio_N: float = 0.0,
        assim_carcass_N: float = 0.0,
        pheno: Phenotype,
        extra_drain: float = 0.0,
        T_env: float = 0.0,
        submersion: float = 0.0,
        age_s: float = 0.0,
        carried_kg: float = 0.0,
    ) -> None:
        """
        Hazard removed.
    
        Single-pay design:
          - Intake updates stores/mass.
          - Compute all drains (including thermo + gestation overhead/build).
          - Pay drains ONCE from buffers.
          - If short -> catabolize mass above M_min to cover deficit, then pay remaining.
          - Then repair/pain (separate payment).
          - Ledger checks energy consistency.
    
        Gestation model ("Väg 2"):
          - gest_M / gest_E_J tracked separately from structural M.
          - gestation build consumes energy (and optionally catabolism) to convert into fetal tissue.
          - (optional) gestation overhead is just another drain term.
        """
        if not self.alive:
            return
    
        dt = float(ctx.dt)
        rng = ctx.rng
    
        WF = 0.6
        WS = 0.4
    
        # ---------------------------------------------------------
        # (0) Numerical guards (pre) — inlineat för att undvika metod-overhead
        # ---------------------------------------------------------
        if not (
            math.isfinite(self.M_fast)
            and math.isfinite(self.M_slow)
            and math.isfinite(self.M)
            and math.isfinite(self.D)
            and math.isfinite(self.Fg)
        ):
            self.guard_steps += 1
            self.guard_killed += 1
            self.guard_last = self._guard_snapshot("pre_state")
            self.death_cause = "guard_pre"
            self.alive = False
            return
    
        if not (
            math.isfinite(speed)
            and math.isfinite(activity)
            and math.isfinite(food_bio_kg)
            and math.isfinite(food_carcass_kg)
            and math.isfinite(extra_drain)
            and math.isfinite(age_s)
        ):
            self.guard_steps += 1
            self.guard_killed += 1
            self.guard_last = {
                **self._guard_snapshot("pre_inputs"),
                "speed": float(speed),
                "activity": float(activity),
                "food_bio_kg": float(food_bio_kg),
                "food_carcass_kg": float(food_carcass_kg),
                "extra_drain": float(extra_drain),
                "age_s": float(age_s),
            }
            self.death_cause = "guard_energy"
            self.alive = False
            return
    
        # ---------------------------------------------------------
        # (0B) Ledger baselines
        # ---------------------------------------------------------
        # Mobiliseringstakets budget för ticken börjar här. Uttag senare i
        # samma tick — parning, attack, reproduktionens avgift — delar på det
        # som steget lämnar.
        self._slow_mobil_used = 0.0
        # Ledgern stänger mot reserven **plus kvävepoolen** (0216): poolens
        # aminosyror bär energi som blir vävnad eller deamineras.
        E_before = float(self.E_store_total())
        M_before = float(self.M)

        # ---------------------------------------------------------
        # (0C) Cacha AP-parametrar som lokala variabler
        # Lokala variabler (LOAD_FAST) är ~3× snabbare än attributuppslag.
        # Alla dessa parametrar är konstanta under agentens liv.
        # ---------------------------------------------------------
        AP = self.AP
        _E_labile     = float(AP.E_labile_J_per_kg)
        _ana_eff      = max(1e-9, float(getattr(AP, 'anabolism_eff', 1.0)))
        _cat_eff      = max(0.0, float(getattr(AP, 'catabolism_eff', 1.0)))
        _k_basal      = float(AP.k_basal)
        _compute_cost = float(AP.compute_cost)
        # Ansträngningen normeras mot djurets **egen** marschfart sedan 0219;
        # `v_max` var ett arkitektoniskt tak och gav små djur en ansträngning
        # nära noll oavsett hur hårt de faktiskt gick.
        _v_max        = max(1e-9, self.marschfart())
        _D_max        = float(AP.D_max)
        # Massorna i `AgentParams` och i genomet är våt levande massa;
        # tillstånden är torrsubstans sedan 0216. Omräkningen sker här.
        _M_min        = float(AP.M_min) * LEAN_DM_FRAC
        _starve_gain  = float(AP.starve_stress_gain)
        _frailty_cap  = float(AP.frailty_gain_cap)
        _fatigue_eff  = float(AP.fatigue_effort)
        _fatigue_rec  = float(AP.fatigue_recover)
        _Tb_set       = float(AP.Tb_set)
        _Tb_min       = float(AP.Tb_min)
        _thermo_k     = float(AP.thermo_k_W_per_C)
        _thermo_exp   = float(AP.thermo_mass_exp)
        _heatcap      = float(AP.heatcap_J_per_kgC)
        _thermo_Pmax  = float(AP.thermo_Pmax_per_kg)
        _cold_dmg     = float(AP.cold_damage_gain)
        _water_heat   = float(getattr(AP, "water_heatloss_gain", 0.0))
        _gest_rate    = self.gest_rate()
        _k_damage     = float(getattr(AP, "k_damage", 0.02))
        _h_base       = float(AP.death_h_base)
        _h_age        = float(AP.death_h_age)
        _h_D          = float(AP.death_h_D)
        _wear_a0      = float(AP.wear_a0)
        _wear_aE      = float(AP.wear_aE)
        _wear_aD      = float(AP.wear_aD)
        # M_target: genetiskt bestämd vuxenmassa från phenotype
        _M_target     = float(getattr(pheno, "M_target", float(AP.M0)))
        _M_target_dm  = _M_target * LEAN_DM_FRAC
        # Egen strukturandel: styr katabolismens utbyte, exkrementets
        # sammansättning och hur mycket näring vävnaden binder per kilo.
        _structure    = min(1.0, max(0.0, float(getattr(pheno, "structure", 0.25))))
        _nut_tissue   = nutrient_content(_structure)
        # --- Syntesarbetet per kilo byggd vävnad ---------------------------
        #
        # **Härlett ur `anabolism_eff`, inte satt.** Reserven är ren labil massa
        # med `E_labile` per kilo, och materialkravet är ett kilo per byggt
        # kilo. Verkningsgraden är då per definition kilo vävnad per kilo
        # bunden reserv, alltså
        #
        #     kg reserv per kg vävnad  =  1 / anabolism_eff
        #     byggarbete               =  E_labile · (1/anabolism_eff − 1)
        #
        # vilket vid 0,70 blir 3,987e6 J/kg. Det tal som stod här var 10 000,
        # alltså **0,107 procent av det labila innehållet i det som byggs** och
        # en faktor 399 fel. Uppmätt på `f6-256-mager` över 400 tick kostade
        # tillväxten 0,133 kg mot materialets 123,5.
        #
        # Talet 10 000 var inte fittat utan ärvt: kommentaren motiverade det med
        # *"0,002 kg/s × 10 000 J/kg = 20 J/s ≈ 2/3 av basalmetabolismen"* — en
        # kalibrering mot en `k_basal` som sedan flyttade 2,6 miljoner gånger vid
        # bytet till månadsskalan. `growth_E_per_kg` är klass C och skulle inte
        # skalas, men dess *referens* var klass A. Samma familj som `wear_a0`.
        #
        # `_build_E_kg = E_body_J_per_kg / anabolism_eff` beräknades redan här
        # och **lästes aldrig** — rätt konstant fanns i filen utan mottagare.
        # Uttrycket bar dessutom `E_body_J_per_kg = 7,0e6`, som 0175 ersatte med
        # `(1 − s)·E_labile`; det talet är därför ute ur mekaniken helt.
        #
        # Verkligheten: netto tillväxtverkningsgrad hos däggdjur ligger på 0,5
        # till 0,75, fettinlagring högre och proteininlagring lägre. 0,70 är
        # mitt i, och det är värdet som redan stod i `AgentParams`.
        #
        # Dräktigheten delar konstanten. Fosterväv är samma sorts syntes, och
        # dräktighetens *egen* overhead är en skild post — som i dag inte finns,
        # eftersom `gestation_P_overhead_per_kg` saknas i `AgentParams`.
        _build_E_kg        = _E_labile * (1.0 / _ana_eff - 1.0)
        _gest_build_E_kg   = _build_E_kg
        _growth_build_E_kg = _build_E_kg
    
        # Reservmassa som lämnat poolerna utan att brännas: inbyggd i vävnad
        # eller överförd till foster. Behövs för att energiledgern ska sluta.
        E_material = 0.0
        E_overflow = 0.0
        self._i_underskott_last_step = False
        self._svalt_andel = 0.0

        # ---------------------------------------------------------
        # (1) Intake -> reserv (massa), överskott exkreteras i (5)
        # ---------------------------------------------------------
        m_bio = max(0.0, float(food_bio_kg))
        m_car = max(0.0, float(food_carcass_kg))

        E_raw_bio = max(0.0, float(food_bio_J))
        E_raw_car = max(0.0, float(food_carcass_J))

        # Assimilationen är redan avgjord i _perform_feeding, som också har
        # exkreterat resten till cellen. Här kommer bara den massa som faktiskt
        # passerat tarmväggen. Den är labil per konstruktion — strukturmaterial
        # assimileras inte — så dess energi är massan gånger E_labile.
        m_assim_bio = max(0.0, float(assim_bio_kg))
        m_assim_car = max(0.0, float(assim_carcass_kg))
        m_assim = m_assim_bio + m_assim_car

        # Energin och kvävet räknas i matsmältningen, ur födans sammansättning
        # (steg 2, 0217), och kommer hit färdiga.
        E_in_bio = max(0.0, float(assim_bio_J))
        E_in_car = max(0.0, float(assim_carcass_J))
        E_in = E_in_bio + E_in_car
        N_in_food = max(0.0, float(assim_bio_N)) + max(0.0, float(assim_carcass_N))

        # Förlusterna är nu massa som ligger i detrituspoolen, inte energi som
        # försvann. Termerna behålls som diagnostik.
        E_in_gross_bio = E_raw_bio
        E_in_gross_car = E_raw_car
        E_loss_digest_bio = max(0.0, E_raw_bio - E_in_bio)
        E_loss_digest_car = max(0.0, E_raw_car - E_in_car)

        # Massan går in i reserven. Taket mot E_cap tillämpas inte här utan i
        # sektion (5), där överskottet exkreteras i stället för att raderas —
        # att klippa intaget mot taket lät massa försvinna ur bokföringen.
        if m_assim > 0.0:
            # Fördelningen mellan snabb och långsam reserv är en evolverbar
            # axel, inte en konstant.
            #
            # Den var hårdkodad 85/15. Med 0157 och 0158 har de två poolerna
            # olika egenskaper, och då finns en verklig avvägning att
            # selektera på — självbegränsande åt båda håll utan att något tak
            # behöver sättas:
            #
            #   för mycket snabbt    ingen vinterbuffert, ingen isolering
            #   för mycket långsamt  varm men trög — `M_slow` släpper bara
            #                        mot ämnesomsättningen per steg, och både
            #                        tillväxt och dräktighet drar ur reserven,
            #                        så fett som ligger som fett finansierar
            #                        ingenting
            #
            # Det är den andra kostnaden som gör axeln levande, och den är en
            # bieffekt av 0157 snarare än något som konstruerats för ändamålet.
            # Den tredje kommer när arbetets värme går in i värmebalansen:
            # isolering sätter tak på uthållig effekt.
            # **Kvävet skiljs från energin (0216).** Födans labila massa bär
            # kväve; det blir aminosyror i kvävepoolen så långt den rymmer,
            # och resten deamineras direkt: kolskelettets energi stannar i
            # kroppen, kvävet går ut som urea. Energin som inte är bundet
            # protein går till reserven, fördelad mellan glykogen och fett
            # efter `fast_frac` — i **energi**, eftersom poolerna har olika
            # täthet. Ett kilo glykogen väger nio gånger mer än ett kilo fett
            # per lagrad joule, räknat vått, och det är den kostnaden som gör
            # axeln till en verklig avvägning.
            p_equiv = N_in_food / N_PER_KG_PROTEIN
            E_prot = p_equiv * E_PROTEIN_J_PER_KG
            if E_prot > E_in and E_prot > 0.0:
                # Födans energi räcker inte till proteinets — kan inträffa så
                # länge `E_labile` är för lågt (steg 2 i skissen).
                p_equiv *= E_in / E_prot
            room = max(0.0, self.N_pool_cap() - float(self.N_pool))
            to_pool = p_equiv if p_equiv < room else room
            self.N_pool = float(self.N_pool) + to_pool
            excess_p = p_equiv - to_pool
            if excess_p > 0.0:
                self.out_nutrient_kg += excess_p * N_PER_KG_PROTEIN
            E_to_reserve = max(0.0, E_in - to_pool * E_PROTEIN_J_PER_KG)
            _fs = float(getattr(pheno, "fast_frac", 0.85))
            self.M_fast += _fs * E_to_reserve / E_GLYCOGEN_J_PER_KG
            self.M_slow += (1.0 - _fs) * E_to_reserve / E_LIPID_J_PER_KG

        dE_store = E_in
        E_to_M = 0.0

        # ---------------------------------------------------------
        # (2) Effective mass (carried load) + basal/compute/sense/loco
        # ---------------------------------------------------------
        # Reserven är massa organismen faktiskt bär, och ska belasta basal,
        # rörelse och värmeförlust som all annan massa. Att utesluta den
        # gjorde fett gratis — och utan kostnad har en evolverbar
        # reservkapacitet ingen avvägning att selekteras på.
        self._reserve_cap = float(getattr(pheno, "reserve_cap", 0.0))
        M_carry = self.M_wet()
        if bool(self.gestating):
            # **Fostret bärs (0231).** Raden fanns men läste
            # `gestation_mass_burden`, en konstant som aldrig lades till i
            # `AgentParams` och därför tyst var noll via `getattr`: en dräktig
            # hona bar ingenting extra i basal, värmeledning eller
            # termoreglering. Uppmätt i p230 var en full kull **128 procent av
            # moderns egen kropp** — hon kunde alltså gå dräktig med mer än sin
            # egen vikt gratis, vilket subventionerade reproduktionen rakt av.
            #
            # Ingen konstant behövs: buren massa är buren massa, faktorn är ett.
            # Samma princip som reserven fick ovan.
            #
            # Att fostret går in i `M_carry` ger **också** dess underhåll, via
            # Kleiber på summan. Det är därför `gestation_P_overhead_per_kg`
            # inte återinförs — den hade blivit en andra betalning för samma
            # vävnad, samma dubbelbokföring som 0212 rättade i termoregleringen
            # och 0226 i omsättningen. Kleiber på (mor + foster) är dessutom
            # rätt form: exponenten 0,75 gör fostret billigare att underhålla
            # inuti en större kropp än fristående, vilket är vad delad cirkulation
            # och delad värmebalans innebär.
            M_carry += max(0.0, self.M_fetus_wet())
        # Diande ungar bärs och belastar som all annan massa (0218).
        M_carry += max(0.0, float(carried_kg))

        # **Vapnet bärs (0240).** `predation` var en gratis egenskap: den
        # avgjorde om djuret jagade och hur hårt det skadade, men kostade bara
        # energi i själva anfallet. Ett verkligt vapen är vävnad som ska
        # underhållas och bäras även när det inte används. Här bärs det som
        # fostret: en andel av den magra massan läggs till den burna, och
        # underhållet och värmeförlusten följer av Kleiber och värmeledningen.
        #
        # **Förenkling.** Vapnet är vävnad utöver den kropp djuret annars skulle
        # behöva, men det finns inte som egen massa i bokföringen: bygget,
        # kvävet och kadavret räknar det inte, bara dess underhåll och
        # värmeförlust betalas. Det är några procent av kroppen. Rörelsekostnaden
        # läser i dag bara den magra massan, även för fostret, så vapnet kostar
        # inte heller där (öppen rad, 0215).
        M_carry += (float(AP.vapen_massandel)
                    * float(getattr(pheno, "predation", 0.0))
                    * self.M_lean_wet())

        M_eff = max(1e-9, M_carry)
        metab = float(pheno.metabolism_scale)

        # Basalmetabolism skalas med nuvarande massa (M_eff).
        # Det obligatoriska tillväxtdrivet (sektion 2C.5) är den mekanism som
        # förhindrar r-strategi via minimerad massa — inte metaboliken.
        out_basal   = dt * metab * (M_eff ** 0.75) * _k_basal
        _basal_full = out_basal      # före omsättningens avdrag; läses av (2b)

        # --- Omsättningen, inom basalen (0226) -----------------------------
        #
        # Flödet är den massa som måste byggas om per tidsenhet, härlett ur
        # omsättningens andel av basalen och syntesarbetet per kilo:
        #
        #     Φ = andel · basal / (M · E_synt)          [kroppar per tidsenhet]
        #
        # `u` är den andel av flödet individen faktiskt utför. Locus
        # `repair_capacity` är **dimensionslöst** sedan 0226: det betyder andel
        # av den omsättning kroppen behöver, inte en absolut takt. Det tar bort
        # den skalkrock mätningen efter 0224 hittade, där taket 0,10–1,50 var
        # ett omsättningstal medan inflödet 0,0013 var ett åldrandetal.
        #
        # Slitaget sänker `u` med den kurva som redan fanns — det var aldrig
        # felet — så åldrandet accelererar av sig självt: mindre omsättning ger
        # mer skada ger mer slitage.
        _E_synt_oms = float(AP.E_labile_J_per_kg) * (1.0 / max(1e-9, float(AP.anabolism_eff)) - 1.0)
        _andel_oms = float(AP.TURNOVER_SHARE_BMR)
        _flode_oms = 0.0
        _u_oms = 1.0
        if _andel_oms > 0.0 and float(self.M) > 0.0 and _E_synt_oms > 0.0:
            _flode_oms = (_andel_oms * out_basal / dt) / (float(self.M) * _E_synt_oms)
            _kap = float(pheno.repair_capacity) * math.exp(
                -float(AP.repair_W_decay) * float(self.W))
            _u_oms = _kap if _kap < 1.0 else 1.0
            _u_oms = _u_oms if _u_oms > 0.0 else 0.0
            # Den som utför mindre omsättning betalar mindre basal.
            out_basal *= (1.0 - _andel_oms * (1.0 - _u_oms))

        out_compute = dt * metab * M_eff * _compute_cost * float(activity)

        # Andel av **full** basal, alltså före omsättningens avdrag (0226) —
        # sinnenas nervvävnad underhålls oavsett hur kroppen prioriterar sin
        # proteinomsättning.
        sense_cost = float(self._sense_cost(pheno))
        out_sense  = _basal_full * sense_cost

        out_loco = max(0.0, float(extra_drain))
    
        # ---------------------------------------------------------
        # (2B) Thermoregulation (ledger-consistent)
        # ---------------------------------------------------------
        Tb   = float(self.Tb)
        Tenv = float(T_env)

        # Vatten leder värme ungefär tjugofem gånger snabbare än luft. **Det
        # är det verkliga skälet att nedsänkning dödar en jämnvarm organism** —
        # inte drunkning, som kräver ett andningssubsystem modellen inte har.
        #
        # `submersion` är samma tal som draget läser: djupet mättat mot en
        # referens, gånger hur långt kroppens täthet ligger från vattnets. En
        # neutral kropp har alltså inte bara lättare att röra sig utan också
        # lättare att hålla värmen, vilket är riktigt: den ligger högre i
        # vattnet och exponerar mindre yta.
        # Späcket isolerar, och till skillnad från päls gör det så även blött.
        # Det är därför sälar har det och inte ull, och det är den egenskap som
        # gör vattennischen möjlig att exploatera: 8,9 procent av all förna
        # ligger i vatten och är åtkomlig — `sample_carcass` har ingen
        # vattengrind — men den tjugofemfaldiga värmeledningen dödar innan
        # måltiden lönar sig.
        #
        # Andelen och inte massan: allometrin sitter redan i `M_eff^exp`, så en
        # stor kropp med samma späckandel ska ha samma *relativa* isolering.
        #
        # `M_slow` är fettet sedan 0157 gav den en egen mobiliseringstakt. Det
        # gör isoleringen till ett tillstånd som byggs långsamt och förloras
        # långsamt — ett djur som bränner späcket för att överleva en svält är
        # kallare i månader efteråt, och det är den dubbelbindningen som gör
        # vintern till en flaskhals i stället för en jämn skatt.
        _spack = float(self.M_slow) / max(1e-9, M_eff)
        _fh = max(1e-9, float(getattr(AP, "isolering_halv", 0.15)))
        _isol = (float(getattr(AP, "isolering_max", 0.0))
                 * _spack / (_spack + _fh))

        K   = _thermo_k * (M_eff ** _thermo_exp) * (1.0 - _isol)
        if submersion > 0.0:
            K *= 1.0 + _water_heat * float(submersion)
        Cth = max(1e-9, _heatcap * M_eff)

        P_need = max(0.0, K * (_Tb_set - Tenv)) if Tb < _Tb_set else 0.0

        # **Den metaboliska värmen täcker först (0212).** Basal, beräkning,
        # sensing och rörelse blir värme i kroppen; bara det som fattas mot
        # värmeförlusten behöver produceras särskilt. Tidigare betalades hela
        # `K·(Tb_set − Tenv)` ovanpå, och värmen från ämnesomsättningen
        # försvann — termoposten var 0,6–1,2 × basal vid 15 till −5 °C
        # (revisionen, M1). Med den här bokföringen ligger den nedre kritiska
        # temperaturen där basalvärmen möter förlusten, ~5 °C vid 2 kg.
        #
        # Överskottsvärme avges fritt, som den i praktiken gjorde förut:
        # modellen har ännu inget övre regleringssvar, och kroppen hålls vid
        # börvärdet. Avgivningen blir en vattenkostnad när vätskebalansen
        # finns (docs/arkiv/sammansattning-och-vatten.md). Byggarbetets värme räknas
        # senare i steget och ingår inte här.
        P_met = ((out_basal + out_compute + out_sense + out_loco) / dt
                 if dt > 0.0 else 0.0)
        P_met_used = P_met if P_met < P_need else P_need
        P_gen  = min(P_need - P_met_used, _thermo_Pmax * M_eff)

        out_thermo = dt * P_gen

        # Analytisk relaxation i stället för explicit Euler. Den termiska
        # tidskonstanten Cth/K är kortare än ett tick — vid månadsskalan
        # ungefär en halv tick — och explicit integrering divergerar då:
        # kroppstemperaturen sköt iväg till hundratals minusgrader. Samma
        # klass av fel som den newtonska rörelsedynamiken, där relaxationen
        # mot terminalhastighet också är mycket kortare än tidssteget.
        #
        # Lösningen på dT/dt = (P_gen + P_met_used - K·(T - Tenv))/Cth är exakt för
        # konstant P_gen över steget och ovillkorligt stabil.
        T_inf = Tenv + ((P_gen + P_met_used) / K if K > 1e-30 else 0.0)
        decay = math.exp(-K * dt / Cth) if Cth > 1e-30 else 0.0
        self.Tb = T_inf + (Tb - T_inf) * decay

        # Ledgern ska bära den värme som faktiskt avgavs, inte den som
        # begärdes; vid jämvikt är de lika.
        Qloss = K * (0.5 * (Tb + float(self.Tb)) - Tenv)
    
        # ---------------------------------------------------------
        # (2C) Gestation (Väg 2): overhead; fostret byggs i (3A)
        # ---------------------------------------------------------
        out_gest_overhead = 0.0   # J
        out_gest_build = 0.0      # J actually paid this tick for fetal tissue
        dM_gest = 0.0             # kg fetal tissue built this tick
    
        # diagnostics for ledger
        dM_cat_gest = 0.0         # kg catabolized specifically to support gestation build
        E_from_M_gest = 0.0       # J injected via that catabolism (then spent)

        # `out_gest_overhead` står kvar som noll (0231). Dräktighetens
        # underhåll betalas sedan dess av basalen, eftersom fostret ingår i
        # `M_carry`; en egen post skulle vara samma vävnad två gånger. Posten
        # behålls i ledgern så att jämförelser bakåt mot p210–p230 går att göra.
        #
        # Fostret byggs i (3A), efter underhållet — se där.
    
        # ---------------------------------------------------------
        # (2C.5) Aktiv juvenil tillväxt mot M_target
        # Efter energikonsolideringen får tillväxt inte vara ett konstant drag
        # hos alla individer under M_target; det dödar warm-startade vuxna som
        # försöker "växa ikapp" genom akut katabolism. Därför krävs nu både:
        #   (a) omogen ålder, och
        #   (b) tillräcklig energireserv.
        # Reservgaten är mjuk mellan growth_R_min och growth_R_full.
        # Juvenil-gate borttagen: indeterminerad tillväxt mot M_target oavsett ålder.
        # Biologisk motivering: fiskar, reptiler och de flesta djur växer kontinuerligt
        # mot ett genetiskt storleksmål under hela livet om energi finns. Den gamla
        # juvenil-gaten innebar att A_mature (5–20s) var för kort för att hinna växa
        # från child_M (0.14 kg) till M_target (1+ kg) → permanenta miniagenterna.
        # Reservgaten (growth_R_min) är det primära skyddet mot okontrollerad tillväxt.
        # ---------------------------------------------------------
        # Tillväxten flyttad till sektion (3B), efter att de obligatoriska
        # dräneringarna och katabolismen är avklarade. Låg den kvar här blev
        # den en obligatorisk post, och när reserven inte räckte täckte
        # katabolismen även tillväxten — organismen bröt ner sin egen kropp
        # för att bygga sin egen kropp. Materialet kom tillbaka som massa, så
        # nettot syntes knappt, men varje varv kostade katabolismens utbyte
        # och lade på skada. Uppmätt kataboliserade en agent varje tick trots
        # fyrtio procents energiöverskott.
        out_growth = 0.0
        dM_growth = 0.0
        growth_gate = 0.0

        # ---------------------------------------------------------
        # (2D) Pay drains ONCE
        # ---------------------------------------------------------
        # OBS: out_gest_build ingår INTE — fostret betalas i (3A), efter dräneringarna.
        E_out_drain = (
            out_basal + out_compute + out_sense + out_loco + out_thermo
            + out_gest_overhead
        )

        # Sparas för aptiten: nästa tick vill organismen äta det den nyss brände
        # plus det som får plats. Se `Agent._perform_feeding`.
        self._kg_ut_forra = float(E_out_drain) / max(1e-30, float(_E_labile))

        paid = float(self.take_energy(E_out_drain, dt=dt))
        deficit = max(0.0, E_out_drain - paid)
        E_paid_drain = paid
        self._svalt_andel = styrning.styrka_svalt(deficit, E_out_drain)

        # Flaggan sätts på andelen, inte på att katabolismen råkade bli
        # nollskild. Två skäl utöver dammet. Andelen har en innebörd — ett
        # djur som måste ta en procent av sitt underhåll ur kroppen är i
        # verkligt underskott — och tröskeln är okänslig: de nollskilda
        # värdena ligger antingen kring 1e-16 eller över 1e-2, alltså fjorton
        # tiopotenser isär, och varje tröskel mellan 1e-12 och 1e-2 ger samma
        # 0,42 procent kvar. Den är alltså vald för mening, inte för passform.
        #
        # Och den fångar ett fall den gamla missade: ett djur som redan står
        # på `M_min` kan inte katabolisera, så `dM_cat` blir noll trots att
        # underskottet är totalt. Det djuret svälter som mest och rapporterade
        # tidigare ingen hunger alls.
        self._i_underskott_last_step = (
            self._svalt_andel > float(getattr(self.AP, "underskott_min", 0.01))
        )
    
        # ---------------------------------------------------------
        # (3) Catabolism: cover remaining deficit (if any), above M_min
        # ---------------------------------------------------------
        E_from_M = 0.0
        dM_cat = 0.0
        paid2 = 0.0
    
        if deficit > 0.0:
            # Utbytet följer individens egen strukturandel i stället för den
            # globala konstanten E_body_J_per_kg. Per kilo protein är det
            # proteinets täthet, samma tal som `_catabolize` ger (0477; före
            # 0477 `E_labile`, 9,3 mot 17,2 MJ/kg, så att 1,85 gånger för
            # mycket vävnad bröts ned och överskottet lades i glykogenet).
            yield_J_per_kg = max(1e-12, (1.0 - _structure) * _cat_eff * E_PROTEIN_J_PER_KG)
            want_cat = deficit / yield_J_per_kg
            free     = max(0.0, float(self.M) - _M_min)
            dM_cat   = min(want_cat, free)

            if dM_cat > 0.0:
                E_from_M = self._catabolize(dM_cat, _structure)
                _k_cat_dmg = float(getattr(AP, 'k_cat_dmg', 1.0))
                dD_cat = _k_cat_dmg * dM_cat / max(float(self.M), 1e-9)
                self.D = clamp(float(self.D) + dD_cat, 0.0, _D_max)

            paid2      = float(self.take_energy(deficit, dt=dt))
            deficit    = max(0.0, deficit - paid2)
            E_paid_drain += paid2

        # ---------------------------------------------------------
        # (3A0) Obligatorisk kväveförlust (0216)
        # ---------------------------------------------------------
        # Proteinomsättningen läcker kväve oavsett om djuret växer: Brodys
        # ~2 mg N per kcal basalmetabolism. Den tas ur kvävepoolen — vars
        # aminosyror deamineras, så att kolskelettets energi stannar i
        # reserven — och räcker den inte bryts mager vävnad ned. Utan den här
        # posten har ett vuxet djur inget kvävebehov alls, och Liebigs lag kan
        # aldrig binda för det.
        out_endog_N = ENDOGENOUS_N_PER_J * out_basal
        if out_endog_N > 0.0:
            p_need = out_endog_N / N_PER_KG_PROTEIN
            from_pool = p_need if p_need < float(self.N_pool) else float(self.N_pool)
            if from_pool > 0.0:
                self.N_pool = float(self.N_pool) - from_pool
                self.M_fast = (float(self.M_fast)
                               + from_pool * E_PROTEIN_J_PER_KG / E_GLYCOGEN_J_PER_KG)
                self.out_nutrient_kg += from_pool * N_PER_KG_PROTEIN
            rest_N = out_endog_N - from_pool * N_PER_KG_PROTEIN
            if rest_N > 1e-18:
                p_per_kg = max(1e-12, 1.0 - _structure)
                dM_endog = rest_N / (N_PER_KG_PROTEIN * p_per_kg)
                free_endog = max(0.0, float(self.M) - _M_min)
                dM_endog = min(dM_endog, free_endog)
                if dM_endog > 0.0:
                    E_from_M += self._catabolize(dM_endog, _structure)
                    dM_cat += dM_endog

        # ---------------------------------------------------------
        # (3A) Fostret — efter underhållet (0214)
        # ---------------------------------------------------------
        # Fostret byggdes i (2C), före dräneringarna, och saknades reserven
        # kataboliserades moderns vävnad ned till `M_min` — utan skada och
        # förbi avmagringsdödens tröskel (revisionen L2). En diskretionär
        # utgift låg alltså bland de obligatoriska, samma fälla som
        # tillväxten hade före (3B).
        #
        # Nu gäller moderns prioritet: underhållet först, fostret sedan, egen
        # tillväxt sist. Fostret byggs bara när underhållet är fullt betalt.
        # Verkliga mödrar mobiliserar egen vävnad för fostret, och det får
        # hon göra här — med katabolismens vanliga skada, och bara ned till
        # strikt ovanför tröskeln där avmagringen dödar. Att graviditeten då
        # avstannar och inte avbryts är en öppen fråga (resorption), inte en
        # del av rättelsen.
        if bool(self.gestating) and deficit <= 0.0:
            M_tgt = max(0.0, float(self.gest_M_target))
            M_cur = max(0.0, float(self.gest_M))

            if M_tgt > 0.0 and M_cur < M_tgt:
                dM_want = min(_gest_rate * dt, M_tgt - M_cur)

                if dM_want > 0.0:
                    # **Fostervävnad byggs av protein ur kvävepoolen (0216).**
                    # Materialet är aminosyror, askan följer med utan egen
                    # källa (mineraler är ingen valuta i modellen), och
                    # byggkostnaden är syntesarbetet ur reserven.
                    _p_per_kg = max(0.0, 1.0 - _structure)
                    need_p = dM_want * _p_per_kg
                    have_kg = float(self.N_pool)

                    if have_kg < need_p and _p_per_kg > 0.0:
                        _M_top = float(getattr(self, "_M_peak", 0.0))
                        _M_golv = (max(_M_min, float(AP.M_waste_frac) * _M_top)
                                   if _M_top > 0.0 else _M_min)
                        free = max(0.0, float(self.M) - _M_golv)
                        # Katabolismen ger protein motsvarande `1 − s` av den
                        # nedbrutna massan; kvävet går ut som urea, så poolen
                        # fylls inte. Den här vägen finansierar alltså bara
                        # syntesarbetet, inte materialet.
                        yield_kg = max(1e-12, (1.0 - _structure) * _cat_eff)
                        dM_cat_gest = min((need_p - have_kg) / max(1e-12, yield_kg * _p_per_kg), free)
                        if dM_cat_gest >= free:
                            # Lika med tröskeln är död i (5); stanna strikt över.
                            dM_cat_gest = free * (1.0 - 1e-9)
                        if dM_cat_gest > 0.0:
                            E_from_M_gest = self._catabolize(dM_cat_gest, _structure)
                            _k_cat_dmg = float(getattr(AP, 'k_cat_dmg', 1.0))
                            dD_cat = _k_cat_dmg * dM_cat_gest / max(float(self.M), 1e-9)
                            self.D = clamp(float(self.D) + dD_cat, 0.0, _D_max)
                        have_kg = float(self.N_pool)

                    build_kg = dM_want if _p_per_kg <= 0.0 else min(dM_want, have_kg / _p_per_kg)
                    if build_kg > 0.0:
                        out_gest_build = float(self.take_energy(build_kg * _gest_build_E_kg, dt=dt))
                        if _gest_build_E_kg > 0.0:
                            # Blev arbetet inte fullt betalt byggs mindre.
                            build_kg = min(build_kg, out_gest_build / _gest_build_E_kg)
                        p_used = build_kg * _p_per_kg
                        self.N_pool = max(0.0, float(self.N_pool) - p_used)
                        dM_gest = build_kg
                        E_material += p_used * E_PROTEIN_J_PER_KG
                        if dM_gest > 0.0:
                            self.gest_M = M_cur + dM_gest
                            self.gest_E_J = float(self.gest_E_J) + out_gest_build

        # ---------------------------------------------------------
        # (3B) Somatisk tillväxt — ur det som faktiskt återstår
        # ---------------------------------------------------------
        # Tillväxt är diskretionär. Den får bara ta av reserven efter att
        # underhållet är betalt, och kan därför aldrig skapa det underskott
        # som katabolismen sedan täcker. En svältande organism växer inte;
        # den överlever, och växer när det finns något över.
        #
        # Reservgraden läses här, efter dräneringarna, så grinden bedömer det
        # som finns kvar i stället för det som var på väg att spenderas.
        if deficit <= 0.0 and float(self.M) < _M_target_dm:
            r_now = self.reserve_frac()
            gR0 = float(getattr(AP, 'growth_R_min', 0.30))
            gR1 = max(gR0 + 1e-9, float(getattr(AP, 'growth_R_full', 0.60)))
            if r_now <= gR0:
                growth_gate = 0.0
            elif r_now >= gR1:
                growth_gate = 1.0
            else:
                growth_gate = (r_now - gR0) / (gR1 - gR0)

            if growth_gate > 0.0:
                # Somatisk vävnad byggs av reservmassa, ett kilo per kilo, med
                # syntesarbetet som tilläggskostnad. Materialet stryper, inte
                # byggkostnaden.
                # Samma kurva som `expected_mass`, uttryckt som hastighet.
                # Massorna är torrsubstans sedan 0216; genomets `M_target` och
                # `child_M` är våt levande massa och räknas om.
                _r = growth_rate(
                    max(float(AP.M_min), float(getattr(pheno, "child_M", AP.M_min))) * LEAN_DM_FRAC,
                    _M_target_dm,
                    max(1e-9, float(getattr(pheno, "A_mature", 1.0))),
                    float(self.M),
                )
                dM_want = min(_r * dt * growth_gate,
                              _M_target_dm - float(self.M))
                # **Materialet är protein ur kvävepoolen (0216).** Askan följer
                # med utan egen källa; mineraler är ingen valuta i modellen.
                _p_per_kg = max(0.0, 1.0 - _structure)
                if _p_per_kg > 0.0:
                    dM_want = min(dM_want, float(self.N_pool) / _p_per_kg)

                if dM_want > 0.0:
                    out_growth = float(self.take_energy(dM_want * _growth_build_E_kg, dt=dt))
                    mat = dM_want
                    if _growth_build_E_kg > 0.0:
                        mat = min(mat, out_growth / _growth_build_E_kg)
                    if mat > 0.0:
                        p_used = mat * _p_per_kg
                        self.N_pool = max(0.0, float(self.N_pool) - p_used)
                        self.M = float(self.M) + mat
                        dM_growth = mat
                        E_material += p_used * E_PROTEIN_J_PER_KG
                        # Kvävet följer med in i vävnaden; ingenting utsöndras.

        # snapshot after drains/catabolism (for stress math)
        Et = float(self.E_total())
        Ecap = float(self.E_cap())
    
        # ---------------------------------------------------------
        # (4) Damage + repair + fatigue
        # ---------------------------------------------------------
        D_before = float(self.D)

        e_lack   = clamp((Ecap - Et) / max(Ecap, 1e-9), 0.0, 1.0)
        d_norm   = clamp(D_before / max(_D_max, 1e-9), 0.0, 1.0)

        speed_n = clamp(float(speed) / max(_v_max, 1e-9), 0.0, 1.0)
        effort  = speed_n + 0.6 * float(activity)
        rest    = max(0.0, 1.0 - speed_n) * max(0.0, 1.0 - float(activity))

        w = float(self.weakness())
        starve_stress = 1.0 + _starve_gain * (1.0 - w)

        susc         = float(pheno.susceptibility)
        frailty_gain = clamp(float(pheno.frailty_gain), 0.0, max(0.0, _frailty_cap))
        frail        = 1.0 + frailty_gain * d_norm

        # Normera dräneringen mot basalmetabolismen, inte mot reservens
        # storlek. Ecap är en stock och drain_rate en takt; kvoten mellan dem
        # har enheten 1/tid och ändrar värde när tidsenheten byts. Mot basalen
        # blir kvoten dimensionslös och skalfri.
        drain_rate   = E_out_drain / max(dt, 1e-12)
        basal_rate   = max(1e-30, _k_basal * (M_eff ** 0.75))
        drain_rate_n = drain_rate / basal_rate

        dD_eff = dt * (_k_damage * susc * (1.0 + 1.2 * e_lack) * frail * effort * starve_stress)
        dD_met = dt * (float(pheno.stress_per_drain) * drain_rate_n * starve_stress)

        # **`dD_age` utgår (0226).** Den var en andra, parallell åldrandeklocka
        # vid sidan av skadeackumulationen — två ägare till ett fenomen. Åldrandet
        # bärs nu av `A`, den irreparabla andelen av omsättningsflödet, och den
        # klockan går i takt med ämnesomsättningen per kilo i stället för med
        # kalendern. Konstanterna är borttagna i 0228; termen står kvar som noll
        # så länge loggen bär sitt fält.
        dD_age   = 0.0

        # Den irreparabla skadan: vad omsättningen inte hinner med, plus den
        # andel av det den *gör* som ändå inte återställer vävnaden.
        dA = dt * _flode_oms * (1.0 - _u_oms * (1.0 - float(AP.IRREPARABLE_FRAC)))

        # Svältskada: massan relativt kroppens **egen topp**, inte relativt en
        # utlovad kurva. Se `_uppdatera_topp` för varför.
        #
        # `expected_mass` beräknas fortfarande och skrivs till `_M_expected`,
        # eftersom tillväxtens målkurva behöver den — men den mäter inte längre
        # kondition, och den delar inte längre ut skada.
        M_expected = self.expected_mass(pheno, age_s)
        self._M_expected = float(M_expected)
        M_ref = self._uppdatera_topp(dt)
        m_rel = float(self.M) / max(M_ref, 1e-9)
        m_ok   = float(getattr(AP, 'starve_mass_ok_frac',   0.85))
        m_crit = float(getattr(AP, 'starve_mass_crit_frac', 0.55))
        mass_severity = styrning.massunderskott(m_rel, m_ok, m_crit)
        dD_starve = dt * float(getattr(AP, 'starve_damage_gain', 0.025)) * mass_severity

        Tb_now = float(self.Tb)
        sev = styrning.styrka_nedkylning(Tb_now, _Tb_min)
        dD_cold = dt * _cold_dmg * sev if sev > 0.0 else 0.0

        dD_in      = dD_eff + dD_met + dD_age + dD_starve + dD_cold
        dD_pos_rate = dD_in / max(dt, 1e-9)

        # Skadeinflödets termer var för sig. Utan uppdelningen går det bara att
        # se att skada dödar, inte vilken term som byggde den — och `effort`
        # normeras mot `v_max`, som är ett arkitektoniskt tak och inte en
        # biologisk fart. Omnormeringen ska göras mot en mätning och inte mot en
        # gissning, så termerna exporteras först.
        self._d_damage = (
            float(dD_eff),
            float(dD_met),
            float(dD_age),
            float(dD_starve),
            float(dD_cold),
            float(dA),
            float(_flode_oms),
            float(_u_oms),
            float(effort),
            float(rest),
            float(speed_n),
        )

        # Skadan före taket. Den, och inte det klampade värdet, är det som
        # avgör om djuret överlever ticken.
        #
        # Klampen låg tidigare före reparationen, och reparationen drar alltid
        # av en flisa. Ett djur vars inflöde slog i taket fick därför D satt
        # till exakt D_max, sedan reparerat till D_max - epsilon, och
        # dödstestet `D >= D_max` blev falskt — varje tick, hur stort inflödet
        # än var. Det gav en fixpunkt exakt på gränsen: maximalt skadad och
        # odödlig. Uppmätt i runs/p78/s2 satt den sista individen på
        # mean_D = 1,00000 i 186 månader och blev 343 månader gammal, mot 140
        # för det äldsta djur som någonsin dött i samma körning.
        D_raw = D_before + dD_in
        self.D = clamp(D_raw, 0.0, _D_max)
        # `A` återställs aldrig. Dödströskeln läser summan av akut och
        # irreversibel skada.
        self.A = float(self.A) + dA

        E_pain_repair = float(self.step_pain_and_repair(ctx, pheno, D_before=D_before))
        E_out_repair  = E_pain_repair

        E_spent_total = float(E_paid_drain) + float(E_out_repair)
        self.step_aging(
            ctx,
            E_spent_total=E_spent_total,
            repro_cost_paid=0.0,
            dD_pos=float(dD_pos_rate),
        )

        d_norm2 = clamp(float(self.D) / max(_D_max, 1e-9), 0.0, 1.0)
        fatigue_effort_eff  = _fatigue_eff * (1.0 + 0.4 * d_norm2)
        fatigue_recover_eff = _fatigue_rec * max(0.0, 1.0 - 0.05 * d_norm2)

        self.Fg = clamp(
            float(self.Fg) + dt * (fatigue_effort_eff * effort - fatigue_recover_eff * rest),
            0.0, 1.0,
        )
    
        # enforce storage capacity
        Et = float(self.E_total())
        Ecap = float(self.E_cap())
        if Et > Ecap:
            # **Överskottet oxideras (0216).** Det utsöndrades tidigare som
            # labil massa till detritus, men reserven är kvävefri: fett och
            # glykogen har inget kväve att bära med sig, och att lägga massan i
            # förnan hade skapat kväve ur ingenting. Massa är inte en sluten
            # storhet; kvävet är. Att i stället begränsa intaget vid källan är
            # biologiskt renare och hör till steg 2.
            # Ingen strypning: det här är utsöndring och inte mobilisering.
            # Med taket blev reservtaket mjukt — överskottet låg kvar över cap
            # tills lipolysen hann ikapp, vilket är precis det 0189 tog bort.
            E_overflow = float(self._take_reserve_energy(Et - Ecap, dt,
                                                        strypt=False))
    
        # ---------------------------------------------------------
        # (5) Deterministic death conditions
        # ---------------------------------------------------------
        # Skadedöden prövas mot D_raw, alltså inflödet innan taket kapade det.
        # Reparationen har verkat däremellan och kan sänka D under D_max, men
        # den kan inte göra ogjort att skadan under ticken översteg vad
        # kroppen bär. Att pröva mot self.D vore att låta klampen bestämma
        # över biologin.
        # Avmagringsdöden mäts mot kroppens egen toppmassa; se
        # `AgentParams.M_waste_frac`. Har ingen topp hunnit sättas används golvet
        # ensamt.
        _M_top = float(getattr(self, "_M_peak", 0.0))
        _M_dod = max(_M_min, float(self.AP.M_waste_frac) * _M_top) if _M_top > 0.0 else _M_min
        _skada_total = float(D_raw) + float(self.A)
        if _skada_total >= _D_max or float(self.M) <= _M_dod:
            self.death_cause = "damage" if _skada_total >= _D_max else "starvation"
            self.alive = False
            return

        # ---------------------------------------------------------
        # (6) Stochastic death
        # ---------------------------------------------------------
        if rng is not None:
            hazard_rate = max(0.0, _h_base + _h_age * float(age_s) + _h_D * d_norm2)
            if hazard_rate > 0.0:
                p = 1.0 - math.exp(-hazard_rate * dt)
                if rng.random() < p:
                    self.death_cause = "hazard"
                    self.alive = False
                    return
    
        # ---------------------------------------------------------
        # (7) Numerical guard (post)
        # ---------------------------------------------------------
        clamped = False
    
        if float(self.M_fast) < 0.0:
            self.M_fast = 0.0
            clamped = True
        if float(self.M_slow) < 0.0:
            self.M_slow = 0.0
            clamped = True
        if float(self.M) < 0.0:
            self.M = 0.0
            clamped = True
    
        D0 = float(self.D)
        self.D = clamp(D0, 0.0, _D_max)
        if float(self.D) != D0:
            clamped = True
    
        Fg0 = float(self.Fg)
        self.Fg = clamp(Fg0, 0.0, 1.0)
        if float(self.Fg) != Fg0:
            clamped = True
    
        if clamped:
            self.guard_steps += 1
            self.guard_clamp_steps += 1
            self.guard_last = self._guard_snapshot("post_clamp")
    
        if not (
            math.isfinite(self.M_fast)
            and math.isfinite(self.M_slow)
            and math.isfinite(self.M)
            and math.isfinite(self.D)
            and math.isfinite(self.Fg)
        ):
            self.guard_steps += 1
            self.guard_killed += 1
            self.guard_last = self._guard_snapshot("post_state")
            self.death_cause = "guard_post"
            self.alive = False
            return
    
        # ---------------------------------------------------------
        # (8) Ledger finalize
        # ---------------------------------------------------------
        # include gestation-catabolism diagnostics into totals
        E_from_M_total = float(E_from_M) + float(E_from_M_gest)
        dM_cat_total = float(dM_cat) + float(dM_cat_gest)
    
        E_after = float(self.E_store_total())
        M_after = float(self.M)
    
        expected_E_after = (
            E_before
            + dE_store
            + E_from_M_total
            - E_out_drain
            - out_gest_build
            - E_out_repair
            - E_material
            - E_overflow
            - out_growth
        )
    
        drift = E_after - expected_E_after
        drift_abs = abs(drift)
    
        scale = max(
            1.0,
            abs(E_before),
            abs(E_after),
            abs(dE_store),
            abs(E_out_drain),
            abs(E_out_repair),
            abs(E_from_M_total),
        )
        drift_rel = drift / scale
        drift_rel_abs = abs(drift_rel)
    
        eps_abs = float(getattr(self.AP, "ledger_eps_abs", 1e-8))
        eps_rel = float(getattr(self.AP, "ledger_eps_rel", 1e-12))
        ok = (drift_abs <= eps_abs) or (drift_rel_abs <= eps_rel)
    
        self.ledger_steps = int(getattr(self, "ledger_steps", 0)) + 1
        if not ok:
            self.ledger_bad_steps = int(getattr(self, "ledger_bad_steps", 0)) + 1
    
        prev_max_abs = float(getattr(self, "ledger_max_abs", 0.0))
        prev_max_rel = float(getattr(self, "ledger_max_rel", 0.0))
    
        self.ledger_max_abs = max(prev_max_abs, drift_abs)
        self.ledger_max_rel = max(prev_max_rel, drift_rel_abs)
    
        self._d_ledger = (
            ok,
            eps_abs,
            eps_rel,
            scale,
            drift,
            drift_abs,
            drift_rel,
    
            E_before,
            E_in,
            E_in_bio,
            E_in_car,
            E_in_gross_bio,
            E_in_gross_car,
            E_loss_digest_bio,
            E_loss_digest_car,
            dE_store,
            E_to_M,
            E_material,
            E_overflow,
    
            out_basal,
            out_compute,
            out_sense,
            out_loco,
            out_thermo,
            out_gest_overhead,
            out_gest_build,
            out_growth,
            E_out_drain,

            E_out_repair,
            E_from_M_total,
            deficit,
            E_after,

            M_before,
            dM_growth,
            dM_cat_total,
            M_after,
    
            # gestation state
            bool(self.gestating),
            float(self.gest_M),
            float(self.gest_M_target),
            float(self.gest_E_J),
            dM_gest,
            dM_cat_gest,
            M_expected,
            m_rel,
            dD_starve,
        )
    
        self._d_flux = (
            float(m_bio),
            float(m_car),
            float(E_in_bio),
            float(E_in_car),
            float(E_in),
            float(E_loss_digest_bio),
            float(E_loss_digest_car),
            float(out_basal),
            float(out_compute),
            float(out_sense),
            float(out_loco),
            float(out_thermo),
            float(out_gest_overhead),
            float(out_growth),
            float(out_gest_build),
            float(E_out_repair),
            float(E_from_M_total),
            # Katabolismens förlust: den labila fraktion som mobiliserades
            # men inte blev energi. Strukturmaterialet räknas inte som förlust
            # — det lämnade kroppen som exkrement och finns kvar i detritus.
            # Proteinets täthet, som `_catabolize` (0478; med `E_labile` var
            # posten alltid noll).
            float(max(
                0.0,
                dM_cat_total * (1.0 - _structure) * E_PROTEIN_J_PER_KG - E_from_M_total,
            )),
            float(dM_growth),
            float(M_expected),
            float(m_rel),
            float(dD_starve),
            float(self.reserve_frac()),
            float(growth_gate),
            float(dM_gest),
            float(dM_cat_total),
        )

        if drift_abs >= prev_max_abs:
            self._d_ledger_worst = self._d_ledger
    
        if bool(getattr(self.AP, "assert_ledger", False)) and (not ok):
            raise AssertionError(
                f"Energy ledger drift: abs={drift_abs:.3e} rel={drift_rel:.3e} "
                f"(eps_abs={eps_abs:.3e}, eps_rel={eps_rel:.3e})"
            )


# -------------------------
# Ray sensors (B and C only)
# -------------------------
@dataclass
class RaySensors:
    AP: AgentParams
    grid: Grid
    store: object | None = None

    _n: int = field(init=False, default=0)
    _m: int = field(init=False, default=0)

    _ang_base: np.ndarray = field(init=False)
    _ang: np.ndarray = field(init=False)
    _d: np.ndarray = field(init=False)
    _w: np.ndarray = field(init=False)
    _wsum: np.float32 = field(init=False)
    _inv_wsum: np.float32 = field(init=False)

    _dx: np.ndarray = field(init=False)
    _dy: np.ndarray = field(init=False)
    _xs: np.ndarray = field(init=False)
    _ys: np.ndarray = field(init=False)

    # samples (kg); overwritten to u for integration
    _Bp: np.ndarray = field(init=False)
    _Cp: np.ndarray = field(init=False)

    # ray accumulators (u-domain)
    _accB: np.ndarray = field(init=False)
    _accC: np.ndarray = field(init=False)

    _noiseB: np.ndarray = field(init=False)
    _noiseC: np.ndarray = field(init=False)
    _noise64: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self._rebuild_cache()

    def _wrap_points_inplace(self, xs: np.ndarray, ys: np.ndarray) -> None:
        self.grid.wrap_pos_inplace(xs, ys)
        
    @staticmethod
    def _sat_u(x_kg: np.ndarray, K: float) -> np.ndarray:
        if K <= 0.0:
            return (x_kg > 0.0).astype(np.float32, copy=False)
        np.maximum(x_kg, 0.0, out=x_kg)
        x_kg /= (x_kg + np.float32(K))
        return x_kg

    @staticmethod
    def _sat1_u(x_kg: float, K: float) -> float:
        x = 0.0 if x_kg < 0.0 else float(x_kg)
        if K <= 0.0:
            return 1.0 if x > 0.0 else 0.0
        return float(x / (x + K))

    def _rebuild_cache(self) -> None:
        n    = int(self.AP.n_rays)
        step = float(self.AP.ray_step)
        r_front = float(self.AP.ray_len_front)
        e       = max(0.0, min(0.999, float(self.AP.ray_eccentricity)))

        self._n = max(0, n)

        def z1(dtype=np.float32):
            return np.zeros((0,), dtype=dtype)
        def z2(dtype=np.float32):
            return np.zeros((0, 0), dtype=dtype)

        if self._n <= 0 or step <= 0.0 or r_front <= 0.0:
            self._m = 0
            self._ray_m = np.zeros((0,), dtype=np.int32)
            self._ang_base = z1(); self._ang = z1()
            self._d = z1(); self._w = z1()
            self._wsum = np.float32(1.0); self._inv_wsum = np.float32(1.0)
            self._dx = z1(); self._dy = z1()
            self._xs = z2(); self._ys = z2()
            self._Bp = z2(); self._Cp = z2()
            self._accB = z1(); self._accC = z1()
            self._noiseB = z1(); self._noiseC = z1()
            self._noise64 = z1(dtype=np.float64)
            self._ixs = np.empty((0, 0), dtype=np.int32)
            self._iys = np.empty((0, 0), dtype=np.int32)
            return

        # Strålvinklar i [0, 2π)
        self._ang_base = (
            np.float32(2.0 * np.pi)
            * (np.arange(self._n, dtype=np.float32) / np.float32(self._n))
        )
        self._ang = np.empty((self._n,), dtype=np.float32)

        # Buffrar allokeras för maximalt djup (framåt = r_front)
        self._d = np.arange(step, r_front + 1e-6, step, dtype=np.float32)
        self._m = int(self._d.size)

        # Per-stråle djup via ellipsformeln (polär konik med fokus i origo):
        #   r(θ) = r_front × (1-e) / (1 - e × cos(θ))
        # θ=0   → r_front          (framåt, maximum)
        # θ=π/2 → r_front × (1-e) (sida)
        # θ=π   → r_front×(1-e)/(1+e) (bakåt, minimum)
        self._ray_m = np.empty((self._n,), dtype=np.int32)
        for i in range(self._n):
            ang = float(self._ang_base[i])
            if ang > math.pi:
                ang -= 2.0 * math.pi
            r_i = r_front * (1.0 - e) / (1.0 - e * math.cos(ang))
            m_i = max(1, int(r_i / step + 0.5))
            self._ray_m[i] = min(m_i, self._m)

        self._w = (np.float32(1.0) / (np.float32(1.0) + np.float32(0.25) * self._d)).astype(
            np.float32, copy=False
        )
        self._wsum    = np.sum(self._w, dtype=np.float32) + np.float32(1e-9)
        self._inv_wsum = np.float32(1.0) / self._wsum

        self._dx = np.empty((self._n,), dtype=np.float32)
        self._dy = np.empty((self._n,), dtype=np.float32)
        self._xs = np.empty((self._n, self._m), dtype=np.float32)
        self._ys = np.empty((self._n, self._m), dtype=np.float32)
        self._Bp = np.empty((self._n, self._m), dtype=np.float32)
        self._Cp = np.empty((self._n, self._m), dtype=np.float32)
        self._accB = np.empty((self._n,), dtype=np.float32)
        self._accC = np.empty((self._n,), dtype=np.float32)
        self._noiseB = np.empty((self._n,), dtype=np.float32)
        self._noiseC = np.empty((self._n,), dtype=np.float32)
        self._noise64 = np.empty((self._n,), dtype=np.float64)
        self._ixs = np.empty((self._n, self._m), dtype=np.int32)
        self._iys = np.empty((self._n, self._m), dtype=np.int32)

    def sense_local(
        self,
        world: World,
        x: float,
        y: float,
        secB: np.ndarray,
        secC: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[float, float], np.ndarray, np.ndarray]:
        """
        Perception när grannskapet redan aggregerats till sektorer.

        Strålarnas geometri behövs inte längre: sektorerna kommer färdiga från
        `Population._build_sector_percept()`, som räknar dem för alla djur på en
        gång. Kvar här är det som är lokalt för individen — cellens eget
        innehåll och sensorbruset.

        Bruset läggs på i u-domänen precis som förut, med samma sigma. Antalet
        dragningar följer antalet sektorer i stället för antalet strålar, så
        slumpströmmen är inte densamma som med strålsensorn.
        """
        B0_kg, C0_kg = world.sample_food_local(x, y)
        Pworld = getattr(world, "WP", None)
        Kb = float(getattr(Pworld, "B_K", 0.0)) if Pworld is not None else 0.0
        Kc = float(getattr(Pworld, "C_sense_K", 0.0)) if Pworld is not None else 0.0

        B0_u = self._sat1_u(float(B0_kg), Kb)
        C0_u = self._sat1_u(float(C0_kg), Kc)

        accB = np.array(secB, dtype=np.float32, copy=True)
        accC = np.array(secC, dtype=np.float32, copy=True)

        sig = float(self.AP.noise_sigma)
        if sig > 0.0 and (rng is not None) and accB.size:
            accB += (rng.standard_normal(size=accB.size) * sig).astype(np.float32, copy=False)
            accC += (rng.standard_normal(size=accC.size) * sig).astype(np.float32, copy=False)
            B0_u = float(B0_u + rng.normal(0.0, sig * 0.5))
            C0_u = float(C0_u + rng.normal(0.0, sig * 0.5))

        np.clip(accB, 0.0, 1.0, out=accB)
        np.clip(accC, 0.0, 1.0, out=accC)

        # Riktningskanalen som reflexerna läser. Strålsensorn exponerade
        # `_accB` och `_ang_base`; sektorpercepten har färre och bredare
        # riktningar, och reflexen ska läsa den som faktiskt kördes.
        # Sektor k pekar (k + 0,5) sektorbredder från nosen.
        S = int(accB.size)
        if getattr(self, "_sector_ang", None) is None or self._sector_ang.size != S:
            self._sector_ang = (
                (np.arange(S, dtype=np.float32) + np.float32(0.5))
                * np.float32(2.0 * math.pi / max(S, 1))
            )
        self._acc_dir_B = accB
        self._acc_dir_C = accC
        self._acc_dir_ang = self._sector_ang

        return (clamp(B0_u, 0.0, 1.0), clamp(C0_u, 0.0, 1.0)), accB, accC

    def sense(
        self,
        world: World,
        x: float,
        y: float,
        heading: float,
        rng: np.random.Generator | None = None,
        m_eff: int = 0,
    ) -> tuple[tuple[float, float], np.ndarray, np.ndarray]:
        """
        Perception API (u-domain):
          - Returns (B0_u, C0_u)
          - Returns rays_B_u, rays_C_u
        m_eff: effektivt antal avståndssteg (0 = använd alla).
        World sampling (new API):
          - world.sample(x,y) -> (B_kg, C_kg)
          - world.sample_many(xs,ys) -> (B_kg_array, C_kg_array)
        """
        # ---- (A) Sample local physics ----
        B0_kg, C0_kg = world.sample_food_local(x, y)
        
        Pworld = getattr(world, "WP", None)
        Kb = float(getattr(Pworld, "B_K", 0.0)) if Pworld is not None else 0.0
        Kc = float(getattr(Pworld, "C_sense_K", 0.0)) if Pworld is not None else 0.0
        
        B0_u = self._sat1_u(float(B0_kg), Kb)
        C0_u = self._sat1_u(float(C0_kg), Kc)
        
        n = int(self._n)
        m_full = int(self._m)
        if n <= 0 or m_full <= 0:
            return (float(B0_u), float(C0_u)), self._accB[:0], self._accC[:0]
        
        # ---- (B) Ray geometry — alltid full räckvidd (m_full) ----
        np.add(self._ang_base, np.float32(heading), out=self._ang)
        np.cos(self._ang, out=self._dx)
        np.sin(self._ang, out=self._dy)
        
        xx = np.float32(x)
        yy = np.float32(y)
        
        np.multiply(self._dx[:, None], self._d[None, :], out=self._xs)
        self._xs += xx
        np.multiply(self._dy[:, None], self._d[None, :], out=self._ys)
        self._ys += yy
        
        self._wrap_points_inplace(self._xs, self._ys)
        
        # ---- (C) Sample flora + carcass separately ----
        self._Bp[:] = world.sample_flora_rays(self._xs, self._ys)
        world.sample_many_carcass(self._xs, self._ys, outC=self._Cp)
        
        Bkg = self._Bp
        Ckg = self._Cp

        # ---- (D) Konvertera kg→u, maskera bortom per-stråle djup, integrera ----
        self._sat_u(Bkg, Kb)
        self._sat_u(Ckg, Kc)

        # Använd m_eff som globalt tak om angivet, annars _ray_m per stråle
        if m_eff > 0 and m_eff < m_full:
            ray_depths = np.minimum(self._ray_m, m_eff)
        else:
            ray_depths = self._ray_m

        # Mask: True där avståndssteg j < stråle i's djup
        j_idx  = np.arange(m_full, dtype=np.int32)[None, :]   # (1, m)
        dmask  = j_idx < ray_depths[:, None]                   # (n, m)

        # Viktad summa per stråle med per-stråle viktsum
        w2d    = np.where(dmask, self._w[None, :], np.float32(0.0))
        wsum_r = w2d.sum(axis=1, keepdims=True).clip(min=1e-9)
        self._accB[:] = (Bkg * w2d).sum(axis=1) / wsum_r.squeeze()
        self._accC[:] = (Ckg * w2d).sum(axis=1) / wsum_r.squeeze()

        # ---- (E) Noise in u-domain
        sig = float(self.AP.noise_sigma)
        if sig > 0.0 and (rng is not None):
            rng.standard_normal(size=n, out=self._noise64)
            self._noiseB[:] = (self._noise64 * sig).astype(np.float32, copy=False)

            rng.standard_normal(size=n, out=self._noise64)
            self._noiseC[:] = (self._noise64 * sig).astype(np.float32, copy=False)

            self._accB += self._noiseB
            self._accC += self._noiseC

            B0_u = float(B0_u + rng.normal(0.0, sig * 0.5))
            C0_u = float(C0_u + rng.normal(0.0, sig * 0.5))

        # ---- (F) Clamp outputs
        np.clip(self._accB, 0.0, 1.0, out=self._accB)
        np.clip(self._accC, 0.0, 1.0, out=self._accC)
        B0_u = clamp(B0_u, 0.0, 1.0)
        C0_u = clamp(C0_u, 0.0, 1.0)

        self._acc_dir_B = self._accB
        self._acc_dir_C = self._accC
        self._acc_dir_ang = self._ang_base

        return (float(B0_u), float(C0_u)), self._accB, self._accC

    def see_agent_first_hit(
        self,
        world: World,
        x: float,
        y: float,
        heading: float,
        self_id: int,
        m_eff: int = 0,
    ) -> tuple[float, float, float, int, int, int]:
        """
        Returns (present, bearing_u, dist_u, j_hit, hit_slot, hit_agent_id).
        j_hit: avståndssteg-index för träffen (-1 om ingen träff).
        hit_slot: store-slot för träffen (-1 om ingen träff).
        hit_agent_id: biologiskt agent-ID vid träffpunkten (0 om ingen träff).
    
        Fauna upptäcks via store.spatial_index.
        """
        n = int(self._n)
        m_full = int(self._m)
        if n <= 0 or m_full <= 0:
            return 0.0, 0.0, 0.0, -1, -1, 0
    
        store = getattr(self, "store", None)
        if store is None:
            return 0.0, 0.0, 0.0, -1, -1, 0
    
        np.add(self._ang_base, np.float32(heading), out=self._ang)
        np.cos(self._ang, out=self._dx)
        np.sin(self._ang, out=self._dy)
    
        xx = np.float32(x)
        yy = np.float32(y)
    
        np.multiply(self._dx[:, None], self._d[None, :], out=self._xs)
        self._xs += xx
        np.multiply(self._dy[:, None], self._d[None, :], out=self._ys)
        self._ys += yy
    
        self._wrap_points_inplace(self._xs, self._ys)
    
        if m_eff > 0 and m_eff < m_full:
            ray_depths = np.minimum(self._ray_m, m_eff)
        else:
            ray_depths = self._ray_m
    
        for j in range(m_full):
            hit_i = -1
            hit_slot = -1
            hit_id = 0
    
            for i in range(n):
                if j >= int(ray_depths[i]):
                    continue
    
                cell = int(self.grid.cell_of_spegel(float(self._xs[i, j]), float(self._ys[i, j])))
                slots = store.fauna_slots_in_cell(cell)
                if slots.size == 0:
                    continue
    
                for slot in slots:
                    s = int(slot)
    
                    if not bool(store.alive[s]):
                        continue
                    if int(store.kind[s]) != 0:
                        continue
    
                    oid = int(store.id[s])
                    if oid == int(self_id):
                        continue
                    if oid <= 0:
                        continue
    
                    hit_i = i
                    hit_slot = s
                    hit_id = oid
                    break
    
                if hit_i >= 0:
                    break
    
            if hit_i >= 0:
                bearing_u = float(hit_i) / float(n)
                dist_u = float(self._d[j]) / max(float(self.AP.ray_len_front), 1e-9)
                return 1.0, bearing_u, dist_u, j, hit_slot, hit_id
    
        return 0.0, 0.0, 0.0, -1, -1, 0



class ActionPlan:
    """
    Planen: det beslutet lämnar till rörelsen, betet och kroppen i samma
    tick. Talen ägs av faunans tabell (`fauna_tabell.PLANENS`, 0439), och
    planen är en vy över dem i djurets rad. Varje djur har en plan
    (`Agent._plan`) hela livet; den skrivs om av varje beslut.
    """
    __slots__ = ("_a",)

    def __init__(self, a) -> None:
        self._a = a


def _planens_egenskap(k: int) -> property:
    def las(self):
        a = self._a
        return a._T.item(a._rad, k)

    def skriv(self, v):
        a = self._a
        a._T[a._rad, k] = v

    return property(las, skriv)


for _k, _namn in enumerate(_ft.PLANENS):
    setattr(ActionPlan, _namn, _planens_egenskap(_ft.KP0 + _k))
del _k, _namn


class BodyStepInput:
    """
    Kroppens indata: det rörelsen, betet och smältningen lämnar till
    kroppens steg i samma tick. Talen ägs av faunans tabell
    (`fauna_tabell.INDATA`, 0445; `Tloc`, `B0` och `C0` är planens), och
    indata är en vy över dem i djurets rad. Varje djur har en
    (`Agent._indata`); den skrivs om av varje rörelsepass.
    """
    __slots__ = ("_a",)

    def __init__(self, a) -> None:
        self._a = a


for _k, _namn in enumerate(_ft.INDATA):
    setattr(BodyStepInput, _namn, _planens_egenskap(_ft.KI0 + _k))
for _namn, _k in (("Tloc", _ft.K_P_TLOC), ("B0", _ft.K_P_B0), ("C0", _ft.K_P_C0)):
    setattr(BodyStepInput, _namn, _planens_egenskap(_k))
del _k, _namn


# -------------------------
# Agent
# -------------------------
@dataclass
class Agent:
    # Fälten i `fauna_tabell.KOLUMNER` ägs av en tabell och är egenskaper
    # här (P12 E5, 0434; egenskaperna sätts efter klassen). Raden finns från
    # första stund: ett djur utanför populationen har en egen lös rad.
    def __new__(cls, *args, **kwargs):
        o = object.__new__(cls)
        o._T = _ft.los_rad()
        # Nätets indata (0459) får sin lösa rad i `__post_init__`, när
        # bredden är känd ur genomet.
        o._X = None
        # Flockens kanter (0463).
        o._FB = _ft.los_flock()
        o._ft_agare = None
        o._rad = -1
        return o

    def __copy__(self):
        # En grund kopia får en egen rad med samma värden, så att den inte
        # skriver i originalets (`runs/takter/rorelsekoll.py`). Kroppen
        # delas, som alltid i en grund kopia, och läser originalets rad.
        ny = object.__new__(type(self))
        ny.__dict__.update(self.__dict__)
        ny._T = self._T[self._rad].reshape(1, -1).copy()
        ny._X = self._X[self._rad].reshape(1, -1).copy()
        ny._FB = _ft.los_flock(self._FB.bredd)
        ny._FB.kopiera_rad(0, self._FB, self._rad)
        ny._ft_agare = None
        ny._rad = -1
        ny._plan = ActionPlan(ny)
        ny._indata = BodyStepInput(ny)
        return ny

    """
    NEP-agent:
      - policy output -> motorik + ätande + kroppsdynamik
      - Phenotype härleds från traits och är konstant över livstid
    """

    AP: AgentParams
    genome: MLPGenome

    x: float
    y: float
    heading: float

    id: int = field(default_factory=_new_agent_id)
    store_slot: int = -1
    wrapper_lookup: object = None

    OBS_DIM: ClassVar[int] = 23   # +2: predator_bearing (cos/sin), predator_dist
    OUT_DIM: ClassVar[int] = 5
    
    body: Body = field(init=False)
    grid: Grid = field(init=False)
    sensors: RaySensors = field(init=False)

    obs_trace: np.ndarray = field(init=False)

    birth_t: float = 0.0
    # Laktationen (0218): moderns id och när ungen är avvand. `mother_id` = -1
    # betyder ingen mor — startdjur och avvanda ungar.
    mother_id: int = -1
    wean_t: float = -1.0

    def dias(self, t: float) -> bool:
        """
        Dias ungen just nu? Massan avgör, tiden är en spärr (0218).

        Modern avvänjer när ungen är stor nog att försörja sig själv,
        `WEAN_MASS_FRAC` av sin vuxenmassa. Tidstaket hindrar att ett par som
        aldrig når dit diar i evighet.
        """
        if int(self.mother_id) < 0 or float(self.wean_t) <= float(t):
            return False
        mal = float(getattr(self.pheno, "M_target", 0.0)) * LEAN_DM_FRAC
        return float(self.body.M) < WEAN_MASS_FRAC * mal
    pheno: Phenotype = field(init=False)

    last_speed: float = 0.0

    # Bansträcka och nettoförflyttning sedan födseln, det senare utan
    # torusvikning. Kvoten mellan dem är Del 1:s mätpunkt i
    # docs/arkiv/rorelsens-arkitektur.md — 0,034 innan riktningen fick tröghet, alltså
    # 33 cellbredders bana för 1,1 cellbredders förflyttning.
    path_len: float = 0.0
    disp_x: float = 0.0
    disp_y: float = 0.0

    last_B0: float = 0.0
    last_C0: float = 0.0

    WF = 0.6
    WS = 0.4

    sense_level: int = field(init=False, default=0)

    # Adaptiv sensing-cache: lagrar senaste sensing-resultat och cooldown-räknare.
    _sense_cd: int = field(init=False, default=0)        # steg kvar tills nästa skanning
    # Minne av senast sedda artfrände: [x, y, kurs, ålder i tick]. None = tomt.
    _nb_mem: object = field(init=False, default=None, repr=False, compare=False)
    # id på den artfrände djuret senast följde. Förstahandsval nästa gång den
    # syns, så att den sociala reflexen får ett stabilt mål över hela mötet.
    _follow_id: int = field(init=False, default=0)
    # (antal, kurs-x, kurs-y) per riktningssektor i kroppsram.
    _soc_sectors: object = field(init=False, default=None, repr=False, compare=False)
    # id -> affinitet. Flocken som relation; se `_acquire_neighbours`.
    _flock: object = field(init=False, default=None, repr=False, compare=False)
    # Realiserad häckningsfas: anlaget plus flockdragningen. Sätts vid födsel
    # till pheno.breed_phase och glider sedan mot flockens.
    _breed_phase_real: float = field(init=False, default=-1.0)
    # Medlemsviktad medelkurs i kroppsram, (x, y).
    _flock_align: object = field(init=False, default=None, repr=False, compare=False)
    # id -> (x, y, kurs) där kamraten senast sågs (0373). Ägare:
    # `Population._acquire_neighbours`; läsare: `_flock_minne`.
    _flock_sett: object = field(init=False, default=None, repr=False, compare=False)
    _hort: object = field(init=False, default=None, repr=False, compare=False)   # senast hörda kontaktrop (x, y), 0376
    # Natten (0391): `_vilar` är lugn eller sover, `_sover` bara sömnen.
    # Ägare: `Population._nattens_lage`; läsare: anspråken, ropet, parningen.
    _vilar: bool = field(init=False, default=False, repr=False, compare=False)
    _sover: bool = field(init=False, default=False, repr=False, compare=False)
    # Sömntrycket (0393, tvåprocessmodellen), 0–1; negativt tills det satts.
    # Ägare: `Population._nattens_lage`.
    _somn_S: float = field(init=False, default=-1.0, repr=False, compare=False)
    # Sovande djur som en väckare (flykt, kyla, svält) höll vaket den här
    # ticken (0393). Ägare: `plan_actions`; läsare: `Population._nattens_lage`.
    _vackt: bool = field(init=False, default=False, repr=False, compare=False)
    # Tarmens fyllnad, kg torrsubstans (0392, `docs/metabolismen.md` §3, form A).
    # Ägare: djuret själv — `tarm_tom` tömmer, `_perform_feeding` fyller.
    # Används bara när ticken är kortare än ett dygn.
    _tarm_F: float = field(init=False, default=0.0, repr=False, compare=False)
    # Tidsbudgetens mål (0374): None, () för att stå kvar, eller (x, y).
    # Ägare: `Population._budget_mal`; läsare: rörelsen. Tre kolumner i
    # faunans tabell sedan 0440 (`fauna_tabell.malets_egenskap`).
    _mal: object = field(init=False, default=None, repr=False, compare=False)
    # Temperatur per riktningssektor i kroppsram, satt av sensingpasset.
    _temp_sectors: object = field(init=False, default=None, repr=False, compare=False)
    # Värmens gradient ur `_temp_sectors`, `(sektorerna, gx, gy)`, och
    # flockens tyngdpunkt och kurssumma ur `_soc_sectors`,
    # `(sektorerna, cx, cy, hx, hy)`. Räknas en gång per synrunda (0412):
    # sektorerna sätts bara när djuret sensar och ändras aldrig efteråt.
    _varme_grad: object = field(init=False, default=None, repr=False, compare=False)
    _soc_summa: object = field(init=False, default=None, repr=False, compare=False)
    # Sittande vinnare i arbitreringen, för hysteresen.
    _sittande: str = field(init=False, default="", repr=False, compare=False)
    # Strömmens förskjutningsbidrag för innevarande tick, lagt av
    # `_drift_system` och konsumerat av `_integrate_motion`.
    _drift_dx: float = field(init=False, default=0.0, repr=False, compare=False)
    # Satt när djuret gått ut över den öppna regionens rand (P10 steg 6).
    utvandrad: bool = field(init=False, default=False, repr=False, compare=False)
    _drift_dy: float = field(init=False, default=0.0, repr=False, compare=False)
    # Sektorperceptet som viewern ritar, dietviktat, i kroppsram. Sektor k
    # pekar `(k + 0,5)` sektorbredder från nosen, som `_acc_dir_ang`. Plus
    # namnet på anspråket som vann. Båda är **bara visning** och har inga
    # läsare i simuleringen.
    _dir_food: object = field(init=False, default=None, repr=False, compare=False)
    _dir_vinnare: str = field(init=False, default="", repr=False, compare=False)
    # Övergångsfördelningens tre tal: steglängd, medelriktning och brusets vidd.
    # Bara visning; se `_integrate_motion`. Ett djur som inte rörde sig under
    # ticket bär förra tickets värden, vilket är rätt — det är den senaste
    # övergång som faktiskt räknades.
    # **Rollen: bärare eller inte — könet.** Dras en gång vid födseln genom ett
    # myntkast och gäller livet ut; se `Population._spawn_child` (0239).
    #
    # `None` betyder att den ännu inte dragits — vilket bara gäller innan
    # `Population` hunnit ge organismen sin `rng`.
    # Rollen är en kolumn i faunans tabell sedan 0462; förvalet var None,
    # som alla läsare tog som False.
    _bearare: bool = field(init=False, default=False, repr=False, compare=False)

    # Senast uppmätta assimilationsandel, alltså assimilerat genom ingesterat.
    # Används för att räkna om ett behov i labil massa till ett intag i
    # rå föda; se `_perform_feeding`. Förvalet gäller tills första målet ätits.
    _assim_ratio: float = field(init=False, default=0.25, repr=False, compare=False)

    _mv_step: float = field(init=False, default=0.0, repr=False, compare=False)
    _mv_dir: float = field(init=False, default=0.0, repr=False, compare=False)
    _mv_sd: float = field(init=False, default=0.0, repr=False, compare=False)
    # Riktningsprofilen från senaste arbitrering: `(bäringar, värden, styrka,
    # n_sektor)`, eller None när sektorerna saknades.
    #
    # Uttrycket `styrka · cos(Δ) − vikt · kostnad(b)` **är** en fördelning över
    # riktningar — attraktion minus kostnad, utvärderad i varje kandidat. Den
    # räknas redan varje tick i `_valj_anspravk`, och `argmax` kastade resten.
    # Här sparas den i stället, oförändrad: fältet har inga läsare i
    # simuleringen och kan inte påverka utfallet.
    #
    # De `n_sektor` första bäringarna efter anspråkets egen är sektormitterna,
    # i den ordning `_acc_dir_ang` ger dem. En eventuell bunden bäring ligger
    # sist. Ordningen är bindande för varje läsare.
    _dir_prof: object = field(init=False, default=None, repr=False, compare=False)
    # Bunden bäring: vald riktning, vilket anspråk som valde den, och kursen
    # den mättes mot. Se `baring_marginal`.
    _bunden_baring: object = field(init=False, default=None, repr=False, compare=False)
    _bunden_namn: str = field(init=False, default="", repr=False, compare=False)
    _bunden_heading: float = field(init=False, default=0.0, repr=False, compare=False)
    # Läskopia av `store.repro_cd`, satt av sensingpasset. Store äger fältet.
    _repro_cd_s: float = field(init=False, default=0.0, repr=False, compare=False)
    _cached_B0: float = field(init=False, default=0.0)
    _cached_C0: float = field(init=False, default=0.0)
    _cached_x_in: np.ndarray = field(init=False)         # cachat obs-vektor
    _last_detect_j: int = field(init=False, default=-1)  # avståndssteg för senaste träff (-1=ingen)
    _cached_agent_hit: tuple = field(init=False)         # (N, Nu, Nd, hit_slot, hit_id) från senaste see_agent_first_hit
    _cached_predator_hit: tuple = field(init=False)      # (pred_bearing, pred_dist) — närmaste hotande predator
    _mating_mode: bool = field(init=False, default=False)
    # Sätts av reflexkedjan när djuret är parningsberett och inte ser någon
    # artfrände alls. Läses av födostyrningen, som annars nollar utforskningen.
    _mate_search: bool = field(init=False, default=False)
    # Parningsanspråkets faktorer från senaste tick (0233). Rent additiv
    # diagnostik; nollställs av pop-loggen efter varje avläsning.
    last_mate_terms: dict | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.AP = replace(self.AP)

        self.body = Body(self.AP)
        _ft.knyt_kroppen(self)
        self._plan = ActionPlan(self)
        self._indata = BodyStepInput(self)
        # Nätets indata (0459): observationerna och det rekurrenta minnet
        # i en rad, nollor från början. `obs_trace`, `_h` och
        # `_cached_x_in` är vyer i den (`fauna_tabell.sinnenas_egenskaper`).
        self._X = _ft.los_x(
            self.OBS_DIM + max(0, int(getattr(self.genome, "h_dim", 0))))

        self.birth_t = float(getattr(self, "birth_t", 0.0))

        self.apply_traits()
        # Den realiserade häckningsfasen börjar i anlaget och glider sedan
        # mot flockens (0461). Förvalet −1,0 stod kvar från 264bf39, så
        # säsongsgrinden och dragningen utgick från fasen −1 (≡ 0) och
        # anlaget verkade aldrig.
        self._breed_phase_real = float(self.pheno.breed_phase)

        self.sense_level = _sense_level(float(self.pheno.sense_strength))
        _apply_sense_to_AP(self.AP, self.sense_level)

        # --- Rekurrent minnestillstånd ---
        # h bärs av agenten mellan stegen; nollställs vid födseln.
        # Nätverkets input = concat(obs, h), output = concat(y, h_raw).
        # Det är platserna efter observationerna i `_X` (0459), nollor här.

        # --- compute_cost skalas med nätverksstorlek ---
        # Agenter med bredare/djupare nätverk betalar mer metabolt per sekund.
        _n_params = int(self.genome.n_params())
        _ref_params = max(1, int(self.AP.compute_cost_ref_params))
        if _n_params > 0 and _ref_params > 0:
            self.AP.compute_cost = float(self.AP.compute_cost) * (_n_params / _ref_params)

        self._init_body_state_from_AP()

        # Sense-cache: börja med noll-vektor; triggar full skanning vid första steget.
        self._sense_cd = 0
        self._cached_B0 = 0.0
        self._cached_C0 = 0.0
        self._last_detect_j = -1
        self._cached_agent_hit = (0.0, 0.0, 0.0, -1, 0)
        self._cached_predator_hit = (0.0, 0.0)

        self._mating_mode = False

    def _init_body_state_from_AP(self) -> None:
        self.body.M = max(0.0, float(self.AP.M0)) * LEAN_DM_FRAC

        E0 = max(0.0, float(self.AP.E0))
        # Poolerna har egna tätheter sedan 0216.
        self.body.M_fast = (0.85 * E0) / E_GLYCOGEN_J_PER_KG
        self.body.M_slow = (0.15 * E0) / E_LIPID_J_PER_KG
        # En nyskapad kropp har ätit: kvävepoolen är full. Vid warm start
        # bokförs den som tillförd näring, se `_book_initial_nutrient`.
        self.body.N_pool = self.body.N_pool_cap()

        self.body.Tb = float(getattr(self.AP, "Tb_init", 37.0))
        
        self.body.D = 0.0
        self.body.Fg = float(self.body.Fg)
        self.body.alive = True

    def bind_world(self, world: World) -> None:
        self.world = world
        if getattr(self, "sensors", None) is None:
            self.sensors = RaySensors(self.AP, grid=self.grid, store=None)

    def bind_grid(self, grid: Grid) -> None:
        self.grid = grid

    def bind_store(self, store) -> None:
        self.store = store
        if getattr(self, "sensors", None) is not None:
            self.sensors.store = store

    def bind_wrapper_lookup(self, fn) -> None:
        self.wrapper_lookup = fn

    def apply_traits(self) -> None:
        self.pheno = derive_pheno(self.genome.traits)
        # Kärnornas parametrar räknas ur fenotypen (0441).
        _ft.ogiltiga_parametrar(self)
        # Kväveförrådets tak behövs innan första steget: grundare och nyfödda
        # får sitt förråd satt vid födseln, och `Body` har ingen fenotyp.
        self.body._n_pool_cap_frac = float(self.pheno.n_pool_cap_frac)
        
    def phenotype_summary(self) -> dict:
        return phenotype_summary(self.pheno)

    @staticmethod
    def _signed_angle(a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _build_obs(self, B0: float, C0: float, rays_B, rays_C,
                   pred_bearing: float = 0.0, pred_dist: float = 0.0) -> np.ndarray:
        rb = np.asarray(rays_B, dtype=np.float32)
        rc = np.asarray(rays_C, dtype=np.float32)

        n = int(rb.shape[0])
        if n <= 0:
            meanB = meanC = maxB = maxC = 0.0
            aB = aC = 0.0
        else:
            iB = int(np.argmax(rb))
            iC = int(np.argmax(rc))
            aB = 2.0 * math.pi * (iB / n)
            aC = 2.0 * math.pi * (iC / n)
            meanB = float(rb.mean())
            meanC = float(rc.mean())
            maxB = float(rb[iB])
            maxC = float(rc[iC])

        hunger = float(self.body.hunger())
        fatigue = float(self.body.Fg)
        D = float(self.body.D)

        obs = np.array(
            [float(B0), float(C0), meanB, meanC, maxB, maxC, hunger, fatigue],
            dtype=np.float32,
        )

        a = 0.06
        self.obs_trace = (1.0 - a) * self.obs_trace + a * obs

        x = np.concatenate(
            [
                obs,
                self.obs_trace,
                np.array([math.cos(aB), math.sin(aB), math.cos(aC), math.sin(aC), D,
                          float(pred_bearing), float(pred_dist)], dtype=np.float32),
            ]
        )
        return x

    def _torus_delta_to(self, other: "Agent") -> tuple[float, float, float]:
        dx, dy = self.grid.torus_delta_pos(
            float(self.x), float(self.y),
            float(other.x), float(other.y),
        )
        d2 = dx * dx + dy * dy
        return dx, dy, math.sqrt(d2) if d2 > 0.0 else 0.0
        
    def attack_value(self, target: "Agent", dist: float) -> float:
        if not target.body.alive:
            return -1e9
        d_norm = 1.0 - clamp(dist / max(float(self.AP.prey_search_radius), 1e-9), 0.0, 1.0)
        m_term = clamp(target.body.M_lean_wet() / max(self.body.M_lean_wet(), 1e-9), 0.0, 2.0)
        e_term = clamp(float(target.body.reserve_frac()), 0.0, 1.0)
        weak_term = 1.0 - clamp(float(target.body.D) / max(float(target.body.AP.D_max), 1e-9), 0.0, 1.0)
        weak_term = 1.0 - weak_term  # low D => low prey value from weakness, high D => high value
        return 0.55 * d_norm + 0.25 * m_term + 0.10 * e_term + 0.10 * weak_term

    def attack_risk(self, target: "Agent", dist: float) -> float:
        d_norm = 1.0 - clamp(dist / max(float(self.AP.prey_search_radius), 1e-9), 0.0, 1.0)
        rel_mass = clamp(target.body.M_lean_wet() / max(self.body.M_lean_wet(), 1e-9), 0.0, 3.0)
        target_pred = clamp(float(getattr(target.pheno, "predation", 0.0)), 0.0, 1.0)
        target_def = 1.0 - clamp(float(target.body.D) / max(float(target.body.AP.D_max), 1e-9), 0.0, 1.0)
        return 0.35 * rel_mass + 0.40 * target_pred + 0.20 * target_def + 0.05 * d_norm

    def attack_score(self, target: "Agent", dist: float) -> float:
        return float(self.attack_value(target, dist) - self.attack_risk(target, dist))

    def _build_inputs_from_cache(self) -> tuple[np.ndarray, float, float]:
        """
        Returnera cachad observationsvektor, men uppdatera de delar som måste
        spegla aktuell kroppsstatus även när ingen full sensing körs.
        """
        self._sense_cd -= 1
    
        hunger = float(self.body.hunger())
        fatigue = float(self.body.Fg)
        D = float(self.body.D)
    
        # obs = [B0, C0, meanB, meanC, maxB, maxC, hunger, fatigue]
        self._cached_x_in[6] = hunger
        self._cached_x_in[7] = fatigue
    
        # sista delen av obs-vektorn innehåller D på index 20
        self._cached_x_in[20] = D
    
        a = 0.06
        self.obs_trace = (1.0 - a) * self.obs_trace + a * self._cached_x_in[:8]
        self._cached_x_in[8:16] = self.obs_trace
    
        # Rekurrentt state ska alltid vara färskt
        _h_dim = int(self._h.shape[0])
        if _h_dim > 0:
            self._cached_x_in[self.OBS_DIM:] = self._h
    
        return self._cached_x_in.copy(), self._cached_B0, self._cached_C0
    
    
    def _run_full_sensing(
        self,
        world: World,
        rng: np.random.Generator,
        sectors: tuple[np.ndarray, np.ndarray] | None = None,
        neighbour: object = False,
    ) -> tuple[
        float, float, np.ndarray, np.ndarray,
        float, float, float, int, int, int,
        bool, bool, float, float
    ]:
        """
        Kör full sensing och returnerar allt som build_inputs behöver vidare.
        """
        # Sektorpercepten är enda vägen sedan 0084, och strålreserven togs
        # aldrig: 23 209 anrop till `_run_full_sensing` gav noll anrop till
        # `RaySensors.sense`, verifierat över två parameteruppsättningar innan
        # grenen togs bort. Att låta den ligga kvar dolde att `sense()` var död.
        secB, secC = sectors
        (B0, C0), rays_B, rays_C = self.sensors.sense_local(
            world, self.x, self.y, secB, secC, rng=rng,
        )
    
        thresh = float(self.AP.sense_alert_thresh)
        food_near = (
            float(B0) > thresh
            or float(C0) > thresh
            or (len(rays_B) > 0 and float(rays_B.max()) > thresh)
            or (len(rays_C) > 0 and float(rays_C.max()) > thresh)
        )
    
        # Batchad artfrändeuppslagning är enda vägen sedan 0085.
        # `see_agent_first_hit` togs aldrig i samma verifiering.
        if neighbour is None or neighbour is False:
            N_ag, Nu_ag, Nd_ag, j_agent, hit_slot, hit_id = 0.0, 0.0, 0.0, -1, -1, 0
        else:
            N_ag, Nu_ag, Nd_ag, j_agent, hit_slot, hit_id = neighbour
        agent_near = j_agent >= 0
    
        pred_bearing = float(Nu_ag) * 2.0 * math.pi if N_ag > 0.5 else 0.0
        pred_dist = float(Nd_ag) if N_ag > 0.5 else 1.0
    
        return (
            float(B0), float(C0), rays_B, rays_C,
            float(N_ag), float(Nu_ag), float(Nd_ag),
            int(j_agent), int(hit_slot), int(hit_id),
            bool(food_near), bool(agent_near),
            float(pred_bearing), float(pred_dist),
        )
    
    
    def _update_sensing_schedule(
        self,
        *,
        food_near: bool,
        agent_near: bool,
        j_agent: int,
        m_full: int,
    ) -> None:
        """
        Uppdatera adaptiv sensingfrekvens och nästa effektiva djup.
        """
        # Avståndsberoende frekvens, som ekolokalisering: långsamma ping när
        # ingenting är i närheten, tätare ju närmare grannen kommer.
        #
        # Två fasta steg — tio i vila, tre i beredskap — räcker inte för
        # alignment. Riktningsbruset verkar varje tick och ackumulerar 61
        # grader över tio tick, mot en alignmentkorrigering på två grader per
        # sensing. Kursen randomiseras helt mellan två observationer, och den
        # regeln kan därför inte verka oavsett vikt.
        #
        # Med avståndsberoende intervall betalar djuret för upplösning bara när
        # den behövs. Sensing kostar energi, så avvägningen finns redan: ett
        # djur som ständigt har grannar nära betalar mer.
        if agent_near:
            j_det = max(0, int(j_agent))
            self._last_detect_j = j_det
            # Linjär interpolation mellan alert och idle efter hur nära
            # grannen är i förhållande til synvidden.
            idle = max(1, self.AP.tick_av(self.AP.sense_idle_dygn))
            alert = max(1, self.AP.tick_av(self.AP.sense_alert_dygn))
            frac = clamp(float(j_det) / max(1.0, float(m_full)), 0.0, 1.0)
            steps = alert + (idle - alert) * frac
            self._sense_cd = max(0, int(round(steps)) - 1)
        elif food_near:
            self._last_detect_j = 0
            self._sense_cd = max(0, self.AP.tick_av(self.AP.sense_alert_dygn) - 1)
        else:
            self._last_detect_j = -1
            self._sense_cd = max(0, self.AP.tick_av(self.AP.sense_idle_dygn) - 1)

        # **Parningsläget låser på (0236).**
        #
        # Ekolokaliseringens andra halva: fladdermusen pingar glest när inget
        # är på gång och tätt när den har ett mål. Här fanns bara den första.
        # En gren i `build_inputs` skulle tvinga tät sensing i parningsläge men
        # nollade nedräkningen först *efter* cachevägen, och schemat skrev
        # sedan över den — den ändrade aldrig kadensen.
        #
        # Uppmätt pingade redo djur i 25 procent av tickarna, och en synepisod
        # varar i median tre tick: en partner som dyker upp inom synhåll hinner
        # ofta försvinna före nästa ping. Se `docs/arkiv/sensingen-mot-rorelsen.md`.
        #
        # Beräkningskostnaden är liten eftersom parningsläget är ovanligt —
        # ungefär 2 µs per agenttick i mätningen. Energikostnaden är oförändrad:
        # sinnena kostar per tick sedan 0232, oberoende av pingtakten.
        #
        # **Bara vaken (0401).** Ett djur som sover eller vilar kan inte para
        # sig (0391), och med timtick var 44–45 % av parningslägets pingar
        # deras (`runs/takter/episod.py`). Det vilande följer schemat ovan,
        # och `build_inputs` låser på igen när det är vaket.
        if self._mating_mode and not self._vilar:
            self._sense_cd = 0
            
    def build_inputs(self, world: World, rng: np.random.Generator,
                     sectors: tuple[np.ndarray, np.ndarray] | None = None,
                     neighbour: object = False):
        if not self.body.alive:
            return None, 0.0, 0.0
    
        m_full = int(self.sensors._m) if self.sensors is not None else 0
    
        # Cacheväg
        if self._sense_cd > 0:
            return self._build_inputs_from_cache()
    
        # Full sensing
    
        (
            B0, C0, rays_B, rays_C,
            N_ag, Nu_ag, Nd_ag,
            j_agent, hit_slot, hit_id,
            food_near, agent_near,
            pred_bearing, pred_dist,
        ) = self._run_full_sensing(world, rng, sectors=sectors,
                                   neighbour=neighbour)
    
        self._cached_agent_hit = (N_ag, Nu_ag, Nd_ag, hit_slot, hit_id)
        self._skriv_sektorer()
    
        x_in = self._build_obs(
            B0, C0, rays_B, rays_C,
            pred_bearing=pred_bearing,
            pred_dist=pred_dist,
        )
    
        self._update_sensing_schedule(
            food_near=food_near,
            agent_near=agent_near,
            j_agent=j_agent,
            m_full=m_full,
        )
    
        # Lägg till rekurrentt state
        _h_dim = int(self._h.shape[0])
        if _h_dim > 0:
            x_full = np.empty(self.OBS_DIM + _h_dim, dtype=np.float32)
            x_full[:self.OBS_DIM] = x_in
            x_full[self.OBS_DIM:] = self._h
            x_in = x_full
    
        # Uppdatera cache
        self._cached_B0 = float(B0)
        self._cached_C0 = float(C0)
        self._cached_x_in[:] = x_in
    
        return x_in, float(B0), float(C0)
        
    # ------------------------------
    # apply_outputs: Helpers
    # ------------------------------
    
    def _split_recurrent_output(self, y: np.ndarray) -> np.ndarray:
        _h_dim = int(self._h.shape[0])
        _out_dim = int(self.OUT_DIM)
        if _h_dim > 0:
            h_raw = y[_out_dim : _out_dim + _h_dim]
            self._h = np.tanh(h_raw).astype(np.float32)
            return y[:_out_dim]
        return y
    
    
    def _decode_action_outputs(
        self,
        y: np.ndarray,
    ) -> tuple[float, float, float, float, float]:
        turn = float(np.tanh(y[0]))
        thrust = float(1.0 / (1.0 + np.exp(-float(y[1]))))
        inh_move = float(1.0 / (1.0 + np.exp(-float(y[2]))))
        inh_eat = float(1.0 / (1.0 + np.exp(-float(y[3]))))
        explore_drive = float(1.0 / (1.0 + np.exp(-float(y[4]))))
    
        allow_move = 1.0 - inh_move
        allow_eat = 1.0 - inh_eat
        return turn, thrust, allow_move, allow_eat, explore_drive
    
    
    def _resolve_detected_agent(
        self,
        hit_slot: int,
        hit_id: int,
        N: float,
    ):
        store = getattr(self, "store", None)
        lookup = getattr(self, "wrapper_lookup", None)
    
        if N <= 0.5:
            return None
        if store is None or not callable(lookup):
            return None
        if int(hit_slot) < 0:
            return None
    
        s = int(hit_slot)
        if s < 0 or s >= int(store.n):
            return None
        if not bool(store.alive[s]):
            return None
        if int(store.kind[s]) != 0:
            return None
    
        detected_id = int(store.id[s])
        if detected_id <= 0 or detected_id == int(self.id):
            return None
        if int(hit_id) > 0 and detected_id != int(hit_id):
            return None
    
        detected = lookup(s)
        if detected is None or detected is self or (not detected.body.alive):
            return None
        return detected
    
    
    def _evaluate_local_agent_drives(
        self,
        detected,
        hunt_eff: float,
        in_mating_mode: bool,
    ) -> tuple[object, float, object, float, object]:
        best_prey = None
        best_prey_score = -1e9
        best_threat = None
        best_threat_score = -1e9
        best_mate = None
    
        if detected is None:
            return best_prey, best_prey_score, best_threat, best_threat_score, best_mate
    
        dx, dy, dist = self._torus_delta_to(detected)
    
        _hunt_diet_exp = float(getattr(self.AP, "hunt_diet_exp", 1.5))
    
        other_pred = float(getattr(detected.pheno, "predation", 0.0))
        other_diet = float(getattr(detected.pheno, "diet", 0.5))
        other_hunt_eff = other_pred * (other_diet ** _hunt_diet_exp)
    
        if other_hunt_eff >= float(self.AP.threat_predation_min):
            sc_th = detected.attack_score(self, dist)
            if sc_th > float(self.AP.hunt_score_min):
                best_threat = (detected, dx, dy, dist)
                best_threat_score = sc_th
    
        if hunt_eff >= float(self.AP.predator_trait_min):
            sc = self.attack_score(detected, dist)
            if sc > float(self.AP.hunt_score_min):
                best_prey = (detected, dx, dy, dist)
                best_prey_score = sc
    
        # **Rollerna måste vara komplementära.** En bärare kan bara para sig med
        # en icke-bärare. Att söka någon med samma roll vore att styra mot det
        # omöjliga, precis det 0177 rättade för säsongen.
        if (in_mating_mode
                and bool(getattr(detected, "_mating_mode", False))
                and bool(getattr(self, "_bearare", False))
                != bool(getattr(detected, "_bearare", False))):
            best_mate = (detected, dx, dy, dist)
    
        return best_prey, best_prey_score, best_threat, best_threat_score, best_mate
    
    
    def _samla_anspravk(
        self,
        world,
        turn_mlp: float,          # oanvänd sedan utforskningsanspråket togs
        explore_drive: float,     # bärs igenom för vinnarens explore_mult
        soc: float,
        hunt_eff: float,
        in_mating_mode: bool,
        N: float,
        Nu: float,
        Nd: float,
        best_prey,
        best_prey_score: float,
        best_threat,
        best_threat_score: float,
        best_mate,
        neighbour_heading: float | None = None,
        neighbour_memory=None,
        vilar: bool = False,
        Tloc: float | None = None,
        hunger: float | None = None,
    ) -> list:
        """
        Bygg samtliga anspråk på rörelseriktningen.

        **Den vilande** (`vilar`, 0403): bara väckarna (`NATTENS_VACKARE`:
        flykt, svält, nedkylning) kan vinna, och de andra anspråken filtreras
        bort av `plan_actions`. De räknas därför inte. Födans och värmens
        bäring räknas bara när svältens respektive nedkylningens styrka är
        positiv. Det som har sidoeffekter görs ändå: parningsgrenen
        (`_mate_search`, `last_mate_terms`) och sällskapets strykning i
        flockens minne (`_flock_minne`). Utfallet är bitlikt med att räkna
        allt och filtrera.

        Varje sensoriskt intryck med påverkan på kursen lämnar ett förslag —
        **(bäring, nivå, styrka)** — och ingen av dem skriver i `turn`. Alla
        utvärderas varje tick; `elif`-kedjan finns inte kvar. Det var den som
        gjorde att ett anspråk kunde försvinna helt bara för att ett annat
        råkade avfyra, och att det som låg efter kedjan lades ovanpå vem som än
        vann.

        Anspråket är `(namn, nivå, styrka, bäring, thrust_min, explore_mult)`.
        Vinnaren bestämmer vart; `thrust_min` och `explore_mult` är dess
        sidoeffekter och tillämpas bara om det vinner.
        """
        A: list = []
        self._mate_search = False

        # --- nivå 1: flykt ------------------------------------------------
        if (
            best_threat is not None
            and hunt_eff < float(self.AP.threat_predation_min)
            and best_threat_score > float(self.AP.flee_score_min)
        ):
            other, dx, dy, dist = best_threat
            err = self._signed_angle(math.atan2(dy, dx) - self.heading)
            st = styrning.styrka_angrepp(
                other.attack_score(self, float(self.AP.attack_range)),
                dist,
                float(self.AP.flee_score_min),
                float(self.AP.attack_score_min),
                float(self.AP.attack_range),
                float(self.AP.prey_search_radius),
            )
            # Bäringen är *bort* från hotet.
            A.append(("flykt", styrning.NIVA_FLYKT, st,
                      -clamp(err / math.pi, -1.0, 1.0), 0.95, 0.10))

        # --- födans bäring: delas av svält och födosök ---------------------
        bias_food = None
        sensors = getattr(self, "sensors", None)
        # Den vilande behöver bäringen bara om svälten har styrka (0403).
        if vilar and not float(getattr(self.body, "_svalt_andel", 0.0)) > 0.0:
            sensors = None
        if sensors is not None:
            accB = getattr(sensors, "_acc_dir_B", None)
            accC = getattr(sensors, "_acc_dir_C", None)
            ang = getattr(sensors, "_acc_dir_ang", None)
            if accB is not None and accC is not None and ang is not None and len(accB) > 0:
                sig, i_best = styrning.foda_signal(
                    accB, accC, float(getattr(self.pheno, "diet", 0.5)))
                if sig > 0.05:
                    bias_food = clamp(
                        self._signed_angle(float(ang[i_best])) / math.pi, -1.0, 1.0)

        # --- nivå 2: svält -------------------------------------------------
        #
        # Svälten har ingen egen riktning. Den pekar dit födan finns, alltså
        # samma bäring som födosöket — den är samma anspråk vid ett annat
        # angelägenhetsläge. Vinner den i stället för födosöket ändras därför
        # bara kraften, inte kursen, vilket är precis vad ett nödläge ska göra.
        if bias_food is not None:
            st = float(getattr(self.body, "_svalt_andel", 0.0))
            if st > 0.0:
                A.append(("svält", styrning.NIVA_SVALT, st, bias_food, 0.90, 0.10))

        # --- värmens bäring: delas av nedkylning och termoreglering --------
        #
        # Riktningen är en viktad vektorsumma över sektorernas avvikelse från
        # sitt eget medelvärde, alltså den lokala gradienten.
        bias_varme = None
        _stress = 0.0
        _ts = getattr(self, "_temp_sectors", None)
        # Den vilande behöver bäringen bara om nedkylningen har styrka (0403).
        if vilar and not styrning.styrka_nedkylning(
                float(self.body.Tb), float(self.AP.Tb_min)) > 0.0:
            _ts = None
        if _ts is not None and len(_ts):
            # `plan_actions` har redan slagit upp temperaturen i samma punkt
            # (0412).
            if not hasattr(world, "temperature_at"):
                _Tloc = float(np.mean(_ts))
            elif Tloc is not None:
                _Tloc = float(Tloc)
            else:
                _Tloc = float(world.temperature_at(self.x, self.y))
            _stress = styrning.kold_stress(float(self.AP.Tb_set), _Tloc)
            # Gradienten beror bara på sektorerna och räknas en gång per
            # synrunda (0412).
            _vg = self._varme_grad
            if _vg is None or _vg[0] is not _ts:
                _S = len(_ts)
                _dev = np.asarray(_ts, dtype=np.float64) - float(np.mean(_ts))
                _angT = (np.arange(_S) + 0.5) * (2.0 * math.pi / _S)
                _vg = (_ts, float(np.sum(_dev * np.cos(_angT))),
                       float(np.sum(_dev * np.sin(_angT))))
                self._varme_grad = _vg
            _gx = _vg[1]
            _gy = _vg[2]
            if abs(_gx) + abs(_gy) > 1e-9:
                bias_varme = clamp(
                    self._signed_angle(math.atan2(_gy, _gx)) / math.pi, -1.0, 1.0)

        # --- nivå 3: nedkylning --------------------------------------------
        if bias_varme is not None:
            st = styrning.styrka_nedkylning(float(self.body.Tb), float(self.AP.Tb_min))
            if st > 0.0:
                A.append(("nedkylning", styrning.NIVA_NEDKYLNING, st,
                          bias_varme, 0.60, 0.30))

        # --- nivå 4: jakt ---------------------------------------------------
        if (
            not vilar
            and best_prey is not None
            and hunt_eff >= float(self.AP.predator_trait_min)
            and best_prey_score > float(self.AP.hunt_score_min)
        ):
            prey, dx, dy, dist = best_prey
            err = self._signed_angle(math.atan2(dy, dx) - self.heading)
            st = styrning.styrka_angrepp(
                self.attack_score(prey, float(self.AP.attack_range)),
                dist,
                float(self.AP.hunt_score_min),
                float(self.AP.attack_score_min),
                float(self.AP.attack_range),
                float(self.AP.prey_search_radius),
            )
            A.append(("jakt", styrning.NIVA_JAKT, st,
                      clamp(err / math.pi, -1.0, 1.0), 0.85, 0.25))

        # --- nivå 5: parning -------------------------------------------------
        if in_mating_mode and best_mate is not None:
            mate, dx, dy, dist = best_mate
            err = self._signed_angle(math.atan2(dy, dx) - self.heading)
            mreq = max(float(self.AP.M_min),
                       float(getattr(self.pheno, "M_repro_min", 0.0)))
            # `M_repro_min` är våt levande massa.
            drift = styrning.parningsdrift(
                -float(getattr(self, "_repro_cd_s", 0.0)),
                float(self.AP.repro_motivation_tau),
                (self.body.M_lean_wet() - mreq) / max(mreq, 1e-9),
                float(self.body.reserve_frac()),
            )
            _narhet = styrning.narhet(dist, float(self.AP.attack_range),
                                      float(self.AP.mate_search_radius))
            st = drift * _narhet
            # **Parningsanspråkets faktorer var för sig (0233).** Anspråket är
            # det svagaste av åtta — median 0,032 mot flockens 0,781 — och
            # vinner 0,1 procent av tickarna i varje version sedan p219. Utan
            # uppdelningen går det inte att se om det är närheten, kapaciteten
            # eller tiden som stryper. Råa insignaler loggas; produkten ägs
            # fortfarande av `styrning.parningsdrift`, så formeln finns på ett
            # ställe.
            self.last_mate_terms = {
                "n": 1.0,
                "t_beredd": max(0.0, -float(getattr(self, "_repro_cd_s", 0.0))),
                "massoverskott": (self.body.M_lean_wet() - mreq) / max(mreq, 1e-9),
                "reservandel": float(self.body.reserve_frac()),
                "drift": float(drift),
                "narhet": float(_narhet),
                "dist": float(dist),
                "styrka": float(st),
                "ensam": 0.0,
                # Avståndshinkar (0234). Parningen verkställs bara inom
                # `PP.mating_radius = 3,0`, så fördelningen säger hur många av
                # de upptäckta partnerna som geometrin överhuvudtaget tillåter.
                "d_inom3": 1.0 if dist <= 3.0 else 0.0,
                "d_3_5": 1.0 if 3.0 < dist <= 5.0 else 0.0,
                "d_5_8": 1.0 if 5.0 < dist <= 8.0 else 0.0,
                "d_over8": 1.0 if dist > 8.0 else 0.0,
            }
            A.append(("parning", styrning.NIVA_PARNING, st,
                      clamp(err / math.pi, -1.0, 1.0), 0.95, 0.0))
        elif in_mating_mode:
            # Redo men ser ingen: räknas för sig, annars går det inte att
            # skilja "hittar ingen" från "hittar någon men driften räcker inte".
            self.last_mate_terms = {
                "n": 0.0, "t_beredd": 0.0, "massoverskott": 0.0,
                "reservandel": 0.0, "drift": 0.0, "narhet": 0.0,
                "dist": 0.0, "styrka": 0.0, "ensam": 1.0,
                "d_inom3": 0.0, "d_3_5": 0.0, "d_5_8": 0.0, "d_over8": 0.0,
            }
            # Redo att para sig och ser ingen alls. Inget anspråk på kursen —
            # men utforskningen ska upp, annars slingrar det mättade djuret på
            # fläcken och hittar aldrig någon. Se p125 och p132.
            self._mate_search = True

        # --- nivå 6: vardagen -------------------------------------------------
        # Föda, flock, termoreglering och utforskning avgörs på styrka allena.
        # Nivåer skiljer nödlägen från vardag, inte vardag från vardag.
        if vilar:
            # Vardagen väcker inte (0403). Sällskapets anspråk stryker i
            # flockens minne när det söker sitt mål där; det görs ändå.
            if (float(getattr(self, "_sallskapsbehov", None) or 0.0)
                    * (2.0 * float(soc) - 1.0) > 0.0
                    and getattr(self, "_sallskap", None) is None
                    and getattr(self, "_hort", None) is None):
                self._flock_minne()
            return A

        if bias_food is not None:
            # `sig` valde bäringen, den bär inte styrkans belopp: avstånd till
            # mat minskar inte hungern, det säger bara var maten troligen finns.
            st = clamp(float(self.body.hunger()) if hunger is None else hunger,
                       0.0, 1.0)
            if st > 0.0:
                A.append(("födosök", styrning.NIVA_VARDAG, st, bias_food, 0.0, 1.0))

        if bias_varme is not None:
            st = float(getattr(self.pheno, "cold_aversion", 0.0)) * _stress
            if st > 0.0:
                A.append(("termoreglering", styrning.NIVA_VARDAG, st,
                          bias_varme, 0.0, 1.0))

        if N > 0.5 or neighbour_memory is not None:
            f = self._flock_anspravk(soc, N, Nu, Nd, neighbour_heading,
                                     neighbour_memory)
            if f is not None:
                A.append(f)

        f = self._sallskap_anspravk(soc)
        if f is not None:
            A.append(f)

        # **Ingen utforskning som anspråk.** Den var ett anspråk utan bäring,
        # och att ge den MLP:ns `y[0]` såg ut som en lösning men var det inte:
        # med `explore_drive` medianen 0,50 mot hungerns 0,21 vann den 58
        # procent av tickarna, och det var ingen som hade valt.
        #
        # Skälet är att utforskning inte är en riktningsfråga. Flockanspråket
        # finns bara när någon syns, så flock och utforskning konkurrerar
        # aldrig om samma situation — utforskning *är* vad som händer när inget
        # anspråk finns. Och det som då ska hända är inte "gå rakt fram" utan
        # ett av tre lägen som skiljs av fart och persistens, inte av kurs:
        #
        #   vila         inget behövs — stanna, återhämta trötthet. Utdelningen
        #                finns redan: `dD_eff` är en tredjedel av all skada.
        #   genomsök     något behövs men syns inte — kort persistens, sväng
        #                ofta, täck ytan.
        #   förflytta    området är tomt — lång persistens, gå rakt.
        #
        # `pheno_dir_tau()` ur `_T_MOB` bär redan just den avvägningen. Lägena
        # hör därför till steg 4, styrkraften, tillsammans med `frac = 1 −
        # exp(−turn_gain · effort · dt)` och energikostnaden — inte hit.
        #
        # Vinner inget anspråk blir kursändringen noll, och farten avgör.

        return A

    def _hort_anspravk(self):
        """
        Kontaktropet (0376): det senast hörda ropet ger riktning och avstånd
        till den som ropade, med full vikt — kohesionen drar mot artfränder
        alls, inte bara mot kamrater. Ingen kurs; alignment kräver att man
        ser. Platsen glöms när djuret når den (inom en cell).

        Returnerar `(bäring, avstånd / synvidd, nan, 1, 1)` eller None.
        """
        h = getattr(self, "_hort", None)
        if h is None:
            return None
        dxm = h[0] - self.x
        dym = h[1] - self.y
        if self.grid.torus:
            ex, ey = float(self.grid.extent_x), float(self.grid.extent_y)
            dxm -= ex * round(dxm / ex)
            dym -= ey * round(dym / ey)
        dm = math.hypot(dxm, dym)
        if dm <= 1.0:
            self._hort = None
            return None
        rf = float(self.AP.ray_len_front)
        return (math.atan2(dym, dxm), dm / max(rf, 1e-9), float("nan"), 1.0, 1.0)

    def _sallskap_anspravk(self, soc):
        """
        Sällskapsbehovets anspråk (0382, `docs/synens-axlar.md` 11, steg b).
        Styrkan är behovet gånger `soc_bias = 2·sociability − 1`; ett asocialt
        djur har inget. Målet är, i ordning: platsen för dem djuret ser,
        viktad med affiniteten; platsen för den det senast hörde ropa;
        flockens minne av var kamraten sågs. Inget mål, inget anspråk.
        Står djuret inom en bållängd från målet har det kontakt och inget att
        begära.

        Returnerar anspråket eller None.
        """
        sb = 2.0 * float(soc) - 1.0
        beh = float(getattr(self, "_sallskapsbehov", None) or 0.0)
        st = beh * sb
        if st <= 0.0:
            return None
        mal = None
        sall = getattr(self, "_sallskap", None)
        if sall is not None:
            mal = (sall[1], sall[2])
        else:
            h = getattr(self, "_hort", None)
            if h is not None:
                mal = (h[0], h[1])
        if mal is not None:
            dxm = mal[0] - self.x
            dym = mal[1] - self.y
            if self.grid.torus:
                ex, ey = float(self.grid.extent_x), float(self.grid.extent_y)
                dxm -= ex * round(dxm / ex)
                dym -= ey * round(dym / ey)
            if math.hypot(dxm, dym) * LENGTH_UNIT_M <= float(balens_langd_m(max(1e-6, self.body.M_wet()))):
                return None
            baring = math.atan2(dym, dxm)
        else:
            m = self._flock_minne()
            if m is None:
                return None
            baring = m[0]
        bias = clamp(self._signed_angle(baring - self.heading) / math.pi, -1.0, 1.0)
        return ("sällskap", styrning.NIVA_VARDAG, min(1.0, st), bias, 0.0, 1.0)

    def _flock_minne(self):
        """
        Flockens minne (0373, `docs/synens-axlar.md` 11): när ingen artfrände
        syns söker det sällskapliga djuret sig mot platsen där den kamrat det
        har starkast affinitet till sågs senast. Ligger den platsen inom
        synvidden utan att någon syns där är minnet fel, och platsen stryks;
        då prövas nästa kamrat. Affiniteten väger dragningen och bleknar som
        förut (`flock_tau_ned_dygn`, 0379), så minnet varar lika länge som
        relationen.

        Returnerar `(bäring, avstånd / synvidd, kurs, tillit, vikt)` eller None.
        Platsen räknas inte framåt längs kamratens kurs: det är där den sågs,
        inte där den är.
        """
        sett = getattr(self, "_flock_sett", None)
        fl = getattr(self, "_flock", None)
        if not sett or not fl:
            return None
        rf = float(self.AP.ray_len_front)
        for cid in sorted(sett, key=lambda k: -fl.get(k, 0.0)):
            aff = float(fl.get(cid, 0.0))
            if aff <= 0.0:
                sett.pop(cid, None)
                continue
            mx, my, mh = sett[cid]
            dxm = mx - self.x
            dym = my - self.y
            if self.grid.torus:
                ex, ey = float(self.grid.extent_x), float(self.grid.extent_y)
                dxm -= ex * round(dxm / ex)
                dym -= ey * round(dym / ey)
            dm = math.hypot(dxm, dym)
            if dm <= rf:
                sett.pop(cid, None)
                continue
            return (math.atan2(dym, dxm), dm / max(rf, 1e-9), mh, 1.0, aff)
        return None

    def _flock_anspravk(self, soc, N, Nu, Nd, neighbour_heading, neighbour_memory):
        """
        Reynolds tre regler som **ett** anspråk.

        Separation, kohesion och alignment är samma beteende och blandas därför
        till en bäring — det är boids ursprungliga formulering. Förbudet mot
        medelvärde gäller mellan nivåer, inte inom ett beteende.

        `soc_bias = 2·sociability − 1` är tecknad, och negativ betyder
        undvikande. Under arbitrering finns ingen negativ styrka: beloppet hör
        till styrkan och tecknet vänder bäringen.
        """
        vikt = 1.0
        if N > 0.5:
            a_hit = self.heading + (2.0 * math.pi * float(Nu))
            Nd_f = float(Nd)
            head_mem = neighbour_heading
            trust = 1.0
        elif len(neighbour_memory) > 4:
            # Flockens minne (0373): tilltron till platsen är full, och
            # affiniteten väger dragningen.
            a_hit, Nd_f, head_mem, trust, vikt = neighbour_memory
        else:
            a_hit, Nd_f, head_mem, trust = neighbour_memory

        err = self._signed_angle(a_hit - self.heading)
        b_granne = clamp(err / math.pi, -1.0, 1.0) * trust
        # Separationen är en kollisionsgräns (0381, `docs/synens-axlar.md` 11,
        # steg a): närmare än en bållängd mellan mittpunkterna överlappar
        # kropparna. Före 0381 var zonen 0,35 av synvidden (`styrning.REP_ZONE`),
        # 25–42 m utan källa. Normerad mot synvidden som avståndet `Nd`.
        _rf_m = float(self.AP.ray_len_front) * LENGTH_UNIT_M
        REP = float(balens_langd_m(max(1e-6, self.body.M_wet()))) / max(_rf_m, 1e-9)
        soc_bias = 2.0 * float(soc) - 1.0
        tecken = -1.0 if soc_bias < 0.0 else 1.0
        bidrag = []

        if Nd_f < REP:
            # Separation: bort från grannen. Gäller oavsett sällskaplighet —
            # ingen vill bli trampad på.
            bidrag.append((styrning.styrka_separation(Nd_f, REP), -b_granne))
        else:
            wcoh = styrning.avstandsvikt(Nd_f, REP)
            b_koh = b_granne
            _soc = getattr(self, "_soc_sectors", None)
            if _soc is not None and soc_bias > 0.0:
                _F, _HX, _HY = _soc
                _S = len(_F)
                if _S:
                    # Summorna beror bara på sektorerna och räknas en gång
                    # per synrunda (0412).
                    _ss = self._soc_summa
                    if _ss is None or _ss[0] is not _soc:
                        _angS = (np.arange(_S) + 0.5) * (2.0 * math.pi / _S)
                        _w = np.asarray(_F, dtype=np.float64)
                        _ss = (_soc, float(np.sum(_w * np.cos(_angS))),
                               float(np.sum(_w * np.sin(_angS))),
                               float(np.sum(_HX)), float(np.sum(_HY)))
                        self._soc_summa = _ss
                    _cx = _ss[1]
                    _cy = _ss[2]
                    if abs(_cx) + abs(_cy) > 1e-9:
                        # Kohesion mot grannskapets tyngdpunkt, inte mot den
                        # närmaste: djur som svänger mot närmaste artfrände
                        # roterar runt varandra i stället för att konvergera.
                        b_koh = clamp(self._signed_angle(math.atan2(_cy, _cx))
                                      / math.pi, -1.0, 1.0)
                    _fa = getattr(self, "_flock_align", None)
                    if _fa is not None and (abs(_fa[0]) + abs(_fa[1])) > 1e-9:
                        _hx, _hy = float(_fa[0]), float(_fa[1])
                    else:
                        _hx = _ss[3]
                        _hy = _ss[4]
                    if abs(_hx) + abs(_hy) > 1e-9:
                        b_ali = clamp(self._signed_angle(math.atan2(_hy, _hx))
                                      / math.pi, -1.0, 1.0)
                        bidrag.append((abs(soc_bias) * styrning.alignment_vikt(wcoh),
                                       tecken * b_ali))
            elif head_mem is not None and soc_bias > 0.0 and head_mem == head_mem:
                errA = self._signed_angle(float(head_mem) - self.heading)
                bidrag.append((vikt * abs(soc_bias) * styrning.alignment_vikt(wcoh),
                               tecken * clamp(errA / math.pi, -1.0, 1.0)))
            bidrag.append((vikt * abs(soc_bias) * wcoh, tecken * b_koh))

        bias, st = styrning.blanda(bidrag)
        if st <= 0.0:
            return None
        return ("flock", styrning.NIVA_VARDAG, st, bias, 0.0, 1.0)

    def _valj_anspravk(self, anskrav, thrust: float, explore_drive: float):
        """
        Hårt val: en vinnare, en riktning. Hysteres på den sittande.

        Returnerar `(turn, thrust, explore_drive, namn)`.

        Två vägar sedan 0433: den här metoden och efterarbetet i
        `plan_actions` äger semantiken, och `beslut_karna.py` gör samma
        räkning för alla djur (`Population._beslut_i_karna`). Ändras den ena
        ändras den andra; `runs/takter/beslutkoll.py` jämför dem.
        """
        # Profilen gäller innevarande tick. Utan nollställningen skulle en
        # läsare se förra tickens fördelning för ett djur som inte fick något
        # anspråk alls, och det är ett tyst fel av samma slag som ett fält utan
        # ägare.
        self._dir_prof = None
        i, _p = styrning.valj(anskrav, getattr(self, "_sittande", ""))
        if i < 0:
            self._sittande = ""
            return 0.0, thrust, explore_drive, ""
        namn, _niva, _st, bias, thrust_min, expl_mult = anskrav[i]
        self._sittande = namn

        # Vinnaren bestämmer *målet*. Vägen dit väljs mot rörelsekostnaden:
        #
        #     b = argmax över kandidater av  styrka · cos(Δ) − vikt · kostnad(b)
        #
        # Kandidaterna är anspråkets egna bäring plus sektorernas mitt. Den
        # egna bäringen är alltid med, så är vägen fri vinner den av sig själv
        # och ingen precision går förlorad — ett tidigare försök lät sektorns
        # mitt bli bäringen och kvantiserade riktningen till sex värden, vilket
        # gjorde utfallet sämre än ingen mekanism alls.
        #
        # Strandföljning är ingen regel utan lösningen till uttrycket längs en
        # kustlinje: projektionen av "dit maten finns" på det som är torrt.
        ang = getattr(getattr(self, "sensors", None), "_acc_dir_ang", None)
        if ang is not None and len(ang) > 1:
            kand = [float(bias)]
            for a in ang:
                b = ((float(a) + math.pi) % (2.0 * math.pi) - math.pi) / math.pi
                kand.append(b)

            # Den bundna bäringen är en kandidat bland de övriga. Den är
            # lagrad i kroppsram från förra ticket, så den måste roteras med
            # den kursändring som skett sedan dess — annars pekar den på en
            # riktning i djuret i stället för i världen.
            bunden = getattr(self, "_bunden_baring", None)
            if bunden is not None and namn == getattr(self, "_bunden_namn", ""):
                d = float(self.heading) - float(getattr(self, "_bunden_heading", 0.0))
                bb = ((float(bunden) * math.pi - d + math.pi)
                      % (2.0 * math.pi) - math.pi) / math.pi
                kand.append(bb)
            else:
                bb = None

            kost = self._kostnad_vag(kand)
            vikt = float(self.AP.kostnad_vikt)
            basta = None
            v_bunden = None
            # Profilen samlas i samma loop som väljer. Att räkna om den efteråt
            # vore ett andra uttryck för samma sak, och det är just den sortens
            # dubblering som låtit styrningen och fysiken glida isär förut.
            prof = []
            for b, k in zip(kand, kost):
                v = float(_st) * math.cos((b - float(bias)) * math.pi) - vikt * k
                prof.append(v)
                if bb is not None and b == bb:
                    v_bunden = v
                if basta is None or v > basta[0]:
                    basta = (v, b)

            # Byt bara om alternativet är *mätbart* bättre. Likvärdiga
            # riktningar ska inte flytta djuret, för det är precis vad den
            # platta profilen producerar tolv gånger om dygnet.
            marg = float(self.AP.baring_marginal) * float(_st)
            if v_bunden is not None and basta[0] - v_bunden < marg:
                bias = bb
            else:
                bias = basta[1]

            self._bunden_baring = float(bias)
            self._bunden_namn = namn
            self._bunden_heading = float(self.heading)
            self._dir_prof = (tuple(kand), tuple(prof), float(_st), int(len(ang)))
        if thrust_min > 0.0:
            thrust = clamp(max(thrust, thrust_min), 0.0, 1.0)
        explore_drive = float(explore_drive) * float(expl_mult)
        return clamp(float(bias), -1.0, 1.0), thrust, explore_drive, namn


    def _kostnad_vag(self, baringar):
        """
        Rörelsekostnaden längs varje bäring, i [0, 1] — **integrerad**, inte
        samplad i en punkt.

        Det värsta provet över `kostnad_prov` punkter ut till
        `kostnad_rackvidd`, avståndsviktat så att nära hinder väger dubbelt mot
        avlägsna. Ett enda prov nära djuret ser strandzonens grunda vatten och
        missar havet bakom; ett medelvärde späder i stället ut faran med den
        torra delen av vägen.

        Hindret är samma uttryck som `_water_factor` läser — djup mättat mot
        kroppens eget djup, viktat med `1 − buoyancy` — så styrningen och
        fysiken kan inte glida isär. Ett djur med hög flytförmåga ser vattnet
        som billigt och simmar rakt; ett tungt landdjur följer kanten. Ingen
        artgräns behöver kodas.
        """
        n = len(baringar)
        world = getattr(self, "world", None)
        if world is None or getattr(world, "drainage", None) is None:
            return [0.0] * n
        ref = self._body_depth()
        hind = 1.0 - float(getattr(self.pheno, "buoyancy", 0.0))
        R = float(self.AP.kostnad_rackvidd)
        np_prov = max(1, int(self.AP.kostnad_prov))
        h = float(self.heading)

        # **Alla prov för alla bäringar i ett svep.**
        #
        # Uttrycket är oförändrat; det som ändrats är att provpunkterna slås upp
        # tillsammans. `grid.cell_of` anropades en gång per prov och bäring —
        # sex gånger åtta — och blev därmed modellens enskilt största post:
        # uppmätt 791 489 anrop på tjugofem tick med 482 djur, alltså
        # **sextiofem per djur och tick**, och sjutton procent av tickens tid.
        #
        # `cell_of_many` finns sedan tidigare och gör samma sak vektoriserat.
        # Fyrtioåtta anrop blir ett.
        _b = np.asarray(baringar, dtype=np.float64) * math.pi + h
        _G = world.grid
        if not _G.torus:
            # Numbakärnan (prestanda, bitlik): samma uttryck prov för prov,
            # utan numpys fasta kostnad per anrop för 48 punkter. Cosinus och
            # sinus räknas i numpy som förut.
            _xm, _zm = _G._mitt_xz
            ut = kostnad_vag_kernel(
                float(self.x), float(self.y), np.cos(_b), np.sin(_b), R, np_prov,
                float(_G.COL_SPACING), float(_G.ROW_SPACING), int(_G.width),
                int(_G.height), _G.rc_cell, int(_G.radie), int(_xm), int(_zm),
                world.water, float(world.WP.submerged_threshold), float(ref),
                float(hind))
            return ut.tolist()
        _frak = (np.arange(np_prov, dtype=np.float64) + 1.0) / np_prov
        _ca = np.cos(_b)[:, None]
        _sa = np.sin(_b)[:, None]
        _xs = float(self.x) + R * _frak[None, :] * _ca
        _ys = float(self.y) + R * _frak[None, :] * _sa
        _c = np.asarray(world.grid.cell_of_many_spegel(_xs.ravel(), _ys.ravel()))
        _d = np.asarray(world.water, dtype=np.float64)[_c].reshape(n, np_prov)

        # **Värsta provet, inte medelvärdet.** En väg som slutar i djupt vatten
        # är oframkomlig hur torr början än är, och medelvärdet späder ut faran
        # just där den räknas: står djuret på stranden är fyra av sex prov torr
        # mark, medelvärdet blir 0,2 och avdraget 0,08 mot ett födoanspråk på
        # 0,63. Djuret går i, och kostnaden hinner ikapp först när de flesta
        # proven är våta — alltså när det redan står i vattnet och försöker
        # vända.
        #
        # Närmare prov väger tyngre. Ett hinder en cellbredd bort är angeläget
        # nu; ett sex cellbredder bort hinner djuret gå runt, och med bunden
        # bäring vore det annars omöjligt att röra sig längs en kust över huvud
        # taget.
        _vat = _d > float(world.WP.submerged_threshold)
        _k = np.minimum(1.0, _d / max(ref, 1e-12)) * hind * (1.0 - 0.5 * _frak[None, :])
        _k = np.where(_vat, _k, 0.0)
        ut = np.maximum(_k.max(axis=1), 0.0)
        return [float(v) for v in ut]

    def _body_depth(self) -> float:
        """
        Kroppens eget djup i längdenheter — modellens enda djupskala.

        Ett djur står i vattnet med sin egen kropp som måttstock: vid den här
        djupleken är det täckt, under den vadar det. Skalan är härledd ur massa
        och täthet och inte vald, och den skalar rätt — ett åtta gånger tyngre
        djur behöver dubbelt så djupt vatten.

        Tre läsare delar den, och det är hela poängen med patchen: draget och
        värmeledningen i `_water_factor`, styrningens kostnadsterm i
        `_kostnad_vag`, och driftens flytkraftsgrind i
        `Population._drift_system`. Innan detta mötte samma kropp vattnet på
        två skalor som skilde tvåhundratusen gånger — en mikrometer räckte för
        att strömmen skulle svepa bort den, men två meter krävdes innan draget
        var fullt.
        """
        return max(float(self.AP.water_depth_floor),
                   body_depth(self.body.M_lean_wet(),
                              float(getattr(self.pheno, "structure", 0.25))))

    def _water_factor(self) -> float:
        """
        Hur mycket vattnet hindrar just den här kroppen, i [0, 1].

        Produkten av två ting: hur djupt cellen står under vatten, mättat mot
        kroppens eget djup, och hur långt kroppens täthet ligger från
        vattnets. Noll på torr mark och noll för en neutral kropp.

        `buoyancy` är härledd ur strukturandelen och skriven vid födsel, så
        beteendet kan aldrig glida isär från fysiologin — se
        phenotype.buoyancy_from_structure.
        """
        world = getattr(self, "world", None)
        if world is None or getattr(world, "drainage", None) is None:
            return 0.0
        d = float(world.water[world.grid.cell_of(float(self.x), float(self.y))])
        if d <= float(world.WP.submerged_threshold):
            return 0.0
        ref = self._body_depth()
        depth = d / ref
        if depth > 1.0:
            depth = 1.0
        return depth * (1.0 - float(getattr(self.pheno, "buoyancy", 0.0)))

    def _slope_along_heading(self) -> float:
        """
        Terrängens lutning i färdriktningen. Positiv uppför, negativ nedför.

        Gradienten är statisk och förberäknad av världen, så kostnaden är två
        uppslag och en skalärprodukt. Noll i en platt värld.
        """
        world = getattr(self, "world", None)
        if world is None or getattr(world, "drainage", None) is None:
            return 0.0
        c = world.grid.cell_of(float(self.x), float(self.y))
        return float(world.slope_along(c, float(self.heading)))

    def _integrate_motion(
        self,
        ctx: "StepCtx",
        turn: float,
        thrust: float,
        allow_move: float,
        explore_drive: float,
    ) -> tuple[float, float]:
        """
        Riktning och fart som tillstånd med tröghet.

        **Riktningen.** Tre saker var fel i den gamla formen. Vridhastigheten
        hade inget tak — `turn_rate · dt = 6,0` rad per tick mot ett varv på
        6,28. Styrningen var proportionell med förstärkningen 1,54 per tick,
        alltså översläng med teckenbyte varje tick. Och bruset skalade med `dt`
        i stället för `√dt`, vilket gör en slumpvandrings diffusion beroende av
        tidsstegets storlek.

        Följden var att headingen dekorrelerade på ett tick. Organismen rörde
        sig fort — uppmätt 37 cellbredder per månad — men kom ingenstans:
        rakheten över livet låg på 0,069.

        **Persistensen är tillståndsberoende, inte hög.** Att göra rörelsen rak
        vore fel svar. Kringgående sök i ett område är rätt beteende när födan
        är riklig, och den slingrande banan är det som håller organismen kvar på
        fläcken. Det som saknades var inte raka linjer utan förmågan att
        **välja** — att färdas när det finns skäl och söka lokalt när det inte
        finns. Se `explore_drive` i steg 2 nedan.

        **Farten** löses ur kraftbalansen i stället för att integreras explicit
        mot en relaxationstid som är kortare än tidssteget. Se steg 1 nedan.
        """
        dt = float(ctx.dt)

        # --- 1. fart: kvasistatisk kraftbalans --------------------------------
        # Explicit Euler mot dragkraften har förstärkningsfaktorn
        # `|1 − dt·c₁/M|`, som passerar ett vid `M = dt·c₁/2 = 2,2 kg`. Uppmätt
        # medianmassa är 1,3–1,7 kg, så schemat var divergent för merparten av
        # populationen och hölls ändligt bara av klampningen mot noll och
        # `v_max`. Farten svängde alltså mellan noll och taket i stället för att
        # följa gaspådraget, och `F_prop` och `v` var aldrig i kraftbalans —
        # vilket också är skälet till att farten inte gick att härleda ur
        # `E_loss_loco` under antagande om stationaritet.
        #
        # Relaxationstiden `M/c₁ ≈ 0,45 tick` är kortare än tidssteget, så
        # kvasistatisk form är den riktiga approximationen: terminalfarten löses
        # direkt ur `F_prop = c₁v + c₂v²`. Samma fälla och samma lösning som den
        # termiska relaxationen; se `docs/metabolismen.md`.
        fatigue = float(self.body.Fg)
        fatigue_factor = clamp(1.0 - 0.9 * fatigue, 0.05, 1.0)
        weak_move = float(self.body.move_factor())
        u = clamp(allow_move * thrust * fatigue_factor * weak_move, 0.0, 1.0)

        M_pre = max(1e-9, self.body.M_lean_wet())
        v_egen = self.body.marschfart()

        # Vattnet som medium. Draget höjs med hur illa kroppen flyter gånger
        # hur djupt vattnet är. En neutral kropp möter inget extra motstånd; en
        # tät kropp som måste hålla sig uppe möter mycket.
        #
        # Framkomlighet är därmed en relation och inte en celltyp, precis som
        # manifestet kräver: världen lagrar vattendjup, och kostnaden faller ut
        # ur djupet mot organismens egen täthet.
        w_fac = self._water_factor()
        if w_fac > 0.0:
            mult = 1.0 + float(self.AP.water_drag_gain) * w_fac

        # Lutningen i färdriktningen. Uppför kostar, nedför är billigt men inte
        # gratis — och asymmetrin mellan de två är fysiologi: koncentriskt
        # muskelarbete uppför kostar ungefär tre gånger excentriskt nedför.
        #
        # Terrängen får därmed en riktning för faunan, inte bara för vattnet.
        # Ett djur som följer en dalgång rör sig billigare än ett som korsar
        # den, utan att någon korridor kodas.
        s_along = self._slope_along_heading()
        smult_cot = 1.0
        if s_along != 0.0:
            sref = max(1e-9, float(self.AP.slope_ref))
            r = s_along / sref
            if r > 1.0:
                r = 1.0
            elif r < -1.0:
                r = -1.0
            if r > 0.0:
                smult = 1.0 + float(self.AP.climb_gain) * r
            else:
                smult = 1.0 + float(self.AP.descend_gain) * r
            if smult < 0.1:
                smult = 0.1
            smult_cot = smult

        # Motståndet — vatten och lutning — sänker farten och höjer kostnaden
        # per meter. Samma tal verkar alltså åt båda hållen, vilket är vad ett
        # motstånd gör.
        motst_fart = 1.0
        if w_fac > 0.0:
            motst_fart *= 1.0 + float(self.AP.water_drag_gain) * w_fac
        if s_along != 0.0:
            motst_fart *= max(0.1, smult_cot)
        speed = max(0.0, u * v_egen / max(1e-9, motst_fart))
        self.last_speed = float(speed)
        self._v_egen = float(v_egen)

        # Vid kraftbalans är den mekaniska effekten exakt dragkraftens
        # dissipation. Uttrycket är oförändrat men beror inte längre på
        # föregående ticks numeriska transient.
        # --- 2. riktning: omedelbar, plus persistent brus ---------------------
        #
        # **Riktningen relaxerar inte.** En tick är 0,02 månader, alltså knappt
        # femton timmar. Relaxationen `frac = 1 − exp(−turn_gain · dt)` gav
        # 0,113 per tick och en tidskonstant på 8,8 tick — fem och ett halvt
        # dygn för att vända om. Taket `w_max` band aldrig, men det var inte
        # bättre: 19,8 grader per tick är 19,8 grader per halvdygn.
        #
        # Det var ett kategorifel. Svängtröghet är ett förlopp på sekunder för
        # en organism som väger ett par kilo, och kan inte modelleras i ett
        # tidssteg som är femtiotusen gånger längre. På halvdygnsskala är kursen
        # inte ett tillstånd som strävar mot ett mål — den *är* beslutet. Ett
        # djur som under fjorton timmar bestämmer sig för att gå åt ett annat
        # håll går åt det hållet.
        #
        # Följden var mätbar och dödlig. Kostnadsfunktionen ser vatten sex
        # cellbredder fram och arbitreringen väljer bort det, men djuret hann
        # 4,6 cellbredder medan det vred sig. I viewern syntes det som djur som
        # försöker vända ute i vattnet när det redan är för sent, och `f6-256`
        # dog ut på 2 400 tick med svält som dödsorsak mitt i 800 000 plantor.
        #
        # `turn_gain`, `turn_rate_max` och `lat_accel_max` är därmed obrukade.
        # De står kvar i `AgentParams` tills det är avgjort om tidssteget ska
        # kortas — se `TODO.md` om synvidd, fart och ticklängd, som är samma
        # fråga sedd från tre håll.
        d_steer = clamp(float(allow_move) * float(turn), -1.0, 1.0) * math.pi

        # Rotationsdiffusion uttryckt som persistenstid. σ = √(2·D·dt) med
        # D = 1/τ gör diffusionen oberoende av tidssteget.
        #
        # τ interpolerar mellan kringgående sök och rak färd. `explore_drive`
        # är redan dämpad av `hunger · food_local` i födostyrningen, alltså låg
        # när organismen står på föda den vill ha och hög annars. Den är därmed
        # rätt signal för regimvalet — men den användes tvärtom: mer utforskning
        # gav mer brus och därmed *sämre* förflyttning.
        #
        # Bruset är kvar och blir viktigare, inte mindre: när riktningen är
        # omedelbar är persistensen det enda som skiljer att beta i en ruta från
        # att vandra.
        tau_local = max(1e-6, float(self.AP.dir_tau_local))
        tau_run = max(tau_local, float(self.pheno_dir_tau()))
        e = clamp(float(explore_drive), 0.0, 1.0)

        # Ett djur som följer flocken irrar inte. `tau_dir` interpolerar redan
        # mot `explore_drive` — låg utforskning ger rakare färd — och att följa
        # en granne är lika mycket "har ett mål" som att stå på föda.
        _soc = getattr(self, "_soc_sectors", None)
        if _soc is not None and float(getattr(self.pheno, "sociability", 0.0)) > 0.5:
            _F = _soc[0]
            if len(_F) and float(np.sum(_F)) > 0.0:
                e *= 1.0 - clamp(2.0 * (float(self.pheno.sociability) - 0.5), 0.0, 1.0)

        tau_dir = tau_local + (tau_run - tau_local) * e

        # Övergångsfördelningens tre tal, fångade innan kursen skrivs över.
        # **Bara visning** — de har inga läsare i simuleringen.
        #
        # Kursen *efter* styrningen men *före* brusdraget är fördelningens
        # medelriktning; bruset är dess vidd; `dt · v` dess längd. Den
        # realiserade kursen är ett drag ur den fördelningen, och det är därför
        # visaren kan avvika från molnets tyngdpunkt — den ska kunna det.
        #
        # Talen skickas råa och sätts inte ihop till en sjucellsfördelning här.
        # Att räkna om den i `viewframe` vore ett andra exemplar av
        # rörelselagen, och det är så styrningen och fysiken glider isär.
        # Viewern får ingredienserna och gör geometrin, vilket är dess arbete.
        self._mv_dir = self._signed_angle(float(self.heading) + d_steer)
        self._mv_sd = math.sqrt(2.0 * dt / tau_dir)

        d_noise = math.sqrt(2.0 * dt / tau_dir) * float(ctx.rng.normal(0.0, 1.0))

        self.heading = self._signed_angle(float(self.heading) + d_steer + d_noise)

        # --- 3. förflyttning och mätning -------------------------------------
        #
        # **Sträckan gås i delsteg (0219).** Med biomekanisk marschfart är
        # steget 11–28 cellbredder per tick, medan synen når 7 och
        # vägkostnaden 6: djuret skulle annars gå två till fyra gånger längre
        # än det kan planera, och uppmätt hamnade det i vatten 53 procent av
        # tickarna mot 12 före. Ett verkligt djur går inte blint i fjorton
        # timmar. Här vandrar det längs sin kurs i steg om högst
        # `kostnad_rackvidd / 2` och stannar där vattnet blir djupare än det
        # själv — kursen omprövas inte, men foten sätts ned med ögonen öppna.
        _langd = abs(dt * speed)
        # Tidsbudgetens mål (0374, `Population._budget_mal`): står kvar och
        # betar, eller går rakt till målcellen. Målet ligger inom synvidden,
        # och i färdfart tar vägen dit minuter av dygnet.
        _mal = getattr(self, "_mal", None)
        if _mal is not None:
            if len(_mal) == 0:
                _langd = 0.0
            else:
                _tx, _ty = float(_mal[0]) - float(self.x), float(_mal[1]) - float(self.y)
                _langd = math.hypot(_tx, _ty)
                if _langd > 0.0:
                    self.heading = math.atan2(_ty, _tx)
        _delsteg = max(1.0, float(self.AP.kostnad_rackvidd) * 0.5)
        _n_del = int(min(8.0, math.ceil(_langd / _delsteg))) if _langd > 0.0 else 0
        _gick = 0.0
        _cx, _cy = float(self.x), float(self.y)
        _ref_djup = max(1e-9, self._body_depth())
        world = getattr(self, "world", None)
        for _i in range(_n_del):
            _d = _langd / _n_del
            _nx, _ny = self.grid.wrap_pos(_cx + _d * math.cos(self.heading),
                                          _cy + _d * math.sin(self.heading))
            if world is not None:
                _c = int(self.grid.cell_of(_nx, _ny))
                # Utanför den öppna regionen går djuret ut i omlandet; det
                # blir en utvandrare (`execute_action_plan`).
                if _c >= 0 and float(np.asarray(world.water)[_c]) > _ref_djup:
                    break
            _cx, _cy = _nx, _ny
            _gick += _d
        speed = _gick / dt if dt > 0.0 else 0.0
        self.last_speed = float(speed)
        step_x = _gick * math.cos(self.heading)
        step_y = _gick * math.sin(self.heading)

        # Bansträcka och nettoförflyttning ackumuleras utan torusvikning, så att
        # kvoten mellan dem går att läsa i life-loggen. Den kvoten är Del 1:s
        # enda mätpunkt: 0,034 före den här ändringen.
        self._mv_step = abs(float(dt) * float(speed))
        self.path_len += abs(dt * speed)
        self.disp_x += step_x
        self.disp_y += step_y

        # Strömmens bidrag, lagt av `_drift_system` som inte längre flyttar
        # något självt. Positionen skrivs en gång, av det pass som äger den.
        #
        # `path_len` räknar **eget arbete** och lämnas orörd — annars blir ett
        # djur som spolats nedför en fåra "rakt gående", och `straightness` i
        # life-loggen slutar mäta det den heter. Nettoförskjutningen tar
        # däremot med driften, eftersom den mäter var djuret faktiskt hamnade.
        #
        # Ordningen i ticken ändras därmed, och det är ingen ren
        # omstrukturering: driften låg före sensing och decision, så djuret
        # uppfattade världen från sin efterdriftade position. Nu beslutar det
        # från där det står och strömmen verkar på tickens totala förflyttning.
        # Det är rätt semantik — hastigheter adderas — men det är en
        # beteendeändring och ska mätas som en.
        _ddx = float(getattr(self, "_drift_dx", 0.0))
        _ddy = float(getattr(self, "_drift_dy", 0.0))
        if _ddx or _ddy:
            self.disp_x += _ddx
            self.disp_y += _ddy
            self._drift_dx = 0.0
            self._drift_dy = 0.0

        # **Transportkostnad, inte dragdissipation.** Se `AgentParams.cot_k`.
        #
        # Kraftbalansen ovan har satt farten och är färdig. Energin räknas i
        # stället som massa gånger sträcka gånger en massberoende
        # transportkostnad, och motståndet **höjer kostnaden** i stället för att
        # sänka farten. Det ger vadandet och klättrandet rätt tecken utan
        # additiva tillägg: den gamla formen gjorde båda billigare än att gå på
        # platt torr mark, och bara vadandet hade fått en lapp.
        #
        # Sträckan är bansträckan — födosökets vandring plus den riktade färden
        # — och inte nettoförflyttningen. Samma storhet som betesytan läser.
        cot = float(self.AP.cot_k) * (M_pre ** float(self.AP.cot_mass_exp))
        # Bansträckan: födosökets vandring plus den sträcka djuret faktiskt
        # gick, alltså efter delstegen (0219).
        stracka_lu = self._bansträcka(dt) + max(0.0, _gick)
        motstand = 1.0
        if w_fac > 0.0:
            motstand *= 1.0 + float(self.AP.water_drag_gain) * w_fac
        if s_along != 0.0:
            motstand *= max(0.1, smult_cot)
        E_move = cot * M_pre * stracka_lu * LENGTH_UNIT_M * motstand

        self.x, self.y = self.grid.wrap_pos(float(self.x) + step_x + _ddx,
                                            float(self.y) + step_y + _ddy)

        return float(speed), float(E_move)

    def pheno_dir_tau(self) -> float:
        """
        Riktningens persistenstid i månader, ur `_T_MOB`.

        Locuset hade noll läsare. Avvägningen behöver ingen egen kostnad för att
        vara tvåsidig: hög persistens ger effektiv förflyttning men dålig lokal
        genomsökning — organismen lämnar en god fläck och hittar inte tillbaka —
        medan låg persistens ger tvärtom. Det är skillnaden mellan en vandrare
        och en betare, och den biter bara i en fläckvis värld, vilket floran
        efter Steg 4 faktiskt ger.
        """
        return direction_tau(
            float(getattr(self.pheno, "mobility", 0.5)),
            float(self.AP.dir_tau_min),
            float(self.AP.dir_tau_max),
        )
    
    
    def _bansträcka(self, dt: float) -> float:
        """
        Födosökets bansträcka under steget, i längdenheter (0223).

        Allometrisk: `forage_path_rate · dt · (M/M_ref)^0,25`, alltså
        dagsvandringens skalning hos växtätare. Se `AgentParams.forage_mass_exp`
        för härledningen. Enda ägaren av storheten — betesytan och
        rörelsearbetet läser båda hit.
        """
        M = max(1e-9, self.body.M_lean_wet())
        M_ref = max(1e-9, float(self.AP.forage_ref_mass_kg))
        skala = (M / M_ref) ** float(self.AP.forage_mass_exp)
        # **Skadan sänker bansträckan (0229).** Utan den här faktorn går
        # åldrandet inte vidare till betesytan och skulle bara sänka
        # förflyttningen.
        #
        # Här står `funktionell_andel()` och **inte** `move_factor()`, trots att
        # den senare är det som gatar den riktade färden. `move_factor` bär
        # också konditionen, och om bansträckan skulle bära den vore avmagring
        # räknad två gånger — den sänker redan betet genom att sänka
        # förflyttningen. Att koppla hela `move_factor` hit prövades i 0229 och
        # föll, då mot ett `weakness()` som var ett dolt storleksmått; det är
        # rättat i 0230, men frågan om konditionen *också* ska sänka
        # bansträckan är en egen mätning och inte given.
        return max(0.0, float(self.AP.forage_path_rate) * float(dt) * skala
                   * float(self.body.funktionell_andel()))

    def energibehov_kg(self) -> float:
        """
        Rå föda som energin kräver, i kilo, utan tak.

        Reservens återstående utrymme plus vad ticken kommer att förbränna,
        omräknat till rå föda med den senast uppmätta assimilationsandelen.
        Utrymmet är en stock: ett djur med tom reserv vill fylla den, och det
        är tarmen som håller tillbaka (`tarmtak_kg`).
        """
        _Ecap = float(self.body.E_cap())
        _Et = float(self.body.E_total())
        _e_lab = float(self.AP.E_labile_J_per_kg)
        _utrymme = max(0.0, (_Ecap - _Et) / _e_lab)
        _forbrukning = max(0.0, float(getattr(self.body, "_kg_ut_forra", 0.0)))
        _assim = min(1.0, max(0.02, float(getattr(self, "_assim_ratio", 0.25))))
        return (_utrymme + _forbrukning) / _assim

    def tarmtak_kg(self, dt: float) -> float:
        """
        Taket på intaget under ticken, kg torrsubstans: tarmens genomflöde
        (0260; Müller m.fl. 2013, se `phenotype.tarmens_genomflode_kg`).
        Smältbarheten är den senast uppmätta assimilationsandelen.

        **Kortare tick än ett dygn** (0392, `docs/metabolismen.md` §3, form
        A): taket är tarmens lediga utrymme `G − F`, efter tickens tömning
        (`tarm_tom`). Djuret fyller magen när det är vaket, och tarmen töms
        också under sömnen.
        """
        if float(dt) < float(DYGN) * (1.0 - 1e-9):
            G = float(tarm_torrsubstans_kg(self.body.M_wet()))
            return max(0.0, G - float(self._tarm_F))
        _assim = min(1.0, max(0.02, float(getattr(self, "_assim_ratio", 0.25))))
        return float(tarmens_genomflode_kg(self.body.M_wet(), dt / DYGN * 24.0, _assim))

    def tarm_tom(self, dt: float) -> None:
        """
        Tarmens tömning under ticken (0392): `F ← F · exp(−dt / τ')`, med
        `τ' = τ · (1 − aD/2)`, samma effektiva uppehållstid som genomflödet
        (Müller m.fl. 2013, ekv. 7). Med tarmen full hela tiden ger tömningen
        `G · (1 − exp(−dt/τ'))` per tick, alltså genomflödet `G · dt / τ'` när
        ticken är kort mot `τ'`. Bara när ticken är kortare än ett dygn.
        """
        if float(dt) >= float(DYGN) * (1.0 - 1e-9) or self._tarm_F <= 0.0:
            return
        _assim = min(1.0, max(0.02, float(getattr(self, "_assim_ratio", 0.25))))
        tau_e = float(retention_time_h(self.body.M_wet())) * (1.0 - 0.5 * _assim)
        self._tarm_F = float(self._tarm_F) * math.exp(-(float(dt) / DYGN * 24.0) / max(tau_e, 1e-9))

    def onskat_intag_kg(self, dt: float) -> float:
        """
        Rå föda djuret vill ta in under ticken, i kilo (bruten ur
        `_perform_feeding` i 0246, som också läser den för betets värde).

        Det minsta av energibehovet och tarmens genomflöde (0260). Före 0260
        var taket `eat_rate · dt` = 2,96 kg per dygn, massfritt, och aptiten
        25–35 % av kroppen per dygn (0252).
        """
        return min(self.tarmtak_kg(dt), self.energibehov_kg())

    def betets_varde_J(self, dt: float) -> float:
        """
        Vad betet under ticken är värt för djuret, i assimilerad energi (0246).

        Det önskade intaget gånger assimilationsandelen och den labila
        energitätheten: den energi djuret skulle få om fläcken räckte.
        """
        _assim = min(1.0, max(0.02, float(getattr(self, "_assim_ratio", 0.25))))
        return (self.onskat_intag_kg(dt) * _assim
                * float(self.AP.E_labile_J_per_kg))

    def anfallets_energi_J(self) -> float:
        """
        Energin ett anfall kostar, i joule: en rusning (0243).

        Rusningens effekt gånger dess längd, räknad på djurets basal; se
        `AgentParams.anfall_effektfaktor`. Bruten ur predationen i 0246, där
        striden om betet kostar samma rusning.
        """
        _AP = self.AP
        _basal = (float(self.pheno.metabolism_scale) * float(_AP.k_basal)
                  * float(self.body.M_wet()) ** 0.75)
        return (float(_AP.anfall_effektfaktor) * _basal
                * float(_AP.anfall_minuter) / MINUTER_PER_MANAD)

    def _ga_till_betet(self, px: float, py: float) -> None:
        """
        Flytta djuret till plantan det betade sist (0418). Kursen vänds längs
        steget, och sträckan räknas in i bansträckan och nettoförflyttningen
        som rörelsens. Arbetet är redan räknat: rörelsekostnaden och
        betesytan läser båda födosökets bansträcka (`_bansträcka`).
        """
        px, py = self.grid.wrap_pos(px, py)
        dx = px - float(self.x)
        dy = py - float(self.y)
        if self.grid.torus:
            ex, ey = float(self.grid.extent_x), float(self.grid.extent_y)
            dx -= ex * round(dx / ex)
            dy -= ey * round(dy / ey)
        d = math.hypot(dx, dy)
        if d <= 0.0:
            return
        self.heading = math.atan2(dy, dx)
        self.x = px
        self.y = py
        self.path_len += d
        self.disp_x += dx
        self.disp_y += dy

    def _perform_feeding(
        self,
        world: World,
        dt: float,
        allow_eat: float,
        fart: float = 0.0,
    ) -> tuple[float, float, float, float, float, float, float, float, float, float]:
        """
        Returnerar (kg_levande, kg_detritus, energi_levande_J, energi_detritus_J,
        assimilerat_levande_kg, assimilerat_detritus_kg, assimilerad_energi_levande_J,
        assimilerad_energi_detritus_J, kväve_levande_kg, kväve_detritus_kg).
        Tio tal på båda vägarna; den tidiga returen gav sex och kraschade
        uppackningen hos anroparen (0338).

        Energin bär substratets faktiska strukturandel med sig. Att bara skicka
        vidare kilon och multiplicera med en konstant hos konsumenten skulle
        kasta bort informationen om vad som faktiskt åts.

        Assimilationen avgörs här och bara här. Body.step() får den upptagna
        massan färdig och behöver inte räkna om verkningsgrader — det var den
        dubbleringen som lät kostpreferensen slå på energin men inte på massan.
        """
        beg = self._bete_begaran(dt, allow_eat, fart)
        if beg is None:
            return (0.0,) * 10
        want_kg, diet, M_kg, t_bete = beg
        got_l, got_d, e_l, e_d, betesplats = world.consume_food(
            self.x,
            self.y,
            amount=want_kg,
            diet=diet,
            reach=int(self.AP.graze_reach_cells),
            M_kg=M_kg,
            t_bete_min=t_bete,
        )
        return self._bete_efter(world, dt, fart, diet, got_l, got_d, e_l, e_d,
                                betesplats)

    def _bete_begaran(self, dt: float, allow_eat: float,
                      fart: float = 0.0) -> tuple[float, float, float, float] | None:
        """
        Betets första halva (0431, bruten ur `_perform_feeding`): vad djuret
        vill ta, `(want_kg, diet, M_kg, t_bete)`, eller None om det inte äter.
        Läser bara djurets egen kropp, så den kan räknas för alla djur före
        tuggorna (`Population._bete_alla`).
        """
        if allow_eat <= 0.20:
            return None

        # **Aptiten begränsas av hur mycket som får plats.**
        #
        # Uttrycket var `eat_rate · dt · (0,25 + 0,75 · hunger)`, alltså enbart
        # motivationsstyrt. Det tog ingen hänsyn till reservens återstående
        # utrymme, och överskottet töms som exkrement i `Body.step` — `Et > Ecap`.
        #
        # Uppmätt i p187 var det **fyrtiofem procent av allt som togs upp**:
        # 3 966 kg mot underhållets 4 296. Ett tugg vid full hunger ger 0,384 kg
        # labil massa mot ett reservtak på 0,319 — **ett enda mål kan fylla hela
        # reserven 1,2 gånger**, och resten går rakt igenom.
        #
        # Följden är inte bara spilld tid. Betestrycket på floran blir dubbelt
        # så högt som organismen har nytta av, i en värld där floran är den
        # begränsande resursen.
        #
        # Kommentaren vid tömningen sa redan vad som borde göras: *"Att i stället
        # begränsa intaget vid källan är biologiskt renare men rör födosöket, och
        # tas när kalibreringen är stabil."*
        #
        # Behovet är återstående utrymme plus vad ticken kommer att förbränna,
        # omräknat till rå föda med den senast uppmätta assimilationsandelen.
        # Taket är tarmens genomflöde (0260), inte längre `eat_rate · dt`.
        want_kg = self.onskat_intag_kg(dt)
        # Hungern styr fortfarande *om* organismen bryr sig om att äta, via
        # `allow_eat` och födoanspråkets styrka. Den behöver inte längre också
        # bestämma mängden.
        diet = float(getattr(self.pheno, "diet", 0.5))
        # **Betestiden** (0424, `docs/synens-axlar.md` 10, "Ätandet"): ticken
        # minus tiden det tog att gå tickens sträcka i färdfart. Intaget
        # under den tiden är Shipleys intagstakt vid den åtkomliga tätheten
        # där djuret står (`Population._consume_flora_from_store`).
        M_kg = max(1e-6, float(self.body.M_lean_wet()))
        t_tick = float(dt) / float(DYGN) * 1440.0
        t_fard = abs(float(fart)) * float(dt) * LENGTH_UNIT_M / float(fardfart_m_min(M_kg))
        t_bete = max(0.0, t_tick - t_fard)
        return want_kg, diet, M_kg, t_bete

    def _bete_efter(self, world: World, dt: float, fart: float, diet: float,
                    got_l: float, got_d: float, e_l: float, e_d: float,
                    betesplats) -> tuple[float, float, float, float, float,
                                         float, float, float, float, float]:
        """
        Betets andra halva (0431, bruten ur `_perform_feeding`): djuret går
        till betet, smälter det som togs och bokför tarmen. Tar emot tuggan
        som `World.consume_food` gav den.
        """
        # **Betesvandringen** (0418, `docs/synens-axlar.md`). Djuret betar av
        # plantorna närmast först och står efter tuggan vid den sista det
        # betade. Före 0418 stod det kvar där rörelsen lämnat det, i
        # målcellens mitt, medan betesytan räknade med en bansträcka som
        # positionen aldrig gick.
        #
        # **Bara det stående djuret går till betet** (0423). Ett djur som har
        # gått under ticken betar de närmaste plantorna där det hamnade och
        # står kvar där. Förut drog betet det tillbaka: närmaste plantan var
        # ofta den det stod vid, och i 69 % av fallen efter en förflyttning
        # gick det tillbaka till exakt sin startpunkt, utan kostnad.
        if betesplats is not None and not float(fart) > 0.0:
            self._ga_till_betet(float(betesplats[0]), float(betesplats[1]))

        herb_eff, scav_eff = diet_efficiency(diet)

        # Uppehållstiden i tarmen följer kroppsstorleken (steg 2).
        tau_h = retention_time_h(self.body.M_wet())
        a_l, E_l, N_l = self._digest(world, got_l, e_l, herb_eff, tau_h)
        a_d, E_d, N_d = self._digest(world, got_d, e_d, scav_eff, tau_h,
                                     fermentable=False)

        _ing = float(got_l) + float(got_d)
        if float(dt) < float(DYGN) * (1.0 - 1e-9):
            self._tarm_F = float(self._tarm_F) + _ing      # 0392
        if _ing > 1e-12:
            self._assim_ratio = min(1.0, max(0.02, (float(a_l) + float(a_d)) / _ing))

        return (float(got_l), float(got_d), float(e_l), float(e_d),
                float(a_l), float(a_d), float(E_l), float(E_d),
                float(N_l), float(N_d))

    def _digest(self, world: World, mass_kg: float, energy_J: float,
                diet_eff: float, tau_h: float,
                *, fermentable: bool = True) -> tuple[float, float, float]:
        """
        Smält en måltid. Returnerar (assimilerad massa, energi J, kväve kg).

        **Födan har en sammansättning sedan steg 2** (0217). Torrsubstansen
        delas i labilt, jäsbar fiber och lignin, och varje del behandlas för
        sig:

        - det labila smälts med tarmens verkningsgrad gånger kostpreferensen,
          och ger 17,2 MJ per kilo, alltså kemins tal och inte den gamla
          konstanten 9,3 som var våt kroppsvävnad räknad på torr föda;
        - fibern jäses av symbionter till den andel som hinner brytas ned
          under uppehållstiden i tarmen, och ger cellulosans energi minus
          jäsningens förluster;
        - ligninet passerar orört.

        Kvävet följer materialet: det labila bär `N_L` per kilo och resten
        `N_S`. Det som inte assimileras lämnar kroppen som exkrement, och dess
        strukturandel väljs så att kvävet stämmer. Går det inte — exkrementet
        kan bara bära mellan `N_S` och `N_L` per kilo — bokförs skillnaden
        direkt mot cellens fria näring.

        Kadaver jäses inte: animalisk vävnad har ingen fiber. Dess labila del
        värderas ännu med växtens tal, vilket underskattar fettet; se raden i
        TODO.md.
        """
        m = float(mass_kg)
        if m <= 1e-15:
            return 0.0, 0.0, 0.0

        e_lab = float(self.AP.E_labile_J_per_kg)
        s_in = 1.0 - (float(energy_J) / max(m * e_lab, 1e-30))
        s_in = min(1.0, max(0.0, s_in))

        dig = min(1.0, max(0.0, 0.80 * float(diet_eff)))
        m_lab = m * (1.0 - s_in)
        m_lab_assim = m_lab * dig
        E_avail = m_lab_assim * E_FOOD_LABILE_J_PER_KG
        N_assim = m_lab_assim * NUTRIENT_PER_KG_LABILE

        m_ferm = 0.0
        if fermentable:
            fib = m * fiber_fraction(s_in)
            # **Skärande tänder maler inte (0241).** Tarmens mikrober når
            # cellulosan bara i finmalda partiklar, och det är kindtänderna som
            # maler. Vapnet `predation` är tändernas skärpa: rovtänder skär som en
            # sax men kan inte mala, och ett djur med fullt vapen får därför
            # ingenting ur fibern. Det är den koppling mellan vapnet och betet som
            # finns i naturen, och den går genom tänderna, inte genom tarmen. Se
            # `docs/design-regleringen.md`, mekanism 1.
            #
            # **Förenkling.** Malningen är linjär i vapnet, `1 − predation`, och
            # tändernas form är samma locus som vapnets storlek; hos rovdjur
            # utvecklas de tillsammans.
            malning = 1.0 - min(1.0, max(0.0, float(getattr(self.pheno, "predation", 0.0))))
            m_ferm = fib * fermented_fraction(tau_h) * float(diet_eff) * malning
            E_avail += m_ferm * E_FIBER_J_PER_KG * (1.0 - FERMENTATION_LOSS)

        N_food = m * (NUTRIENT_PER_KG_LABILE * (1.0 - s_in)
                      + NUTRIENT_PER_KG_STRUCT * s_in)
        out_kg = max(0.0, m - m_lab_assim - m_ferm)
        N_ut = max(0.0, N_food - N_assim)
        if out_kg <= 1e-15:
            if N_ut > 0.0:
                self.out_nutrient_kg_pending(world, N_ut)
            return float(m_lab_assim + m_ferm), float(E_avail), float(N_assim)

        span = NUTRIENT_PER_KG_LABILE - NUTRIENT_PER_KG_STRUCT
        s_out = (NUTRIENT_PER_KG_LABILE - N_ut / out_kg) / max(1e-30, span)
        s_out = min(1.0, max(0.0, s_out))
        world.excrete_at(self.x, self.y, out_kg, s_out)
        N_i_exkrement = out_kg * (NUTRIENT_PER_KG_LABILE * (1.0 - s_out)
                                  + NUTRIENT_PER_KG_STRUCT * s_out)
        diff = N_ut - N_i_exkrement
        if abs(diff) > 1e-18:
            self.out_nutrient_kg_pending(world, diff)
        return float(m_lab_assim + m_ferm), float(E_avail), float(N_assim)

    def out_nutrient_kg_pending(self, world: World, kg_N: float) -> None:
        """
        Kväve som varken följde med exkrementet eller kroppen.

        Uppstår när exkrementets halt hamnar utanför vad `s` kan uttrycka.
        Positivt läggs i cellen som fri näring, negativt tas därifrån.
        """
        n = float(kg_N)
        if n == 0.0:
            return
        cell = int(world.grid.cell_of(float(self.x), float(self.y)))
        if n > 0.0:
            world.add_nutrient(cell, n)
        else:
            world.take_nutrient(cell, -n)

    def _activity_proxy(
        self,
        speed: float,
        allow_eat: float,
        food_bio_kg: float,
        food_carcass_kg: float,
    ) -> float:
        speed_n = clamp(speed / max(self.body.marschfart(), 1e-9), 0.0, 1.0)
        ate = 1.0 if (allow_eat > 0.20 and (food_bio_kg + food_carcass_kg) > 0.0) else 0.0
        return 0.03 + 0.45 * speed_n + 0.10 * ate

    
    def _skriv_sektorer(self) -> None:
        """
        Skriv av sensorernas riktningsfält till djurets rad (0455,
        `fauna_tabell.K_SEK_*`), så att valet läser dem som matriser.
        Anropas när synrundan är gjord. Sensorerna äger fälten; raden är
        härledd, och den som ändrar fälten på annat håll anropar den här.
        """
        T = self._T
        r = self._rad
        sn = self.sensors
        M = _ft.SEK_MAX
        for namn, k_n, k0 in (("_acc_dir_B", _ft.K_SEK_NB, _ft.K_SEK_B),
                              ("_acc_dir_C", _ft.K_SEK_NC, _ft.K_SEK_C),
                              ("_acc_dir_ang", _ft.K_SEK_NANG, _ft.K_SEK_ANG)):
            v = getattr(sn, namn, None)
            if v is None:
                T[r, k_n] = 0.0
                T[r, k0:k0 + M] = 0.0
                continue
            n = len(v)
            if n > M:
                T[r, k_n] = -1.0
                continue
            T[r, k0:k0 + n] = v
            T[r, k0 + n:k0 + M] = 0.0
            T[r, k_n] = n

    def _plan_fore_valet(self, world: World, ctx: StepCtx, turn: float,
                         explore_drive: float, Tloc=None, hunger=None):
        """
        Allt i `plan_actions` före valet: temperaturen, grannen, minnena,
        sällskapsbehovet och anspråken (`_samla_anspravk`). Returnerar
        `(anspråk, Tloc)`.

        Utbrutet ur `plan_actions` i 0433, oförändrat, så att valet kan göras
        för alla djur på en gång (`beslut_karna.valj_alla`) efter att varje
        djur har samlat sina anspråk här. `turn` och `explore_drive` är
        nätets avkodade utdata och bärs bara igenom till `_samla_anspravk`.

        `Tloc` och `hunger` är temperaturen där djuret står och
        `Body.hunger()`, när beslutspasset redan har räknat dem för alla
        djur i svep (0452). Utan dem räknas de här, referensvägen.
        """
        if Tloc is None:
            Tloc = float(world.temperature_at(self.x, self.y)) if hasattr(world, "temperature_at") else 0.0
    
        soc = float(getattr(self.pheno, "sociability", 0.0))
        pred = float(getattr(self.pheno, "predation", 0.0))
        N, Nu, Nd, hit_slot, hit_id = self._cached_agent_hit
        in_mating_mode = bool(self._mating_mode)
    
        _hunt_diet_exp = float(getattr(self.AP, "hunt_diet_exp", 1.5))
        _diet_val = float(getattr(self.pheno, "diet", 0.5))
        hunt_eff = pred * (_diet_val ** _hunt_diet_exp)
    
        detected = self._resolve_detected_agent(hit_slot, hit_id, N)
    
        (
            best_prey,
            best_prey_score,
            best_threat,
            best_threat_score,
            best_mate,
        ) = self._evaluate_local_agent_drives(
            detected,
            hunt_eff,
            in_mating_mode,
        )
    
        # Termisk gradient. `cold_aversion` hade ingen läsare alls — djuren
        # bar en ärftlig köldaversion som inte gjorde någonting, och drev
        # därför mot kylan: 68 procent dog kallare än de föddes, och
        # svältdöden hade median 2,6 grader mot världens 12,2.
        #
        # Riktningen är en viktad vektorsumma över sektorernas avvikelse från
        # sitt eget medelvärde, alltså den lokala gradienten. Styrkan skalas av
        # köldaversionen och av hur mycket djuret faktiskt fryser — ett djur i
        # trettio grader har ingen anledning att söka värme.
        # Minnet av senast sedda artfrände. Uppdateras när någon syns och
        # dödräknas annars framåt längs dess senast sedda kurs. Det överbryggar
        # både sensingintervallet och den sida där synfältet är kortast.
        mem_lim = self.AP.tick_av(getattr(self.AP, "social_memory_dygn", 0.0))
        if detected is not None:
            self._nb_mem = [float(detected.x), float(detected.y),
                            float(detected.heading), 0]
        elif self._nb_mem is not None:
            # Minnet är kolumner i djurets rad sedan 0454: listan är en
            # kopia, och den skrivs tillbaka.
            m = self._nb_mem
            m[3] += 1
            if m[3] > mem_lim:
                self._nb_mem = None
            else:
                v = float(getattr(self, "last_speed", 0.0)) * float(ctx.dt)
                m[0] += v * math.cos(m[2])
                m[1] += v * math.sin(m[2])
                self._nb_mem = m

        # Sällskapsbehovet (0382). Sällskap som homeostatiskt behov (Matthews &
        # Tye 2019, figur 1): kontakten är summan av affiniteten till dem
        # djuret såg i sin senaste synrunda (`_sallskap`, satt av
        # `Population._acquire_neighbours`) och till den det senast hörde ropa,
        # högst ett. Underskottet `1 − kontakten` är fullt för det ensamma och
        # för det som bara ser främlingar, noll bland kamrater. Behovet följer
        # underskottet med `sallskapsbehov_tau_dygn` och bär anspråket
        # `sällskap` (`_sallskap_anspravk`).
        _sall = getattr(self, "_sallskap", None)
        _kont = float(_sall[0]) if _sall is not None else 0.0
        _h = getattr(self, "_hort", None)
        if _h is not None and len(_h) > 2:
            _fl = getattr(self, "_flock", None) or {}
            _kont += float(_fl.get(int(_h[2]), 0.0))
        _und = 1.0 - min(1.0, _kont)
        _beh = getattr(self, "_sallskapsbehov", None)
        if _beh is None:
            _beh = _und
        else:
            _tau = float(self.AP.sallskapsbehov_tau_dygn) * float(DYGN)
            _beh = _und + (_beh - _und) * math.exp(-float(ctx.dt) / max(_tau, 1e-12))
        self._sallskapsbehov = _beh

        nb_mem = None
        if detected is not None:
            self._hort = None
        elif float(soc) > 0.5:
            nb_mem = self._hort_anspravk()
            if nb_mem is None:
                nb_mem = self._flock_minne()
        if detected is None and nb_mem is None and self._nb_mem is not None and mem_lim > 0:
            mx, my, mh, mage = self._nb_mem
            dxm = mx - self.x
            dym = my - self.y
            if self.grid.torus:
                ex, ey = float(self.grid.extent_x), float(self.grid.extent_y)
                dxm -= ex * round(dxm / ex)
                dym -= ey * round(dym / ey)
            dm = math.hypot(dxm, dym)
            rf = float(self.AP.ray_len_front)
            if dm <= rf:
                # Tilltron avtar linjärt med minnets ålder.
                nb_mem = (math.atan2(dym, dxm), dm / max(rf, 1e-9), mh,
                          max(0.0, 1.0 - mage / max(1.0, float(mem_lim))))

        anskrav = self._samla_anspravk(
            world=world,
            turn_mlp=turn,
            explore_drive=explore_drive,
            soc=soc,
            hunt_eff=hunt_eff,
            in_mating_mode=in_mating_mode,
            N=N,
            Nu=Nu,
            Nd=Nd,
            best_prey=best_prey,
            best_prey_score=best_prey_score,
            best_threat=best_threat,
            best_threat_score=best_threat_score,
            best_mate=best_mate,
            neighbour_heading=(float(detected.heading) if detected is not None else None),
            neighbour_memory=nb_mem,
            vilar=bool(self._vilar),
            Tloc=Tloc,
            hunger=hunger,
        )
        for _krok in ANSPRAKENS_KROKAR:
            _krok(self, world, anskrav)
        return anskrav, Tloc

    def plan_actions(
        self,
        world: World,
        ctx: StepCtx,
        y: np.ndarray,
        B0: float,
        C0: float,
        avkodat=None,
    ) -> ActionPlan:
        """
        Planeringsdel av gamla apply_outputs():
          - tolka policy-output
          - lokala reflexer/social steering
          - food steering
    
        Ingen state-exekvering här:
          - ingen rörelse
          - ingen feeding
          - ingen body.step()
    
        Returnerar ett litet beslutspaket som move_system senare verkställer.

        `avkodat` är `(turn, thrust, allow_move, allow_eat, explore_drive)` när
        beslutspasset redan har avkodat utdata och uppdaterat `_h` för alla
        djur på en gång (0411). Utan det avkodas `y` här, referensvägen.
        """
        if avkodat is None:
            y = self._split_recurrent_output(y)
            turn, thrust, allow_move, allow_eat, explore_drive = \
                self._decode_action_outputs(y)
        else:
            turn, thrust, allow_move, allow_eat, explore_drive = avkodat
    
        anskrav, Tloc = self._plan_fore_valet(world, ctx, turn, explore_drive)
        # **Natten** (0391, `docs/varldens-skala.md` 2.3, användarens beslut
        # 5 december). Det lugna eller sovande djuret fattar inga vardagliga
        # beslut: bara hot, kyla och svält väcker det. Vinner inget av dem
        # står det stilla och betar inte.
        if self._vilar:
            anskrav = [k for k in anskrav if k[0] in NATTENS_VACKARE]
        turn, thrust, explore_drive, _vinnare = self._valj_anspravk(
            anskrav, thrust, explore_drive)
        if EFTER_VALET is not None:
            EFTER_VALET(self, _vinnare)
        self._vackt = bool(self._sover and _vinnare)
        if self._vilar and not _vinnare:
            thrust = 0.0
            allow_move = 0.0
            allow_eat = 0.0
            explore_drive = 0.0

        # Utforskningens dämpning av att stå på föda man vill ha. Den rör inte
        # kursen, bara persistensen, och hör därför inte till anspråken.
        _hunger = float(self.body.hunger())
        _diet_local = float(getattr(self.pheno, "diet", 0.5))
        _food_local = clamp(float(B0) * ((1.0 - _diet_local) ** 0.7)
                            + float(C0) * (_diet_local ** 0.7), 0.0, 1.0)
        # Samma uttryck per sektor, för viewern. **Bara visning** — värdet har
        # ingen läsare i simuleringen.
        #
        # Det är den här profilen och inte arbitreringens `styrka · cos(Δ)` som
        # är en fördelning över riktningar. 1013 mätte att den senare är en
        # cosinus: spridningen låg på 1,94 av teoretiskt högsta 2,0, oberoende
        # av terräng, eftersom sex sektorer spänner hela varvet kring en bäring
        # som redan är ett `argmax`. Profilen före kollapsen bär däremot verklig
        # flerkantighet — näst bästa sektorn är 97 procent av bästa i median.
        #
        # Arrayerna kan vara en tick gamla när sensingen cachats. Det är rätt:
        # det är på dem djuret faktiskt handlade.
        _sn = getattr(self, "sensors", None)
        _aB = getattr(_sn, "_acc_dir_B", None)
        _aC = getattr(_sn, "_acc_dir_C", None)
        if _aB is not None and _aC is not None and len(_aB) == len(_aC) and len(_aB) > 1:
            self._dir_food = np.clip(
                np.asarray(_aB, dtype=np.float32) * np.float32((1.0 - _diet_local) ** 0.7)
                + np.asarray(_aC, dtype=np.float32) * np.float32(_diet_local ** 0.7),
                0.0, 1.0,
            )
        else:
            self._dir_food = None
        self._dir_vinnare = str(_vinnare)

        # Andelen sektorer som pekar mot vatten två cellbredder fram. **Bara
        # mätning.** Kustlinjen är den enda skarpa kanten i en värld där marken
        # är sluten överallt, och den är därför det enda stället där perceptet
        # *måste* vara riktat: tre sektorer mot land och tre mot hav kan inte ge
        # en jämn profil. Talet gör den kontrollen möjlig genom att skilja
        # kustdjuren från de inne i landet.
        #
        # Uppslaget går via samma `world.water` och `submerged_threshold` som
        # hydro skriver, i samma punkt som `_kostnad_vag` provar.

        explore_drive *= 1.0 - _hunger * _food_local
        if getattr(self, "_mate_search", False):
            explore_drive = max(explore_drive, 1.0 - _hunger)

        # Planen skrivs i djurets rad (0439), i `fauna_tabell.PLANENS`
        # ordning.
        self._T[self._rad, _ft.KP0:_ft.KP1] = (
            float(turn), float(thrust), float(allow_move), float(allow_eat),
            float(explore_drive), float(B0), float(C0), float(Tloc),
        )
        return self._plan
    
    def execute_action_plan(
        self,
        world: World,
        ctx: StepCtx,
        plan: ActionPlan,
    ) -> BodyStepInput:
        """
        Exekveringsdel av action plan:
          - rörelse
          - feeding
          - activity proxy
    
        Returnerar ett explicit underlag för body_system.
        """
        dt = float(ctx.dt)
        x0, y0 = float(self.x), float(self.y)
    
        speed, E_move = self._integrate_motion(
            ctx=ctx,
            turn=float(plan.turn),
            thrust=float(plan.thrust),
            allow_move=float(plan.allow_move),
            explore_drive=float(plan.explore_drive),
        )
        # **Utvandring** (P10 steg 6, varldens-skala 5.3 punkt 5). Ett djur
        # som går ut över den öppna regionens rand lämnar modellen. Det står
        # kvar på sin sista plats i regionen resten av ticken, så att allt som
        # läser dess cell läser en riktig cell, och det betar inte.
        # Populationen tar bort det efter rörelsen (`_step_utvandring`).
        if not self.grid.torus and int(self.grid.cell_of(float(self.x), float(self.y))) < 0:
            self.utvandrad = True
            self.x, self.y = x0, y0
        return self._efter_rorelsen(world, ctx, plan, speed, E_move)

    def _efter_rorelsen(
        self,
        world: World,
        ctx: StepCtx,
        plan: ActionPlan,
        speed: float,
        E_move: float,
        tugga=None,
    ) -> BodyStepInput:
        """
        Det som följer på rörelsen i `execute_action_plan`: betet, aktiviteten
        och kroppens underlag. Rörelsepassets kärna (0408) räknar rörelsen för
        alla djur först och anropar sedan den här djur för djur.

        `tugga` är tuggan som `Population._bete_alla` redan tagit (0431):
        `(diet, got_l, got_d, e_l, e_d, betesplats)`, eller `BETE_INGEN` när
        djuret inte äter. None tar tuggan här, genom `_perform_feeding`.
        """
        dt = float(ctx.dt)
        (
            food_bio_kg,
            food_carcass_kg,
            food_bio_J,
            food_carcass_J,
            assim_bio_kg,
            assim_carcass_kg,
            assim_bio_J,
            assim_carcass_J,
            assim_bio_N,
            assim_carcass_N,
        ) = (0.0,) * 10 if self.utvandrad else (
            self._perform_feeding(
                world=world,
                dt=dt,
                allow_eat=float(plan.allow_eat),
                fart=float(speed),
            ) if tugga is None else (
                (0.0,) * 10 if tugga is BETE_INGEN
                else self._bete_efter(world, dt, float(speed), *tugga)))
    
        activity = self._activity_proxy(
            speed=speed,
            allow_eat=float(plan.allow_eat),
            food_bio_kg=food_bio_kg,
            food_carcass_kg=food_carcass_kg,
        )
    
        # Indata skrivs i djurets rad (0445), i `fauna_tabell.INDATA`:s
        # ordning. `Tloc`, `B0` och `C0` står redan där, i planen.
        self._T[self._rad, _ft.KI0:_ft.KI1] = (
            float(speed), float(activity), float(food_bio_kg),
            float(food_carcass_kg), float(food_bio_J), float(food_carcass_J),
            float(assim_bio_kg), float(assim_carcass_kg), float(assim_bio_J),
            float(assim_carcass_J), float(assim_bio_N), float(assim_carcass_N),
            float(E_move),
        )
        return self._indata
        
    # --- reproduction hooks (Population uses these) ---
    
    def start_gestation(self, n: int = 1) -> bool:
        # `child_M` är kullens **totala** massa; `n` är hur den delas.
        # `child_M` är kullens våta massa; fostret bärs som torrsubstans.
        M_target = float(getattr(self.pheno, "child_M", 0.0)) * LEAN_DM_FRAC
        return bool(self.body.start_gestation(M_target, n))
    
    def pay_repro_cost(self, cost_E_J: float, *, transfer: bool = False,
                       dt: float = 1.0) -> float:
        """
        Dra energi från parent. Returnerar faktiskt betald energi (J).
        OBS: Den här är bara en transfer; pain/damage ska uppstå via
        din ordinarie energi-/stresslogik i steget.

        `transfer=True` när massan går vidare till en avkomma i stället för att
        oxideras. Reproduktionens overhead brinner; barnets startreserv gör det
        inte.

        Överföringen möter inte mobiliseringstaket — den bygger avkomma på
        samma sätt som anabolismen bygger vävnad. Avgiften brinner och möter
        det, med `dt` från steget. Före 0193 anropades båda utan `dt` och fick
        därmed ett femtio gånger generösare tak än underhållet.
        """
        want_J = max(0.0, float(cost_E_J))
        paid_J = float(self.body.take_energy(want_J, burn=not bool(transfer),
                                             dt=float(dt),
                                             strypt=not bool(transfer)))
        return paid_J
    
    def init_newborn_state(
        self,
        parent_pheno: Phenotype,
        child_M_from_parent: float | None = None,
        child_E_fast_J: float | None = None,
        child_E_slow_J: float | None = None,
    ) -> None:
        """
        Initiera nyfödd deterministiskt:
          - Massan: från parent om provisionerad, annars fallback till pheno/AP.
          - Energi: får bara komma från parent (J in), aldrig från Ecap.
          - Klipp mot Ecap.
          - Reset interna tillstånd.
        """
    
        # ---- Mass ----
        if child_M_from_parent is not None:
            child_M = float(child_M_from_parent)
        else:
            child_M = (float(getattr(parent_pheno, "child_M", float(self.AP.M0) * 0.5))
                       * LEAN_DM_FRAC)
    
        # **Ingen klämning här.** `max(M_birth_min, child_M)` skapade massa ur
        # ingenting när kullen delades tunt, och `Agent` har ingen förälder att
        # ta den ifrån. Påfyllningen mot golvet görs nu i `_try_birth`, där
        # bäraren finns och kan betala. Kvar står bara att en massa på noll inte
        # är en kropp.
        child_M = max(0.0, float(child_M))
        self.body.M = float(child_M)
    
        # ---- Energy (J -> internal units via WF/WS) ----
        Ef_J = max(0.0, float(child_E_fast_J)) if child_E_fast_J is not None else 0.0
        Es_J = max(0.0, float(child_E_slow_J)) if child_E_slow_J is not None else 0.0
    
        # Poolerna har egna tätheter sedan 0216.
        self.body.M_fast = Ef_J / E_GLYCOGEN_J_PER_KG
        self.body.M_slow = Es_J / E_LIPID_J_PER_KG
        # Ungen föds med tom kvävepool. Att ge den en full vore att skapa
        # kväve ur ingenting; det modersmjölken skulle ha gett finns inte
        # ännu (laktationen är väntetid, se revisionen L4).
        self.body.N_pool = 0.0
    
        # ---- Clip to Ecap deterministiskt ----
        # Barnet kan inte bära mer reserv än dess massa tillåter.
        Et = float(self.body.E_total())
        Ecap = float(self.body.E_cap())
        if Et > Ecap:
            # Överskottet oxideras; reserven är kvävefri (0216).
            self.body._take_reserve_energy(Et - Ecap, strypt=False)
    
        # ---- Other body fields ----
        self.body.Fg = clamp(float(getattr(parent_pheno, "child_Fg", 0.15)), 0.0, 1.0)
        self.body.Tb = float(getattr(self.AP, "Tb_init", 37.0))
    
        # ---- Reset internal accumulators/state ----
        self.body.D = 0.0
        self.body.W = 0.0
        self.body.P = 0.0
        self.body._D_prev = 0.0
    
        self.body.alive = True

        # Nollställ rekurrent minnestillstånd — nyfödd börjar utan minne
        self._h.fill(0.0)


for _k, (_namn, _slag) in enumerate(_ft.KOLUMNER):
    setattr(Agent, _namn, _ft.egenskap(_k, _slag))
for _k, (_namn, _slag) in enumerate(_ft.KROPPENS):
    setattr(Body, _namn, _ft.egenskap(_ft.KB0 + _k, _slag))
Agent._mal = _ft.malets_egenskap()
for _namn, _eg in _ft.sociala_egenskaper().items():
    setattr(Agent, _namn, _eg)
for _k, (_namn, _slag) in enumerate(_ft.SINNENAS):
    setattr(Agent, _namn, _ft.egenskap(_ft.KS0 + _k, _slag))
for _k, (_namn, _slag) in enumerate(_ft.PARNINGENS):
    setattr(Agent, _namn, _ft.egenskap(_ft.KM0 + _k, _slag))
for _k, (_namn, _slag) in enumerate(_ft.FLOCKENS):
    setattr(Agent, _namn, _ft.egenskap(_ft.KF0 + _k, _slag))
for _namn, _eg in _ft.sinnenas_egenskaper(Agent.OBS_DIM).items():
    setattr(Agent, _namn, _eg)
for _namn, _eg in _ft.flockens_egenskaper().items():
    setattr(Agent, _namn, _eg)
del _k, _namn, _slag, _eg


def _prova_forvalen() -> None:
    """
    Varje fält som flyttats till faunans tabell ska läsas med sitt gamla
    förval ur en ny rad (0442). Fält med `init=False` tilldelas inte i
    `__init__`, så ett förval som inte är radens nolla måste stå i
    `fauna_tabell.FORVAL`.
    """
    import dataclasses as _dc
    for cls, namn in ((Agent, [n for n, _ in _ft.KOLUMNER] + ["_mal"]
                       + list(_ft.sociala_egenskaper())
                       + [n for n, _ in _ft.SINNENAS]
                       + [n for n, _ in _ft.PARNINGENS]),
                      (Body, [n for n, _ in _ft.KROPPENS])):
        falt = {f.name: f for f in _dc.fields(cls)}
        o = object.__new__(cls)
        o._T = _ft.los_rad()
        o._rad = -1
        for n in namn:
            f = falt.get(n)
            if f is None or f.init or f.default is _dc.MISSING:
                continue
            v = getattr(o, n)
            if v != f.default or type(v) is not type(f.default):
                raise AssertionError(
                    f"{cls.__name__}.{n}: förvalet {f.default!r} blev {v!r} "
                    f"i en ny rad; lägg det i fauna_tabell.FORVAL")


_prova_forvalen()
