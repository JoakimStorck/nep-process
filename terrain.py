"""
Terrängen som statiskt världsfält.

**Geometrin läcker inte.** En FFT över ett `(h, w)`-rutnät vore exakt det
kvadratantagande Steg 1 grävde ut, och skulle gå sönder tyst vid nästa
geometribyte. Höjden byggs därför som **spektralsyntes över `Grid`s
kontinuerliga koordinater**: en summa av plana vågor med heltaliga vågtal över
`extent_x` och `extent_y`. Periodiciteten på torusen följer av konstruktionen i
stället för av rutnätets form, och modulen känner bara till `cell_center_x`,
`cell_center_y`, `extent_x` och `extent_y`. Latituden lästes en gång härifrån
och gör det inte längre — den var en klimatstorhet på villovägar i geometrin.

**Moderna räknas i våglängd, inte i modindex.** Första försöket band `kmax` till
heltalsindex per axel, vilket vid 64x256 gav helt olika fysiska våglängder i x
och y — sex moder i x är elva cellers våglängd, sex i y är fyrtio. Tillsammans
med en amplitudvikt som lät den längsta vågen dominera blev resultatet en slät
gradient utan relief. Bandet uttrycks nu i cellbredder, och en mod tas med om
dess våglängd faller inom det. Bandets övre gräns
avgör var bruset slutar och de placerade formerna tar vid.

Höjden är

    elevation = relief * (grundhöjd + fraktalt brus + placerade former)

Bruset har en enda spektrallutning över hela bandet. Den tidigare uppdelningen i
"kontinent" och "strävhet" var fyra parametrar för vad ett brett band med en
lutning gör lika bra: `beta` avgör både om floderna samlar sig och hur många
sänkor som finns att fylla, eftersom det är samma egenskap sedd i två skalor.

**Havet ger basnivån.** Det placeras som en bred bassäng och inte som ett
polarbälte: latituden föll ur världsmodellen när skalan fastställdes, och en
värld på någon kilometer har ingen pol. Vad som gör ett hav till ett hav är att
allt annat dräneras till det och att det självt dräneras ingenstans — en
hydrologisk definition och inte en geografisk, och därmed skalfri.

Bassängens mjuka kant gör två jobb: den är havet, och den är den regionala
lutningen mot basnivån. Den kontinentala lutning som tidigare låg här som egen
form generaliseras därmed från "mot polerna" till "mot basnivån", vilket är vad
den alltid var.

Havet är också den enda form som skalar med världen, eftersom en basnivå måste
omsluta det den är basnivå för. Övriga former är tektonik och har absoluta mått:
ett berg blir inte högre för att kartan blir större.

Havsnivån är noll per definition. Enheten är godtycklig men delas med `water`,
eftersom fri yta är `elevation + water`.

**Fältet på klotet** (`docs/geologin-och-vattnet.md` 2.1–2.2, P10). Allt ovan
gäller torusen. På den öppna regionen (`Grid(rand="oppen")`) är terrängen ett
fält på klotet, och regionen ligger i tangentplanet vid sin position (`latitud`,
`longitud`): **ett frö är en planet.** Vågvektorerna är fria i rummet i stället
för heltaliga över världens utsträckning, bandets båda ändar är i längdenheter
(`lambda_max`), amplituden normeras i ett band ur uppmätt topografi (`sd_ref`),
havsnivån är absolut och skorpan avgör kontinent och ocean, formernas positioner
är i längdenheter i tangentplanet, och fönstret ligger på cellgittret
(`fonster_rad`, `fonster_kol`). Ingen standardbassäng. Ingenting i höjden beror
på fönstret, så två överlappande fönster med samma position ger bit för bit
samma höjd. Höjden räknas också för randcellerna.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass

import numpy as np

try:
    from numba import njit as _njit, prange as _prange

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - beror på miljön
    HAVE_NUMBA = False
    _prange = range

    def _njit(*a, **k):  # type: ignore[misc]
        def deco(f):
            return f

        return deco


@dataclass
class TerrainParams:
    """
    Terrängens form. Våglängderna är i cellbredder; `relief` sätter skalan mot
    `water`, eftersom de två adderas till fri yta.
    """

    seed: int = 1

    # Brusets standardavvikelse i **cellängder**, vid referensvåglängden
    # `lambda_ref`.
    #
    # Höjd, vattendjup och vågrätt avstånd delar en enda längdenhet: cellarean
    # är 1, alltså är cellbredden 1,07 och grannavståndet detsamma. Att uttrycka
    # höjden i samma enhet gör lutningen till en verklig dimensionslös gradient
    # och varje höjdtal läsbart.
    #
    # Normeringen sker mot den *analytiska* standardavvikelsen,
    # `sqrt(Σ amp² / 2)` för en summa cosinus med slumpfaser. Den är exakt och
    # seedoberoende, så fältets spridning blir det begärda talet oavsett frö.
    #
    # **Men den normeringen gjorde amplituden oberoende av bandet**, alltså av
    # hur stora landformerna är. Modellen låg därmed på Hurstexponent noll: en
    # värld på hundra kilometer fick samma tjugo meters relief som en på en
    # kilometer. Talet nedan är därför inte längre fältets spridning utan dess
    # spridning **vid `lambda_ref`**; den faktiska följer av `hurst`.
    noise_sd: float = 0.17

    # Hurstexponenten: brusets amplitud går som `(lambda_max / lambda_ref)^H`.
    #
    # **Verkliga landskap är självaffina, inte självsimilära.** De blir flackare
    # ju större bit man tittar på, och det är skillnaden mellan H = 0,64 och
    # H = 1. Skandinaviska halvön är 1 800 km lång och 2,5 km hög, alltså 1:700
    # i medellutning, medan en enskild dalsida är 1:3. Med H = 1 — konstant
    # lutning i alla skalor — skulle halvön ha varit tiotals kilometer hög.
    #
    # Anpassning mot relief-mot-skala för verklig topografi:
    #
    #        1 km  ->    30 m          H = 0,64
    #       10 km  ->   200 m          relief(1 km) = 37 m
    #      100 km  ->   900 m
    #     1000 km  ->  2500 m
    #
    # Vad de tre lägena ger, med bandet skalat mot världen:
    #
    #     värld        lambda km    H=0 (förut)   H=0,64   H=1 (förkastat)
    #     64x128          0,52          10 m        10 m        10 m
    #     512x512         4,13          10 m        38 m        80 m
    #     1024x1024       8,25          10 m        59 m       160 m
    #     4096x4096      33,0           10 m       142 m       640 m
    #
    # Följden är att **bruset inte kan bära en höjdgradient på flera grader.**
    # Inte ens 4096² ger mer än en grad vid 6,5 °C/km. Det är riktigt:
    # femhundra meter på tio kilometer är en tektonisk struktur och inte en
    # eroderad yta, och sådana byggs som placerade former med höjd i meter.
    hurst: float = 0.64

    # Grundhöjden är borttagen som parameter. Den satte var havsnivån hamnade i
    # höjdfältet, och det gör `hav_andel` nu direkt: nivån är den kvantil som
    # ger den begärda andelen. En grundhöjd vid sidan av den vore två rattar för
    # samma sak, och den ena skulle tyst vinna.

    # Global multiplikator på hela höjdfältet. Kvar för bakåtkompatibilitet och
    # för att kunna skala en hel värld i ett grepp; 1,0 betyder att talen ovan
    # gäller som de står.
    relief: float = 1.0

    # Bandets övre ände som **andel av världens kortaste sida**, alltså hur
    # stor den största landformen är i förhållande till världen.
    #
    # Var 48 cellbredder oavsett värld. Det är 0,75 av sidan vid bredd 64 men
    # 0,09 vid 512, så en större värld blev *finkornigare* i stället för större:
    # en slätt med krusningar där varje sänka är sin egen ändstation. Uppmätt
    # gav det 10,6 till 14,0 procent sjö vid 256x256 mot 1,6 till 2,0 vid
    # 64x128, med samma parametrar i övrigt.
    #
    # Den gamla invändningen mot ett brett band — att den världsspännande vågen
    # korrelerade med latituden och därmed med klimatet — föll med latituden.
    #
    # `lambda_min` sätter finkornigheten och står kvar i celler, eftersom den är
    # upplösningens gräns och inte världens: under två celler finns ingenting
    # att upplösa oavsett hur stor världen är.
    lambda_max_frac: float = 0.75
    lambda_min: float = 3.0

    # Referensvåglängd i cellbredder för `noise_sd`. Förankrad i den värld
    # amplituden en gång kalibrerades i — 0,75 av 64 celler — så att 64x128 är
    # bitidentisk med före Hurstskalningen.
    lambda_ref: float = 48.0

    # Spektrallutningen för de **långa** vågorna: amplituden går som våglängden
    # upphöjt till beta. Den avgör om floderna samlar sig och hur många stora
    # sänkor som finns att fylla, eftersom det är samma egenskap sedd i två
    # skalor.
    beta: float = 2.2

    # Spektrallutningen för de **korta** vågorna, under `lambda_bryt`.
    #
    # **Verklig topografi har en knäck i spektret**, där tektonikens formgivning
    # slutar och erosionens tar över. Med en enda lutning måste ett tal göra två
    # jobb: hålla dräneringen samlad och ge ytan finstruktur. Vid `beta = 2,4`
    # har landskapet nästan ingen kortvågig energi — ytan *är* slät lokalt, och
    # då kan ingen kustlinje bli fransig hur havet än läggs.
    #
    # Uppmätt vid 256x256, tre frön, med havet som nivå:
    #
    #     β_kort  bryt   kusttal            sjö %            största sjö
    #      2,4     —    1,22/2,15/1,22    1,7/ 6,5/ 3,8    1039/2622/1675
    #      1,2     12   1,24/2,70/1,25    2,3/ 8,3/ 5,0     995/2553/1658
    #      1,4     24   2,01/3,12/2,52    9,9/ 9,5/ 8,6  (64x128)
    #      1,4     24   1,32/3,42/1,36    3,7/10,8/ 7,4  (256x256)
    #      0,8     24   1,78/6,27/2,24   10,4/18,8/15,2     954/2402/1580
    #
    # **Största sjön är praktiskt taget oförändrad** genom hela svepet. Det var
    # hela poängen: de stora sjöarna styrs av de långa vågorna, alltså av
    # dräneringens organisation, och den rörs inte. Det som växer är antalet
    # små sjöar — och tio procent sjöyta i ett kuperat landskap är inte ett fel
    # utan Fennoskandien.
    #
    # **Golvet är hårt.** Vid 0,6 kraschade dräneringen med en cykel: den
    # topologiska ordningen täckte 65 532 av 65 536 celler, sannolikt plana
    # partier där grannar blir exakt lika höga i float32. Under ungefär 0,8 är
    # spektret för flackt för att en dräneringsordning ska existera.
    beta_kort: float = 1.4

    # Brytvåglängden i cellbredder, alltså i **absolut mått och inte som andel
    # av världen**. Erosionens finstruktur bestäms av jordart och nederbörd,
    # inte av hur stor kartan är — samma argument som gör placerade former
    # skalfria. I en större värld hamnar knäcken därmed längre ner i bandet,
    # vilket är riktigt.
    #
    # 24 cellbredder är omkring 260 meter.
    lambda_bryt: float = 24.0

    # Antalet moder växer som kvadraten på bandets bredd i vågtal, alltså till
    # tiotusentals i en stor värld. Ett slumpmässigt urval bevarar spektrets
    # form och håller kostnaden linjär i cellantalet.
    max_modes: int = 4096

    # Havet som regional lutning plus en havsnivå.
    #
    # **Havet är inte en form utan en nivå.** Det var den insikt som saknades:
    # så länge havet var en bassäng med ett djup blev kustlinjen bassängens kant
    # och inte landskapets nivåkurva. Uppmätt vid 256x256 var bassängens lutning
    # vid kustlinjen 0,0248 mot brusets typiska 0,0135 — nästan dubbelt så
    # brant — så kusten följde formen och terrängen syntes inte i den.
    # Kustlinjen vandrade 17 celler av en våglängd på 192, alltså nio procent.
    #
    # Nu läggs i stället en **regional lutning** över världen, och havsnivån
    # sätts som den kvantil av det färdiga fältet som ger den begärda
    # havsandelen. Kustlinjen är därmed per konstruktion en nivåkurva i hela
    # höjdfältet, bruset inräknat, och får vikar, uddar och öar utan att någon
    # mekanism läggs till.
    #
    # Lutningens styrka anges som **multipel av landskapets egen typiska
    # lutning**, alltså dimensionslöst och skalfritt. Det är också den enda
    # storhet som styr avvägningen mellan en fransig kust och ett sammanhängande
    # hav. Uppmätt vid 256x256:
    #
    #     kvot 0,5   kust 2,11   hav  9,7 %   sjö 14,70 %   största sjö 6 855
    #     kvot 1,0   kust 1,91   hav 19,4 %   sjö  3,42 %                2 077
    #     kvot 1,5   kust 1,38   hav 20,0 %   sjö  2,94 %                1 676
    #     kvot 2,0   kust 1,27   hav 20,0 %   sjö  2,82 %                1 627
    #     kvot 3,0   kust 1,19   hav 20,0 %   sjö  0,18 %                   37
    #
    # Kusttalet är kustlinjens längd delad med omkretsen hos en cirkel med samma
    # havsarea. Under ungefär ett fragmenteras havet: de lägsta punkterna ligger
    # då utspridda i landskapets egna sänkor i stället för i en sammanhängande
    # bassäng, och det som skulle vara hav blir insjöar. Över två tar den
    # regionala lutningen över och kusten blir en cirkel igen.
    #
    # 1,0 är valt som den svagaste lutning som fortfarande ger ett hav.
    hav_lutning: float = 1.0

    # Andel av världen under havsnivån. Nivån läses som denna kvantil ur det
    # färdiga höjdfältet, så talet träffas exakt i varje världsform och
    # storlek — till skillnad från en radie, som gav 21 procent hav vid 64x128
    # men 12 vid 64x256 eftersom en cirkel inte når hörnen i en avlång värld.
    hav_andel: float = 0.20

    # Placerade former. `None` ger havsbassängen ovan, alltså världens basnivå
    # och ingenting annat. Sätts listan tar den över helt, och `hav_lutning`
    # läses inte längre: det finns då bara ett ställe som beskriver strukturen.
    # Havsnivån sätts däremot alltid ur `hav_andel`, eftersom den är en nivå och
    # inte en form.
    #
    # Se `_shapes` för formtyperna.
    former: list | None = None

    # --- Fältet på klotet, bara på den öppna regionen (P10 3c) ----------------
    #
    # Världen är en planet (`docs/varldens-skala.md` 5.4): fältet är definierat
    # på klotet, och regionen ligger i tangentplanet vid sin position. Där
    # läses `beta`, `beta_kort`, `lambda_bryt`, `lambda_min` och `max_modes`
    # som på torusen; `hurst`, `noise_sd` och `lambda_ref` läses inte, eftersom
    # amplituden normeras i ett band (`sd_ref`) i stället för ur Hurstkurvan.
    #
    # Bandets övre ände i längdenheter: landskapets största landform. Den får
    # vara mycket längre än regionen; de långa vågorna syns då i fönstret som en
    # lutning. Verklig topografi skalar utan brott till minst 50–100 km (0328)
    # och enligt Gagnon m.fl. 2006 till planetens skala. Högst en halv
    # omkrets. Måste anges (> 0) på den öppna regionen.
    lambda_max: float = 0.0

    # Regionens position på klotet i grader: tangentpunkten, alltså fältets
    # origo (0, 0). Sätts ur scenariots `varld.latitud` och `varld.longitud`
    # och anges inte i terrängen.
    latitud: float = 0.0
    longitud: float = 0.0

    # Amplitudens normering: fältets standardavvikelse i våglängderna mellan
    # `sd_lam_lo` och `sd_lam_hi`, i längdenheter. Uppmätt (0328, sextio
    # slumpvisa landrutor ur Copernicus): 4,4 m i median mellan 200 m och 1 km,
    # 0,9–25 m mellan tionde och nittionde percentilen. Bandet ligger där
    # höjdmodellen är säkrast; spektrumets form ger resten. Måste anges (> 0)
    # på den öppna regionen.
    sd_ref: float = 0.0
    sd_lam_lo: float = 20.0
    sd_lam_hi: float = 100.0

    # Skorpan (P10 3c, geologin 2.2): ett långvågigt fält på klotet som avgör
    # kontinent och ocean. Fältets fördelning över klotets yta avbildas
    # kvantil för kvantil på jordens hypsografiska kurva (`HYPSOMETRI_FIL`), så
    # att varje planet får jordens höjdfördelning: andelen land, sockeln,
    # sluttningen och djuphavet. Formen, alltså var kontinenterna ligger, ges av
    # fröet. Bandet i längdenheter, högst en halv omkrets. Konstanterna är valda,
    # inte uppmätta: kontinenter av jordens storlek (tusentals km) med de
    # största vågorna dominerande. De prövas med atlasverktyget.
    skorpa_lam_min: float = 300_000.0      # 3 000 km
    skorpa_lam_max: float = 2_000_000.0    # 20 000 km, en halv omkrets
    skorpa_beta: float = 2.0
    skorpa_moder: int = 512
    # Punkter på klotet (Fibonaccigitter) för skorpfältets ytfördelning.
    skorpa_prov: int = 200_000

    # Fönstrets läge i tangentplanet: regionens cell (0, 0) är tangentplanets
    # cell (`fonster_rad`, `fonster_kol`) räknat från tangentpunkten. Raden måste
    # vara jämn, annars stämmer inte radförskjutningen, och två fönster samplar
    # då olika punkter. Scenariot sätter det så att positionen är regionens
    # mitt; omlandet flyttar det.
    fonster_rad: int = 0
    fonster_kol: int = 0

    # Omlandets bredd i celler runt regionen (P10 3b, `drainage.omland`). Noll
    # betyder inget omland: randcellen är mynning på sin egen höjd, och randen
    # dränerar bassänger som i landskapet är slutna. Måste vara jämn, av samma
    # skäl som `fonster_rad`. Bör vara minst de största slutna bassängernas
    # storlek, alltså av storleksordningen `lambda_max`.
    omland: int = 0


@_njit(cache=True, fastmath=True, parallel=True)
def _synth(x, y, kx, ky, amp, phase, inv_Lx, inv_Ly, out):
    n = x.shape[0]
    m = kx.shape[0]
    two_pi = 2.0 * math.pi
    for i in _prange(n):
        s = 0.0
        xi = x[i] * inv_Lx
        yi = y[i] * inv_Ly
        for j in range(m):
            s += amp[j] * math.cos(two_pi * (kx[j] * xi + ky[j] * yi) + phase[j])
        out[i] = s


# Klotets radie i längdenheter (10 m): jordens medelradie, 6 371 km
# (`docs/varldens-skala.md` 5.4; klimatformeln är anpassad till jorden).
KLOTETS_RADIE = 637_100.0


@_njit(cache=True, fastmath=False, parallel=True)
def _synth_klot(px, py, pz, kx, ky, kz, amp, phase, out):
    """
    Fältet på klotet i punkterna `(px, py, pz)`, längdenheter från klotets
    medelpunkt. Vågvektorerna är i radianer per längdenhet. Utan fastmath:
    summan över moderna tas i samma ordning för varje punkt, så samma punkt
    ger samma bitar i varje fönster.
    """
    n = px.shape[0]
    m = kx.shape[0]
    for i in _prange(n):
        s = 0.0
        xi = px[i]
        yi = py[i]
        zi = pz[i]
        for j in range(m):
            s += amp[j] * math.cos(kx[j] * xi + ky[j] * yi + kz[j] * zi + phase[j])
        out[i] = s


def band_max(tp: TerrainParams, grid) -> float:
    """
    Bandets övre ände i cellbredder, ur världens kortaste sida.

    Att uttrycka den som en andel i stället för ett celltal är skillnaden
    mellan en större värld och en finkornigare: 48 celler är 0,75 av sidan vid
    bredd 64 men 0,09 vid 512.
    """
    kort = min(int(grid.width), int(grid.height))
    return max(float(tp.lambda_min), float(tp.lambda_max_frac) * float(kort))


def amp_scale(tp: TerrainParams, lam_max: float) -> float:
    """
    Höjdskalans faktor vid ett band, ur Hurstexponenten.

    Den gäller **hela basnivån** — bruset, grundhöjden och havsdjupet — och
    inte de placerade formerna. Skälet står i `docs/geologin-och-vattnet.md`:
    bruset är erosion och skalar fraktalt, medan en placerad form är tektonik
    med en storlek i meter. Ett berg blir inte högre för att kartan blir
    större.

    Grundhöjden och havsdjupet hör till basnivån och inte till tektoniken. Att
    skala bruset men inte dem gav ett hav som dränktes i brus: uppmätt vid
    512x512 föll den sammanhängande havsmassan till 10,8 procent av begärda 20,
    medan sjöandelen steg till 21,3 och största sjön till 21 486 celler —
    kustlinjen fragmenterades och bassängen upphörde att vara en basnivå.

    Vid referensbandet är faktorn exakt ett, så den värld amplituden
    kalibrerades i är oförändrad.
    """
    lam_ref = max(1e-9, float(tp.lambda_ref))
    return (max(1e-9, lam_max) / lam_ref) ** float(tp.hurst)


def _modes(tp: TerrainParams, Lx: float, Ly: float, lam_max: float, rng):
    """
    Halva vågtalsplanet — den andra halvan är komplexkonjugatet och skulle bara
    dubbla amplituden. En mod tas med om dess fysiska våglängd faller i bandet.
    """
    lam_min = max(1e-6, float(tp.lambda_min))
    lam_max = max(lam_min, float(lam_max))
    amax = int(Lx / lam_min) + 1
    bmax = int(Ly / lam_min) + 1

    kxs: list[float] = []
    kys: list[float] = []
    amps: list[float] = []
    for a in range(0, amax + 1):
        for b in range(-bmax, bmax + 1):
            if a == 0 and b <= 0:
                continue
            k = math.hypot(a / Lx, b / Ly)
            if k <= 0.0:
                continue
            lam = 1.0 / k
            if lam < lam_min or lam > lam_max:
                continue
            kxs.append(float(a))
            kys.append(float(b))
            # Knäckt potenslag, kontinuerlig i brytpunkten: brant för de långa
            # vågorna som organiserar dräneringen, flack för de korta som ger
            # ytan och kustlinjen sin finstruktur.
            lb = max(1e-9, float(tp.lambda_bryt))
            if lam >= lb:
                amps.append(lam ** float(tp.beta))
            else:
                amps.append((lb ** float(tp.beta)) * (lam / lb) ** float(tp.beta_kort))

    kx = np.asarray(kxs, dtype=np.float64)
    ky = np.asarray(kys, dtype=np.float64)
    amp = np.asarray(amps, dtype=np.float64)
    if kx.size == 0:
        raise ValueError(
            f"terrängbandet [{lam_min:g}, {lam_max:g}] innehåller inga moder i "
            f"en värld med utsträckning {Lx:.1f} x {Ly:.1f}"
        )

    cap = int(tp.max_modes)
    if cap > 0 and kx.size > cap:
        # Likformigt urval: modtätheten växer redan som k², så urvalet bevarar
        # spektrets form. Amplituderna skalas så att variansen består.
        pick = rng.choice(kx.size, size=cap, replace=False)
        scale = math.sqrt(kx.size / cap)
        kx, ky, amp = kx[pick], ky[pick], amp[pick] * scale

    phase = rng.uniform(0.0, 2.0 * math.pi, size=amp.shape[0])
    return kx, ky, amp, phase


def _modes_klot(tp: TerrainParams, rng):
    """
    Moderna för fältet på klotet: våglängden log-likformig i bandet,
    riktningen likformig i rummet och fasen likformig. Ingenting beror på
    fönstret eller på positionen.

    Varje mod har vikten `a(λ) · k`, som i planet. Det ger rätt spektrum även
    sett på klotets yta: en mod med vågtalet k syns i tangentplanet med
    vågtalet k·sin θ, där θ är vinkeln mot normalen. Fördelningen av sin θ
    beror inte på k, så en potenslag förblir samma potenslag (effekten per
    logaritmiskt vågtal ∝ k^(2 − 2·beta), alltså P(k) ∝ k^(−2·beta) i två
    dimensioner). Nära bandets ändar smetas spektrumet något mot längre
    våglängder.

    Returnerar också varje mods våglängd, för normeringen.
    """
    lam_min = float(tp.lambda_min)
    lam_max = float(tp.lambda_max)
    m = int(tp.max_modes)
    if m <= 0:
        raise ValueError("max_modes måste vara positivt på klotet")
    u = rng.uniform(0.0, 1.0, size=m)
    mu = rng.uniform(-1.0, 1.0, size=m)            # cos θ, likformig i rummet
    az = rng.uniform(0.0, 2.0 * math.pi, size=m)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=m)

    k = np.exp(-math.log(lam_max) + u * math.log(lam_max / lam_min))   # cykler per längdenhet
    lam = 1.0 / k
    lb = max(1e-9, float(tp.lambda_bryt))
    a = np.where(lam >= lb,
                 lam ** float(tp.beta),
                 (lb ** float(tp.beta)) * (lam / lb) ** float(tp.beta_kort))
    amp = a * k
    st = np.sqrt(1.0 - mu * mu)
    w = 2.0 * math.pi * k
    kx = w * st * np.cos(az)
    ky = w * st * np.sin(az)
    kz = w * mu
    return kx, ky, kz, amp, phase, lam


def plan_xy(grid, tp: TerrainParams) -> tuple[np.ndarray, np.ndarray]:
    """
    Tangentplanets koordinater för regionens celler och därefter randcellernas,
    i längdenheter: x österut, y söderut (radindexets riktning). De räknas ur
    cellens heltaliga rad och kolumn i fältet och inte ur `cell_center_x`, som
    är float32: samma cell ska ge samma punkt i varje fönster, bit för bit.
    """
    rows = np.concatenate((np.asarray(grid.cell_row, dtype=np.int64),
                           np.asarray(grid.ring_row, dtype=np.int64)))
    cols = np.concatenate((np.asarray(grid.cell_col, dtype=np.int64),
                           np.asarray(grid.ring_col, dtype=np.int64)))
    rf = rows + int(tp.fonster_rad)
    cf = cols + int(tp.fonster_kol)
    odd = (rf & 1).astype(np.float64)
    x = (cf.astype(np.float64) + 0.5 + 0.5 * odd) * float(grid.COL_SPACING)
    y = (rf.astype(np.float64) + 0.5) * float(grid.ROW_SPACING)
    return x, y


def klot_punkter(x: np.ndarray, y: np.ndarray, tp: TerrainParams):
    """
    Tangentplanets punkter (x österut, y söderut, längdenheter) på klotet,
    genom centralprojektion från tangentpunkten (`latitud`, `longitud`).
    Höjden räknas mot havsnivån, så projektionen påverkar inte avrinningen;
    avståndens förvrängning är av storleksordningen (d/R)², 10⁻⁴ på 100 km.
    """
    R = KLOTETS_RADIE
    fi = math.radians(float(tp.latitud))
    la = math.radians(float(tp.longitud))
    upp = (math.cos(fi) * math.cos(la), math.cos(fi) * math.sin(la), math.sin(fi))
    ost = (-math.sin(la), math.cos(la), 0.0)
    nord = (-math.sin(fi) * math.cos(la), -math.sin(fi) * math.sin(la), math.cos(fi))
    X = R * upp[0] + x * ost[0] - y * nord[0]
    Y = R * upp[1] + x * ost[1] - y * nord[1]
    Z = R * upp[2] + x * ost[2] - y * nord[2]
    f = R / np.sqrt(X * X + Y * Y + Z * Z)
    return X * f, Y * f, Z * f


def hojd_klot(x: np.ndarray, y: np.ndarray, tp: TerrainParams) -> np.ndarray:
    """
    Det fraktala fältet i tangentplanets punkter, float64, i längdenheter, utan
    medelhöjd, former och `relief`. Normerat så att standardavvikelsen i
    bandet `sd_lam_lo`–`sd_lam_hi` är `sd_ref`.
    """
    if float(tp.lambda_max) <= 0.0:
        raise ValueError("terrängen på klotet kräver lambda_max > 0 (längdenheter)")
    if float(tp.lambda_max) < float(tp.lambda_min):
        raise ValueError("lambda_max är kortare än lambda_min")
    if float(tp.lambda_max) > math.pi * KLOTETS_RADIE:
        raise ValueError("lambda_max är längre än en halv omkrets")
    if float(tp.sd_ref) <= 0.0:
        raise ValueError("terrängen på klotet kräver sd_ref > 0 (längdenheter)")
    px, py, pz = klot_punkter(np.asarray(x, dtype=np.float64),
                              np.asarray(y, dtype=np.float64), tp)
    rng = np.random.default_rng(int(tp.seed))
    kx, ky, kz, amp, phase, lam = _modes_klot(tp, rng)
    band = (lam >= float(tp.sd_lam_lo)) & (lam <= float(tp.sd_lam_hi))
    if not band.any():
        raise ValueError("normeringens band innehåller inga moder")
    sd_band = math.sqrt(float((amp[band] ** 2).sum()) * 0.5)

    out = np.empty(px.shape[0], dtype=np.float64)
    if HAVE_NUMBA:
        _synth_klot(px, py, pz, kx, ky, kz, amp, phase, out)
    else:  # pragma: no cover - endast utan numba
        out[:] = 0.0
        for j in range(amp.shape[0]):
            out += amp[j] * np.cos(kx[j] * px + ky[j] * py + kz[j] * pz + phase[j])
    return out * (float(tp.sd_ref) / sd_band)


# Jordens hypsografiska kurva: höjden i meter vid varje andel av ytan, räknad
# ur ETOPO 2022 (60 bågsekunder, ytan med isarna) med cellernas area som vikt.
# Skapas av `topografi_analys.py hypsometri`; källan är Eakins & Sharman 2012
# (`refs/eakins-2012.pdf`) och ETOPO 2022 (`refs/README.md` 12).
HYPSOMETRI_FIL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "data", "hypsometri-etopo2022.csv")


@functools.lru_cache(maxsize=1)
def _hypsometri() -> tuple[np.ndarray, np.ndarray]:
    """(andel av ytan under höjden, höjden i längdenheter), stigande."""
    d = np.loadtxt(HYPSOMETRI_FIL, delimiter=",", comments="#")
    return d[:, 0].copy(), d[:, 1] / 10.0


def _fibonacci_klot(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """n punkter jämnt fördelade över klotets yta, längdenheter."""
    i = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    fi = i * math.pi * (3.0 - math.sqrt(5.0))
    R = KLOTETS_RADIE
    return R * r * np.cos(fi), R * r * np.sin(fi), R * z


def _skorpans_moder(tp: TerrainParams):
    """
    Skorpfältets moder, med en egen slumpföljd ur fröet så att det fraktala
    fältet inte ändras av skorpans konstanter. Amplituden går som λ^beta
    per mod, vägd med k som i `_modes_klot`.
    """
    lam_min = float(tp.skorpa_lam_min)
    lam_max = float(tp.skorpa_lam_max)
    if not (0.0 < lam_min <= lam_max <= math.pi * KLOTETS_RADIE):
        raise ValueError("skorpans band måste ligga mellan noll och en halv omkrets")
    rng = np.random.default_rng([int(tp.seed), 1])
    m = int(tp.skorpa_moder)
    u = rng.uniform(0.0, 1.0, size=m)
    mu = rng.uniform(-1.0, 1.0, size=m)
    az = rng.uniform(0.0, 2.0 * math.pi, size=m)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=m)
    k = np.exp(-math.log(lam_max) + u * math.log(lam_max / lam_min))
    amp = (1.0 / k) ** float(tp.skorpa_beta) * k
    st = np.sqrt(1.0 - mu * mu)
    w = 2.0 * math.pi * k
    return w * st * np.cos(az), w * st * np.sin(az), w * mu, amp, phase


def _skorpfalt(px, py, pz, moder) -> np.ndarray:
    kx, ky, kz, amp, phase = moder
    out = np.empty(np.asarray(px).shape[0], dtype=np.float64)
    if HAVE_NUMBA:
        _synth_klot(np.ascontiguousarray(px, dtype=np.float64),
                    np.ascontiguousarray(py, dtype=np.float64),
                    np.ascontiguousarray(pz, dtype=np.float64),
                    kx, ky, kz, amp, phase, out)
    else:  # pragma: no cover
        out[:] = 0.0
        for j in range(amp.shape[0]):
            out += amp[j] * np.cos(kx[j] * px + ky[j] * py + kz[j] * pz + phase[j])
    return out


_SKORPANS_FORDELNING: dict = {}


def _skorpans_fordelning(tp: TerrainParams) -> np.ndarray:
    """Skorpfältets värden i Fibonaccipunkterna, sorterade; cachade per planet."""
    nyckel = (int(tp.seed), float(tp.skorpa_lam_min), float(tp.skorpa_lam_max),
              float(tp.skorpa_beta), int(tp.skorpa_moder), int(tp.skorpa_prov))
    if nyckel not in _SKORPANS_FORDELNING:
        px, py, pz = _fibonacci_klot(int(tp.skorpa_prov))
        _SKORPANS_FORDELNING.clear()
        _SKORPANS_FORDELNING[nyckel] = np.sort(_skorpfalt(px, py, pz, _skorpans_moder(tp)))
    return _SKORPANS_FORDELNING[nyckel]


def skorpans_hojd(px, py, pz, tp: TerrainParams) -> np.ndarray:
    """
    Skorpans nivå i punkterna på klotet, längdenheter. Skorpfältets andel av
    ytan under punktens värde slås upp på jordens hypsografiska kurva: den
    punkt som har 71 % av klotets yta under sig ligger där 71 % av jordens yta
    ligger under, alltså vid kusten.
    """
    c = _skorpfalt(px, py, pz, _skorpans_moder(tp))
    sorterad = _skorpans_fordelning(tp)
    n = sorterad.shape[0]
    andel = np.interp(c, sorterad, (np.arange(n, dtype=np.float64) + 0.5) / n)
    q, z = _hypsometri()
    return np.interp(andel, q, z)


def havsandel_klot(grid, tp: TerrainParams, n_prov: int = 4096) -> float:
    """
    Andelen av regionens celler under havsnivån, ur skorpan och fältet i ett
    jämnt urval av högst `n_prov` celler. Det används för startförrådet
    (`Scenario.jamviktsfaktor`), som behöver talet innan världen är byggd.
    Hav här betyder under noll. Avrinningens hav är det som hänger ihop med
    omlandets rand, och en sänka under noll inne på land räknas därför här
    men inte där. Former räknas inte.
    """
    x, y = plan_xy(grid, tp)
    n = int(grid.n_cells)
    steg = max(1, int(math.ceil(n / max(1, int(n_prov)))))
    x = x[:n:steg]
    y = y[:n:steg]
    px, py, pz = klot_punkter(x, y, tp)
    z = skorpans_hojd(px, py, pz, tp) + hojd_klot(x, y, tp)
    return float(np.mean(z < 0.0))


def generate_elevation_klot(grid, tp: TerrainParams) -> np.ndarray:
    """
    Höjd för regionens celler och randcellerna (`n_total`), float32, ur
    skorpan och det fraktala fältet på klotet. Havsnivån är noll.
    """
    if int(tp.fonster_rad) % 2 != 0:
        raise ValueError("fonster_rad måste vara jämnt: radförskjutningen följer radens paritet")
    x, y = plan_xy(grid, tp)
    land = hojd_klot(x, y, tp)
    px, py, pz = klot_punkter(x, y, tp)
    skorpa = skorpans_hojd(px, py, pz, tp)
    forms = getattr(tp, "former", None)
    struct = _shapes_at(x, y, forms, 1.0, 1.0, wrap=False) if forms else 0.0
    z = skorpa + land + struct
    return (float(tp.relief) * z).astype(np.float32, copy=False)


def _default_shapes(grid, tp, lam_max: float, skala: float) -> list:
    """
    Formlistan när scenariot inte anger någon: **den regionala lutningen mot
    basnivån, och ingenting annat.**

    Havet självt är inte en form utan en nivå — se `TerrainParams.hav_lutning`.
    Det som läggs här är bara den lutning som gör en del av världen
    systematiskt lägre, så att de lägsta punkterna hamnar samlade i stället för
    utspridda. Utan den blir havet en arkipelag av isolerade sänkor.

    Lutningen uttrycks som multipel av landskapets egen typiska lutning,
    `sd * 2π / lambda`, vilket gör talet dimensionslöst och därmed skalfritt:
    samma värde ger samma karaktär i varje världsstorlek.
    """
    forms = getattr(tp, "former", None)
    if forms:
        return list(forms)

    Lx = float(grid.extent_x)
    Ly = float(grid.extent_y)
    sd = float(tp.noise_sd) * float(skala)
    bruslutning = sd * 2.0 * math.pi / max(1e-9, float(lam_max))
    # Fallhöjden över halva världsdiagonalen vid den begärda lutningen.
    amp = float(tp.hav_lutning) * bruslutning * 0.5 * math.hypot(Lx, Ly)
    return [{
        "typ": "bassang",
        "x": 0.5,
        "y": 0.5,
        "radie_x": 0.72 * Lx,
        "radie_y": 0.72 * Ly,
        "djup": amp,
    }]


def _shapes(grid, tp, forms) -> np.ndarray:
    """
    De placerade formerna: terrängens strategiska lager.

    **Bruset är textur, inte plan.** Ett fraktalt fält har ingen avsikt — det
    ger detalj men kan inte ombes lägga en sjö någonstans. Verkliga landskap är
    tektonik som ger struktur plus erosion som ger detalj, och den
    arbetsfördelningen är den här funktionens hela poäng.

    Polarhavet och kontinentallutningen var redan sådana former; de var bara
    hårdkodade specialfall. Här blir de två poster i en lista bland andra, och
    utan `former` i scenariot återges exakt de två.

    **Positionerna är normerade världskoordinater**, alltså andel av
    utsträckningen. En bassäng på (0,40, 0,55) betyder samma sak vid 64x128 som
    vid 512x512 — nödvändigt eftersom världsstorleken ska bytas. Avstånden tas
    med `grid.torus_delta_pos`, så former wrappar korrekt över sömmen.

    **Formerna adderas med mjuk avtoning.** Addition bevarar den spektrala
    tolkningen — bruset är också en summa — och två överlappande former
    komponerar i stället för att den ena maskera den andra. Avtoningen är en
    smoothstep, så ingen form har en kant.

    Höjder och djup är i cellängder, samma enhet som allt annat vågrätt.
    """
    n = int(grid.n_cells)
    if not forms:
        return np.zeros(n, dtype=np.float64)

    x = np.asarray(grid.cell_center_x, dtype=np.float64)
    y = np.asarray(grid.cell_center_y, dtype=np.float64)
    Lx = float(grid.extent_x)
    Ly = float(grid.extent_y)
    return _shapes_at(x, y, forms, Lx, Ly, wrap=True)


def _shapes_at(x, y, forms, Lx: float, Ly: float, wrap: bool) -> np.ndarray:
    """
    Formernas summa i punkterna `(x, y)`.

    På torusen (`wrap`) är positionerna andel av utsträckningen `Lx`, `Ly`, och
    avstånden tas kortaste vägen kring torusen. I fältet över planet är
    positionerna längdenheter i fältet (`Lx = Ly = 1`) och avstånden raka.
    """
    out = np.zeros(x.shape[0], dtype=np.float64)

    def _wrapped_delta(px, py):
        dx = x - px
        dy = y - py
        if wrap:
            dx -= Lx * np.round(dx / Lx)
            dy -= Ly * np.round(dy / Ly)
        return dx, dy

    def _pos(f, nyckel):
        if not wrap and nyckel not in f:
            raise ValueError(f"terrängform utan {nyckel!r}: i fältet över planet "
                             "har formen ingen förvald plats")
        return float(f.get(nyckel, 0.5))

    for f in forms:
        typ = str(f.get("typ", "")).strip().lower()

        if typ in ("bassang", "bassäng", "basin", "kon", "cone"):
            # En sänka eller ett massiv. Tecknet på `djup` respektive `hojd`
            # avgör vilket, så det är en formtyp och inte två.
            #
            # `radie` ger en cirkel; `radie_x` och `radie_y` var för sig ger en
            # ellips. Ellipsen behövs för havet, som ska följa världens form:
            # en rund bassäng når inte hörnen i en värld som är fyra gånger
            # högre än bred. En landform har ingen anledning att vara elliptisk
            # och anger bara `radie`.
            px = _pos(f, "x") * Lx
            py = _pos(f, "y") * Ly
            r = max(1e-9, float(f.get("radie", 10.0)))
            rx = max(1e-9, float(f.get("radie_x", r)))
            ry = max(1e-9, float(f.get("radie_y", r)))
            amp = float(f.get("hojd", -float(f.get("djup", 1.0))))
            dx, dy = _wrapped_delta(px, py)
            d = np.hypot(dx / rx, dy / ry)
            out += amp * (1.0 - _smoothstep(0.0, 1.0, np.minimum(d, 1.0)))

        elif typ in ("rygg", "ridge"):
            # En höjdrygg längs en sträcka. Avståndet tas till segmentet, så
            # ryggen har ändar i stället för att vara en oändlig vägg.
            if not wrap and ("fran" not in f or "till" not in f):
                raise ValueError("ryggen saknar 'fran' eller 'till': i fältet över "
                                 "planet har formen ingen förvald plats")
            ax, ay = [float(v) for v in f.get("fran", (0.2, 0.5))]
            bx, by = [float(v) for v in f.get("till", (0.8, 0.5))]
            ax *= Lx; ay *= Ly; bx *= Lx; by *= Ly
            vx = bx - ax
            vy = by - ay
            vv = vx * vx + vy * vy
            dxa, dya = _wrapped_delta(ax, ay)
            t = 0.0 if vv <= 0.0 else np.clip((-dxa * vx - dya * vy) / vv, 0.0, 1.0)
            dx = dxa + t * vx
            dy = dya + t * vy
            r = max(1e-9, float(f.get("bredd", 6.0)))
            d = np.hypot(dx, dy) / r
            out += float(f.get("hojd", 1.0)) * (
                1.0 - _smoothstep(0.0, 1.0, np.minimum(d, 1.0))
            )

        else:
            raise ValueError(f"okänd terrängform: {typ!r}")

    return out


def _smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    if b <= a:
        return (x >= b).astype(np.float64)
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def generate_elevation(grid, tp: TerrainParams) -> np.ndarray:
    """
    Höjd per cell, float32, med havsnivån vid noll.

    Deterministisk i `tp.seed`: samma frö och samma geometri ger samma värld.

    På den öppna regionen är det fältet på klotet (`generate_elevation_klot`),
    med längden `n_total`.
    """
    if not bool(getattr(grid, "torus", True)):
        return generate_elevation_klot(grid, tp)
    x = np.asarray(grid.cell_center_x, dtype=np.float64)
    y = np.asarray(grid.cell_center_y, dtype=np.float64)
    Lx = float(grid.extent_x)
    Ly = float(grid.extent_y)

    rng = np.random.default_rng(int(tp.seed))
    lam_max = band_max(tp, grid)
    kx, ky, amp, phase = _modes(tp, Lx, Ly, lam_max, rng)

    out = np.empty(x.shape[0], dtype=np.float64)
    if HAVE_NUMBA:
        _synth(x, y, kx, ky, amp, phase, 1.0 / Lx, 1.0 / Ly, out)
    else:  # pragma: no cover - endast utan numba
        out[:] = 0.0
        for j in range(amp.shape[0]):
            out += amp[j] * np.cos(
                2.0 * math.pi * (kx[j] * x / Lx + ky[j] * y / Ly) + phase[j]
            )

    # Analytisk normering: variansen hos en summa av cosinus med oberoende
    # slumpfaser är summan av amplituderna i kvadrat genom två. Att dela med
    # den ger ett fält med standardavvikelse ett oavsett frö och band, till
    # skillnad från en normering mot det realiserade min och max.
    sd = math.sqrt(float((amp ** 2).sum()) * 0.5)
    land = (out / sd) if sd > 1e-300 else np.zeros_like(out)
    skala = amp_scale(tp, lam_max)
    land = land * (float(tp.noise_sd) * skala)

    struct = _shapes(grid, tp, _default_shapes(grid, tp, lam_max, skala))

    # **Havsnivån är en kvantil, inte en form.** Den nivå som ger den begärda
    # havsandelen läses direkt ur det färdiga fältet, så kustlinjen blir en
    # nivåkurva i hela höjden — brus, lutning och placerade former tillsammans.
    # Det är skälet att kusten får vikar och öar utan att någon mekanism läggs
    # till: den *är* landskapets egen nivåkurva.
    #
    # Tidigare löstes en bassängradie fram med bisektion mot samma mål. Det gav
    # rätt havsandel men fel kust, eftersom bassängens kant var brantare än
    # landskapet och därmed bestämde kustlinjens form.
    z = land + struct
    mal = min(max(float(tp.hav_andel), 0.0), 0.95)
    if mal > 0.0:
        z = z - float(np.quantile(z, mal))
    return (float(tp.relief) * z).astype(np.float32, copy=False)


def describe(elevation: np.ndarray) -> dict:
    """Sammanfattning av en terräng. Underlag för loggrad och gallring av frön."""
    z = np.asarray(elevation, dtype=np.float64)
    sea = z < 0.0
    land = ~sea
    return {
        "sea_frac": float(sea.mean()),
        "z_min": float(z.min()),
        "z_max": float(z.max()),
        "land_z_mean": float(z[land].mean()) if land.any() else 0.0,
    }
