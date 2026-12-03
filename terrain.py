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

**Fältet över planet** (`docs/geologin-och-vattnet.md` 2.1, P10). Allt ovan
gäller torusen. På den öppna regionen (`Grid(rand="oppen")`) är terrängen ett
fält över planet och regionen ett fönster i det: **ett frö är ett landskap.**
Vågvektorerna är fria i stället för heltaliga över världens utsträckning,
bandets båda ändar är i längdenheter (`lambda_max`), havsnivån är absolut
(`medelhojd`), formernas positioner är i längdenheter i fältet, och fönstret
ligger på cellgittret (`fonster_rad`, `fonster_kol`). Ingen standardbassäng.
Ingenting i höjden beror på fönstret, så två överlappande fönster ger bit för
bit samma höjd. Höjden räknas också för randcellerna.
"""

from __future__ import annotations

import math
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

    # --- Fältet över planet, bara på den öppna regionen (P10) -----------------
    #
    # Bandets övre ände i längdenheter: landskapets största landform, och
    # därmed en egenskap hos landskapet och inte hos kartan. Den får vara
    # längre än regionen; de långa vågorna syns då i fönstret som en lutning.
    # Spridningen över planet följer Hurstkurvan ovan,
    # `noise_sd · (lambda_max / lambda_ref)^hurst`. Måste anges (> 0) på den
    # öppna regionen. 192 ger samma spridning som bruset i 256²-torusen.
    lambda_max: float = 0.0

    # Landskapets medelhöjd över havet, i längdenheter (10 m). Havsnivån är noll,
    # och havet ligger där fältet går under `-medelhojd`.
    medelhojd: float = 0.0

    # Fönstrets läge i fältet: regionens cell (0, 0) är fältets cell
    # (`fonster_rad`, `fonster_kol`). Raden måste vara jämn, annars stämmer inte
    # radförskjutningen, och två fönster samplar då olika punkter.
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


@_njit(cache=True, fastmath=False, parallel=True)
def _synth_plan(x, y, kx, ky, amp, phase, out):
    """
    Fältet över planet i punkterna `(x, y)`. Vågvektorerna är i radianer per
    längdenhet. Utan fastmath: summan över moderna tas i samma ordning för
    varje punkt, så samma punkt ger samma bitar i varje fönster.
    """
    n = x.shape[0]
    m = kx.shape[0]
    for i in _prange(n):
        s = 0.0
        xi = x[i]
        yi = y[i]
        for j in range(m):
            s += amp[j] * math.cos(kx[j] * xi + ky[j] * yi + phase[j])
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


def _modes_plan(tp: TerrainParams, rng):
    """
    Moderna för fältet över planet: våglängden log-likformig i bandet,
    riktningen och fasen likformiga. Ingenting beror på fönstret.

    Spektralformen är densamma som torusens: på torusens gitter har varje mod
    amplituden `a(λ)` (knäckt potenslag vid `lambda_bryt`), och gittret har
    likformig täthet i vågtalsplanet. Ett urval som är log-likformigt i |k|
    har tätheten `1 / (2π k² ln(kmax/kmin))` per ytenhet, så varje mod får
    vikten `a(λ) · k` för att summan ska ha samma spektrum. Konstanterna faller
    i normeringen.
    """
    lam_min = float(tp.lambda_min)
    lam_max = float(tp.lambda_max)
    m = int(tp.max_modes)
    if m <= 0:
        raise ValueError("max_modes måste vara positivt i fältet över planet")
    u = rng.uniform(0.0, 1.0, size=m)
    theta = rng.uniform(0.0, 2.0 * math.pi, size=m)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=m)

    k = np.exp(-math.log(lam_max) + u * math.log(lam_max / lam_min))   # cykler per längdenhet
    lam = 1.0 / k
    lb = max(1e-9, float(tp.lambda_bryt))
    a = np.where(lam >= lb,
                 lam ** float(tp.beta),
                 (lb ** float(tp.beta)) * (lam / lb) ** float(tp.beta_kort))
    amp = a * k
    kx = 2.0 * math.pi * k * np.cos(theta)
    ky = 2.0 * math.pi * k * np.sin(theta)
    return kx, ky, amp, phase


def plan_xy(grid, tp: TerrainParams) -> tuple[np.ndarray, np.ndarray]:
    """
    Fältkoordinaterna för regionens celler och därefter randcellernas, i
    längdenheter. De räknas ur cellens heltaliga rad och kolumn i fältet och
    inte ur `cell_center_x`, som är float32: samma cell ska ge samma punkt i
    varje fönster, bit för bit.
    """
    W = int(grid.width)
    n = int(grid.n_cells)
    c = np.arange(n, dtype=np.int64)
    rows = np.concatenate((c // W, np.asarray(grid.ring_row, dtype=np.int64)))
    cols = np.concatenate((c % W, np.asarray(grid.ring_col, dtype=np.int64)))
    rf = rows + int(tp.fonster_rad)
    cf = cols + int(tp.fonster_kol)
    odd = (rf & 1).astype(np.float64)
    x = (cf.astype(np.float64) + 0.5 + 0.5 * odd) * float(grid.COL_SPACING)
    y = (rf.astype(np.float64) + 0.5) * float(grid.ROW_SPACING)
    return x, y


def generate_elevation_plan(grid, tp: TerrainParams) -> np.ndarray:
    """
    Höjd för regionens celler och randcellerna (`n_total`), float32, ur
    fältet över planet. Havsnivån är noll.

    Spridningen över planet är `noise_sd · (lambda_max / lambda_ref)^hurst`:
    Hurstkurvan, med landskapets band i stället för fönstrets.
    """
    if float(tp.lambda_max) <= 0.0:
        raise ValueError("terrängen över planet kräver lambda_max > 0 (längdenheter)")
    if float(tp.lambda_max) < float(tp.lambda_min):
        raise ValueError("lambda_max är kortare än lambda_min")
    if int(tp.fonster_rad) % 2 != 0:
        raise ValueError("fonster_rad måste vara jämnt: radförskjutningen följer radens paritet")

    x, y = plan_xy(grid, tp)
    rng = np.random.default_rng(int(tp.seed))
    kx, ky, amp, phase = _modes_plan(tp, rng)

    out = np.empty(x.shape[0], dtype=np.float64)
    if HAVE_NUMBA:
        _synth_plan(x, y, kx, ky, amp, phase, out)
    else:  # pragma: no cover - endast utan numba
        out[:] = 0.0
        for j in range(amp.shape[0]):
            out += amp[j] * np.cos(kx[j] * x + ky[j] * y + phase[j])

    sd = math.sqrt(float((amp ** 2).sum()) * 0.5)
    skala = amp_scale(tp, float(tp.lambda_max))
    land = (out / sd) * (float(tp.noise_sd) * skala)

    forms = getattr(tp, "former", None)
    struct = _shapes_at(x, y, forms, 1.0, 1.0, wrap=False) if forms else 0.0
    z = float(tp.medelhojd) + land + struct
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

    På den öppna regionen är det fältet över planet (`generate_elevation_plan`),
    med längden `n_total`.
    """
    if not bool(getattr(grid, "torus", True)):
        return generate_elevation_plan(grid, tp)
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
