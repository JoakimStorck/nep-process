# 19 Plantans liv och död — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller.*

*Huvudkällor i repot: `docs/vaxternas-livscykel.md` 1, 3.1–3.2, 3.8, 4, 6,
7.2–7.5, 8, 10.5–10.7, 10.9, 10.12, 11–12 (§2, §7 och §13 ligger efter
koden: livslängden `6·40^s` är ersatt av röterisken sedan 0295); KRONIKA
0291, 0294, 0295, 0361, 0385, 0416–0417; rapporterna
`rapporter/2026-11-30-floran-500-ar.md` och
`rapporter/2026-11-30-heuristik-granskning.md`; koden `phenotype.py` (rad
1255–1310, 1525–1660), `population.py` (`_tillvaxt_flora_numpy`,
`_dispersal_system_flora`, `_landningsplats`, `_rot_klimat`,
`_forna_och_staende_dod`), `flora_growth.py`.*

## Kapitlets bärande fråga

Vad som avgör hur fort en växt växer, hur många och hur stora frön den
sätter, var avkomman hamnar och hur den till sist dör, och om olika sätt att
leva kan uppstå ur det. Läsaren ska förstå att modellen inte har några arter
och inga livsformer i koden, bara ärftliga tal och kostnader, och att den
stora frågan, om gräs, buske och träd kan uppstå av sig själva, ännu är
obesvarad.

---

## 19.1 Tillväxten och minimilagen

**I naturen.** Minimilagen förknippas med Justus von Liebig (och Carl
Sprengel före honom) och jordbruksgödslingen på 1800-talet: skörden begränsas
av den näring som är knappast i förhållande till behovet, inte av summan
[allmän kunskap — källa behövs]. Bilden är tunnan med bräder av olika längd.
Ekofysiologin har nyanserat den: Bloom, Chapin och Mooney (1985) visade att en
växt som fördelar sin tillväxt ekonomiskt blir *lika begränsad av alla
resurser*, så att ett tillskott av vilken som helst ger lite (`bloom-1985`,
förutsägelse 3, s. 368). I ett verkligt bestånd skiftar det som binder med
årstiden: i fuktig tempererad gräsmark ligger produktionens topp sent på
våren och försommaren och avtar under sommaren (`wingler-2016`, s. 2, efter
Hurtado-Uria 2013).

**Temperaturen** verkar på tillväxten på ett annat sätt än på fotosyntesen.
I kyla hämmas celldelningen och cellsträckningen, växten blir
sink-begränsad, och fotosyntatet lagras (`wingler-2016`, s. 2). Peacock mätte
bladförlängningen hos engelskt rajgräs i fält: den följer
dygnsmedeltemperaturen exponentiellt utan någon tröskel, med högsta takt
32,2 mm per dygn (`peacock-1975-I`, s. 107, 111, tabell 3). Temperaturen verkar
vid stamspetsen, som hos gräs sitter vid markytan (`peacock-1975-II`). Vid
samma temperatur växer bladen 20–100 % fortare på våren än på hösten, av en
inre orsak kopplad till blomningen (`peacock-1975-III`, s. 688), och inom
varje fas är sambandet linjärt, brantare efter blomanläggningen
(`peacock-1976`, tabell 1 s. 229). På våren styr markens temperatur på 5–10 cm
djup (`wingler-2016`, tabell 1 s. 4).

**I modellen.** *Byggt.*

- **Tillväxten är Liebigs minimum** av tre tal: vad som återstår till
  vuxenmassan, vad reserven av kväve räcker till, och kolförrådet efter det
  som går till fröna (`docs/vaxternas-livscykel.md` 3.8; tillväxtpasset):
  `dm = min(vuxenmassa − m, reserv / n(s), förråd − kol_till_frön)`.
- Bakom de tre ligger egna minimum: kolet är redan det mindre av ljus och
  vatten (kapitel 17.4), kvävet det minsta av rötternas förmåga, tillgången
  och behovet (kapitel 18.1).
- **Temperaturen** verkar på tre ställen, inget av dem på inbyggnaden:
  bruttoproduktionen (MOD17:s f(TMIN), gemensam), andningen (Q₁₀) och
  näringsupptaget (en ärftlig gaussisk grind kring `T_opt` med bredden
  `T_bredd`).
- **Förnafallet** är underhållets flöde: plantan fäller
  `0,083 · (1 − s) + 0,0083 · s` av sin massa per månad, så att en labil planta
  omsätts på ett år och en vedartad på tio. Skottets del står kvar som stående
  döda (19.4). Kväve återtas ur bladen innan de fälls (62,1 %, 0291).

*Mätt:* vad som binder har skiftat genom versionerna, och det är så modellens
minimilag syns:

| version | vattenbundna | ljusbundna | övrigt |
|---|---|---|---|
| 500-årsförsöket (0272) | 0,93 | 0,016, bara kring vintersolståndet | vuxenmassan binder aldrig |
| 0279 | 0,33–0,41 | 0,17–0,19 | sommaren binds av upptaget, vintern av ljuset |
| 0293 (MOD17) | 0,26 | 0,52 | |
| 0295 (röterisken) | 0,11 | 0,48 | |

Årstiden efter 0279 (10.6a, en körning): på sommaren band näringsupptaget
trots 12,7 g fritt kväve per m², på vintern ljuset, och produktionen blev jämn
över året. Med MOD17 (0293) och förrådet (0385) fick produktionen en vårtopp,
men vintern bygger fortfarande när kvävet räcker (kapitel 17.5).

**Förankring.** Formen `min(…)` är Liebig som räkneregel; den är inte
förankrad i en källa i refs/. Förnafallets takter saknar källa (granskningen:
D; ersättning bladens livslängd ur LMA, `wright-2004`, och rötternas omsättning
ur `gill-2000`). Kväveåtertagningen: `vergutz-2012`, s. 211 (globalt medel
62,1 % över 948 observationer; gräs 74,6 %). Peacocks kurva och Winglers
sink-begränsning: *Förslag* 10.7.

**Friheter.**

- **Ingen sink-begränsning i kylan:** kroppen byggs lika fort vid 2 °C som
  vid 17 °C om kol och kväve finns. Peacocks kurva, `f(T)` = 0,03 vid 0 °C,
  0,33 vid 10 och 1 vid 17 °C, ligger klar som förslag (10.7).
- **Den ärftliga temperaturgrinden på upptaget saknar källa,** och bredden
  kostar inget, så den glider mot taket 18 °C (optimum 12,3 °C, bredd 13,8 °C
  vid 0279; 10.6a).
- **Vuxenmassan binder aldrig:** ingen planta når den, så egenskapen
  uttrycks inte och kan inte selekteras (7.4; rapporten 3.4: median 0,52 kg
  mot 26 kg, 23 % mogna).
- **Förnafallet följer inte årstiden:** bladen dör i jämn takt; torka och kyla
  borde påskynda det (öppen punkt efter 0361).
- **Tillväxten saknar en högsta takt** (RGRmax): en planta växer så fort
  resurserna medger.

**Vägval.** Principen "inkomst skild från allokering" (§1 punkt 1) bär
kapitlet: vad plantan tjänar bestäms av rotarea, bladarea och den lokala
tillgången, inte av vad den vill bygga. Ett tidigare upptag fördelat efter
tillväxtunderskottet gav inkomst åt den som deklarerade hög vuxenmassa och är
falsifierat (§8).

> **Formler för referens.**
> - ★ Liebig i modellen: `dm = min(vuxenmassa − m, reserv / n(s), förråd − kol_till_frön)`.
> - Förnafall per månad: `0,083 · (1 − s) + 0,0083 · s`.
> - Upptagets grind: `exp(−½ · ((T − T_opt)/T_bredd)²)`.
> - Peacocks form (förslag): `f(T) = (α + β·e^(k·T)) / 32,2`, klämd till [0, 1],
>   α −2,16, β 3,19, k 0,14 (luft 5 cm, `peacock-1975-I` tab. 3).

---

## 19.2 Fröet: storlek mot antal

**I naturen.** En förälder med en given budget för fortplantning kan göra
många små eller få stora avkommor. Smith och Fretwell visade 1974 att det
finns en **optimal fröstorlek** om avkommans överlevnad stiger med
investeringen men mättas: föräldern maximerar antalet gånger överlevnaden,
och optimum ligger där en linje från origo tangerar
överlevnadskurvan (`smith-1974`, s. 499–501, fig. 1–2). Kurvan måste börja en
bit från noll, eftersom en avkomma åtminstone måste bära en full uppsättning
gener, och vara tillräckligt böjd (s. 500). Optimum beror på miljön men inte
på hur stor budgeten är: en rikare förälder gör fler frön, inte större.

Westoby gör fröets massa till den tredje axeln i LHS-schemat: den är inversen
av antalet frön per satsad enhet och uttrycker "the capacity to colonize
growth opportunities at a distance" (`westoby-1998`, sammanfattningen). Stora
frön ger groddplantor som klarar skugga, torka och konkurrens bättre, små
frön når fler platser [allmän kunskap — källa behövs; Moles & Westoby 2004,
som granskningen föreslår, finns inte i refs/]. Frömassan spänner över mer än
tio tiopotenser mellan arter, och gräsmarkens örter och gräs har frön på
milligram [allmän kunskap — källa behövs; Moles m.fl. 2005 saknas].

**I modellen.** *Byggt* (`docs/vaxternas-livscykel.md` 4, 6;
`phenotype.establish_p`, `_dispersal_system_flora`).

- **Fröets massa är ett ärftligt drag,** log-likformigt mellan 0,1 g och 0,5
  kg (`_T_SEED_MASS`).
- **Fröet har en egen sammansättning,** s = 0,15, oavsett moderns.
- **Budgeten** kommer ur två pooler: kväve (`repro_alloc` av upptaget) och
  kol (samma andel av kolförrådet), med taket 64 frön per pass.
- **Tre grindar** måste alla passeras: kvävepoolen räcker till ett frö,
  kolpoolen räcker till ett frö, och plantan väger minst tre gånger sitt frö
  och sin mognadsandel av vuxenmassan.
- **Antalet** är det minsta av 64, kvävepoolen delad med fröets kvävekostnad
  och kolpoolen delad med fröets massa.
- **Etableringen** är en Hillfunktion med exponent 2 på fröets förråd (fröets
  massa minus apparaten, 19.3): `p = förråd² / (förråd² + h²)`. Med
  exponenten 2 har fitness `p/m` ett inre optimum exakt vid `h`; en vanlig
  mättande funktion har inget, och då vinner alltid det minsta fröet
  (`phenotype.py`-kommentaren).
- **h växer med trängseln i målcellen,** `h = 0,05 kg · e^(2·trängsel)`, så
  stora frön vinner där det är trångt och små där det är öppet.

*Mätt:*

- Frömassan har ett inre optimum (Smith–Fretwell bekräftat sedan 0056) och
  följer trängseln: 0,007 kg vid start, 0,157 kg efter 500 månader i median
  (7.5), 0,21–0,25 kg i 500-årsförsöket (rapporten 3.2).
- Fröregnet möter i median trängseln ~2,3, där h ≈ 5 kg i stället för 0,05
  (0198; äldre mätning).

**Förankring.** Formen: `smith-1974` (Hillexponenten 2 är modellens sätt att
ge kurvan Smith & Fretwells böjning, inte ett tal ur källan). Axeln:
`westoby-1998`. **`ESTABLISH_HALF` = 0,05 kg och `ESTABLISH_CROWD` = 2,0 är
kalibrerade, inte härledda:** 2,0 ger "fri etablering på öppen mark, omkring
hälften vid halvt sluten och några procent vid sluten" (`phenotype.py`).

**Friheter.**

- **Fröna är tio tusen gånger för tunga.** Ett frö på 0,16–0,25 kg är en
  rotknöl eller ett skott, inte ett gräsfrö (granskningen 3.5: D). Det hänger
  ihop med A8: om modellplantan är en klon kan dess "frö" läsas som en
  ramet som lossnat; det är en tolkning, inte ett beslut.
- **`ESTABLISH_CROWD` är en protes** för saknad underhållsrespiration
  (CLAUDE.md; §9). Respirationen finns sedan 0293–0294, men protesen
  avvecklas sist, efter respirationen, en ändring per körning, och inget
  annat steg (till exempel rötterna som skivor, 10.12) får ta bort den på
  vägen. Granskningen påpekar att konkurrensen därmed räknas två gånger, i
  etableringen och i passet (H16).
- **Trängseln är inte upptagets anspråk:** etableringen räknar
  `Σ min(1, m / B_K)`, definitionen från före 0063, medan anspråket är
  rotarean (§12, motsägelse i koden).
- **64 frön per pass** är en beräkningsgräns som används som biologiskt tak
  (granskningen: D).
- **Fröet är förrådet, inget annat:** ingen frövila, inget skal, ingen
  kemi.

**Vägval.** Fröet var tio procent av moderns vuxenmassa, vilket gav ett träd
på 44 kg ett frö på 4,4 kg och gjorde storleksaxeln skalfri, så att den bara
kunde falla (`_dispersal_system_flora`-docstringen). Fröet fick en egen
strukturandel i 0062, eftersom moderns struktur gav vedartade mödrar 4,5
gångers rabatt på varje frö. En linjär trängselterm var uppmätt verkningslös
(0059): vid ΣA = 1,44 etablerade sig ett frö på 0,15 kg med 60 %. Skalfria
grindar (70 % eller 20 % av vuxenmassan) gav en steril flora och låste 944 kg
näring i pooler (w1, 0059). Alla tre är *Falsifierade* (§8).

> **Formler för referens.**
> - ★ Etableringen: `p = förråd² / (förråd² + h²)`, `h = 0,05 · e^(2·trängsel)`;
>   föräldrens vinst per satsad enhet ∝ `p / m`, med optimum vid `förråd = h`.
> - Antalet frön: `min(64, kvävepool / (m_frö · n(0,15)), kolpool / m_frö)`.
> - Grinden för storleken: `m ≥ max(3 · m_frö, mognadsandel · vuxenmassa)`.

---

## 19.3 Spridning och etablering

**I naturen.** De flesta frön faller nära modern, men en liten andel förs
långt, så att spridningskärnan, fördelningen av avstånd, har en tung svans
[allmän kunskap — källa behövs; Thomson m.fl. 2011 och Katul m.fl. 2005,
som granskningen nämner, saknas i refs/]. Höjden vid frigöringen och fröets
vingar eller pappus avgör hur långt vinden bär. Att stora frön faller nära är
ett syndrom som selektionen byggt, inte en fysisk nödvändighet (resonemanget
i `phenotype.py` vid `DISPERSAL_SCALE`). Etableringen avgörs av var fröet
landar: på bar mark, i en lucka, eller i skuggan och rotzonen hos etablerade
plantor [allmän kunskap — källa behövs]. Westoby knyter frömassan till
förmågan att kolonisera på avstånd och höjden till hur mycket som hinns med
mellan störningarna (`westoby-1998`, sammanfattningen).

**I modellen.** *Byggt* (§4; 0208, 0416–0417).

- **Avståndet** dras i kontinuerligt rum kring moderns plats: en skala
  `L = 0,6 · vuxenmassa^(1/3) · apparat^(1/3) / m_frö^(1/6)` i cellbredder,
  gånger `E^(1/0,7)` med E exponentialfördelad, och en likformig riktning.
  Frigöringshöjden kommer ur vuxenmassan, inte ur skottets höjd.
- **Apparaten** (vinge, pappus) är en ärftlig andel 0–0,5 av fröet som ökar
  avståndet men minskar förrådet.
- **Fröet står där det landade** (0417): landningspunkten blir plantans
  plats i cellen. Landar det utanför den öppna regionen speglas cellen in.
- **Etableringen** dras innan en plats i storen tas: ett frö som inte
  etablerar sig blir förna i målcellen ("fröregn föder marken"). Det finns
  ingen fröbank.
- **Avkomman är asexuell:** moderns drag muteras (σ 0,05, sannolikhet 0,10
  per locus, klämma ±2,5 i logitrymden).
- **En planta utan förälder** (sådden, starten ur jämviktsmodellen) står
  likformigt i cellens sexhörning, ur sitt id (0416).

*Mätt:*

- Avståndet från mor till barn är 1,0 cellbredd (10 m) i median, 5,2 vid p90
  och 14 vid p99; 45 % av barnen hamnar i moderns vattenkvintil, mot 20 % av
  slumpen (10.5, `runs/selektion`).
- **0417:** på startbeståndet i `oppen6` är spridningsskalan 2,1 cellbredder
  i median. Från cellens mitt föll 32,9 % av fröna i moderns egen cell, från
  plantans plats 27,5 %; färre frön möter därför moderns trängsel, och
  plantorna blev 1,8 % fler i alla sex frön på ett år, med oförändrad massa.
- 83 % av plantorna överlever ett år, och 11 % får minst en rekryt (10.5).

**Förankring.** Kärnans form och skalan 0,6 saknar källa (granskningen 3.5:
D). Etableringens Hillform: `smith-1974` (19.2).

**Friheter.**

- **Etableringen läser inte platsen.** Fröet har en plats sedan 0417, men
  trängseln räknas för hela målcellen. Etableringen där fröet landar, i eller
  utanför en annan plantas rotskiva, är *Förslag* (10.12).
- **Apparaten blir kropp:** förrådet är `m_frö · (1 − apparat)`, men
  groddplantan startar med fröets hela massa (§12, motsägelse).
- **Mutationsklämman ±2,5** är hårdkodad i spridningen, medan faunans höjdes
  till 4,0 i 0185 (§12). Den sätter rotandelens tak vid 0,907, som inte nåtts
  (rapporten 3.2).
- **Frön gror i havet och i sjöar:** 0,76 % av plantorna stod i havsceller
  efter 300 dygn (0320), och i sjöar svälter de av torka i stället för att
  kvävas (10.10). Saltet och syret saknas.
- **Ingen fröbank, ingen dvala, ingen könlig förökning** (`sexual_mode`
  har bara kostnad hos floran, §12).

**Vägval.** Spridningen drog tidigare en landningspunkt men behöll bara
cellen, så alla frön spreds från cellernas mittpunkter. Att låta fröet stå
där det landade (0417) var användarens "nivå 1" på vägen mot att djuren står
vid plantorna de betar (0418), och det första steget mot att rötterna kan bli
skivor kring stjälken (10.12). Den tidigare BFS-sökningen över en skiva med
två radier ersattes av en kärna i kontinuerligt rum i 0208.

> **Formler för referens.**
> - ★ Spridningen: `d = L · E^(1/0,7)`, `E ~ Exp(1)`,
>   `L = 0,6 · vuxenmassa^(1/3) · apparat^(1/3) / m_frö^(1/6)` cellbredder.
> - Förrådet: `förråd = m_frö · (1 − apparat)`.

---

## 19.4 Svält och röta

**I naturen.** Har växter en biologisk klocka för åldrandet? Jones m.fl.
(2014) jämförde dödlighet och fruktsamhet mot ålder hos 46 arter, däribland
tolv kärlväxter: arter med **obestämd tillväxt** (växter, reptiler, koraller)
har ungefär konstant eller något sjunkande dödlighet med åldern
(`jones-2014`, manus s. 6). Organen har däremot program: blad åldras och
fälls, och deras livslängd följer bladens massa per yta (`wright-2004`).

Varför lever då en björk kort och en ek länge? Loehle (1988) gick igenom 159
nordamerikanska trädarter (`loehle-1988`, s. 209 och bilaga 1):

- lång livslängd kräver investering i försvar, tjock bark, försvarskemi och
  rötresistent kärnved, och försvaret kostar tillväxt;
- snabb tillväxt kan ersätta försvaret men ger snabb nedgång vid mognaden;
- hos lövträd följer livslängden vedens energiinnehåll (försvarsämnena),
  hos barrträd vedens rötresistens;
- tillväxttakt och livslängd är negativt korrelerade, och tidig mognad går
  med kort liv.

Björken är pionjären: snabb, tidigt fröproducerande, med ved som lätt angrips
av röta. Eken har garvämnen i en mycket rötresistent kärnved (10.9). Di
Filippo m.fl. (2015) fann i årsringsserier att lövträdens högsta ålder i
tempererad gammelskog är 300–400 år, att långsamt växande träd lever längst,
att **storleken snarare än åldern** begränsar livslängden, och att de äldsta
träden levt mest i underordnad ställning; kärnrötan ökar med åldern
(`difilippo-2015`, s. 1–2). Lines m.fl. (2010) analyserade över 430 000 träd i
östra USA: dödligheten är **U-formad** mot stamdiametern för alla 21 arter,
hög för de små och stigande igen för de största; vid 20 cm diameter är den
årliga dödligheten 0,5 % i median, med spannet 0,05–4 % (`lines-2010`,
sammanfattningen, tabell 1 s. 7). Tät ved ger lägre dödlighet (`chave-2009`,
fig. 5b).

Den andra vägen till döden är **svält**: en växt som inte bär sin andning
förbrukar sina förråd och sin vävnad. Groddplantor dör i skugga när
fotosyntesen inte täcker andningen; blad under kompensationspunkten fälls
(`monsi-1953`, s. 564).

**I modellen.** *Byggt* (0294, 0295, 0361; `_tillvaxt_flora_numpy`,
`phenotype.flora_lifespan`, `_rot_klimat`).

- **Röterisken** är en konstant risk per tid utan åldrande (Jones), som
  skalas med **vävnadens nedbrytbarhet**, samma som förnans: lignin och
  försvarsämnen som bromsar nedbrytarna i förnan bromsar dem i den levande
  plantan (Loehle). Nivån är 0,5 % per år för vedartad vävnad (s = 0,85),
  Lines median; det ger 1,7 % per år för ren labil vävnad. Livslängden vid
  10 °C blir 58–200 år.
- **Klimatet** skalar risken som förnans nedbrytning (0292): Lloyd & Taylors
  temperaturkurva (0,30 vid 0 °C, 1 vid 10, 2,30 vid 20; `lloyd-1994`
  ekv. 11) och en fuktfunktion `4W(1 − W)` under halva vattenkapaciteten
  (`sierra-2015` tabell 2). Rötan går fortare i varmt och fuktigt.
- **Svälten:** när andningen överstiger fotosyntesen dras underskottet ur
  kolförrådet och sedan ur vävnaden, proportionellt i alla fack (0294,
  0385). Plantan dör när massan faller under `max(10⁻⁴ · B_K, ½ · m_frö)`.
  En planta som inte växer snabbare än sitt förnafall och sin andning krymper
  dit; groddplantornas risk är emergent, inte påslagen (3.2).
- **Vid död** går kroppen och de stående döda till förnan, reserven och
  reproduktionspoolen tillbaka till cellen som löst kväve innan grannarna
  gör anspråk, och kolförrådet förloras som kol.
- **De stående döda** (0361): skottets del av förnafallet står kvar på
  plantan som vissna blad och strån och faller till förnan med 0,1 per månad.

*Mätt* (`runs/p0295`, `f6-256`, två frön, 100 år, år 90–100, mot 0294):

| | 0294 (klockan) | 0295 (röta) |
|---|---|---|
| döda per post av ålder / röta | 1 320 | 52 |
| döda per post av svält | 167 | 378 |
| etablerade per post | 236 | 75 |
| produktion, g/m²·år | 176–181 | 231–233 |
| stående massa, g/m² | 295–313 | 448–451 |
| bladarealindex | 1,03 | 1,83–1,86 |
| strukturandel | 0,64–0,66 | 0,54 |
| mogna plantor | 26 % | 34 % |

- **Döden flyttade från klockan till svälten och skuggan,** som avsett.
  Floran blev tätare, och transpirationen tog över från markavdunstningen.
- **Strukturandelen sjönk,** eftersom kort liv inte längre kostar: struktur
  lönar sig nu bara genom rötskyddet och det billiga kvävet.
- **De stående döda** planar ut på 28 % av det stående skottet i median och
  toppar i slutet av den torra årstiden (månad 6–7); utan fauna är den levande
  floran oförändrad till sista siffran (`runs/c1/dod_prov.py`, 0361).

**Förankring.** Formen utan åldrande: `jones-2014`. Försvaret som
rötresistens: `loehle-1988`. Nivån: `lines-2010` tabell 1. Klimatet:
`lloyd-1994`, `sierra-2015`. Svälten: MOD17:s respiration (`running-2015`).

**Friheter.**

- **Lines mäter träd,** och nivån används för all vävnad; en ört med labil
  vävnad får en förväntad livslängd på 58 år vid 10 °C.
- **Storleksberoendet saknas:** U-kurvans stigande ände, att stora träd dör
  oftare (och Di Filippos storlek före ålder), har ingen källa för lutningen
  och finns inte med.
- **Röta och skada är samma risk;** stormfällning, brand, torka, frost och
  patogener finns inte som egna orsaker.
- **De stående dödas fall, 0,1 per månad, är en konvention** utan källa;
  de skuggar inte, äts inte och väger inte i anspråket, och vissnandet följer
  inte årstiden.
- **Ingen monokarpi:** ingen planta dör av att sätta allt på en fröskörd;
  skillnaden mellan ettåriga och fleråriga kan därför inte uppstå
  (*Förslag*, steg 3 i 10.9; Thomas 2013 behövs först).

**Vägval.** Livslängden var `6 · 40^s` månader, 7 månader vid s = 0,05 och
138 vid 0,85, utan källa, och den dominerade dödsfallen så att ingen planta
nådde sin vuxenmassa (granskningen H14). Användaren frågade 2 december om det
finns en genetisk klocka och varför björkar dör unga av röta medan tallar och
ekar lever länge; svaret i källorna (ingen klocka, försvaret mot röta) blev
0295, sedan svälten fanns i 0294. Principen att livslängden härleds ur
strukturandelen och inte är ett eget locus (§1 punkt 4) står kvar: ett fritt
livslängdslocus skulle låta selektionen välja långt liv utan att betala i
långsam tillväxt.

> **Formler för referens.**
> - ★ Röterisken per år: `0,005 · nedbrytbarhet(s) / nedbrytbarhet(0,85) · f(T) · f(W)`,
>   `nedbrytbarhet(s) = 1,00 · (1 − s) + 0,15 · s`.
> - Svältgolvet: `m ≤ max(10⁻⁴ · B_K, 0,5 · m_frö)`.
> - Stående döda: fall `0,1 · dt` per månad av poolen.

---

## 19.5 Strategier som uppstår

**I naturen.** Växter ordnas i strategier efter vad de satsar på. Grimes
CSR-triangel har konkurrenter, stresståliga och ruderater i hörnen; Westoby
föreslog i stället tre mätbara axlar, **bladens yta per massa, höjden vid
mognad och fröets massa**, så att varje art kan placeras utan att mäta dess
ämnesomsättning (`westoby-1998`, sammanfattningen). SLA motsvarar CSR:s axel
mellan snabb och långsam, och höjd och frömassa två skilda sätt att hantera
störning. Längs bladaxeln ligger Wrights spektrum från snabb till långsam
avkastning (`wright-2004`). Längs livslängden Loehles avvägning mellan
tillväxt och försvar (`loehle-1988`). Höjden är ett spel där samexistens
kräver en kostnad som accelererar med höjden (`falster-2003`).

Samexistens kräver i allmänhet att olika strategier vinner på olika platser
eller tider, i en skala större än spridningen, eller att det sällsynta får en
fördel (frekvensberoende) [allmän kunskap — källa behövs; formuleringen står
i `docs/vaxternas-livscykel.md` 10.5]. Selektionens styrka på en egenskap
mäts med Lande och Arnolds selektionsgradienter: relativ fitness regresserad
på standardiserade egenskaper [allmän kunskap — Lande & Arnold 1983 saknas i
refs/].

**I modellen.** *Byggt:* inga arter och inga livsformer (§11: "Ettårig och
flerårig, ört och träd, faller ut ur allokeringen och strukturandelen").
Floran har elva ärftliga drag (§6), av vilka de som verkar är:

| drag | intervall | drar upp / drar ned |
|---|---|---|
| skottets höjd h (och därmed s) | 1 cm–10 m | ljus i skikt, långt liv, billigt kväve / mindre blad och rot per kg |
| rotandel ρ | 0,02–0,98 | kväve, vatten / ljus |
| fröets massa | 0,1 g–0,5 kg | etablering / antal |
| apparatandel | 0–0,5 | avstånd / förråd |
| repro_alloc | 0–0,9 | frön nu / tillväxt |
| mognadsandel, vuxenmassa | 0,01–0,5; 0,25–4 · B_K | verkar inte (uttrycks inte) |
| uptake_capacity | 0,25–1 | upptag / ingen kostnad |
| T_opt, T_bredd | −5–35 °C; 4–18 °C | årstiden / bredden kostar inget |

Strukturandelen är sedan 0344 en axel från snabb till långsam i Wrights och
Loehles mening, men i en enda dimension: lågt h ger bladrik, kväverik,
snabbt omsatt och rötkänslig vävnad, högt h seg, kvävefattig, långsamt
omsatt och rötresistent.

*Mätt:*

- **Den första splittrande selektionen** uppstod i 0270: strukturandelen
  väljs nedåt där vattnet binder (β −0,076, snabb och billig vävnad) och uppåt
  där näringen binder (+0,047, seg och långlivad) (10.6, `runs/selektion`).
  Rotandelen blev positivt vald överallt, starkast genom rekryteringen i de
  blötaste cellerna.
- **Men egenskaperna delar sig inte** i fördelningen: η² högst 0,006 per
  egenskap mellan vattenkvintilerna (10.5, `runs/gradient`). Mätpunkterna
  "tvåtoppighet i vuxenmassa eller struktur" och "egenskaper skiljer mellan
  platser" står på **nej** (§13).
- **Floran har ett tillstånd, inte två:** 500-årsförsöket falsifierade
  slutsatsen i 0272 att jämvikten beror på historien; starterna konvergerar
  inom 1 % i produktion (rapporten, slutsats 1). Strukturandelen ligger still
  efter år 300 men på olika nivåer i olika körningar (0,60–0,65), vilket tyder
  på svag selektion och drift.
- **Höjden** (0344) har efter 50 år inte delat sig: 15 % av plantorna står
  under 0,3 m, men fördelningen är nästan startens och strukturandelen stiger
  fortfarande (kapitel 18.2). Kriteriet "falsifierat om höjden samlas i en
  enda strategi trots den accelererande kostnaden" (10.11b) är inte prövat än.

*Varför floran blir en enda strategi* (10.5, mätt och tolkat):

- miljön varierar i fel skala: näringens fläckar är en till två celler,
  mindre än fröspridningen, och mineraliseringen ur förnan är fjorton gånger
  vittringen, så varje cell göds av sitt eget bestånd (7.3);
- markvattnet varierar i landskapets skala men har stort brus i cellskala,
  mycket av det växternas egen uttorkning (korrelationen mellan moderns och
  barnets markvatten 0,24);
- avvägningarna slår inte om, och vuxenmassan är död;
- beståndet sluter sig inte, så skuggans nisch inte finns.

**Förankring.** Axlarna: `westoby-1998`, `wright-2004`, `loehle-1988`,
`falster-2003`, `givnish-1982`. Kandidaterna för att dela floran (10.5,
*Förslag*): bladekonomin (`wright-2004`), kronan och höjden (`monsi-1953`),
symbiotisk fixering (`cleveland-1999`; kolkostnaden fattas), bete och
störning, och klonal tillväxt.

**Friheter.**

- **SLA är fast,** så Westobys första axel finns inte; bara höjd och frö.
- **Allt är asexuellt;** ingen rekombination, inga arter, ingen
  artbildning hos floran.
- **Drag med en enda konsekvens** är reglage, inte anpassningar (§1 punkt
  5): `uptake_capacity` och temperaturbredden har ingen kostnad och glider.
- **Mognadsandelen och vuxenmassan** står i praktiken stilla, eftersom de
  aldrig uttrycks.
- **Livsformerna i bilden** (strån, stjälkar, buskar) är bildens avläsning av
  höjd och styvhet, inte modellens klasser.

**Vägval.** Floran har flera gånger lästs som jämvikt under en transient, två
gånger med fel tecken, och därför gäller metoden "ingenting bedöms före
mättnad" (§9): floran ställer in sig på 75–140 år, och milstolpar utvärderas på
omkring 150 år med minst tre frön. Att ljuset skulle göra struktur dyrt och
storlek lönsamt (0061–0066), och att mognadströskeln skulle bromsa strukturen
(0066), är *Falsifierat* (§8).

> **Formler för referens.**
> - Selektionsgradienten: β ur `w_rel = α + Σ β_j · z_j + γ · log m`, z
>   standardiserade egenskaper, w överlevnad plus antal rekryter (10.5).
> - Fenotypen ur genomet: `fenotyp = lerp(min, max, sigmoid(x))`, x klämt
>   till ±2,5, alltså `u ∈ [0,076, 0,924]`.

---

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 19.1 | Liebigs tunna bredvid modellens tre tal (vuxenmassa, kväve, kol) och kolets egna minimum (ljus, vatten) | schema | 19.1, kapitel 17 | måste ritas |
| 19.2 | Vad som binder floran genom versionerna (vatten / ljus / näring) | diagram | tabellen i 19.1; `runs/p500/flora_500.png` (panel 6), KRONIKA 0279, 0293, 0295 | går att göra |
| 19.3 | Vad som binder per månad över året, och produktionen, mot Winglers form | diagram | tabellen i 10.6a (`runs/tgrind` finns inte längre; tal i dokumentet) | går att göra ur tabellen |
| 19.4 | Peacocks kurva f(T) och modellens saknade broms (förslaget 10.7) | diagram | `peacock-1975-I` tab. 3; tabellen i 10.7 | går att göra |
| 19.5 | Smith–Fretwells tangent: etableringen p mot förrådet för trängsel 0, 1, 2 och fitness p/m med optimum vid h | diagram | `phenotype.establish_p` | går att göra |
| 19.6 | Frömassans väg: 7 g → 157 g → 210–250 g, mot gräsfrön på milligram (logaritmisk axel) | diagram | 7.5, rapporten 3.2 | går att göra |
| 19.7 | Spridningskärnan: avståndsfördelningen `L · E^(1/0,7)` för några mödrar, och andelen i egen cell från mitten (32,9 %) mot från platsen (27,5 %) | diagram | `phenotype.dispersal_scale`; KRONIKA 0417 | går att göra |
| 19.8 | Plantorna på sina platser i sexhörningarna, ovanifrån | bild | `runs/bild3d/p0416/ovanifran.png` | finns |
| 19.9 | Dödsorsakerna före och efter 0295: ålder/röta mot svält, och etablerade | diagram | tabellen i 19.4; `runs/p0295/world_s*.jsonl` | går att göra |
| 19.10 | Röterisk och förväntad livslängd mot strukturandel och temperatur, med Lines median och spann | diagram | `phenotype.flora_lifespan`, `world._nedbrytningens_klimat`; `lines-2010` tab. 1 | går att göra |
| 19.11 | Lines U-kurva (dödlighet mot stamdiameter) som modellen saknar den stigande änden av | diagram | `lines-2010` fig. (avbildning kräver tillstånd) | måste ritas |
| 19.12 | De stående döda: årsgång i andel av skottet; bild av bruna strån | diagram + bild | `runs/c1/dod_prov.py`, `runs/c1/arstid3.py`; `runs/bild3d/dod-nara.png`, `dod-hog.png` | finns / går att göra |
| 19.13 | Westobys LHS-kub med modellens population som moln (höjd och frömassa varierar, SLA är ett plan) | diagram | `runs/p344/ny_s*.npz` (drag per planta) | går att göra |
| 19.14 | Den splittrande selektionen: β för strukturandel per vattenkvintil, från −0,076 till +0,047 | diagram | tabellen i 10.6; `runs/selektion/analys.py` | går att göra |
| 19.15 | Egenskaperna längs vattengradienten (rotandel, struktur, frömassa per kvintil), nästan platta | diagram | tabellen i 10.5; `runs/gradient/analys.py` | går att göra |

## Ännu inte i modellen

- **Tillväxtens temperatur** (Peacock, sink-begränsning; *Förslag*, 10.7) och
  förrådets golv.
- **Fröbank** med förlusttakt (*Förslag*, §10), frövila.
- **Etableringen där fröet landar** och rötterna som skivor (*Förslag*,
  10.12); därefter avvecklingen av `ESTABLISH_CROWD` (*Beslutat* som ordning:
  sist, en ändring per körning).
- **Storleksberoende dödlighet** (U-kurvans stigande ände), monokarpi
  (*Förslag*, 10.9 steg 3).
- **Vissnandet efter årstiden** (torka och kyla påskyndar), de döda som
  skugga och föda.
- **Syre i dränkta rötter, salt i havet** (*Förslag*, 10.10).
- **Bladekonomin, symbiotisk fixering, klonal tillväxt, bete som störning**
  som vägar till flera strategier (*Förslag*, 10.5, P6).
- **Könlig förökning hos floran.**
- **Ålder i `store.age`** för floran (A10), så att generationstiden går att
  läsa.

## Källor i kapitlet

- I refs/: `bloom-1985`, `wingler-2016`, `peacock-1975-I`, `peacock-1975-II`,
  `peacock-1975-III`, `peacock-1976`, `hoglind-2016`, `vergutz-2012`,
  `gill-2000`, `wright-2004`, `smith-1974`, `westoby-1998`, `jones-2014`,
  `loehle-1988` (inskannad; text via OCR i `runs/refs-text/`),
  `difilippo-2015`, `lines-2010`, `chave-2009`, `monsi-1953`,
  `running-2015`, `lloyd-1994`, `sierra-2015`, `falster-2003`,
  `givnish-1982`, `cleveland-1999`.
- Saknas och behövs: en källa för Liebigs minimilag (historiken), Grime om
  CSR (citeras bara via `westoby-1998`), Moles m.fl. 2005 om frömassa, Moles &
  Westoby 2004 om groddplantans överlevnad, Thomson m.fl. 2011 eller Katul
  m.fl. 2005 om spridningskärnor, Lande & Arnold 1983, Thomas 2013 om
  monokarpi, Iwasa m.fl. 1985, en källa för stående dött i gräsmark, och en
  källa för plantor per m² i tempererad gräsmark (A9).

---

*Motsägelser mellan grunddokumentet och koden, funna under sammanställningen
(för slutrapporten, inte för boken):*

- `docs/vaxternas-livscykel.md` §2 anger livslängden `6 · 40^s` månader; sedan
  0295 är `flora_lifespan` röteriskens invers (58–200 år vid 10 °C).
- §11 säger "Livslängd över 240 månader … finns inte"; röterisken ger
  700–2 400 månader.
- §3.2 skriver hasarden `dt / flora_lifespan` utan klimatfaktorn
  `_rot_klimat` som koden har.
- §7 (nuläget) och §13 (mätpunkterna) gäller tiden före 0266, med bland annat
  "plantorna dör av ålder" och "näringen binder 63 %".
- Docstringen i `_dispersal_system_flora` säger att halvmättnaden växer med
  "målcellens anspråkade area", men trängseln är `Σ min(1, m / B_K)` (§12).


---

# Kapitel 19 (plantans liv och död): källunderlag för fördjupningen

Sammanställt 6 december 2026. BibLaTeX-posterna står i `kap19.bib` i samma katalog (40 nya poster, alltså vid taket), läsnivåerna i `kap19.tsv`.

**Märkning.** [läst i fulltext] = jag har läst texten och talet står där jag anger. [läst sammanfattningen] = bara sammanfattningen (abstract) är läst, i OpenAlex. [bara bibliografiskt belagd] = posten är kontrollerad mot Crossref, men ingen text är läst. [ej verifierat mot källan] = gängse uppgift som jag inte har kunnat läsa i källan. [egen räkning] = härlett här ur lästa tal. [andra hand] = läst i en annan källa som återger den. Ingen källa är läst genom ett sammanfattande hämtverktyg; nivån `hamtverktyg` förekommer inte. Sökträffarnas egna sammandrag har bara använts för att hitta filer, aldrig som belägg.

**Återanvända nycklar** (finns redan, ingen ny post): `vanderploeg-1999`, `bloom-1985`, `smith-1974`, `westoby-1998`, `harper-1977`, `grime-1975` (Grime och Hunt), `poorter-1990` (Poorter och Remkes), `diaz-2016`, `loehle-1988`, `jones-2014`, `lines-2010`, `thomas-2013`, `elser-2007`, `cornwell-2008`, `wright-2004`. Nyckeln `adams-2017` är upptagen av en annan artikel (Adams, Zenil m.fl. i Scientific Reports); metaanalysen av trädens torkdöd heter därför `adams-2017b`.

**Om åtkomsten.** Fritt hämtbara var universitetsarkiv (Maryland, Alberta, Leiden, UC:s eScholarship), NERC:s NORA, OSTI, WSL:s DORA, Internet Archive, Darwin Online, Wood and Fiber Science, Nature Communications och några författarsidor. Spärrade för maskinell hämtning (Cloudflare eller 403) var Wiley, PNAS, PMC:s och Europe PMC:s pdf-visning, Smithsonians arkiv, UNM:s arkiv, Zürichs ZORA och Cedar Creek. Jag har inte försökt gå runt spärrarna. Europe PMC:s REST-gränssnitt gav fulltext som XML bara för artiklar i den öppna delmängden (`comita-2014`, `sallon-2020`, `brienen-2025`); PNAS-artiklarna (`moles-2005b`, `yashina-2012`, `nelsen-2016`, `mullerlandau-2010`, Levins och Culver 1971) ligger utanför den och är därför lästa bara i sammanfattning. Fem av de sparade filerna är författarmanus eller postprint, inte förlagets sättning (`bullock-2017`, `adams-2017b`, `floudas-2012`, `kahl-2017`; `lande-1983` är en inskannad kopia från en privat webbplats): hänvisningar till dem gäller avsnitt, tabell eller manusets rad, inte tryckt sida. Arbetsfilerna (text ur pdf:erna, Crossref- och OpenAlex-svaren) ligger under `k19/` i jobbkatalogen.

**Två varningar om OpenAlex.** Sammanfattningarna som OpenAlex ger för Harper, Lovell och Moore 1970 och för Scheffer och Cowling 1966 hör till helt andra artiklar (om habitatfragmentering respektive rotmikrober). De två är därför inte lästa alls och har ingen post.

---

## 1. Tillväxten: minimilagen, samlimitering och ränta på ränta

**Liebig mot fältförsöken.** Harpole m.fl. gick igenom 641 försök där kväve och fosfor tillsatts var för sig och tillsammans, i sötvatten, hav och på land (`harpole-2011`, sammanfattningen s. 852) [läst i fulltext]. De beskriver Liebigs lag med tunnans bräder och påpekar att den formulerades för enskilda grödor, inte för samhällen av många arter (s. 852). Utfallet: mer än hälften av försöken, 54 %, svarade synergistiskt, alltså mer på båda näringsämnena tillsammans än summan av svaren på vart och ett (s. 855–856). Strikt samlimitering fanns i 28 % av försöken: 114 svarade bara när båda tillsattes (*simultaneous*) och 65 svarade på vart och ett för sig (*independent*); 141 visade *serial limitation*, där det ena ämnet måste komma först och det andra sedan ger ytterligare svar (fig. 2 och s. 855–856). Det sista är Liebigs fall. Enheten är försök (ett samhälles biomassa), inte arter eller plantor, och gränsen för "svar" var en ökning på 38,5 % (s. 855). Andelen 28 % är 179 av 641 [egen räkning]; seriell begränsning är 22 % [egen räkning]. Begreppen bygger på Saito m.fl. 2008, som skiljer tre slag av samlimitering (oberoende, biokemiskt utbytbara, biokemiskt beroende) [läst sammanfattningen; ingen post]. `elser-2007` (finns) är datamängden bakom.

**Ränta på ränta.** Blackman visade 1919 att en växt vars bladyta växer med kroppen ökar sin torrvikt som ett kapital med ränta på ränta: "the plant in its increase of dry weight will follow the compound interest law" (`blackman-1919`, s. 353) [läst i fulltext]. Slutvikten beror på tre saker: fröets vikt, räntan och tiden (s. 354). Räntan kallade han *efficiency index* (s. 357); i dag heter den relativ tillväxthastighet. Hans exempel, räknade ur andras försök: en solros (*Helianthus macrophyllus giganteus*) med frö på 0,0241 g nådde 6,77 g på 32 dygn, vilket kräver 17,63 % per dygn; hampa 13,1 %, tobak 20,5 %, majs i vattenkultur 7,45 % per dygn (s. 356–357). En procentenhets skillnad i ränta fördubblar slutvikten på 69 dygn (s. 356). 17,63 % per dygn är en fördubbling på 3,9 dygn [egen räkning]. Talen är medelräntor över hela försöket, inte högsta takt.

**Vad gör en art snabbväxande?** Grime och Hunt mätte den högsta relativa tillväxthastigheten hos 132 arter från Sheffieldtrakten, två till fem veckor efter groningen i en näringsrik standardmiljö. Vedväxter och finbladiga gräs låg lågt, ettåriga högt; snabbväxande arter dominerade störda eller produktiva växtplatser och saknades nästan helt på stabila, magra. Artikeln slutar i tre strategier (konkurrent, ruderal, stresstålig), alltså triangelns första form (`grime-1975`) [läst sammanfattningen]. Spannet i tal (per vecka) står inte i sammanfattningen [ej verifierat mot källan]. `poorter-1990` saknar sammanfattning i OpenAlex; att bladarea per plantmassa förklarar skillnaden mer än fotosyntes per bladyta är [ej verifierat mot källan]. Lambers och Poorter 1992 är [bara bibliografiskt belagd; ingen post].

Källor: `harpole-2011`, `blackman-1919`, `grime-1975`, `poorter-1990`, `vanderploeg-1999`, `bloom-1985`, `elser-2007`.

---

## 2. Fröet: storlek mot antal

**Spannet.** Den lästa källan med belagda ändpunkter är `diaz-2016` (finns, fil i `refs/inkommande/`), tabell 1: spridningsenhetens massa hos fröväxter går från 3,0 × 10⁻⁴ mg (orkidén *Laelia undulata* och rotparasiten *Alectra vogelii*) till 2,05 × 10⁷ mg (dubbelkokosnöten *Lodoicea maldivica*), över 24 449 arter [läst i fulltext]. Det är 0,3 mikrogram till 20,5 kg, alltså 10,8 tiopotenser [egen räkning]. Orkidéernas ände bekräftas oberoende: kända frövikter 0,31–24 µg (`arditti-2000`, sammanfattningen s. 367) [läst i fulltext]. Moles m.fl. lade frömassan för 12 987 arter på fröväxternas släktträd; den största enskilda delningen var den mellan gömfröiga och nakenfröiga, och stora skiften i frömassa följde oftare skiften i växtform än i spridningssätt eller latitud (`moles-2005`) [läst sammanfattningen]. "Elva tiopotenser" står inte i sammanfattningen [ej verifierat mot källan]. Inom ett samhälle varierar frömassan över fem till sex tiopotenser (`mullerlandau-2010`) [läst sammanfattningen].

**Ängens milligram.** Salisbury vägde frön av den brittiska floran: medel för 70 arter från öppna växtplatser 0,00119 g, för 32 örter i bryn och buskmark 0,0044 g och för 27 skuggarter i skog 0,0137 g (`salisbury-1942`, kapitel I, tabell I–IV) [läst i fulltext; inskannad bok läst i teckentolkad text, sidnummer inte säkert avlästa]. Skuggarternas frön är alltså drygt tio gånger tyngre än de öppna markernas [egen räkning: 13,7/1,19].

**Hur många frön?** Salisburys räkningar, medel per planta: fingerborgsblomma 85 551 ± 7 104 (omkring 83 kapslar à 1 029 frön), kornvallmo 1 360 frön per kapsel och omkring 17 000 per planta (texten har på ett ställe 170 000, på ett annat 17 000; det senare stämmer med kapseltalet), rågvallmo 13 700 (`salisbury-1942`, artavsnitten) [läst i fulltext]. En enda kapsel av orkidén *Cycnoches chlorochilon* rymmer 4 000 000 frön à 3,6 µg, tillsammans 14,4 g (`arditti-2000`, s. 368, med hänvisning till tabell 2–3) [läst i fulltext].

**Avvägningen är nästan exakt.** Hos 47 vedartade arter i New South Wales, med nära 3 000 gångers spann i frömassa, förklarade frömassan ensam 72 % av variationen i fröantal per m² kronyta och år, med en log-log-lutning som inte skiljer sig från −1; reproduktionens totala massa per yta varierar alltså mycket mindre än frömassan. Kväve eller fosfor per frö förutsade antalet något bättre än torrvikten (83 och 78 %) (`henery-2001`) [läst sammanfattningen]. I svensk gräsmark: avvägningen stöds över 72 arter, 45 av 50 sådda arter var fröbegränsade, och rekryteringen i orörd grässvål ökade med frömassan (`jakobsson-2000`) [läst sammanfattningen].

**Vad det stora fröet köper.** Moles och Westobys syntes: inget samband mellan frömassa och överlevnad från frö till uppkommen groddplanta (P = 0,47, 33 arter); därefter överlever storfröiga arter bättre genom den tidiga etableringen (P = 0,006, 112 arter), men fördelen räcker inte för att väga upp småfröiga arters större antal per m² kronyta och år. En art med tio gånger tyngre frön skulle behöva mellan 8,8 veckor och "an implausible 4.2 years" av fortsatt högre överlevnad för att hinna ikapp. Slutsatsen: fördelen måste också komma i andra skeden, till exempel större krona och längre reproduktiv livstid (`moles-2004`) [läst sammanfattningen]. `westoby-1998` (s. 219 i filen i `refs/`) säger att fördelen gäller medan fröets förråd används [läst i fulltext]. Leishman m.fl. 2000 och Westoby m.fl. 1996 är lästa i sammanfattning men har ingen post.

Källor: `diaz-2016`, `arditti-2000`, `moles-2005`, `moles-2004`, `salisbury-1942`, `henery-2001`, `jakobsson-2000`, `mullerlandau-2010`, `smith-1974`, `westoby-1998`.

---

## 3. Spridningen

**Kärnorna är uppmätta.** Bullock m.fl. samlade 168 uppmätta spridningskärnor för 144 kärlväxtarter ur 107 arbeten och passade 11 funktioner till var och en (`bullock-2017`, sammanfattningen) [läst i fulltext, postprint]. Bäst passade den exponentiella potensfunktionen (ExP) och log-sech. Av 144 kärnor med god ExP-passning hade 117 formparametern b < 1, alltså tjock svans; normalfördelningen passade sämst (avsnittet "Fitting dispersal functions to 168 datasets"). Medianavstånd för de passade kärnorna (medel av medianerna, ExP; avsnittet "Generalised dispersal kernels" och tabell 3):

| grupp | medianavstånd |
|---|---|
| träd | 20,9 m |
| buskar | 3,05 m |
| örter och gräs | 0,38 m |
| ryggradsdjur (utom gnagare) | 22,5 m |
| vind, med vinge eller pappus | 8,75 m |
| gnagare | 5,45 m |
| myror | 0,87 m |
| ballistiskt | 0,45 m |
| vind, utan anordning | 0,20 m |

Talen är medianer per kärna (halva fröna faller närmare), inte längsta avstånd. Högre plantor sprider längre inom samma grupp; frömassan gav inget entydigt mönster. Hos örter gav vinge eller pappus inte längre spridning än ingen anordning. 43 % av datamängderna gäller spridning med ryggradsdjur och 100 av 168 skog, så urvalet är snett.

**Höjden, inte frömassan.** I 210 arter följde medelavståndet frömassan *positivt*: hundra gånger tyngre frö gav 4,5 gånger längre spridning (R² = 0,16). Höjden förklarade mycket mer: fem gånger högre planta gav 4,6 gånger längre spridning (R² = 0,54, 211 arter). Först när höjden hållits konstant spred småfröiga arter längre (lutning −0,130, 181 arter), och frömassan lade bara 2 % till förklaringsgraden (`thomson-2011`) [läst sammanfattningen].

**Reids paradox.** Clement Reid 1899, citerad hos Clark m.fl.: eken måste ha vandrat "fully six hundred miles, and this without external aid would take something like a million years" (`clark-1998`, s. 13) [läst i fulltext; Reid i andra hand]. Pollendiagrammen visar i stället 150–500 m per år i Europa och Nordamerika efter istiden (s. 13). Skellam ställde 1951 upp räkningen: om en ek ger R₀ = 10⁷ ollon under sitt liv, vilket spridningsavstånd krävs för 1 000 km på 300 generationer? Diffusion kräver ett medelavstånd som närmar sig 1 km, vilket är orimligt (s. 15). Lösningen är kärnans svans: sällsynta långa hopp styr frontens fart, och en tjocksvansad kärna ger en front som lämnar utposter framför sig (s. 15–18 och fig. 2–3). Skellam 1951 själv är [bara bibliografiskt belagd; ingen post]. Clark m.fl. 1999 (2Dt-kärnan: mindre frö än normalfördelningen utanför 5 m, mer bortom 30 m) är [läst sammanfattningen; ingen post].

**Janzen–Connell.** Hypotesen: fiender som är specialiserade på en art dödar frön och groddplantor nära modern och där arten står tätt, vilket lämnar plats åt andra arter (Janzen 1970, läst i sammanfattning, ingen post; Connell 1971 i andra hand). Metaanalysen: 63 artiklar med 154 försök (120 om avstånd, 34 om täthet; 95 tropiska, 59 tempererade) gav signifikant stöd för båda; verkan var starkare på groddplantor än på frön, tenderade att vara starkare på blötare platser och skilde sig *inte* mellan tropiker och tempererad zon (`comita-2014`, sammanfattningen och resultaten) [läst i fulltext]. Enheten är försök, och alla gäller överlevnad hos frö och groddplantor, inte vuxna träds täthet.

**Ridley** samlade 1930 allt känt om spridning i ett band. På Krakatau fanns tre år efter utbrottet 19 vindburna sporväxter, 5 fröväxter med plym eller lätta frön och 6 havsburna arter (`ridley-1930`, kapitel I) [läst i fulltext; teckentolkad text, sidan inte avläst].

Källor: `bullock-2017`, `thomson-2011`, `clark-1998`, `comita-2014`, `ridley-1930`.

---

## 4. Fröbanken

**Darwin** tog i februari tre matskedar slam under vattnet i kanten av en liten damm; torrt vägde det 6¾ uns. På sex månader drog han upp 537 plantor ur det: "and yet the viscid mud was all contained in a breakfast cup!" (`darwin-1859`, s. 386–387) [läst i fulltext, faksimilen]. Det är omkring 190 g torr jord och nära tre groddplantor per gram [egen räkning]. Hans ärende var fåglars spridning av sötvattensväxter, men försöket är det första tal på en fröbank som brukar citeras.

**Fyra slags fröbank.** Thompson och Grime tog jordprov (0–3 cm) var sjätte vecka på tio olika växtplatser kring Sheffield och urskilde fyra typer: två övergående (I och II, som utnyttjar luckor som uppstår förutsägbart med årstiden) och två bestående (III och IV, där en del frön är minst ett år gamla; IV ger förnyelse där störningen är oförutsägbar i tid och rum). Fröbankens artsammansättning stämde ofta inte med vegetationen ovanför: på vissa platser fanns stora bestående fröbanker av arter som var sällsynta eller saknades i beståndet (`thompson-1979`) [läst sammanfattningen].

**Hur länge?** Beals försök (nedgrävda flaskor, Michigan, start 1879): efter 120 år grodde 23 frön av *Verbascum blattaria* och två av en annan *Verbascum* (50 % groning för släktet), samt ett enda frö av *Malva rotundifolia* (2 %); plantorna var normala och satte frö (`telewski-2002`) [läst sammanfattningen]. Dadelpalmen: av 32 välbevarade forntida kärnor från Masada, Qumran och två wadier i Judeens öken grodde sex; tillsammans med den första ("Methuselah", rapporterad 2008) är de äldsta daterade till första–fjärde århundradet f.Kr., alltså omkring 2 000–2 400 år (`sallon-2020`, inledningen och avsnitten "Seed germination" och "Radiocarbon dating") [läst i fulltext]. Sallon m.fl. 2008 kallar i sammanfattningen kärnan för "this oldest, directly dated, viable seed" [läst sammanfattningen; ingen post]. *Silene stenophylla* ur permafrosten: 31 800 ± 300 år gammal, men det som växte var inte ett frö som grodde utan vävnad ur omogna frukter, uppdragen i vävnadsodling (`yashina-2012`) [läst sammanfattningen]. Det skiljer rekorden åt: det äldsta frö som grott är dadelkärnan.

**Groning som riskspridning.** Cohen 1966 visade i teorin att en ettårig växt i en osäker miljö bör låta bara en del av fröna gro varje år [andra hand, genom `venable-2007`; bara bibliografiskt belagd, ingen post]. Venable prövade det på 22 års demografi för 10 ökenannueller i Sonoraöknen: arter med större variation i reproduktiv framgång mellan år hade lägre genomsnittlig groningsandel, och de var också känsligast för regnet under växtsäsongen (`venable-2007`) [läst sammanfattningen]. Groningsandelarna i tal står inte i sammanfattningen [ej verifierat mot källan].

Källor: `darwin-1859`, `thompson-1979`, `telewski-2002`, `sallon-2020`, `yashina-2012`, `venable-2007`.

---

## 5. Etableringen

**Säkra platser.** Harper, Williams och Sagar sådde frö av groblad, losta, svinmålla och kål på jordytor där de lagt föremål, gjort gropar eller format mikrotopografi, och fann att ytans småmiljöer väljer mellan arterna och bestämmer antalet "'safe' germination sites"; tillgången på lämpliga mikroplatser kan därför reglera hur många plantor som etablerar sig och arternas inbördes mängd (`harper-1965`) [läst sammanfattningen]. Begreppet utvecklas i `harper-1977` (finns; inte läst här).

**Frö eller plats?** Turnbull, Crawley och Rees gick igenom såddförsök: omkring hälften av de försök där frö lades till en befintlig population visade fröbegränsning, oftare i tidiga successionsstadier. Där arten såddes in på platser där den saknades dök den upp på minst en plats i 53 % av studierna, men i de studier som följde både groddplantor och vuxna hade 64 % av platserna groddplantor och bara 23 % vuxna plantor: villkoren för etablering är strängare än för groning (`turnbull-2000`) [läst sammanfattningen]. Clarks metaanalys skärper det: de flesta arter är fröbegränsade, men verkan av tillsatt frö är liten och "most added seeds fail to recruit to the seedling stage", så etableringsbegränsningen är starkare än fröbegränsningen. Fröbegränsningen var större för storfröiga arter, i störda mikromiljöer och för arter med kortlivad fröbank (`clark-2007`) [läst sammanfattningen]. Andelen frön som blir plantor i tal står inte i sammanfattningarna [ej verifierat mot källan].

**Luckan.** Grubb hävdade 1977 att artrikedomen inte kan förstås ur de vuxna plantornas nischer: när en planta dör avgörs i luckan vem som ersätter den, och arterna skiljer sig nästan obegränsat i vad de kräver för att förnya sig (fröproduktion, spridning i rum och tid, groning, etablering, ungplantans utveckling). En växts nisch har fyra delar: växtplatsens, livsformens, fenologins och förnyelsens (*regeneration niche*) (`grubb-1977`) [läst sammanfattningen].

Källor: `harper-1965`, `harper-1977`, `turnbull-2000`, `clark-2007`, `grubb-1977`, `jakobsson-2000`.

---

## 6. Döden: svält, hydrauliskt haveri och livslängd

**Två vägar att dö av torka.** McDowell m.fl. ställde upp hypoteserna: en *isohydrisk* växt stänger klyvöppningarna tidigt, undgår hydrauliskt haveri men svälter på kol om torkan varar; en *anisohydrisk* håller öppet, tål torkan längre men arbetar med små marginaler och riskerar att ledningsbanorna fylls med luft (`mcdowell-2008`, sammanfattningen s. 719 och s. 726–727) [läst i fulltext]. Fallet: vid Los Alamos dog omkring 97 % av piñontallarna (16 av 484 överlevde) mellan 2000 och 2007, mot under 1 % av enarna (559 av 561 överlevde) (s. 721, fig. 2).

**Vad mätningarna sedan visade.** Adams m.fl. sammanställde 19 studier av 26 arter (34 fall): där ledningsförlusten var mätt vid döden var den minst 60 % i *alla* fall, i medel 84,3 %, och högre än hos kontrollträden i varje fall. Minskade kolhydratförråd var vanliga men inte allmänna: signifikant lägre i 48 % av fallen och 38 % av arterna, oftare hos barrträd (83 % av fallen) än hos lövträd, och ingen gemensam tröskel fanns (`adams-2017b`, manusets rad 101–105 och 163–194) [läst i fulltext, accepterat manus]. Hydrauliskt haveri är alltså det genomgående, kolsvälten ett inslag hos somliga. Enheten är fall (art gånger studie); ledningsförlust var mätt i 14 fall av 9 arter, så "alla" vilar på få arter. Underlaget gäller träd i torka, inte örter och inte skugga.

**Semelparitet.** Cole räknade 1954 ut att en ettårig art bara behöver ett frö mer per planta för att växa lika fort som en odödlig flerårig, vilket gjorde fleråriga växter till en gåta; Charnov och Schaffer löste den 1973 genom att skilja på ungas och vuxnas överlevnad: det krävs P/C fler avkommor, där P är den vuxnas och C den ungas årliga överlevnad (`young-1990`, fig. 2 s. 160) [andra hand; läst i fulltext hos Young; Cole och Charnov–Schaffer bara bibliografiskt belagda, ingen post]. Young prövade modellen på två lobelior på Mount Kenya. *Lobelia telekii* (torra lägen) blommar en gång och dör; *L. keniensis* (fuktiga lägen) blommar upprepat. Vid artgränsen ger den engångsblommande 3–4 gånger så många frön och 4–5 gånger så tung blomställning (s. 168). Överlevnaden mellan två blomningar hos den upprepat blommande var 0,966 i fuktigt läge, 0,878 i torrare och 0,64 i det torraste (s. 165). Med Youngs förenklade villkor B_s/B_i = 1/(1 − P^Z) (s. 167) krävs då 29, 8 respektive 2,8 gångers fruktsamhet för att engångsblomning ska löna sig [egen räkning]: bara i det torraste läget räcker tre till fem gånger. Tabell 1 (s. 157) anger att kortlivade engångsblommande arter satsar 2,2–5,3 gånger mer på reproduktion än upprepat blommande släktingar. `thomas-2013` (finns): monokarpi och polykarpi är två utfall av balansen mellan toppmeristemens bestämdhet och signalerna mellan källa och sänka; mutationer, telomerer och reparationskostnader verkar inte betyda mycket för växters livslängd [läst sammanfattningen].

**De äldsta.** Brienen m.fl. sammanställde högsta belagda ålder för 739 trädarter, främst ur årsringar. Två vägar leder till hög ålder: långsam tillväxt i karg miljö ("adversity begets longevity"), som barrträden följer, och produktiva, fuktiga miljöer, där lövträd blir äldst. Lövträdens medellivslängd är mindre än hälften av barrträdens. Texten nämner 5 000-åriga borsttallar och 2 000-åriga enar vid trädgränsen (`brienen-2025`, sammanfattningen, inledningen och diskussionen) [läst i fulltext]. Currey 1965 beskriver en 4 900-årig borsttall på Wheeler Peak [läst sammanfattningen; ingen post]. Den exakta rekordåldern för ett levande, daterat träd är [ej verifierat mot källan]. Silvertown, Franco och Perez-Ishiwara 2001 gick inte att nå (tidskriften kräver prenumeration) och har ingen post.

**Loehle, läst om.** `loehle-1988` (fil i `refs/`), s. 213–214: de långsammast växande lövträden blir nästan tre gånger så gamla som de snabbaste (190 mot 68 år, typisk livslängd; tabell 2). Men vedens rötresistens förutsade livslängden bara hos barrträd (klass 1: 274 år, klass 3: 465 år, P < 0,1); "There was no difference for angiosperms". Loehle påpekar själv att rötresistens mäter det passiva försvaret, inte det aktiva (kompartmentaliseringen) [läst i fulltext, teckentolkad text i `runs/refs-text/`]. Tabellens rader för björkarna gick inte att läsa ur teckentolkningen; vitek (*Quercus alba*) har typisk livslängd 300 och högsta 600 år.

Källor: `mcdowell-2008`, `adams-2017b`, `young-1990`, `thomas-2013`, `brienen-2025`, `loehle-1988`, `jones-2014`, `lines-2010`.

---

## 7. Rötan

**Björk och ek, uppmätt.** Kahl m.fl. lade ut stockar av 13 trädslag på 30 ytor i tre tyska regioner och mätte densitetsförlusten efter 6,5 år (`kahl-2017`, sammanfattningen, avsnitt 3.1 och bilagans tabell A3-1 och A3-2) [läst i fulltext, accepterat manus]:

| trädslag | nedbrytningstakt k, per år | kärnved |
|---|---|---|
| avenbok | 0,077 | nej |
| bok | 0,065 | nej |
| asp och poppel | 0,051 | nej |
| lönn | 0,050 | nej |
| björk (*Betula pendula*) | 0,037 | nej |
| gran | 0,035 | — |
| ek (*Quercus robur*, *Q. petraea*) | 0,021 | ja |
| ask | 0,019 | ja |
| tall | 0,016 | — |
| lärk | 0,004 | — |
| douglasgran | 0,002 | — |

Lövträd i medel 0,046 ± 0,021 per år (9 släkten), barrträd 0,014 ± 0,016 (4 släkten). Takten föll med kärnved, ligninhalt, extraktivhalt och fenolhalt och steg med enzymaktivitet och med svamparnas och skalbaggarnas mångfald. Björkstocken bryts alltså ned knappt dubbelt så fort som ekstocken, inte tio gånger; uppehållstiden till 95 % förlust (3/k, artikelns eget mått) blir omkring 80 år för björk och 140 för ek [egen räkning]. Bok och avenbok ruttnar fortare än björk. Mätningen gäller död ved på marken, efter bara 6,5 år (artikeln varnar för att takterna ändras), och ekens tal blandar splint och kärna. Kahl nämner att ekens fenoler och tanniner hämmar rötsvampar och att EN 350-2 klassar trädslag med tydlig kärnved som mer resistenta (inledningen).

**Kärnveden.** Taylor, Gartner och Morrell: kärnveden är död ved mitt i stammen, ofta impregnerad med extraktivämnen som ger rötresistens; splintens naturliga beständighet är i regel låg hos alla arter. Hos ek avtar ellagitanninerna från splintgränsen in mot märgen. Kärnveden bär lite av stammens last, och ihåliga träd står länge. "many long-lived species have durable heartwood, but some do not (e.g., Picea sitchensis)"; sådana arter kan i stället ha aktivt försvar i splintens levande celler (`taylor-2002`, s. 589–591, 597 och 599) [läst i fulltext]. Scheffer och Cowling 1966 är klassikern som Taylor bygger på [andra hand; ingen post, se varningen ovan].

**Världen.** Metaanalys av 36 studier från alla skogklädda kontinenter: barrved bryts genomgående ned långsammare än lövved på samma plats, och hos lövträd följer takten vedens kväve, fosfor och C:N (`weedon-2009`) [läst sammanfattningen]. Harmon m.fl. 1986 är [bara bibliografiskt belagd; ingen post].

**Vitröta, brunröta och kolet.** Vitrötesvampar bryter ned alla cellväggens delar, också ligninet; brunrötesvampar omvandlar ligninet men bryter inte ned det nämnvärt. Floudas m.fl. jämförde 31 svampgenom: vitrötesvamparna har 5–26 gener för ligninnedbrytande klass II-peroxidaser, brunrötesvamparna inga; den gemensamma förfadern till Agaricomycetes var en vitrötesvamp, och molekylklockan lägger det första ligninnedbrytande manganperoxidaset vid omkring 295 miljoner år sedan, vilket sammanfaller med att kolbildningen avtog vid karbons slut. Författarna föreslår att nedgången "was caused, at least in part" av detta (`floudas-2012`, manusets sammanfattning och slutstycken) [läst i fulltext, accepterat manus]. Nelsen m.fl. avvisar hypotesen: ligninnedbrytande svampar kan ha funnits före karbon, lignin bryts också ned av andra svampar och bakterier, en stor del av karbons kol består av *olignifierad* bark från lummerträd, kol ansamlades lika fort genom skiftena mellan ligninfattig och ligninrik flora, och spår av röta finns i allt organiskt material som legat i luft. Kolet förklaras i stället av ständigt våta tropiker och stora sedimentationsbäcken när Pangea sattes ihop (`nelsen-2016`) [läst sammanfattningen].

Källor: `kahl-2017`, `taylor-2002`, `weedon-2009`, `floudas-2012`, `nelsen-2016`, `cornwell-2008`.

---

## 8. Strategier som uppstår

**Triangeln.** Grime 1977: tre primära strategier. Konkurrenten råder i produktiv, föga störd vegetation; den stresståliga i ständigt improduktiva miljöer; ruderalen i hårt störda men potentiellt produktiva. Triangeln sägs kunna förenas med r- och K-selektionen (`grime-1977`) [läst sammanfattningen]. Den globala kalibreringen: tre bladmått (bladarea, bladets torrsubstanshalt, specifik bladarea) för 3 068 kärlväxter ur 198 familjer, sex kontinenter och 14 biom ger varje art en plats i triangeln. Inga ruderala trädarter finns, åtminstone i Europa; vedväxter ligger mellan C och S (`pierce-2017`, sammanfattningen s. 444 och inledningen) [läst i fulltext]. Strategin räknas alltså i dag ur bladet, samma axel som modellen håller fast (kapitlets "Leaf area per mass is fixed").

**r och K.** MacArthur och Wilson 1967 och Pianka 1970 är [bara bibliografiskt belagda; ingen post]. Kritiken: teorin var inte tillräckligt skarp för att kunna prövas med avgörande försök (Stearns 1977), och i början av 1980-talet hade den ersatts av demografiska modeller byggda på åldersspecifik dödlighet; täthetsberoende, resurstillgång och fluktuationer lever kvar inom dem (Reznick m.fl. 2002) [båda lästa i sammanfattning; ingen post].

**Samexistens.** Chesson skiljer *utjämnande* mekanismer, som minskar skillnaden i medelfitness mellan arter, från *stabiliserande*, som gör att en art hämmar sig själv mer än den hämmar andra. "Stabilizing mechanisms are essential for species coexistence"; utjämning ensam ger bara långsam förlust (`chesson-2000`) [läst sammanfattningen]. Adler, HilleRisLambers och Levine förklarar: kännetecknet på stabilisering är att en arts tillväxt per individ sjunker när dess andel av samhället ökar, alltså negativt frekvensberoende; resursdelning, olika klimattålighet och artspecifika fiender är exempel, och neutralteorin är specialfallet utan stabilisering och med lika fitness (`adler-2007`, s. 95–96 och fig. 1) [läst i fulltext]. Janzen–Connell (avsnitt 3) är en sådan mekanism.

**Två avvägningar kring fröet.** Konkurrens mot kolonisation: i en modell med grannkonkurrens och slumpvis spridning kan obegränsat många arter samexistera på en enda resurs, om den sämre konkurrenten sprider sig bättre (Tilman 1994, efter Levins och Culver 1971) [lästa i sammanfattning; ingen post]. Muller-Landau menar att belägg saknas för den mekanismen hos frön och föreslår tålighet mot fruktsamhet: storfröiga arter vinner alla stressade etableringsplatser (skugga, torka) och en del av de gynnsamma, småfröiga vinner de flesta gynnsamma genom antal. Det kräver att etableringsplatserna skiljer sig i stress (`mullerlandau-2010`) [läst sammanfattningen].

**Att mäta selektion.** Lande och Arnold: "the vector of partial regression coefficients of individual relative fitness on the characters" är den riktade selektionsgradienten β (`lande-1983`, s. 1213); den krökta gradienten γ, ur en kvadratisk regression, mäter stabiliserande (negativ) eller disruptiv (positiv) selektion. Poängen är korrelerade egenskaper: regressionen skiljer direkt selektion på en egenskap från den som följer med via en annan (s. 1210). Standardiserade gradienter fås med egenskaperna i standardavvikelser och fitness relativ (s. 1219) [läst i fulltext]. Hur stark är selektionen i naturen? 63 studier av 62 arter, över 2 500 skattningar: |β| är exponentialfördelad med medianen 0,16; |γ| har medianen 0,10 och är symmetrisk kring noll, så stabiliserande selektion är inte vanligare än disruptiv. De flesta studier hade under 135 individer (`kingsolver-2001`) [läst sammanfattningen]. Uppföljningen bekräftar medianen omkring 0,16 (`kingsolver-2012`, avsnittet "Patterns of directional selection"; författarens kopia saknar tryckta sidnummer) och lägger till förbehållen: omkring 90 % av variationen i riktad selektion mellan år kan vara stickprovsfel, och det finns litet stöd för att selektionens riktning växlar i tiden i de flesta populationer [läst i fulltext].

Källor: `grime-1977`, `grime-1975`, `pierce-2017`, `chesson-2000`, `adler-2007`, `mullerlandau-2010`, `lande-1983`, `kingsolver-2001`, `kingsolver-2012`, `comita-2014`.

---

## Nycklar, läsnivå och sparade filer

| nyckel | läsnivå | pdf sparad i `refs/inkommande/` |
|---|---|---|
| `harpole-2011` | fulltext | ja (förlagets pdf, Marylands arkiv) |
| `blackman-1919` | fulltext | ja (Internet Archive) |
| `arditti-2000` | fulltext | ja (eScholarship; inskannad, 10 MB) |
| `bullock-2017` | fulltext | ja (postprint, NORA) |
| `clark-1998` | fulltext | ja (Albertas arkiv) |
| `comita-2014` | fulltext | nej (läst som XML ur PMC; pdf spärrad) |
| `mcdowell-2008` | fulltext | ja |
| `adams-2017b` | fulltext | ja (accepterat manus, OSTI) |
| `floudas-2012` | fulltext | ja (accepterat manus, OSTI) |
| `kahl-2017` | fulltext | ja (accepterat manus med bilagor, DORA) |
| `pierce-2017` | fulltext | ja (Leidens arkiv) |
| `lande-1983` | fulltext | ja (inskannad kopia, privat webbplats) |
| `taylor-2002` | fulltext | ja (tidskriften) |
| `salisbury-1942` | fulltext | ja (Internet Archive, 24 MB; läst i teckentolkad text) |
| `darwin-1859` | fulltext | ja (Darwin Online, faksimil utan textlager, 91 MB) |
| `ridley-1930` | fulltext | nej (teckentolkad råtext läst; pdf:en hos Internet Archive är 108 MB) |
| `kingsolver-2012` | fulltext | ja (författarens kopia) |
| `adler-2007` | fulltext | ja (författarens kopia) |
| `young-1990` | fulltext | ja (författarens kopia) |
| `brienen-2025` | fulltext | ja (open access) |
| `sallon-2020` | fulltext | nej (läst som XML ur Europe PMC; pdf spärrad) |
| `moles-2004` | sammanfattning | nej (fri hos Wiley, spärrad) |
| `moles-2005` | sammanfattning | nej |
| `henery-2001` | sammanfattning | nej |
| `jakobsson-2000` | sammanfattning | nej |
| `thomson-2011` | sammanfattning | nej |
| `thompson-1979` | sammanfattning | nej |
| `telewski-2002` | sammanfattning | nej (fri hos Wiley, spärrad) |
| `yashina-2012` | sammanfattning | nej (fri i PMC, spärrad) |
| `venable-2007` | sammanfattning | nej (författarens sida svarade inte) |
| `harper-1965` | sammanfattning | nej |
| `turnbull-2000` | sammanfattning | nej |
| `clark-2007` | sammanfattning | nej |
| `grubb-1977` | sammanfattning | nej |
| `nelsen-2016` | sammanfattning | nej (fri i PMC och hos Smithsonian, spärrad) |
| `mullerlandau-2010` | sammanfattning | nej (fri i PMC och hos Smithsonian, spärrad) |
| `chesson-2000` | sammanfattning | nej |
| `kingsolver-2001` | sammanfattning | nej |
| `grime-1977` | sammanfattning | nej |
| `weedon-2009` | sammanfattning | nej |

Summa: 40 nya nycklar, 21 lästa i fulltext och 19 i sammanfattning; ingen post är bara bibliografiskt belagd. 18 pdf:er sparade. Av befintliga nycklar är `diaz-2016`, `loehle-1988` och `westoby-1998` lästa om i filerna i `refs/`, och `grime-1975` och `thomas-2013` i sammanfattning.

**Belagda mot Crossref men utan post (taket).** De nämns i underlaget och kan läggas till om texten citerar dem. DOI:erna är kontrollerade mot Crossref 6 december 2026; läsnivån står inom parentes.

| arbete | DOI | läst |
|---|---|---|
| Saito, Goepfert och Ritt 2008, Limnol. Oceanogr. 53(1):276–290 | 10.4319/lo.2008.53.1.0276 | sammanfattning |
| Lambers och Poorter 1992, Adv. Ecol. Res. 23:187–261 | 10.1016/S0065-2504(08)60148-8 | post |
| Moles m.fl. 2005, PNAS 102(30):10540–10544 | 10.1073/pnas.0501473102 | sammanfattning |
| Leishman, Wright, Moles och Westoby 2000, i Fenner (red.), Seeds, s. 31–57 | 10.1079/9780851994321.0031 | sammanfattning |
| Westoby, Leishman och Lord 1996, Phil. Trans. R. Soc. B 351:1309–1318 | 10.1098/rstb.1996.0114 | sammanfattning |
| Harper, Lovell och Moore 1970, Annu. Rev. Ecol. Syst. 1:327–356 | 10.1146/annurev.es.01.110170.001551 | post |
| Nathan och Muller-Landau 2000, TREE 15(7):278–285 | 10.1016/S0169-5347(00)01874-7 | post |
| Clark, Silman, Kern och Macklin 1999, Ecology 80(5):1475–1494 | 10.1890/0012-9658(1999)080[1475:SDNAFP]2.0.CO;2 | sammanfattning |
| Nathan m.fl. 2002, Nature 418:409–413 | 10.1038/nature00844 | post |
| Tackenberg 2003, Ecol. Monogr. 73(2):173–189 | 10.1890/0012-9615(2003)073[0173:MLDOPD]2.0.CO;2 | post |
| Skellam 1951, Biometrika 38(1–2):196–218 | 10.1093/biomet/38.1-2.196 | post |
| Janzen 1970, Am. Nat. 104(940):501–528 | 10.1086/282687 | sammanfattning |
| Sallon m.fl. 2008, Science 320(5882):1464 | 10.1126/science.1153600 | sammanfattning |
| Cohen 1966, J. Theor. Biol. 12(1):119–129 | 10.1016/0022-5193(66)90188-3 | post |
| Cole 1954, Q. Rev. Biol. 29(2):103–137 | 10.1086/400074 | post |
| Charnov och Schaffer 1973, Am. Nat. 107(958):791–793 | 10.1086/282877 | post |
| Currey 1965, Ecology 46(4):564–566 | 10.2307/1934900 | sammanfattning |
| Harmon m.fl. 1986, Adv. Ecol. Res. 15:133–302 | 10.1016/S0065-2504(08)60121-X | post |
| Scheffer och Cowling 1966, Annu. Rev. Phytopathol. 4:147–168 | 10.1146/annurev.py.04.090166.001051 | post |
| Grime 1974, Nature 250:26–31 | 10.1038/250026a0 | post |
| Pianka 1970, Am. Nat. 104(940):592–597 | 10.1086/282697 | post |
| Stearns 1977, Annu. Rev. Ecol. Syst. 8:145–171 | 10.1146/annurev.es.08.110177.001045 | sammanfattning |
| Reznick, Bryant och Bashey 2002, Ecology 83(6):1509–1520 | 10.1890/0012-9658(2002)083[1509:RAKSRT]2.0.CO;2 | sammanfattning |
| Tilman 1994, Ecology 75(1):2–16 | 10.2307/1939377 | sammanfattning |
| Levins och Culver 1971, PNAS 68(6):1246–1248 | 10.1073/pnas.68.6.1246 | sammanfattning |

Inte kontrollerade alls: Connell 1971 (kapitel i den Boer och Gradwell, *Dynamics of Populations*; sedd bara i referenslistan hos `comita-2014`), MacArthur och Wilson 1967, Silvertown m.fl. 2001 (Evol. Ecol. Res. 3:393–412 enligt tidskriftens sida, inte läst).

---

## Kapitlets `\note{...}`

| rad | not | läge | nyckel |
|---|---|---|---|
| 28 | source needed: the law of the minimum | löst: `vanderploeg-1999` för Sprengel och Liebig (som i kapitel 16); tunnbilden och lagens räckvidd står också hos `harpole-2011` (s. 852) | `vanderploeg-1999`, `harpole-2011` |
| 93–94 | fresh measurement needed (500-årskörningen) | ingen källfråga; väntar på körningen | — |
| 117–118 | seed mass and seedling survival; range of seed mass | löst: överlevnaden ur `moles-2004` (med förbehållet att fördelen inte räcker); spannet ur `diaz-2016` tabell 1 (0,3 µg till 20,5 kg) och `arditti-2000`; milligrammen ur `salisbury-1942` | `moles-2004`, `diaz-2016`, `arditti-2000`, `salisbury-1942`, `moles-2005` |
| 182–183 | dispersal kernels | löst: `bullock-2017` (168 kärnor, tjocka svansar, medianer per grupp), `thomson-2011` (höjd mot frömassa), `clark-1998` (svansens betydelse) | `bullock-2017`, `thomson-2011`, `clark-1998` |
| 187–188 | safe sites and seedling establishment | löst på sammanfattningsnivå: `harper-1965` (begreppet), `turnbull-2000` och `clark-2007` (frö mot plats), `grubb-1977` (luckan); `harper-1977` finns | `harper-1965`, `turnbull-2000`, `clark-2007`, `grubb-1977` |
| 244 | source needed for birch and oak specifically | löst för vedens röta: `kahl-2017` (björk 0,037, ek 0,021 per år; ek har kärnved, björk inte) och `taylor-2002`. Inte löst för livslängden: björkarnas rader i `loehle-1988` gick inte att läsa, och "dead of rot within a century" är obelagt. Se också punkt 6 i listan nedan | `kahl-2017`, `taylor-2002`, `loehle-1988` |
| 314–315 | state the interval | ingen källfråga | — |
| 331–333 | monocarpic senescence; thomas-2013 not yet read | löst: `young-1990` (fulltext) ger Cole och Charnov–Schaffer och ett fältprov; `thomas-2013` nu läst i sammanfattning | `young-1990`, `thomas-2013` |
| 341–342 | Grime's CSR scheme | löst: `grime-1977` (sammanfattning), `pierce-2017` (fulltext), `grime-1975` (triangelns första form) | `grime-1977`, `pierce-2017`, `grime-1975` |
| 346–347 | coexistence theory | löst: `chesson-2000` (sammanfattning) och `adler-2007` (fulltext); meningen bör formuleras om, se punkt 9 nedan | `chesson-2000`, `adler-2007` |
| 349–350 | Lande and Arnold 1983 | löst: `lande-1983`, s. 1213 (definitionen) och 1219 (standardiseringen) | `lande-1983`, `kingsolver-2001`, `kingsolver-2012` |

---

## Ställen där kapitlets text säger något som källorna inte stöder

1. **Rad 114–115: "Large seeds give seedlings that survive shade, drought and competition better; small seeds reach more places."** Första halvan stöds (`moles-2004`, `westoby-1998`), men `moles-2004` visar att fördelen är för liten för att väga upp antalet och att den saknas helt mellan frö och uppkommen groddplanta. Andra halvan stämmer i antal, inte i avstånd: storfröiga arter sprids i medel *längre* (`thomson-2011`).
2. **Rad 183–185: "That large seeds fall near their mother is a syndrome built by selection rather than a physical necessity".** Premissen håller inte över arter: hundra gånger tyngre frö går med 4,5 gånger längre medelavstånd, eftersom stora frön sitter på höga växter (`thomson-2011`). Meningen bör utgå från höjden. Modellens svaga negativa verkan av frömassan (exponent −1/6) ligger däremot nära Thomsons lutning −0,130 med höjden konstanthållen [egen räkning; bara sammanfattningen läst].
3. **Rad 179–183 och 218: "The shape of the kernel and its scale have no source."** Formen har nu stöd: modellens sträckta exponential med exponent 0,7 hör till samma familj som den exponentiella potensfunktionen med b < 1, den form som passade 117 av 144 kärnor (`bullock-2017`). Skalan har det inte: modellens median på 10 m passar vindspridda trädfrön med vinge (8,75 m) men är 26 gånger längre än medianen för örter och gräs (0,38 m) [egen räkning]. Att höjden vid frigöringen avgör stöds starkt (`bullock-2017`, `thomson-2011`), vilket talar för att läsa skottets höjd i stället för vuxenmassan.
4. **Rad 23–28: "Add more of anything else and nothing happens."** Så lyder lagen, men i 641 fältförsök svarade 54 % synergistiskt på kväve och fosfor tillsammans, och bara 22 % följde det seriella mönster som Liebig beskriver (`harpole-2011`). Stycket om Bloom, Chapin och Mooney kan få detta som empiriskt stöd.
5. **Rad 253–256: "The other road to death is starvation."** För skuggade groddplantor är kolsvält den rimliga vägen. För torka säger mätningarna något annat: ledningsförlusten var minst 60 % i alla fall, kolsvält syntes i knappt hälften (`adams-2017b`). Modellens plantor dör av torka bara genom kolet (kapitlets egen mening på rad 223–225 att de "starve of drought"), alltså genom den väg som har svagast stöd. Det hör hemma bland friheterna.
6. **Rad 236–246 och 262–264: rötresistensen som nyckeln till lövträdens livslängd ("as Loehle argued").** `loehle-1988`, s. 213: rötresistens förutsade livslängden hos barrträd men "There was no difference for angiosperms"; det som höll för lövträd var tillväxttakten (190 mot 68 år). Björk mot ek är dessutom ingen ytterlighet i rötan: ekstocken bryts ned knappt hälften så fort som björkstocken, och bok och avenbok fortare än björk (`kahl-2017`). `taylor-2002` påpekar att långlivade arter med föga beständig kärnved finns. Modellens koppling mellan förnans nedbrytbarhet och den levande plantans risk är alltså en hypotes med stöd hos barrträd, inte ett belagt samband.
7. **Rad 8–10: "A birch seedling … dead of rot within a century. An oak … may still stand in four hundred years."** Ekens 300–600 år stöds av `loehle-1988` (vitek). Björkens sekel och dödsorsaken är inte belagda i någon läst källa.
8. **Rad 115–117: "Seed mass spans more than ten orders of magnitude".** Stämmer: 10,8 tiopotenser (`diaz-2016`). "Four or five orders of magnitude heavier than those of any meadow plant" (rad 155–156) stämmer mot medlet 1,19 mg [egen räkning: 5,2 tiopotenser], men "any" är för starkt; gräsmarkens ärtväxter har frön på tiotals milligram [ej verifierat mot källan].
9. **Rad 344–347: "they must in general win in different places or at different times, on a scale larger than dispersal, or the rare must have an advantage."** Hos Chesson är fördelen som sällsynt inte ett alternativ till de två första utan det gemensamma villkoret: stabiliserande mekanismer "are essential", och att vinna på olika platser eller tider är sätt att få dem (`chesson-2000`, `adler-2007`). "Or" bör bli "so that". Villkoret om spridningens skala står inte i de lästa texterna [ej verifierat mot källan].
10. **Rad 363–366 och figur 19-14: "disruptive selection".** I Lande och Arnolds mening är disruptiv selektion en positiv krökning γ inom en population (`lande-1983`). Det kapitlet beskriver, riktad selektion med olika tecken i olika miljöer, är rumsligt varierande riktad selektion. Och talen: −0,076 och +0,047 är små mot naturens median |β| = 0,16 (`kingsolver-2001`), om modellens gradienter är standardiserade på samma sätt, vilket bör anges. Det stärker kapitlets slutsats om svag selektion och drift.
11. **Rad 330–331: "no plant dies of putting everything into one crop of seed, so the difference between annuals and perennials cannot arise."** Stöds, och kan skärpas: villkoret är känt. Engångsblomning lönar sig när den ger 1/(1 − P^Z) gånger fler frön, och fältvärdet för vinsten är tre till fem gånger (`young-1990`). I en modell där 83 % av plantorna överlever året (rad 211) krävs nära sex gånger [egen räkning: 1/(1 − 0,83), med blomning varje år].
12. **Rad 201: "There is no seed bank."** En frihet som saknas i listan på rad 218–225 annat än som "no dormancy". Källorna gör den tyngre: fröbanken stämmer ofta inte med vegetationen ovanför (`thompson-1979`), och groningsandelen är själv ett selekterat drag (`venable-2007`).

Det som stämmer och får stöd: Smith och Fretwells avvägning (lutningen −1 hos `henery-2001`), att stora frön hör till skuggan (`salisbury-1942`: tio gånger tyngre hos skuggarter), kärnans tjocka svans, att etableringen är trängre än groningen (`turnbull-2000`, `clark-2007`), att tillväxttakt och livslängd står mot varandra (`loehle-1988`, `brienen-2025`), och triangelns tre hörn.

---

## Påståenden jag inte lyckades belägga

1. "Elva tiopotenser" hos Moles m.fl. 2005 (Science eller PNAS); talet 10,8 är räknat ur `diaz-2016`.
2. Grime och Hunts spann i högsta relativa tillväxthastighet (tal per vecka) och Poorter och Remkes resultat; Lambers och Poorter 1992 oläst.
3. Saitos tre slag av samlimitering i detalj (bara sammanfattningen); Sperfeld m.fl. 2012 är hämtad men gäller betande djurplankton och togs inte med.
4. Smith och Fretwell utöver det som redan står i kapitlet; Harper, Lovell och Moore 1970 oläst.
5. Sidnummer i `salisbury-1942` och `ridley-1930` (teckentolkad text). Salisburys tal för kornvallmo är motsägande i texten (170 000 och 17 000).
6. Spridning: Nathan och Muller-Landau 2000, Nathan m.fl. 2002 (uppvindar), Tackenberg 2003 (fallhastighet) och Skellam 1951 är olästa. Inga tal för fallhastighet är belagda.
7. Reids egen text (1899); citatet är Clarks.
8. Janzen 1970 utöver sammanfattningen; Connell 1971 inte ens bibliografiskt kontrollerad.
9. Beals försök efter 2002 (senare uppgrävningar) och årtalet 1879 för starten [ej verifierat mot källan]. Sallon 2008 i original.
10. Cohen 1966 i original; Venables groningsandelar i tal.
11. Andelen frön som blir etablerade plantor, i tal (står inte i sammanfattningarna hos `turnbull-2000` och `clark-2007`).
12. Cole 1954 och Charnov och Schaffer 1973 i original (återgivna efter `young-1990`).
13. Den äldsta daterade borsttallens exakta ålder; `brienen-2025` säger "5000 year old", Curreys sammanfattning 4 900.
14. Silvertown, Franco och Perez-Ishiwara 2001.
15. Björkens livslängd (Loehles tabell oläslig i teckentolkningen; pdf:en finns i `refs/` och kan läsas för hand).
16. Weedons tal per art och Harmon m.fl. 1986; Scheffer och Cowling 1966 i original.
17. Vitröta och brunröta hos björk respektive ek specifikt; ekens tanninhalt i tal.
18. MacArthur och Wilson 1967, Pianka 1970, Grime 1974 i original.
19. Chessons villkor i formler och villkoret om spridningens skala; Tilman 1994 och Levins och Culver 1971 utöver sammanfattningarna.
20. Kingsolver 2001 utöver sammanfattningen (fördelningens svans, urvalet per egenskapstyp).
