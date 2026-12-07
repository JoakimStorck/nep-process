# CLAUDE.md — nep-process

Agentbaserad evolutionssimulator: flora och fauna som organismer i en
gemensam SoA-store (`organism_store.py`), världspass för näring, vatten och
temperatur (`world.py`), fasbaserad exekvering i `population.py`, numba-kärna
för floratillväxten i `flora_growth.py`. Allt arbete, alla kommentarer,
commitmeddelanden och dokument skrivs på svenska.

## Var planen finns

- `TODO.md` är **arbetsplanen** och inget annat: läget, arbetspaketen i
  ordning (P1, P2 …), beslut som väntar på användaren, det som är parkerat,
  och de öppna punkterna sorterade. Den hålls kort och uppdateras när ett
  paket avslutas, ändras eller får ett beslut. Historik hör inte hemma där.
- `KRONIKA.md` är **historiken och patchloggen** (hette TODO.md till 29
  november 2026). Under Steg 7 står en tabell med en rad per ändring i
  stigande ordning, där de öppna punkterna (`—` i första kolumnen) står sist
  efter de klara. Därefter följer en sektion per ändring, nyaste överst. En
  ändring är inte klar förrän dess rad och sektion finns där. En ny öppen
  punkt får en rad i krönikan och sorteras samtidigt in i TODO.md.
  Städcommits som bara rör arbetsordningen (CLAUDE.md, `.gitignore`) får
  ingen rad.
- Raden bär patchnumret i första kolumnen (överstruket när den är klar),
  och sektionsrubriken bär numret inom parentes: `### Kort rubrik (0201)`.
- `refs/` har källorna i fulltext (pdf, ignoreras av git via `*.pdf`),
  namngivna `förstaförfattare-år.pdf`; `refs/README.md` är listan och regeln.
  Grunddokumenten hänvisar till filen vid sidan av den bibliografiska
  uppgiften, och tal som läses ur en källa märks med var de står (ekvation,
  tabell eller avläst ur figur).
- `rapporter/` har försöksrapporter i IMRAD-form, namngivna
  `ÅÅÅÅ-MM-DD-ämne.md`. En rapport beskriver ett försök och dess utfall och
  kan föreslå åtgärder, men den är inte gällande sanning. Det som håller
  förs in i grunddokumentet och åtgärderna i TODO.md.
- `ideer/` har idédokument: tankar som inte är beslutade att genomföras.
  De är varken plan eller sanning och får ingen rad i TODO.md eller
  KRONIKA.md. Det som beslutas flyttas in i grunddokumentet för sitt område
  och arbetet in i TODO.md.
- `patches/` är arkivet med de gamla patch- och difffilerna. Den ignoreras
  av git; historiken finns i git-loggen.
- `docs/` har **ett grunddokument per område**, och det är den gällande
  sanningen. Där ett annat dokument, en kommentar eller en äldre TODO-sektion
  säger något annat gäller grunddokumentet:

  | område | grunddokument |
  |---|---|
  | mark, geologi, vatten, näringens fysiska väg | `docs/geologin-och-vattnet.md` |
  | världen: skala, tid, kadensklasser, rand, region | `docs/varldens-skala.md` |
  | scenariofilen och vad som gör en körning ogiltig | `docs/scenariers-anatomi.md` |
  | floran | `docs/vaxternas-livscykel.md` |
  | faunans kropp: metabolism, sammansättning, åldrande | `docs/metabolismen.md` |
  | faunans anatomi: kroppens mått, proportioner, munnen och räckvidden, förlagan | `docs/djurens-anatomi.md` |
  | faunans perception och rörelse | `docs/synens-axlar.md` |
  | populationens reglering, fortplantning, strid och rang | `docs/design-regleringen.md` |
  | bilden: landskapet från en vald kamera, som mätinstrument | `docs/bilden.md` |

  Varje avsnitt bär status: *Byggt*, *Mätt*, *Beslutat*, *Förslag* eller
  *Falsifierat*. Ny design och nya mätningar skrivs in i områdets
  grunddokument — revidera på plats, skriv inte ett nytt dokument bredvid.
  Ett nytt område får ett nytt grunddokument och en rad i tabellen.
  Ersatta dokument ligger i `docs/arkiv/` med en arkivrad överst; de är
  historik, inte sanning.

## Grundprinciper

1. **Mekanism före heuristik.** Kod ska modellera en process, inte
   producera ett önskat utfall. Konstanter härleds fysiskt; en kalibrerad
   konstant markeras som sådan i kommentar, med vad den kalibrerades mot.
   Bygg aldrig en ny motkraft för att nå ett önskat utfall — hitta den
   saknade mekanismen i stället.
2. **Mät före bygg.** Ingen optimering och ingen mekanismändring utan
   mätning först. Misslyckanden dokumenteras lika noga som framgångar:
   en falsifierad hypotes skrivs in i KRONIKA.md så att den inte prövas om.
   (Exempel som redan står där: parallelliseringen av tillväxtkärnan,
   0117, tillbakadragen 4 augusti — en procent långsammare på tolv kärnor,
   och Amdahl-räkningen hade gått att göra i förväg.)
3. **En ändring per commit.** Instrumentering och dynamikändring blandas
   aldrig i samma commit. Varje patch numreras löpande med fyra siffror i
   committiteln, följt av en kort svensk mening om vad som var fel eller
   vad som ändras: `0201: kort beskrivning`. Nästa nummer är det högsta
   0xxx-numret i `git log` plus ett. Numret är referensen i KRONIKA.md och i
   löptext ("se 0190") — det tål omskrivning, vilket hashen inte gör.
   7xxx-serien var Steg 7:s geologi och vatten och fortsätts inte.
   Städcommits som bara rör arbetsordningen är onumrerade.
4. **Bitidentisk bana är måttstocken** för instrument- och
   prestandapatchar: kör referensen på ren HEAD och den patchade koden med
   samma frö, jämför alla loggrader utom tidtagning — och vid minsta tvivel
   även sluttillståndets arrayer bitvis. En dynamikändring får i stället en
   egen körning med uppmätt utfall i commitmeddelandet.
5. **Source of truth.** Varje fält har exakt en ägare; inget fält har två
   skrivare. Slotindex återanvänds, organism-id aldrig — kod som följer en
   individ över tid använder id.

## Verifiering före varje commit

Rökprov (invariantsviten ska godkännas):

    python run_headless.py --scenario scenarios/oppen6.yaml \
        --ticks 2160 --seed 1 --stats --report-every 720 --check-every 240

(90 dygn med timtick sedan 0398; före 0398 400 tick, alltså 13 månader.)

Bitprov för icke-dynamiska ändringar: samma kommando på ren HEAD respektive
arbetsträdet, diffa utskrifterna med tidtagningsrader bortfiltrerade
(`ms/tick`, `uppstart`, `på …s`). Noll skillnad krävs.

Tidsåtgång att räkna med innan ett kommando startas: rökprovet tar omkring
40 s; `oppen6-256` kostar ~10–40 s i uppstart plus omkring 0,6 s per
simulerat dygn med timtick så länge populationen är omkring hundra djur
(0397, ~25 ms/tick; 14,5 efter 0457). Kostnaden följer antalet djur,
omkring 10 ms plus 51 µs per djur och tick (0458), och populationen når
taket på 8 192 djur inom tio år: 150 år tar då framskrivet omkring 6,5
dygn, inte tio timmar. Räkna på populationen innan en lång körning
startas. Långkörningar (tiotusentals tick) startas i bakgrunden med `nohup … &` mot
en egen katalog under `runs/`.

## Commitkonventioner

Claude committar direkt i trädet — ingen diffleverans, inga meddelandefiler
vid sidan av.

- Meddelandet dokumenterar **mekanism och uppmätt utfall**, inklusive
  förbehåll och det som inte gick att mäta.
- KRONIKA.md får sin rad och sin sektion i samma commit, och TODO.md
  uppdateras om paketets läge ändras.
- Rör aldrig omkringliggande kod "i förbifarten" — följdrättelser är egna
  patchar.

## Tekniska konventioner och kända fällor

- Heta pass är numpy-operationer över slotdelmängder — inga Python-loopar
  över `range(store.n)`. Per-organism-loopar tolereras bara för sällsynta
  händelser (födslar, dödsfall).
- `flora_growth.py` har två vägar: numpy-vägen **äger semantiken**,
  numba-kärnan ska ge samma resultat (dokumenterad divergens 1e-16). Ändras
  passet ändras båda vägarna.
- Faunans kropp har också två vägar sedan 0406: `Body.step` **äger
  semantiken**, och `kropp_karna.py` ska ge samma resultat bitvis.
  `runs/takter/kroppkoll.py` jämför dem per djur och tick. Ändras steget
  ändras båda; bitprovet mot sig själv ser inte en ändring som bara gjorts
  i den ena.
- Beslutens val och efterarbete har två vägar sedan 0433:
  `Agent._valj_anspravk` och slutet av `Agent.plan_actions` **äger
  semantiken**, och `beslut_karna.py` ska ge samma resultat bitvis.
  `runs/takter/beslutkoll.py` jämför dem per djur och tick. Ett nytt
  anspråk får sin kod i `fauna_tabell.ANSPRAK_NAMN`.
- Ett fält som flyttas till faunans tabell och har ett förval som inte är
  noll (eller None) får förvalet i `fauna_tabell.FORVAL`; `agent.py`
  prövar det vid import (0442). Tarmens tömning har två vägar sedan 0443:
  `Agent.tarm_tom` äger semantiken, `tarm_karna.py` ska ge samma resultat
  bitvis, och `runs/takter/tarmkoll.py` jämför dem. Efterarbetet efter
  rörelsen (smältningen, aktiviteten, kroppens indata) har två vägar
  sedan 0446: `Agent._efter_rorelsen` äger semantiken,
  `tarm_karna.efter_kernel` ska ge samma resultat, och
  `runs/takter/efterkoll.py` och `smaltkoll.py` jämför dem. Betets
  begäran likaså sedan 0449: `Agent._bete_begaran` äger semantiken,
  `tarm_karna.begaran_kernel` ska ge samma resultat, och `efterkoll.py`
  med `FLAGGA=BEGARAN_I_KARNA` jämför dem.
- Anspråken har två vägar sedan 0457: `Agent._plan_fore_valet` (med
  `_samla_anspravk`, `_flock_anspravk`, `_sallskap_anspravk`) **äger
  semantiken**, och `anspravk_karna.py` ska ge samma resultat bitvis för
  de djur den tar; `runs/takter/anspravkkoll.py` jämför dem. Ett nytt
  anspråk, eller en ny läsning i de metoderna, byggs i båda, eller så
  läggs villkoret till i kärnans urval (`SPEC`) så att djuret går genom
  Python. Instrument lindar inte de metoderna utan hakar i
  `agent.ANSPRAKENS_KROKAR` (0456).
- Sinnenas cacheväg har två vägar sedan 0459: `Agent.build_inputs`
  (`_build_inputs_from_cache`) **äger semantiken**, och
  `Population._sinnenas_cachevag` ska ge samma resultat bitvis;
  `runs/takter/sinnekoll.py` jämför dem. Nätets indata ligger i
  `FaunaTabell.X`, och `obs_trace` och `_h` är vyer i djurets rad där:
  den som tilldelar dem skriver i raden. Parningsläget likaså sedan 0460:
  `Population._mating_mode_slot` äger semantiken,
  `_parningslaget_i_svep` ska ge samma resultat, och
  `runs/takter/parningkoll.py` jämför dem. En säsongs- eller
  vinkelgrind som ska vara bitlik räknas med `math` i numba, inte med
  numpys `np.cos`/`np.exp` över en array.
- Flockens relation är en kanttabell sedan 0463 (`FaunaTabell.FB`,
  `fauna_tabell.Flockblock`): `_flock` och `_flock_sett` är vyer med
  ordbokens metoder, och insättningsordningen är ett löpande tal per kant
  (`OF`, `OS`). Kod som läser kanterna i svep går i den ordningen, inte i
  platsernas; ordningen bär bitarna i följandet och i flockminnet.
  Grannarnas flockslinga har två vägar sedan 0464:
  `Population._flockslinga_python` äger semantiken,
  `flock_karna.flock_kernel` ska ge samma resultat, och
  `runs/takter/flockkoll.py` jämför dem. Blocket hålls så smalt det går;
  varje svep över kanterna betalar för bredden.
- **CPythons `math.hypot` är inte C-bibliotekets**, och numba använder
  C-bibliotekets: sista biten skiljer i 0,15 % av fallen. En kärna som
  ska vara bitlik med Python använder `anspravk_karna._hypot`.
- Kärnornas parametrar ligger i `FaunaTabell.P` sedan 0441 och räknas
  bara när `K_PAR_OK` är 0 (nytt djur i tabellen, eller `apply_traits`).
  Den som byter `pheno` eller `AP` på ett levande djur anropar
  `fauna_tabell.ogiltiga_parametrar`; annars kör kärnorna med de gamla
  talen. `runs/takter/parkoll.py` jämför matrisen med nyräknade tal.
- Traitsemantik ägs av `phenotype.py`, mutation och arv av `genetics.py` —
  ny biologisk logik byggs där och anropas från passen.
- Tidsenheten är **månader**, och ticken är en timme sedan 0398:
  `dt = world.TIMME = world.DYGN / 24` → 730,5 tick per månad (ett dygn
  0250–0397; scenarierna utan fauna har kvar dygnet).
  `--world-every` räknar simulerade månader, inte tick.
- `_flora_slots()` cachas per tick; andra `rebuild_spatial_index`-anropet
  per tick är no-op via smutsflaggan — bryt inte de invarianterna.
- Mikrobenchfynd från utvecklingssandlådan, värda att minnas men billiga
  att ompröva på den här maskinen innan de får avgöra ett vägval:
  `np.empty` är i praktiken gratis (lat allokering), `np.take(out=)` var
  långsammare än fancy indexing, `np.bincount` används redan där det hör
  hemma. Prestandabeslut fattas på mätningar gjorda här, i realistisk
  skala.
- `store.energy` är för floran härledd diagnostik, inte tillstånd.
- **Numba-cachen bakar in importerade konstanter.** Kärnorna kompileras med
  `cache=True`, och cachen ogiltigförklaras bara när kärnans egen fil ändras.
  Ändras en konstant i `phenotype.py` (t.ex. `NUTRIENT_PER_KG_*`) som en kärna
  läser, kör kärnan med det gamla talet tills `__pycache__/<modul>*.nbi` och
  `*.nbc` tas bort. Symptomet 1 december var en näringsläcka i takt med
  florapasset.
- Fysisk härledning i docstrings: enheter och källa för varje konstant.

## Vad som inte får göras

- Ändra dynamik i något som kallas prestanda- eller instrumentpatch.
- Ta bort en heuristik innan mekanismen som ersätter den finns och är mätt
  (`ESTABLISH_CROWD` är protes för saknad underhållsrespiration — den
  avvecklas sist, efter respirationen, en ändring per körning).
- Lägga till nya världsfält eller pooler utan konsument ("write-only-ytan").
- Optimera något som inte först profilerats i realistisk skala.
