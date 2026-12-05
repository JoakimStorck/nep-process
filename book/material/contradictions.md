# Motsägelser som sammanställningen hittade

*5 december 2026, läget vid 0417. När underlaget skrevs jämfördes
grunddokumenten med koden. Här är det som inte stämde. Inget av det är rättat:
varje punkt är en egen dokument- eller följdpatch enligt CLAUDE.md, och boken
ska citera det som är byggt, inte det inaktuella avsnittet.*

## Tickens längd (timme sedan 0398) står fel på flera ställen

- `docs/varldens-skala.md` §2 (ingressen, "`WorldParams.dt = DYGN`") och §7 punkt 2
- `docs/geologin-och-vattnet.md` §1
- huvudet i `docs/synens-axlar.md`
- `docs/bilden.md` §13.1 och §14, samt `web/js/sol.js` och `web/js/main.js`, som motiverar klockkonventionen med dygnsticken
- `hydro.py` (docstring: 0,02 månader)
- förvalet `DYGN` i `run_headless.py --dt` och `scenario.VarldSpec.dt` (scenarierna med fauna sätter timmen själva)

## Världen och geologin

- `varldens-skala.md` §3: den gamla formeln för temperaturens eftersläpning (koden har CRU-anpassningen från 0280). Där står också att fotoperioden saknar läsare. Docstringen i `world._update_temperature` är lika gammal.
- `geologin-och-vattnet.md` §5: nedbrytningen beskrivs som konstant, men 0292 gav Lloyd–Taylor gånger en fuktfunktion.
- `geologin-och-vattnet.md` §2 (*Byggt*) beskriver torusens terräng, som är arkiverad. §8 punkt 3 placerar havet vid randen.
- `geologin-och-vattnet.md` §10: vattnets storheter sägs sakna enhet, vilket 0275–0286 i stort sett löste.
- `hydro.py`: där står att nederbörden följer temperaturen. Den ersattes av CRU-profilen i 0282.
- **Klimatet i scenarierna.** De ligger vid 30° N, men regn, fukt, vind och regndagar är förval ur CRU för 46–50° N. ET₀ blir omkring 1 400 mm mot 551 mm regn. Det är värt ett beslut, inte bara en texträttelse.
- `oppen6.yaml` anger 33 m över havet. Räknat ur terrängen blir det 138–169 m.
- Omlandet är 128 celler i scenarierna, men sjöarna stabiliseras först vid omkring 512 (geologin §2.1).
- `abiotic.py` används inte längre.
- `scenariers-anatomi.md` §2 har kvar `bredd`/`hojd`, fast regionen anges med `radie`. Fältet `flora.plantmassa` har ingen läsare.
- `scenariers-anatomi.md` §4 sätter inkörningsgränsen vid tick 15 000 (300 månader med den gamla ticken), medan huvudet i `oppen6-256.yaml` säger dygn 15 000.

## Floran

- `vaxternas-livscykel.md` §2: livslängden `6·40^s` (röterisk sedan 0295) och kvävet `(1−s)/30` (2,0 % labilt sedan 0289–0291).
- §3.6 anger ε = 2,4. Sedan 0293 gäller MOD17.
- §3.2 saknar klimatfaktorn `_rot_klimat`. §11 säger att ingen livslängd går över 240 månader, men röterisken ger 700–2 400.
- §7 och §13 beskriver läget före 0266.
- `TODO.md` §1 och kommentaren vid `kvave_ur_luften` (3,3 %) är inaktuella.
- `runs/tgrind`, som 10.6a hänvisar till, finns inte längre.
- Det saknas ett aktuellt facit efter 0293–0385 i en och samma värld: `oppen6-256` ligger vid 30° N och `f6-256` vid 48° N.

## Faunan

- `metabolismen.md` §3 och §13: uppehållstiden står som 20 h·(M/2)^0,25, jäsningsandelarna 11/26/70 % och kvävet 1/30. Koden har 22,8·M^0,297, 12/26/79 % och 0,020.
- **Jäsningen gör ingenting i dag.** Djuren äter bara blad sedan 0261, bladen värderas med strukturandel 0, och fibern blir därför noll. Det står inte i grunddokumentet.
- Fettets spann anges olika på tre ställen: 1,5–25 % i `E_cap` och metabolismen, 8–42 % i förlagan, svg:n och agent.py, och 5–54 % i kommentaren i phenotype.py.
- `metabolismen.md` §14: raden F2 står kvar som öppen för `eat_rate`, som utgick i 0260.
- `djurens-anatomi.md` §4.5–4.6 bär tal från före 0380. §7 säger att bålen och höften bara räknas i förlagan, men modellen läser bålen (0381) och ögats höjd (0375). §5 kallar Pontzer och Christiansen saknade, men pdf:erna finns.
- Gompertz-kurvan mättes i 0229, före dygns- och timticken. Livslängdens skalning är konstruerad, aldrig mätt.
- `sociability` kallas låst (scenariers-anatomi 2, synens-axlar 4 och 11). I koden sätts bara grundarnas medel (0,8, sd 0,5), och locuset muteras sedan fritt.
- Nätets `turn` saknar läsare, men nätets `allow_move` skalar svängen (`allow_move · turn · π`). Det står inte i synens-axlar §7.
- När budgetens mål styr sätts sträckan till avståndet till målet, oberoende av nätets gaspådrag.
- Docstringen i `genetic_compatibility` säger ±2. Klämman är ±4.
- Vid olika arkitektur ärvs nätvikterna från bäraren. Det följer av koden men är inte en uttalad regel.

## Bilden

- `bilden.md` §2 kallar plantans plats i cellen en konvention, vilket motsägs av 0416–0417.
- `bilden.md` §17 säger att ingen av bildens källor finns i refs/, men fem finns där.

## Metod och tal

- `invariants.py`: modulens docstring säger att ingen sluten balans prövas, men näring och vatten prövas. Toleransen är 1e-6 i koden mot "1e-9" i varldens-skala 5.3 och 6.3.
- Det glesa kadaverfältet saknar invariant.
- Körtiden i CLAUDE.md (~0,6 s per dygn, ~25 ms per tick, 10 timmar för 150 år) är äldre än varldens-skala 2.5 (omkring 290 ms per dygn).
- `varldens-skala.md` §9: mätpunkterna är inaktuella, florans massa omkring 46 mot 111 g/m².
- "Frö 1–4" betyder olika populationer på samma planet, eftersom terrängfröet alltid är 1. Det bör sägas där frön diskuteras.
- README-manifestet är från augusti och beskriver torus och ett tidssteg på omkring 15 timmar. Principerna gäller, talen inte.
