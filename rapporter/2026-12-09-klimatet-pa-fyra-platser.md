# Klimatet på fyra platser: floran, vattnet och Ψ per planta (0525)

*9 december 2026. P14 punkt 3. Kod 0524, frö 1, `oppen6-256-utan-fauna`
flyttad till fyra positioner på planeten, tio år utan fauna.*

## Inledning

Efter 0522–0524 kommer klimatet på den öppna regionen ur planetens egen
geografi. Klimatet räknas av en GCM per frö och rättas mot jorden (geologin
3.1). Det gäller regnets summa och årstid, regndagarna per månad,
fuktigheten, temperaturen per månad och kontinentaliteten. P14 punkt 3 bad om
korta körningar vid några platser innan något mer byggs. Frågan är hur
klimatet påverkar floran, vattnet och Ψ per planta. Svaret är underlag för
beslut 9 (floran 10.13 del 5), vars vattengrind läser plantans Ψ mot
−0,2 MPa (Borchert 1994).

## Metod

Planetens 513 landrutor i T21 lästes ur klimatfilen för frö 1
(`data/klimat/planet-fro1-034ff05cad45.npz`), och fyra platser valdes för att
spänna över olika klimat. Regionen på varje position prövades mot havet med
`terrain.havsandel_klot`. Tropiken flyttades 1° österut, eftersom regionen
på rutans mittpunkt var hav. De övriga ligger på land som de är.

| plats | position | regn | regndagar | temperatur | k | RF |
|---|---|---|---|---|---|---|
| tropik | 2,8° N, 355,4° O | 2 003 mm, jämnt, topp sep | 224 | 24,6 (22,7–27,4) °C | 0,21 | 74–81 % |
| hav | 41,5° N, 275,6° O | 1 063 mm, jämnt | 161 | 11,0 (6,9–14,2) °C | 0,05 | 76–78 % |
| syd | 41,5° S, 292,5° O | 807 mm, sommarregn (dec–mar) | 137 | 11,2 (0,9–24,5) °C | 0,61 | 70–77 % |
| oppen6 | 30,0° N, 8,5° O | 316 mm, topp okt | 83 | 20,3 (15,3–24,2) °C | 0,21 | 57–70 % |

Scenarierna är kopior av `oppen6-256-utan-fauna` med bara latitud och
longitud ändrade (`runs/p14-r2/*.yaml`). Terrängen är skorpans på varje
position, så reliefen och sjöarna skiljer sig mellan platserna.

Instrumenten är kopior av `runs/p13-r1/kor.py` och `runs/p13-r2/psi.py`.
Den enda skillnaden är att scenariot och kodträdet anges som miljövariabler
(`runs/p14-r2/`). För oppen6 kommer floran och vattnet ur 0524-körningen
(`runs/p14-r1/r0524.jsonl`). Talen är medel över år 5–10. Kvartalen är
kalenderns, så på södra halvklotet är DJF sommar.

## Resultat

**Floran och vattnet.**

| | tropik | hav | syd | oppen6 |
|---|---|---|---|---|
| plantor | 522 000 | 403 000 | 367 000 | 381 000 |
| massa, Mkg | 3,03 | 2,44 | 2,14 | 1,00 |
| massa år 10, Mkg | 3,31 (växer) | 2,60 (växer) | 2,80 (växer linjärt) | 1,01 (platt från år 2) |
| vatten in, Mmm·c/år | 112,8 | 57,5 | 47,0 | 22,1 |
| transpiration, Mmm·c/år | 42,0 | 18,2 | 15,9 | 1,5 |
| transpiration / in | 37 % | 32 % | 34 % | 7 % |
| markvatten p50, mm | 142 | 147 | 96 | 0,5 |
| djupets vatten p50, mm | 127 | 132 | 84 | 0 |
| vattnet satte gränsen | 0,05 | 0,04 | 0,09 | 0,86 |
| ljuset satte gränsen | 0,22 | 0,26 | 0,37 | 0,01 |

**Rotzonens Ψ p50 per kvartal, MPa (cellerna).**

| | DJF | MAM | JJA | SON |
|---|---|---|---|---|
| tropik | −0,04 | −0,05 | −0,04 | −0,04 |
| hav | −0,04 | −0,04 | −0,04 | −0,04 |
| syd | −0,22 | −0,20 | −0,05 | −0,05 |
| oppen6 | −1,42 | −1,51 | −1,51 | −1,45 |

**Ψ per planta: Ψ_max p50 och andel plantdygn över −0,2 MPa.**

| | hela perioden (Ψ_max / Ψ_med) | DJF | MAM | JJA | SON |
|---|---|---|---|---|---|
| tropik | 85 % / 83 % | −0,04 / 83 % | −0,04 / 91 % | −0,04 / 85 % | −0,04 / 79 % |
| hav | 89 % / 87 % | −0,04 / 85 % | −0,04 / 86 % | −0,04 / 89 % | −0,04 / 94 % |
| syd | 92 % / 80 % | −0,08 / 85 % | −0,05 / 94 % | −0,04 / 96 % | −0,04 / 92 % |
| oppen6 | 3 % / 0,2 % | −1,17 / 5 % | −1,48 / 1 % | −1,51 / 1 % | −1,21 / 5 % |

Med förvalens klimat (0517: 551 mm, topp i juni) låg 36 % av plantdygnen i
oppen6 över −0,2 MPa, med en tydlig säsong.

## Diskussion

**Klimatet avgör nu mer än något annat i floran.** Regnet sträcker sig från
316 till 2 003 mm, och vatten in per år varierar fem gånger. Massan
varierar tre gånger. Vid oppen6 sätter vattnet gränsen i 86 % av fallen.
På de tre våtare platserna gör det det i 4–9 %, och där sätter ljuset
gränsen oftare (22–37 %). Resten av begränsningen, i tropiken 73 %, delas
inte upp av instrumentet. Det är troligen näringen eller temperaturen, men
det är inte mätt.

**Ψ per planta ligger i två lägen.** På de våta platserna ligger 85–92 % av
plantdygnen över −0,2 MPa, och mediantplantan ligger vid −0,04 året om. Vid
oppen6 ligger 3 % över, och medianen ligger vid −1,2 till −1,5. Ingen av de
fyra platserna har den blandade säsong som 0517 mätte med förvalens klimat.
Syd har en svag säsong: rotzonen torkar till −0,22 under sommaren, men
plantans fuktigaste lager håller −0,08.

**För beslut 9.** En vattengrind som kräver att Ψ först legat under en
stressgräns och sedan stiger över −0,2 MPa skulle sällan utlösas på någon av
platserna:
- På de våta platserna kommer plantan sällan under stressgränsen.
- Vid oppen6 kommer den sällan över −0,2 MPa: 5 % av plantdygnen under
  hösten och vintern.
- Syd ligger närmast: där torkar rotzonen under sommaren och fuktas under
  vintern.

Med en ärftlig vikt (9a) avgör urvalet i varje värld om grinden används.
Mätningen säger att den sällan har något att läsa på de här fyra platserna.
Det talar för att 9a byggs med vikten fri, inte med V1 som krav.

**Förbehåll.**
- Tio år räcker inte för jämvikt på de våta platserna. Massan växer ännu
  vid år 10, i syd linjärt. Talen är ett tidigt läge, inte florans jämvikt.
- Ett frö och en körning per plats.
- Tropikens dygnsspann och solsken räknas av `klimat.py` utanför
  anpassningens 15–70°, och kontinentaliteten är inverterad med latituden
  hållen vid 15°.
- Varje plats har sin egen terräng, så skillnaderna är inte bara klimatets.
- GCM:ens 20-årsmedel har ett brus på omkring 5 % i årsregnet (0522).

## Åtgärder

- Beslut 9 kan nu läggas fram med de här talen (TODO P14 är klar).
- En längre körning vid någon våt plats behövs om florans jämvikt där ska
  bedömas. Den är inte begärd.
