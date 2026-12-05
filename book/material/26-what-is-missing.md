# 26 Det som ännu saknas — underlag

*Sammanställt 5 december 2026, läget vid 0417. Underlag, inte sanning:
grunddokumenten i docs/ gäller. Källor: avsnitten märkta *Förslag* och "Vad
som inte görs" i alla nio grunddokument, `TODO.md` (arbetspaketen P1–P12,
beslut som väntar, parkerat, öppna punkter) och `ideer/maiarna.md`.*

## Kapitlets bärande fråga

Vad modellen inte har, och varför en del av det är medvetet. Läsaren ska
kunna skilja tre sorter: det som saknas och är planerat (*Förslag*), det
som prövats och fallit (*Falsifierat*), och det som modellen avstår från av
princip ("Vad som inte görs"). Till sist en idé som inte är beslutad alls.

Ett återkommande mönster att bära fram: det som saknas har ofta *mätts*
först. Modellen vet ganska precist var den brister, och säger det i tal.

---

## 26.1 Marken som äger något

**I naturen.** Växtsamhällen skiljer sig mellan platser för att platserna
skiljer sig: jorddjupet, berggrunden, fuktigheten i en svacka mot en rygg.
Jord bildas ur berget i en takt som avtar med jordens djup (Heimsath m.fl.
1997, "soil production function", `heimsath-1997`, ingen åtkomst; formen
citerad i `docs/geologin-och-vattnet.md` 7.2) och förs bort längs
sluttningen genom krypning. Humus binder kväve och vatten och omsätts på år
till decennier i ytjorden, tusentals år på djupet (Schmidt m.fl. 2011,
`schmidt-2011` figur 1, enligt refs/README). Tre fjärdedelar av det
mineraliserade kvävet tas upp igen direkt (`booth-2005`, enligt TODO P4).

**I modellen: vad som saknas (*Mätt*).** Geologin avsnitt 6, "platsen äger
ingenting": näringen är florans egen och fläckarna är en till två celler
stora, mindre än fröspridningen; vattnet varierar svagt (0,43–0,52) och
ändras mer av växterna än av terrängen; temperaturen och ljuset är
desamma i varje cell. Då finns ingen plats där en egenskap lönar sig som
inte lönar sig överallt, och selektionen kan inte ge olika strategier på
olika platser. Mätpunkterna i geologin 10 står på **nej**: biomassan mot en
platsbunden egenskap ρ ≈ −0,1 till −0,16 (målet > 0,3); rotandelen skiljer
0,632–0,639 mellan ytterkvintilerna.

**Kravet** (geologin 6): platsen ska äga egenskaper som (a) beståndet inte
ändrar på ekologisk tid, (b) varierar grövre än fröspridningen och (c) gör
olika växtegenskaper lönsamma på olika platser.

**Förslaget: markmodellen** (geologin 7, *Förslag*, P7). Jorddjup ovanpå en
berggrund; vattenkapaciteten ur djup och textur; vittringen som samma
process som jordbildningen ("tunn jord är färsk och näringsrik men torr;
djup jord håller vatten men är utlakad"); humus; rotdjup som växtegenskap
med kostnad. Användarens inriktning 25 september: jorden ska vara ett
tillstånd i kretsloppet, inte bara ett startvärde.

**Ett försök som föll** (geologin 7.8, *Mätt* 28 november, räknat offline
innan något byggdes): Heimsaths jämviktsdjup på modellens terräng varierar
finare än fröspridningen, eftersom krökningen byter tecken varannan cell.
Halva landet är konkavt och saknar jämvikt. Krav (b) faller. Kandidater
som inte prövats: uppströmsarean, avståndet till fåran, en berggrund med
egna fläckar. Valet är användarens (TODO 4, "jordmodellens form efter att
Heimsath föll").

**Annat i marken som väntar:**
- Humus med immobilisering (P4 steg 4; källa för humifieringen saknas).
  Det fria kvävet, omkring 17 g/m², lakas ut i stället för att bindas.
- Landskapet är inte utskuret av vattnet: 20–33 % slutna sänkor mot
  verklighetens 3,8 % (0330). Erosionsförsöket (0331) visar att tektonik och
  erosion tillsammans ger rätt sänkor, relief och spektrum. Byggs en
  erosionshistoria in, eller får sjöarna stå? Pausat 3 december (P11).
- Omlandet med inflöde uppströms, konton och migration
  (`docs/varldens-skala.md` 6, *Förslag*): en region kan i dag inte ha en
  flod större än sin egen nederbörd.
- Kalluftsdränering och sluttningsriktning: verkliga på skalan, men väntar
  (geologin 9).

**Friheter.** Talen i markmodellen är storleksordningar ur litteraturen, inte
valda värden (geologin 7, inledningen).

## 26.2 Faunans reglering

**I naturen.** Populationer av växtätare regleras av födan, av rovdjur, av
konkurrens mellan individer och av utvandring. Ekologin skiljer på
*scramble* (alla får lika lite när det blir trångt, och alla svälter
samtidigt) och *contest* (några vinner och får tillräckligt, andra
förlorar), med revir och rang som former av contest [allmän kunskap —
källa behövs]. Interferens vid
betet beskrivs med Beddington–DeAngelis-svaret [allmän kunskap — källa
behövs].

**I modellen (*Mätt*).** Faunan boomar och kraschar i alla körningar. Med mer
föda boomar den upp till taket `max_antal`, och då mäter utfallet taket,
inte regleringen (TODO 1, P5). Konkurrensen är ren scramble. Mätpunkterna i
`docs/design-regleringen.md` 14 står mest på **nej**: födslarna faller inte
med tätheten innan dödligheten stiger; mödrarna parar sig nästan fulla
(E_frac 0,95–0,99) även i kraschen; samma par möts sällan igen (en
fjärdedel, 0247), så rang har inget att bygga på. Det viktigaste fyndet:
**födan är inte lokalt knapp där djuren strider**, så kraschen kommer ur
något annat.

**Förslagen** (regleringen 11, ordningen är ett förslag, användaren avgör):
1. Mät var och när födan är knapp (*Förslag, nästa*): global uttömning eller
   lokal?
2. Inkomstbaserad fortplantning: grinden läser nettointaget den senaste
   tiden, inte bara kapitalet.
3. Interferens vid betet ur möteshastigheten (Beddington–DeAngelis).
4. Revir, helst som utfall av strid, minne och återvändande.
5. Täthetsberoende utvandring (den minsta formen byggd i 0248: förloraren
   går).
6. Växternas refugier (typ III-svar, oätliga delar).
7. Rang utan individuell bekantskap (statussignaler; 0249 är en sådan).
8. Arter och partnerval på det som syns (designskissen är inte skriven).
9. Strid om partner.

**Det som byggts nyss och verkar** (TODO P5, 4–5 december): avsvalning vid
insättning (0372), flockens minne (0373), målet för födan (0374), sikten
som skyms (0375), kontaktropet (0376), sällskapsbehovet (0381–0382),
sömnen (0391–0393), timticken (0398). Beståndet fördubblades och födslarna
tredubblades med timticken. Ingen av dem är en reglering; boom och krasch
står kvar.

**Kvar i faunans kropp** (TODO 6.3, parkerat, ett urval): hungern ser bara
energi, inte kväve; djurens vätskebalans och törsten (`docs/metabolismen.md`
15, *Förslag*); verklig inlagringseffektivitet (protein, fett, glykogen);
graviditeter avbryts aldrig; reserven belastar inte rörelsen; kullstorleken
som ärftlig axel; hur högt munnen når (`z_r`, källa saknas,
`docs/djurens-anatomi.md` 7); benens längd som ärftligt drag
(djurens-anatomi 6).

**Kvar i perceptionen och besluten** (`docs/synens-axlar.md` 10b, 13, 16):
händelser längs banan i stället för i ändpunkterna (möten mitt i ticken
missas, 33–49 %); tidsbudgetens rest (betet ur tuggan, vilan, värmens mål);
synens fyra axlar med kostnad; logiken flyttad från behovstrappan till det
ärftliga nätverket (beslutad inriktning, formen öppen; i dag har nätets
`turn` ingen läsare).

**Friheter.** Taket `max_antal` är en teknisk gräns, inte en mekanism, och
det är just därför det inte får bli regleringen (regleringen 13: "en
logistisk term, ett tak eller en N/K-dödlighet: förbjudet").

## 26.3 Det modellen medvetet utelämnar

Sammanställt ur "Vad som inte görs" och de låsta besluten. Ordnat efter
skälet.

**Av princip: ingen motkraft för att nå ett utfall** (CLAUDE.md, princip 1)
- Ingen logistisk term, inget tak, ingen N/K-dödlighet; ingen bärförmåga som
  konstant (regleringen 12–13).
- Ingen programmerad åldersdöd: "åldrandet dödar inte, det gör djuret
  sämre" (metabolismen 16, beslut 7; 18).
- Ingen regel som straffar att inte nå den programmerade storleken
  (falsifierad, p179; metabolismen 17–18).
- Ingen motkraft mot storleksglidningen: "blir litenhet svaret står det som
  resultat" (metabolismen 16, beslut 10).
- Ritualiserade strider byggs inte som kod; de ska uppstå om de lönar sig.
- Ingen längre synvidd för att djuren ska hitta varandra i glesa bestånd
  (synens-axlar 14–15: "sikten är lokal").

**Av princip: indelningar ska falla ut, inte deklareras**
- Inga artgränser hos floran: ettårig och flerårig, ört och träd, faller ut
  ur allokeringen och strukturandelen (floran 11).
- Livslängd är inget eget locus; ingen livslängd över 240 månader, eftersom
  eken inte ryms i ett simuleringsfönster (floran 11).
- Inga separata förnafält per ursprung; det vore en artgräns (floran 11).
- Inga separata förmags- och baktarmsjäsare (metabolismen 16, 18).
- Två givna kön, 1:1 genom myntkast; kön ur ärftliga loci prövas inte om
  (regleringen 12).

**Av skala och kostnad**
- Ingen erosion eller geomorfologi under körningen; terrängen är fast
  (geologin 9). Inga transienta översvämningar.
- Ingen plattektonik som process: planeten är resultatet, inte rörelsen
  (varldens-skala 8).
- Ingen latitud som cellfält; longituden påverkar inte klimatet
  (varldens-skala 8).
- Mikronäring och mineraler som valuta; askan förblir utan källa
  (metabolismen 18). Näringen är kväve; fosfor delas inte ut förrän en
  fråga kräver det (metabolismen 16, beslut 2).
- Inga evolverande grovregioner i ett omland (varldens-skala 8).

**Av randens natur**
- Ingen hård rand, ingen vägg att studsa mot; randen är mynning och spegel.
- Torusen tas bort: den bar en sluten massbalans, ett genflöde som gick runt
  i sig självt och ett hav som skalade med världen (varldens-skala 5.2, 8).

**I bilden** (`docs/bilden.md` 6, 16)
- Ingen försköning: ingen textur, inget gräs eller löv som modellen inte har.
- Inga nya fält i världen för bildens skull.
- Ingen vind i gräset: modellen har ingen vind.

**Prövat och fallit** (falsifierat; står kvar så att det inte prövas om)
- Parallelliseringen av tillväxtkärnan (0117, tillbakadragen 4 augusti):
  en procent långsammare på tolv kärnor (floran 11; KRONIKA 0118–0119).
- Svängtröghet i nuvarande tidssteg; utforskning som riktningsanspråk;
  parningsanspråket utan närhetsfaktor (0234); uppvaktningsbromsen (0235)
  (synens-axlar 15).
- Svältskada mot en förväntad massa för åldern (p179); åldrande som
  kalenderterm; förnan som föda (0197); fettets mobilisering mot depån
  (metabolismen 17).
- Latituden som cellfält (varldens-skala 3.1).
- Socialt födosök via flocken (TODO P5 punkt 2A); sällskapsbehovet i första
  formen (prövat, inte infört).
- Kalendern för de sovande djuren (byggs inte, beslut 5 december).

## 26.4 En idé: maiarna

**Status: idé, inte beslut.** `ideer/maiarna.md`, skrivet 2 december efter
ett samtal: "Det här är varken plan eller sanning. Det är inte beslutat att
något av det ska byggas." Idédokument får ingen rad i TODO eller KRONIKA
(CLAUDE.md). Tolkienhänvisningarna är skrivna ur minnet och ska prövas mot
texterna innan de får bära något.

**Idén.** Några varelser i världen får en språkmodell som hjärna och egen
agens. De har inget mål, bara en lust att upptäcka. Förebilden är Tolkiens
maiar och Istari: de sändes inte för att utöva makt utan för att finnas i
världen, så att de som lever där kunde klara sig själva. Här finns inga onda
makter, bara utmaningen att överleva.

**Bärande tankar (sammandrag):**
- **Musiken som spektrum.** Simuleringen är ett band ur ett spektrum: en
  tick och en cell är samplingstakten (Nyquist). Ovanför bandet ligger
  konstanterna ur litteraturen, "de höga frekvenserna, stelnade"; nedanför
  ligger omlandet. En maia är en klangfärg som sträcker sig utanför bandet;
  en Istar i kropp är en wavelet, bunden till plats och tid. (Skrivet när
  ticken var ett dygn.)
- **Kroppen.** En av faunans arters gestalt; fortplantar sig inte; åldras
  långsamt som en öppen förordning i scenariot; ser bara det kroppens ögon
  ser (P9:s djurets ögon, 0415, finns nu).
- **Kunnighet, inte immunitet.** Istaren kan dö, men svälter inte, eftersom
  den vet var födan finns. "Gåvan och överlevnaden är samma kunskap."
  Svälter den ändå är det en mätning: världen går kanske inte att överleva
  ens för den som vet, och det är frågan P5 står inför.
- **Påverkan genom kunskap, inte resurser.** Hjälp som ersätter djurens egen
  ansträngning minskar selektionen (Melians gördel). Istaren styr bara sin
  egen kropp och visar vägen genom att gå först; flocken följer genom
  affinitet och är fri att låta bli.
- **Mot grundprinciperna.** Istaren som **sond efter den saknade
  mekanismen**: kan den rädda en hjord genom att leda den till vatten, vet vi
  vad faunan saknar (ett minne av avlägsna resurser). Saruman som varning:
  Istaren får inget populationsmått att förbättra, annars blir den en
  regulator. Reproducerbarheten: språkmodellens beslut loggas, och frö plus
  avsiktslogg spelar upp körningen igen. Utan maiar är banan bitidentisk.
- **Ordningen, om något byggs:** först "den grå pilgrimen", ett osynligt
  spöke som följer en hjord och iakttar (samma mätning som P5 behöver);
  sedan kroppen; det som ligger utanför bandet (elden, ingivelsen) sist,
  om alls.

**Öppet i idén:** hur en maias spektrum uttrycks konkret; vad som händer när
en Istar dör; hur rovdjuret väljer byte; om maiar ska tala med varandra (en
egen forskningsfråga, bör hållas isär); vad språkmodellen kostar per
simulerat år (inte räknat).

**En jordisk motsvarighet som nämns:** elefanthjordar som överlever torka
för att en gammal matriark minns var vattnet finns (Foley m.fl. 2008, **ej
kontrollerad**, saknas i refs/).

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 26.1 | Kravet på platsen: tre villkor och var modellen står | schema | geologin 6, mätpunkterna 10 | måste ritas |
| 26.2 | Jämviktsdjupets autokorrelation mot fröspridningens räckvidd | diagram | tabellen i geologin 7.8, `runs/markdjup/` | går att göra |
| 26.3 | Boom och krasch: beståndet över tid i några frön | diagram | körningar i `runs/` (t.ex. p263, p0398) | går att göra |
| 26.4 | Tre sorter av frånvaro: förslag, falsifierat, medvetet utelämnat | schema | detta underlag | måste ritas |
| 26.5 | Simuleringen som ett band ur spektrumet (maiarna 4) | schema | `ideer/maiarna.md` 4 | måste ritas, märks som idé |

## Ännu inte i modellen (översikt för hela boken)

Utöver ovanstående, från TODO.md:
- **Florans strategier** (P6): olika växtstrategier uppstår inte; ingen
  planta når sin vuxenmassa. Underhållsrespirationen (som ska ersätta
  protesen `ESTABLISH_CROWD`), fröbanken, temperaturgrinden på kolet,
  rotdjupet, fotoperioden, växter i vatten (rötternas syre; frön gror i
  dag i havet), kronans bas ur kompensationspunkten, rötterna som skivor
  kring stjälken (floran 10.12), betet bara upp till djurets höjd.
- **Skalan** (P8): 2048² celler (420 km²) är inte startad; i dag 256² och
  1024². Parallella rutor, kloner och kohorter för gräs och groddplantor.
- **Faunans kärna** (P12): besluten som en kärna över alla djur väntar på
  beslut.
- **Scenarioformen**: kalibreringsblock, `dt` i varje fil (scenariers-anatomi 5).
- **Arter**: partnerval på synliga egenskaper (parkerat).
- **Floran är fortfarande omkring en tiopotens för gles ovan jord** jämfört
  med en fuktig tempererad gräsmark (TODO 1, läget efter P2–P3).

**Beslut som väntar på användaren** (TODO 4): P12 vidare eller stanna;
jordmodellens form efter Heimsath; MLP:ns kursutgång; faunans tak;
erosionen; omlandets upplösningsnivåer.

## Källor i kapitlet

I refs/: `schmidt-2011`, `booth-2005` (humus, kvävet). Listade men utan
åtkomst: `heimsath-1997`, `weiner-1990`, `schwinning-1998`. Saknas men behövs:
en lärobokskälla för scramble/contest och populationsreglering, en källa
för Beddington–DeAngelis-svaret (interferensen), Foley m.fl. 2008 (elefanterna, ej
kontrollerad), Tolkiens texter för maiakapitlet.
