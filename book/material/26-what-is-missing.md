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


---

# Kapitel 26 (det som ännu saknas) — källpass 6 december 2026

Kapitel: `book/chapters/26-what-is-missing.tex` (186 rader, läget 0424).
Underlag: `book/material/26-what-is-missing.md`, `TODO.md`,
`docs/geologin-och-vattnet.md` (6, 7, 10, raderna 438–462 och 1193–1205),
`docs/design-regleringen.md`, `ideer/maiarna.md`. Arbetsfiler: `k26/`
(Crossref-svar i `cr/`, OpenAlex i `oa/`, text i `txt/`, hämtlogg
`hamtlogg.tsv`, PubMed-sammanfattningar i `txt/_pubmed.txt`).
Inget i projektet är ändrat utom tolv nya pdf:er i `refs/inkommande/`.
Inga simuleringar eller projektskript har körts.

Läsnivåer inom hakparentes: [läst i fulltext], [läst sammanfattningen],
[bara bibliografiskt belagd], [egen räkning], [andra hand],
[ej verifierat mot källan]. "Läst i fulltext" betyder här att jag har
texten och har läst sammanfattningen, inledningen och de ställen som
anges med sida; ingen av de tolv är läst från pärm till pärm, och det jag
påstår om dem är bara det som står på de angivna ställena.

Utfall: 24 nya poster (12 fulltext, 9 sammanfattning, 3 post). Därtill är
de befintliga `schmidt-2011`, `booth-2005` och `couzin-2005` omlästa i
`refs/` på de ställen kapitlet lutar sig mot.

---

## 1. Mark som äger något (rad 15–66)

**Jordbildningen (rad 19–22).** Heimsath, Dietrich, Nishiizumi och Finkel,
"The soil production function and landscape equilibrium", *Nature* 388
(6640): 358–361, 1997, doi 10.1038/41056 (`heimsath-1997`, finns redan)
[bara bibliografiskt belagd; Crossref ger förnamnet "Arjun M."]. Artikeln
är stängd hos Nature, saknar sammanfattning hos Crossref och OpenAlex och
har ingen fri kopia enligt OpenAlex. Att takten avtar med jorddjupet och att
jorden kryper nedför sluttningen är därför [ej verifierat mot källan]; det
är samma läge som i kapitel 16:s källpass. Se avvikelse 1.

**Humusens omsättning (rad 22–24).** Schmidt m.fl. (`schmidt-2011`), omläst
i `refs/schmidt-2011.pdf` (ett korrektur, sidorna numrerade 1–8):
- Figur 1 (pdf-sida 3) sammanställer "data from surface horizons of 20
  long-term field experiments (up to 23 years) in temperate climate" med
  ¹³C-märkning, och figurtexten säger att också kemiskt lättnedbrutna ämnen
  omsätts som jorden i stort, "on the order of years or even decades"
  [läst på stället]. Figuren gäller alltså bara ytjorden.
- Djupet står i löptexten under *Deep soil carbon* (pdf-sida 4): "Organic
  matter in subsoil horizons is characterized by very long turnover times
  that increase with depth—radiocarbon ages of 1,000 to >10,000 years are
  common—but the reasons for this are not clear" [läst på stället].
- Samma sida: de klassiska humusämnena "have not been found in situ" ens i
  submikrometerskala [läst på stället]. Artikeln talar om markens organiska
  material och dess beständighet som en egenskap hos ekosystemet, inte om
  "humus" som ämne. Se avvikelse 2.
- Att humus binder kväve och vatten står inte på de ställen jag läst
  [ej verifierat mot källan].

**Det mineraliserade kvävet (rad 24–27).** Booth, Stark och Rastetter
(`booth-2005`), omläst i `refs/booth-2005.pdf`:
- Texten (s. 144, pdf-sida 6): "In untransformed data, NH₄⁺ consumption was
  approximately 113% of mineralization and NH₄⁺ assimilation was
  approximately 84% of mineralization, while NO₃⁻ assimilation was about
  59% of nitrification" [läst på stället].
- Tabell 3 (s. 144): `log NH₄⁺ assim = 1,02 · log min − 0,153` (n = 126,
  R² = 0,86) [läst på stället]. Det ger 70 % vid 1 mg N per kg och dygn och
  76 % vid 38 mg [egen räkning: 10^−0,153 · min^0,02]. "Tre fjärdedelar" är
  alltså projektets räkning ur regressionen, inte ett tal i artikeln;
  artikelns eget tal är 84 %.
- Upptaget är **mikrobernas** assimilation: "Assimilation is considered
  synonymous with immobilization" (s. 140, pdf-sida 2) [läst på
  stället]. Växternas upptag mäts inte.
- "At once": ammonium- och nitratpoolernas medeluppehållstid skilde sig inte
  signifikant från ett dygn (s. 144) [läst på stället].
- Förbehåll i artikeln (s. 145): assimilationen "is likely to be
  overestimated", eftersom den räknas som skillnaden mellan en förbrukning
  som ¹⁵N-tillsatsen kan ha stimulerat och en nitrifikation som inte
  stimulerats [läst på stället]. Se avvikelse 3.

**Hur stabilt organiskt material bildas (ämne 1; stöd för förslaget om
humus, rad 43–46 och 60–62).**
- Cotrufo m.fl. (`cotrufo-2013`): ramverket MEMS. Hypotesen att "labile
  plant constituents are the dominant source of microbial products,
  relative to input rates, because they are utilized more efficiently by
  microbes", och att dessa mikrobiella produkter blir "the main precursors
  of stable SOM by promoting aggregation and through strong chemical
  bonding to the mineral soil matrix" (sammanfattningen, s. 988) [läst i
  fulltext]. Artikeln är märkt *Opinion*: det är en hypotes, inte en
  mätning. På s. 989 beskrivs att teorin om humusbildning genom omvandling
  av växternas strukturämnen har ifrågasatts till förmån för mikrobiell
  nybildning stabiliserad av markens matris (hänvisning till Schmidt 2011)
  [läst i fulltext].
- Kallenbach, Frey och Grandy (`kallenbach-2016`): modelljordar utan
  växtmaterial, ympade med mikrober och matade varje vecka med glukos,
  cellobios, syringol eller växtlöst organiskt kol i 15 månader och
  inkuberade 18 månader, med kaolinit eller montmorillonit som lera.
  Jordarna byggde upp "C concentrations between 1 and 1.4% C, with a
  chemical diversity and stability characteristic of natural soils" (s. 2)
  [läst i fulltext]. Sammanfattningen kallar det "the first direct evidence
  that soil microbes produce chemically diverse, stable SOM" [läst i
  fulltext]. Pdf:en är märkt "Corrected: Author correction"; rättelsen
  (doi 10.1038/s41467-018-06427-3) har jag inte läst.
- Lehmann och Kleber (`lehmann-2015`, finns redan, läst i ett tidigare
  pass): inte omläst här.
- Mikrobernas kolanvändningseffektivitet: Manzoni m.fl. 2012 definierar CUE
  som "the ratio of growth over C uptake" och finner att den faller med
  stigande temperatur och sjunkande näringstillgång; Sinsabaugh m.fl. 2013
  anger ett termodynamiskt tak på omkring 0,60 och rekommenderar 0,30 för
  storskaliga modeller [båda: läst sammanfattningen; utan post, se nedan].
  `manzoni-2010` och `mooshammer-2014` finns redan och är inte omlästa.

**Markens tidsskala (ämne 1).** Amundson m.fl. (`amundson-2015`): "Soil
erosion greatly exceeds rates of production in many agricultural regions"
[läst sammanfattningen]. Inga tal i sammanfattningen. Jenny 1941 är bara
belagd mot bibliotekspost (se "utan post"). `montgomery-2007` (finns redan)
bär talen i kapitel 16.

**Mykorrhiza (ämne 1; kapitlet nämner den inte).** van der Heijden, Martin,
Selosse och Sanders (`vanderheijden-2015`), sidorna enligt pdf:en från
Utrechts arkiv (försättsblad + artikeln):
- "Almost all land plants form symbiotic associations with mycorrhizal
  fungi" och "Up to 80% of plant N and P is provided by mycorrhizal fungi"
  (sammanfattningen, s. 1406) [läst i fulltext]. Tabell 2 ger spannen:
  växtens kväveupptag 0–20 % (AM) och 0–80 % (EM, erikoid), fosforupptaget
  0–90 % (AM) [läst i fulltext]. Talen är övre gränser, inte typvärden.
- Omkring 74 % av alla växtarter bildar arbuskulär mykorrhiza, 2 % EM, 9 %
  orkidémykorrhiza och 1 % erikoid (s. 1408, efter Brundrett 2009) [läst i
  fulltext; andra hand för talen].
- Växterna lägger "between 10 and 20% of their photosynthates" på AM-svampar
  (s. 1410) [läst i fulltext; andra hand].
- Mykorrhiza kan minska utlakningen av kväve med "up to 70 kg N ha⁻¹ yr⁻¹"
  (s. 1410) [läst i fulltext; andra hand]. Det är upp till 7 g N per m² och
  år [egen räkning], att ställa mot modellens 17 g/m² fritt kväve som lakas
  ut (rad 60–62; enheten där är ett förråd, inte ett flöde).

**Kvävefixeringen och berget (ämne 1).** `cleveland-1999`, `vitousek-2013`
och `houlton-2018` finns redan och är inte omlästa. Vitousek m.fl. 2002 är
bara belagd mot Crossref (utan post).

**Slutna sänkor (rad 62–64).** Talet 3,8 % är inte ett litteraturvärde. Det
är projektets egen mätning (0328, `docs/geologin-och-vattnet.md` rad
438–462): fyra typlandskap i 30 m och sextio slumpvisa landrutor i 90 m ur
Copernicus höjdmodell, slutna sänkor djupare än 1 m, median 3,8 % med
spannet 0,3–12 %. Dokumentets eget förbehåll: Copernicus är en ytmodell med
skogens kronor, "som ger kortvågig ojämnhet och falska sänkor" [läst i
grunddokumentet; inga körningar gjorda]. Jag har inte sökt ett
litteraturvärde för andelen slutna sänkor. Se avvikelse 4.

## 2. Faunans reglering (rad 68–100)

**Vad som håller växtätare i schack (rad 70–71).**
- Hairston, Smith och Slobodkin (`hairston-1960`): "Herbivores are seldom
  food-limited, appear most often to be predator-limited, and therefore are
  not likely to compete for common resources" [läst sammanfattningen, som
  hos OpenAlex är artikelns egen slutsummering].
- Oksanen, Fretwell, Arruda och Niemelä (`oksanen-1981`): betestrycket bör
  vara hårdast i improduktiva miljöer; med stigande produktivitet väger
  rovdjuren tyngre i regleringen av växtätarna [läst sammanfattningen].
  Crossref skriver efternamnet "Niemela".
- Sinclair, Mduma och Brashares (`sinclair-2003`): 40 års data ur
  Serengeti; små klövdjur har fler rovdjur och högre predation, och "a
  threshold occurs at prey body sizes of approximately 150 kg, above which
  ungulate species have few natural predators and exhibit food limitation"
  [läst sammanfattningen, PubMed].
- Hopcraft, Olff och Sinclair (`hopcraft-2010`): om reglering uppifrån eller
  nedifrån råder beror på födans tillgång och på kroppsstorleken, som
  bestämmer både risken och näringskraven [läst sammanfattningen, PubMed].
- Sjukdom: Holdo m.fl. (`holdo-2009`): gnuerna i Serengeti "were
  historically kept at low numbers by the rinderpest virus" och ökade
  explosivt när boskapspesten utrotades på 1960-talet; därefter följde
  födobegränsning (författarsammanfattningen, pdf-sida 2, och metoddelen,
  pdf-sida 7) [läst i fulltext]. Modellen förklarar "about three-quarters of the variance" i
  både brand och trädtäthet (s. 2) [läst i fulltext]. Samma artikel bär
  elden: fler gnuer betade ned gräset, bränderna minskade och träden kom
  tillbaka (sammanfattningen) [läst i fulltext].
- Födans kvalitet: `white-1978` finns redan (sammanfattningen läst i ett
  tidigare pass). Sinclair 1975 är bara belagd (utan post).

**Scramble och contest, interferens (rad 71–75, kapitlets \note).**
- Begreppen går tillbaka på Nicholson 1954 (`nicholson-1954`, finns redan).
  Kapitel 24:s källpass läste sammanfattningen och fann att orden *scramble*
  och *contest* inte står där; artikeln är stängd hos CSIRO (404 på
  pdf-adressen, ingen fri kopia enligt OpenAlex) och förblir oläst.
- Hassell 1975 (`hassell-1975`) [bara bibliografiskt belagd; OpenAlex har
  ingen verklig sammanfattning]. Att artikeln ställer upp en täthetsberoende
  modell som spänner mellan scramble och contest är [ej verifierat mot
  källan].
- Interferensen: `beddington-1975` och `deangelis-1975` finns redan
  (sammanfattningar lästa i kapitel 24:s pass). Ingen ny läsning.
- Läget är alltså detsamma som i kapitel 24 (rad 364–371 där): begreppsparet
  saknar en läst källa.

**Utrymme, revir och utvandring (rad 71, 92–93).**
- Wolff (`wolff-1997`): inre (beteendemässig) reglering kan bara uppstå hos
  arter där honorna är territoriella, utrymmet för att föda upp ungar är
  begränsat och unga honor hämmas i fortplantningen. Spridningen "should be
  density-independent in nonterritorial species and inversely
  density-dependent in territorial species and thus has limited potential
  to regulate population density in any species". Inre reglering "should
  not occur in species with precocial young, nonterritorial species, or in
  species in which daughters do not associate with male relatives, such as
  the ungulates, marine mammals, bats and marsupials". Slutsatsen: "most mammal populations are probably
  controlled by extrinsic factors" [läst sammanfattningen]. Det är en
  begreppsmodell med förutsägelser, inte en mätning. Crossref ger bara
  förstasidan (66(1): 1). Se avvikelse 5.
- López-Sepulcre och Kokko (`lopezsepulcre-2005`): en modell där
  bärförmågan följer av hur försvaret av revir utvecklas. Samma process ger
  två sätt att reglera: revir som krymper och växer (låg fekunditet, billigt
  försvar) eller fasta revir med ett överskott av revirlösa ("floaters") som
  buffert (hög fekunditet, dyrt försvar). "Territoriality has often been
  found to increase population stability, but this may come at a cost of
  reduced equilibrium densities" [läst sammanfattningen].

**Smågnagarna (ämne 2).** Andreassen m.fl. (`andreassen-2021`), en öppen
översikt med tio obesvarade frågor:
- Sorkar och lämlar på norra halvklotet har regelbundna cykler, smågnagare
  på södra halvklotet oregelbundna utbrott med stor amplitud
  (sammanfattningen, s. 601) [läst i fulltext]. Topparna kommer "every 3–5
  years" (s. 602) [läst i fulltext].
- Uppgången hänger samman med "abundant food resources, enemy-free
  conditions, and certain types of social behaviour" (s. 606) [läst i
  fulltext].
- Toppens höjd bestäms "to a large extent by food resources"; kraschen har
  oftast kopplats till specialiserade rovdjur, särskilt små mårddjur, men
  några författare lägger till inre faktorer, som att predationen bryter
  sönder det sociala systemet och följs av infanticid (s. 609, pdf-sida 9) [läst i
  fulltext].
- Efter nästan hundra år av forskning finns alltså ingen enig förklaring;
  det är artikelns ärende [läst i fulltext]. Det passar kapitlets modell,
  där boom och krasch står kvar utan att mekanismen är funnen.
- `krebs-2001` (finns redan, pdf i `refs/inkommande/`) är inte omläst.
  Krebs och Myers 1974 och Lambin m.fl. 2000 är utan post.

**Växternas refuger (rad 93).** Noy-Meir (`noymeir-1975`): betessystem
analyserade med rovdjur–bytesgrafer; stabiliteten beror på djurtäthet och
växtbiomassa "either continuously, or discontinuously", och verkliga betes-
marker tyder på att somliga är diskontinuerligt stabila [läst
sammanfattningen]. Sammanfattningen nämner inte ordet refug; att modellen
innehåller en oåtkomlig växtreserv är [ej verifierat mot källan]. Crossref
ger bara förstasidan (63(2): 459). McNaughton 1984 (betesmattor) är läst i
sammanfattning men utan post.

**Självreglering (ämne 2, kort).** Wynne-Edwards 1962 är bara belagd mot
bibliotekspost (utan post); kritiken har jag inte läst. Wolff 1997 ovan är
den lästa källan för var inre reglering kan väntas och inte.

## 3. Det modellen utelämnar med avsikt (rad 102–138)

Kapitlets avsnitt hänvisar inte till någon källa om naturen; allt i rutan
är modellens egna beslut. Källorna om modellers avgränsning finns redan:
`levins-1966`, `box-1976`, `box-1979`, `oreskes-1994`, `grimm-2005book`,
`grimm-2020`. Ingen av dem är omläst i det här passet.

- Evans m.fl. 2013, "Do simple models lead to generality in ecology?":
  "viewing simple models as the main way to achieve generality may be an
  obstacle to the progress of ecological research" [läst sammanfattningen,
  PubMed; utan post].
- Sjukdom och eld, som kapitlet inte nämner bland det utelämnade:
  `holdo-2009` bär båda i ett läst arbete (se avsnitt 2). Bond och Keeley
  2005: elden som en global "växtätare", "large parts of the world burn on a
  regular basis" [läst sammanfattningen, PubMed; utan post]. Anderson och
  May 1978: parasiter kan reglera värdpopulationen; tre stabiliserande
  processer anges [läst sammanfattningen; utan post].
- Fosfor (rad 126–127): `vitousek-2010` och `elser-2007` finns redan; inte
  omlästa. `vanderheijden-2015` visar att mykorrhizan bär en stor del av
  just fosforupptaget (se avsnitt 1).
- Ritualiserade strider (rad 117): `maynardsmith-1973` finns redan; inte
  omläst.

## 4. Maiar-idén (rad 140–186)

**Tolkien (rad 145–150, 161–163, 172–173, 182).** *The Silmarillion*,
utgiven av Christopher Tolkien, London: Allen & Unwin 1977, 365 s.
(`tolkien-1977`); *Unfinished Tales of Númenor and Middle-earth*, "ed. with
introd., comment., index and maps by Christopher Tolkien", London: Allen &
Unwin 1980, 472 s. (`tolkien-1980`) [båda bara bibliografiskt belagda, mot
Libris poster 4484163 och 4484166]. Jag har inte läst någon av böckerna;
de lämnas inte ut fritt. Allt kapitlet säger om maiar, Istari, Melians
gördel, Saruman och "den grå pilgrimen" är därför [ej verifierat mot
källan]. Libris-posten anger inte kapitelnamn, så att essän heter "The
Istari" och står i *Unfinished Tales* är också obelagt här. Se avvikelse 6.

**Generativa agenter.**
- Park m.fl. (`park-2023`): en arkitektur med minnesström, reflektion och
  planering ovanpå en språkmodell (gpt3.5-turbo, s. 8), prövad med
  "twenty-five agents" i en sandlåda (s. 1) [läst i fulltext]. Fotnot 1
  (s. 2): beteendena "aim to create a sense of believability, but they do
  not imply genuine agency" [läst i fulltext]. Kostnaden (s. 17): "The
  present study required substantial time and resources to simulate 25
  agents for two days, costing thousands of dollars in token credits and
  taking multiple days to complete" [läst i fulltext]. Agenterna "hallucinated
  embellishments to their knowledge" (s. 15) [läst i fulltext]. Sidorna är
  pdf:ens (arXiv-versionen med UIST-sidhuvud, 22 s.).
- Wang m.fl., Voyager (`wang-2023`, förtryck): en agent i Minecraft styrd
  av GPT-4 genom tre delar: en automatisk läroplan, ett växande bibliotek
  av färdigheter som körbar kod, och upprepad promptning med återkoppling
  (s. 1–2) [läst i fulltext]. Läroplanen skapas "based on the overarching
  goal of 'discovering as many diverse things as possible'", vilket
  författarna kallar "an in-context form of novelty search" (s. 2) [läst i
  fulltext]. Begränsningar (s. 10): "The GPT-4 API incurs significant costs.
  It is 15× more expensive than GPT-3.5"; läroplanen föreslår ibland
  omöjliga uppgifter, som en "copper sword" som inte finns i spelet [läst i
  fulltext].
- Vezhnevets m.fl., Concordia (`vezhnevets-2023`, förtryck): ett bibliotek
  för generativa agentbaserade modeller där en särskild agent, spelledaren
  (Game Master), simulerar omgivningen; agenterna beskriver på naturligt
  språk vad de vill göra, och spelledaren "checks the physical plausibility
  of agent actions and describes their effects". "In general, the GM can use
  any existing modeling technique to simulate the non-linguistic parts of
  the simulation (e.g. physical, chemical, digital, financial, etc)" (s. 3)
  [läst i fulltext]. Om valideringen: att finna villkoren under vilka en
  sådan modells förutsägelser går att lita på "should be highest priority
  right now for this nascent field" (s. 3) [läst i fulltext]. Figuren på
  s. 5 har en "Log of what happened" [läst i fulltext].
- Sumers m.fl., CoALA (`sumers-2023`, förtryck; pdf:ens sidhuvud säger
  "Published in Transactions on Machine Learning Research (02/2024)"): ett
  begreppsramverk som ordnar språkagenter efter tre dimensioner: "their
  information storage (divided into working and long-term memories); their
  action space (divided into internal and external actions); and their
  decision-making procedure" (s. 2) [läst i fulltext].
- Gao m.fl. (`gao-2024`): en översikt över språkmodeller i agentbaserad
  modellering, indelad i fyra domäner: "cyber, physical, social, and hybrid"
  (s. 1) [läst i fulltext]. Ekologi och arters samspel nämns som klassiska
  användningar av agentbaserade modeller (s. 3), men den fysiska domänens
  språkmodellstillämpningar i avsnittet på s. 16 är människors rörlighet,
  navigering, trafik och trådlösa nät [läst på stället]. Jag har inte
  hittat något arbete i översikten där en språkmodell styr ett djur i en
  ekologisk modell; hela översikten är inte genomsökt rad för rad.
- Argyle m.fl. (`argyle-2023`): GPT-3 betingad på tusentals verkliga
  svarandes bakgrund ger "silicon samples" som jämförs med mänskliga
  enkätsvar; egenskapen kallas "algorithmic fidelity", och slutsatsen gäller
  "in the realm of U.S. politics" (sammanfattningen och pdf-sida 2) [läst i
  fulltext].
- Grossmann m.fl. 2023 (*Science*): sammanfattningen är en enda mening,
  "Careful bias management and data fidelity are key" [läst sammanfattningen;
  utan post].

**Har en språkmodell en vilja? (rad 152–153).** Shanahan, McDonell och
Reynolds (`shanahan-2023`; läst i arXiv-versionen 2305.16367, 10 s., inte i
*Nature*-versionen):
- Rollspelet som ram, för att kunna beskriva beteendet "without falling into
  the trap of anthropomorphism" (s. 1) [läst i fulltext].
- "it isn't appropriate to ascribe full agency to a dialogue agent … A
  dialogue agent acts, but it doesn't act for itself. However, a simulacrum
  can role-play having full agency in this sense" (s. 5–6) [läst i
  fulltext].
- Om den underliggande modellen: "it has no agency of its own, not even in a
  degraded sense. Nor does it have beliefs, preferences, or goals of its
  own, not even simulated versions" (s. 6) [läst i fulltext].
- Avsnitt 8 heter "Role-playing Self-preservation" (s. 7) [läst i
  fulltext]. Se avvikelse 7.

**Att leda genom att gå först (rad 163–165).** Couzin, Krause, Franks och
Levin (`couzin-2005`, finns redan, omläst i `refs/inkommande/`): en modell
där några få individer har kunskap om en riktning, "such as knowledge about
the location of a food source, or of a migration route"; information kan
föras över "without signalling and when group members do not know which
individuals, if any, have information", och "the larger the group the
smaller the proportion of informed individuals needed to guide the group"
(sammanfattningen, s. 513) [läst på stället]. Det är den närmaste lästa
källan för Istarens sätt att verka.

**Elefanterna (rad 165–167, kapitlets \note).** Foley, Pettorelli och Foley
(`foley-2008`): kalvars överlevnad i en elefantpopulation under en svår
torka i Tanzania 1993. "Calf loss was higher among young mothers than among
more experienced mothers", och familjegrupper som stannade i national-
parken förlorade många kalvar "compared with the ones that left the Park".
Slutmeningen: extrema väderhändelser kan verka som selektion, "allowing
only individuals with the appropriate behaviour and/or knowledge to
survive" [läst sammanfattningen]. Sammanfattningen nämner varken matriark,
minne eller vatten. Fulltexten kom jag inte åt (se listan). McComb m.fl.
2001 handlar om social kunskap (igenkänning av läten i uppspelningsförsök),
inte om vatten [läst sammanfattningen; utan post]. Se avvikelse 8.

---

## Tabell: nya poster

| nyckel | läsnivå | sparad pdf |
|---|---|---|
| `cotrufo-2013` | fulltext | `refs/inkommande/cotrufo-2013.pdf` (mountainscholar.org) |
| `kallenbach-2016` | fulltext | `refs/inkommande/kallenbach-2016.pdf` (nature.com) |
| `vanderheijden-2015` | fulltext | `refs/inkommande/vanderheijden-2015.pdf` (dspace.library.uu.nl) |
| `andreassen-2021` | fulltext | `refs/inkommande/andreassen-2021.pdf` (link.springer.com) |
| `holdo-2009` | fulltext | `refs/inkommande/holdo-2009.pdf` (journals.plos.org) |
| `park-2023` | fulltext | `refs/inkommande/park-2023.pdf` (arXiv 2304.03442) |
| `wang-2023` | fulltext | `refs/inkommande/wang-2023.pdf` (arXiv 2305.16291) |
| `vezhnevets-2023` | fulltext | `refs/inkommande/vezhnevets-2023.pdf` (arXiv 2312.03664) |
| `sumers-2023` | fulltext | `refs/inkommande/sumers-2023.pdf` (arXiv 2309.02427) |
| `gao-2024` | fulltext | `refs/inkommande/gao-2024.pdf` (nature.com) |
| `argyle-2023` | fulltext | `refs/inkommande/argyle-2023.pdf` (cambridge.org) |
| `shanahan-2023` | fulltext (arXiv-versionen) | `refs/inkommande/shanahan-2023.pdf` (arXiv 2305.16367) |
| `amundson-2015` | sammanfattning | — |
| `hairston-1960` | sammanfattning | — |
| `oksanen-1981` | sammanfattning | — |
| `hopcraft-2010` | sammanfattning (PubMed) | — |
| `sinclair-2003` | sammanfattning (PubMed) | — |
| `wolff-1997` | sammanfattning | — |
| `lopezsepulcre-2005` | sammanfattning | — |
| `noymeir-1975` | sammanfattning | — |
| `foley-2008` | sammanfattning | — |
| `hassell-1975` | post | — |
| `tolkien-1977` | post (Libris) | — |
| `tolkien-1980` | post (Libris) | — |

Om posterna: `andreassen-2021` står hos Crossref med utgivningsåret 2020
(nätpubliceringen 28 december 2020); pdf:en säger "Oecologia (2021)
195:601–622", och posten bär 2021. Crossref och pdf:en stavar tredje
författaren "Fraucke Ecke". `shanahan-2023` bär *Nature*-uppgifterna ur
Crossref och arXiv-numret för den lästa versionen; titeln i *Nature* är
"Role play with large language models", i förtrycket "Role-Play with Large
Language Models". `park-2023` bär UIST-uppgifterna ur Crossref (som ger
andre författaren som "Joseph O'Brien"; arXiv har "Joseph C. O'Brien").
`sumers-2023` är förd som förtryck; tidskriftsuppgiften (TMLR 02/2024) står
bara i pdf:ens sidhuvud och är inte belagd mot någon post. `wolff-1997`,
`noymeir-1975` och `hassell-1975` har bara förstasidan hos Crossref.
Böckerna är belagda mot Libris, och `verifiedat` säger det.

## Tabell: kapitlets \note{...}

| rad | not | läge |
|---|---|---|
| 22 | "Heimsath 1997 not in refs" | **öppen**: posten belagd mot Crossref, artikeln stängd och oläst; ingen fri kopia. Hämtas för hand. |
| 64 | "source needed for the real-world 3.8 per cent" | **löst i sak, inte med litteratur**: talet är projektets egen mätning på Copernicus höjdmodell (0328), median 3,8 % (0,3–12 %), med förbehåll för falska sänkor. Texten bör säga det. |
| 74–75 | "source needed: scramble and contest; Beddington–DeAngelis interference" | **delvis**: `nicholson-1954`, `beddington-1975`, `deangelis-1975` finns (sammanfattningar); `hassell-1975` ny, bara post. Ingen läst källa använder orden scramble och contest. |
| 149–150 | "source needed: Tolkien, Unfinished Tales, 'The Istari'; references written from memory and to be checked" | **bibliografiskt löst, i sak öppen**: `tolkien-1977` och `tolkien-1980` belagda mot Libris; texterna olästa. |
| 166–167 | "source needed: Foley et al. 2008, not checked" | **delvis, och texten håller inte**: `foley-2008` läst i sammanfattning, som inte nämner matriark, minne eller vatten. |

## Ställen där kapitlets text säger något källorna inte stöder

1. **Rad 20–21**, "the soil production function that Arjun Heimsath and
   colleagues measured in 1997". 1997 är utgivningsåret (Crossref); när
   mätningarna gjordes har jag inte kunnat läsa. Säkrare: "described in
   1997" eller "published in 1997". Förnamnet Arjun står i Crossref-posten.
   Sakpåståendena (takten avtar med djupet; jorden kryper nedför
   sluttningen) är olästa.
2. **Rad 22–24**, "Humus binds nitrogen and water; in the topsoil it turns
   over in years to decades, at depth over thousands of years
   \parencite[fig.~1]{schmidt-2011}". Figur 1 bär bara ytjorden (20
   långtidsförsök i tempererat klimat, upp till 23 år). Djupet står i
   löptexten (*Deep soil carbon*): radiokolåldrar på 1 000 till över 10 000
   år är vanliga. Hänvisningen bör inte vara till figur 1 ensam. Artikeln
   säger dessutom att de klassiska humusämnena inte har återfunnits i
   marken; ordet "humus" och att det "binder kväve och vatten" kommer inte
   därifrån.
3. **Rad 24–27**, "a plant community recycles most of what it releases:
   about three-quarters of the nitrogen freed by decomposers is taken up
   again at once". Booth mäter mikrobernas assimilation (immobilisering) av
   ammonium, inte växtsamhällets upptag; det är nedbrytarna själva som tar
   upp det igen. Artikelns tal är 84 % av mineraliseringen i otransformerade
   data (s. 144); 70–76 % är projektets räkning ur regressionen i tabell 3.
   Artikeln varnar för att assimilationen sannolikt är överskattad (s. 145).
   "At once" har stöd: poolernas uppehållstid är omkring ett dygn.
4. **Rad 63–64**, "against about four per cent in real landscapes". Talet är
   en egen mätning på sextiofyra rutor ur en ytmodell, median 3,8 % med
   spannet 0,3–12 %, och grunddokumentet varnar för falska sänkor under
   skog. Det är inget allmänt värde för verkliga landskap, och spannet bör
   följa med.
5. **Rad 70–71**, "Populations of grazers are held in check by their food,
   by predators, by competition between individuals and by emigration".
   (a) Utvandringen: Wolffs modell säger att spridningen "has limited
   potential to regulate population density in any species", och att inre
   reglering inte bör väntas hos klövdjur. (b) Födan och rovdjuren är inte
   jämbördiga överallt: Hairston m.fl. säger att växtätare sällan är
   födobegränsade; Sinclair m.fl. 2003 att gränsen går vid omkring 150 kg,
   med predation under och födobegränsning över. (c) Sjukdom saknas i
   uppräkningen, fast boskapspesten höll Serengetis gnuer nere (Holdo m.fl.).
   Uppräkningen är inte fel som lista över föreslagna faktorer, men den
   framställer som enighet det som källorna behandlar som en strid.
6. **Rad 145–150**, Tolkien. Inget av detta är läst. Särskilt bör tre
   detaljer prövas mot texten innan de trycks: att Istari var just fem
   ("five of them"), att de kom "in the bodies of old men", och
   formuleringen om varför de sändes. Jag kan inte säga att de är fel, bara
   att de är obelagda. Detsamma gäller Melians gördel (rad 162–163),
   Saruman som varning (rad 172–173) och "grey pilgrim" (rad 182).
7. **Rad 152–153**, "a language model as a mind, and with it a will of their
   own. They would have no goal, only a wish to discover". (a) De lästa
   källorna avstår uttryckligen från att tillskriva agens: Park m.fl.
   fotnot 1 ("do not imply genuine agency"), Shanahan m.fl. ("acts, but it
   doesn't act for itself"; modellen har inga egna mål, "not even simulated
   versions"). "A will of their own" går längre än litteraturen. (b) I
   Voyager är lusten att upptäcka just ett mål som skrivs in i prompten
   ("the overarching goal of 'discovering as many diverse things as
   possible'"). "No goal, only a wish to discover" är alltså en motsägelse i
   de termer fältet använder: upptäckarlusten är målet.
8. **Rad 165–167**, "Elephant herds are said to survive droughts because an
   old matriarch remembers where water lies". Foley m.fl. 2008 handlar om
   kalvars överlevnad under en torka 1993, och sammanfattningen säger att
   förlusten var högre hos unga mödrar och i grupper som stannade i parken;
   matriark, minne och vatten nämns inte där. McComb m.fl. 2001 gäller
   social kunskap. "Are said to" räddar meningen formellt, men en hänvisning
   till Foley bär bara "grupper som lämnade parken förlorade färre kalvar,
   och författarna föreslår att beteende eller kunskap avgjorde".
9. **Rad 156–157**, "it would not starve, because it would know where the
   food is". Inget fel i sak (det är en avsikt), men källorna visar att en
   språkmodell inte säkert *vet*: Voyager föreslår föremål som inte finns,
   och Parks agenter broderar ut sina minnen. Concordia löser det med en
   spelledare som prövar handlingarnas fysiska rimlighet.
10. **Rad 185–186**, "What a language model would cost per simulated year
    has not been reckoned". Stämmer för projektet; litteraturen ger en
    storleksordning att ställa bredvid: 25 agenter i två speldygn kostade
    "thousands of dollars in token credits" (Park m.fl., s. 17).

## Påståenden jag inte lyckades belägga

- Heimsaths funktion: att takten avtar med djupet, att jorden kryper, och
  att det är en mätning (rad 19–22).
- "Humus binds nitrogen and water" (rad 22–23).
- Scramble och contest som begreppspar, och vem som skiljer dem åt (rad
  71–73); att interfererande betare bromsas med tätheten (rad 73–74) har
  bara sammanfattningar av Beddington och DeAngelis bakom sig.
- Allt om Tolkien (rad 145–150, 162–163, 172–173, 182), också att essän
  heter "The Istari" och står i *Unfinished Tales*.
- Matriarken som minns var vattnet finns (rad 165–167).
- Förnamn i löptexten: "Arjun Heimsath" (rad 20) är belagt mot Crossref.
  "J. R. R. Tolkien" (rad 145) är belagt mot Libris. Inga yrken,
  nationaliteter eller orter står i kapitlets löptext.
- Modellens egna tal (17 g/m², 20–33 %, fördubblingen och tredubblingen med
  timticken, en procent långsammare på tolv kärnor) har jag bara jämfört med
  `TODO.md`, underlaget och grunddokumentet, där de står; inget är
  omräknat.

## Arbeten belagda mot Crossref (eller bibliotekspost) utan post

Lästa i sammanfattning:
- Manzoni S, Taylor P, Richter A, Porporato A, Ågren GI (2012).
  Environmental and stoichiometric controls on microbial carbon-use
  efficiency in soils. *New Phytologist* 196(1): 79–91.
  doi 10.1111/j.1469-8137.2012.04225.x.
- Sinsabaugh RL, Manzoni S, Moorhead DL, Richter A (2013). Carbon use
  efficiency of microbial communities: stoichiometry, methodology and
  modelling. *Ecology Letters* 16(7): 930–939. doi 10.1111/ele.12113.
- Sinclair ARE (2003). Mammal population regulation, keystone processes and
  ecosystem dynamics. *Phil. Trans. R. Soc. B* 358(1438): 1729–1740.
  doi 10.1098/rstb.2003.1359. ("Resource limitation is the fundamental cause
  of regulation.")
- Sinclair ARE (1975). The resource limitation of trophic levels in tropical
  grassland ecosystems. *J. Anim. Ecol.* 44(2): 497. doi 10.2307/3608.
- McNaughton SJ (1984). Grazing lawns: animals in herds, plant form, and
  coevolution. *Am. Nat.* 124(6): 863–886. doi 10.1086/284321.
- Lambin X, Petty SJ, Mackinnon JL (2000). Cyclic dynamics in field vole
  populations and generalist predation. *J. Anim. Ecol.* 69(1): 106–119.
  doi 10.1046/j.1365-2656.2000.00380.x.
- Anderson RM, May RM (1978). Regulation and stability of host-parasite
  population interactions: I. Regulatory processes. *J. Anim. Ecol.* 47(1):
  219. doi 10.2307/3933.
- Evans MR m.fl. (2013). Do simple models lead to generality in ecology?
  *Trends Ecol. Evol.* 28(10): 578–583. doi 10.1016/j.tree.2013.05.022.
- Bond WJ, Keeley JE (2005). Fire as a global 'herbivore': the ecology and
  evolution of flammable ecosystems. *Trends Ecol. Evol.* 20(7): 387–394.
  doi 10.1016/j.tree.2005.04.025.
- Grossmann I m.fl. (2023). AI and the transformation of social science
  research. *Science* 380(6650): 1108–1109. doi 10.1126/science.adi1778.
- Bender EM, Gebru T, McMillan-Major A, Shmitchell S (2021). On the dangers
  of stochastic parrots. *Proc. 2021 ACM Conference on Fairness,
  Accountability, and Transparency*: 610–623. doi 10.1145/3442188.3445922.
  (Kapitlet berör inte ämnet.)
- McComb K, Moss C, Durant SM, Baker L, Sayialel S (2001). Matriarchs as
  repositories of social knowledge in African elephants. *Science*
  292(5516): 491–494. doi 10.1126/science.1057895.
- McComb K m.fl. (2011). Leadership in elephants: the adaptive value of age.
  *Proc. R. Soc. B* 278(1722): 3270–3276. doi 10.1098/rspb.2011.0168.
- Brent LJN m.fl. (2015). Ecological knowledge, leadership, and the
  evolution of menopause in killer whales. *Current Biology* 25(6): 746–750.
  doi 10.1016/j.cub.2015.01.037. (Sammanfattningarna för de två sista finns
  i `k26/oa/` men är inte använda ovan.)

Bara posten:
- van der Heijden MGA m.fl. (1998). Mycorrhizal fungal diversity determines
  plant biodiversity, ecosystem variability and productivity. *Nature*
  396(6706): 69–72. doi 10.1038/23932.
- Vitousek PM m.fl. (2002). Towards an ecological understanding of
  biological nitrogen fixation. *Biogeochemistry* 57–58(1): 1–45.
  doi 10.1023/A:1015798428743.
- Fretwell SD (1977). The regulation of plant communities by the food
  chains exploiting them. *Perspectives in Biology and Medicine* 20(2):
  169–185. doi 10.1353/pbm.1977.0087. (Crossref anger en andra författare,
  "Barach, Alvan L.", som ser ut som ett fel i posten; inte utrett.)
- Krebs CJ, Myers JH (1974). Population cycles in small mammals. *Advances
  in Ecological Research* 8: 267–399. doi 10.1016/S0065-2504(08)60280-9.
  (Bandnumret 8 saknas hos Crossref och är [ej verifierat].)
- Anderson RM, May RM (1979). Population biology of infectious diseases:
  Part I. *Nature* 280(5721): 361–367. doi 10.1038/280361a0.
- Fishlock V, Caldwell C, Lee PC (2016). Elephant resource-use traditions.
  *Animal Cognition* 19(2): 429–433. doi 10.1007/s10071-015-0921-x.
- Smith SE, Read DJ (2008). *Mycorrhizal Symbiosis*. Academic Press.
  doi 10.1016/B978-0-12-370526-6.X5001-6 (Crossref utan författare; Libris
  ger "Smith, Sally E.", San Diego/London: Academic Press 2008; upplagan
  och medförfattaren är [ej verifierat]).
- Jenny H (1941). *Factors of Soil Formation: A System of Quantitative
  Pedology*. New York, 281 s. (Libris post 787605; serien "McGraw-Hill
  publications in the agricultural sciences", förlaget anges inte i fältet
  men följer av serien).
- Wynne-Edwards VC (1962). *Animal Dispersion in Relation to Social
  Behaviour*. Edinburgh: Oliver and Boyd (Libris post 8193969).

Ej sökta, fast uppdraget nämner dem: Brown 1969 (Crossref-sökningen gav
ingen träff), Sinclair 1989, Box/Levins m.fl. (finns redan), Jenkinson &
Rayner och Parton (finns redan), Smith & Read utöver posten.

## Fria för människa, hämtas för hand

Värden spärrade den automatiska klienten (403 med botkontroll om inget
annat sägs); jag har inte gått runt någon spärr.

- `foley-2008`: https://pmc.ncbi.nlm.nih.gov/articles/PMC2610102/ (PMC:s
  pdf-adress gav en html-sida, Europe PMC och Royal Society 403; NCBI
  E-utilities lämnar bara sammanfattningen, "The publisher of this article
  does not allow downloading of the full text in XML form"). **Viktigast**,
  eftersom rad 165–167 hänger på den.
- Sinclair 2003 (*Phil. Trans.*):
  https://pmc.ncbi.nlm.nih.gov/articles/PMC1693264/
- `amundson-2015`: https://escholarship.org/content/qt8f42m6w4/qt8f42m6w4.pdf
- `hopcraft-2010`: https://www.cell.com/article/S0169534709002626/pdf eller
  https://research.rug.nl/en/publications/45b88dff-588d-47e6-9d7b-683d0f2abfd9
- Manzoni m.fl. 2012:
  https://onlinelibrary.wiley.com/doi/pdfdirect/10.1111/j.1469-8137.2012.04225.x
- Lambin m.fl. 2000 (inte försökt, samma värd som ovan):
  https://onlinelibrary.wiley.com/doi/pdfdirect/10.1046/j.1365-2656.2000.00380.x
- Bender m.fl. 2021: https://dl.acm.org/doi/pdf/10.1145/3442188.3445922
- McComb m.fl. 2011: https://pmc.ncbi.nlm.nih.gov/articles/PMC3169024/
  (inte försökt efter att samma värdar spärrat de andra)
- Brent m.fl. 2015:
  https://ore.exeter.ac.uk/repository/bitstream/10871/32919/9/1-s2.0-S096098221500069X-main.pdf
  (svar 202 utan innehåll)

Inte fria, så vitt jag kunnat se: `heimsath-1997` (Nature), `nicholson-1954`
(CSIRO, 404 på pdf-adressen), `hassell-1975`, `wolff-1997`, `noymeir-1975`
(JSTOR), `hairston-1960`, `oksanen-1981`, `lopezsepulcre-2005` (University
of Chicago Press), `sinclair-2003` (Nature), Fishlock m.fl. 2016 (Springer
gav en html-sida), Tolkiens böcker.

Om hämtningen: alla begäranden gick med klientnamnet "kallpass/1.0
(bibliographic check)". För `foley-2008` prövade jag tre värdar i följd
(Europe PMC, förlaget, PMC) och för `hopcraft-2010` två (förlaget,
Groningens arkiv); alla är verkets egna utgivare eller arkiv, ingen är en
spegel, och ingen gav filen. Hela loggen står i `k26/hamtlogg.tsv`.
