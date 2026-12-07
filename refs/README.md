# Källor i fulltext

Källorna som grunddokumenten och koden hänvisar till. Pdf-filerna ignoreras
av git (`*.pdf` i `.gitignore`), men den här listan spåras, så att det syns
vilka källor som behövs och vilka som finns lokalt.

## Namngivning

`förstaförfattare-år.pdf` (eller `.txt` för en källa som bara finns som text; `refs/*.txt` ignoreras också av git), i gemener och ASCII: å och ä blir a, ö och ü blir
o, mellanslag och bindestreck i namnet tas bort (`clutton-brock` →
`cluttonbrock`). Har en författare flera källor samma år läggs a, b … till:
`weiner-1990a.pdf`. Saknas en uppgift tas den ur pdf:en när den hämtas.

Grunddokumenten hänvisar med sökvägen, till exempel `refs/muller-2013.pdf`,
bredvid den bibliografiska uppgiften. Ett tal som läses ur en källa märks med
var det står: ekvation, tabell eller avläst ur figur.

## Listan

Status: **finns** — filen ligger här; **saknas** — ska hämtas; **ingen åtkomst** — användaren nådde den inte 28 november; **valfri** —
täcks av en annan källa. *Fri* betyder troligen fritt tillgänglig, inte
kontrollerat.

### 1. Byggplanen 0258–0265: aptiten, ätandet, sömnen, farten

| fil | referens | förankrar | status |
|---|---|---|---|
| `muller-2013.pdf` | Müller DWH, Codron D, Meloro C, Munn A, Schwarm A, Hummel J, Clauss M (2013). Assessing the Jarman–Bell Principle: scaling of intake, digestibility, retention time and gut fill with body mass in mammalian herbivores. *Comp. Biochem. Physiol. A* 164: 129–140 | tarmens fyllnad, uppehållstiden och intaget, tabell 3–5; ekv. 7 för smältbarheten (`docs/metabolismen.md` §3) | **finns** |
| `shipley-1994.pdf` | Shipley LA, Gross JE, Spalinger DE, Hobbs NT, Wunder BA (1994). The scaling of intake rate in mammalian herbivores. *Am. Nat.* 143: 1055–1082 | `t_bit`, tuggan ∝ M^0,72, `R_tugg`, Imax | **finns** |
| `spalinger-1992.pdf` | Spalinger DE, Hobbs NT (1992). Mechanisms of foraging in mammalian herbivores: new models of functional response. *Am. Nat.* 140: 325–348 | ätandets form (`docs/synens-axlar.md` §10b) | **finns** |
| `illius-1987.pdf` | Illius AW, Gordon IJ (1987). The allometry of food intake in grazing ruminants. *J. Anim. Ecol.* 56: 989–999 | munnens bredd `b = 8,6 · M^0,36` mm | **finns** |
| `szymczak-2020.pdf` | Szymczak LS, de Moraes A, Sulc RM, Monteiro ALG, Lang CR, Moraes RF, da Silva DFF, Bremm C, Carvalho PCF (2020). Tall fescue sward structure affects the grazing process of sheep. *Sci. Rep.* 10: 11786 (PMC7366922) | tackornas tugga 91,5 mg och 5,61 g/min, som `R_tugg` löses ur | **finns** |
| `fortin-2006.pdf` | Fortin D (2006). The allometry of plant spacing that regulates food intake rate in mammalian herbivores. *Ecology* 87: 1861 | växtavstånd och intagstakt | **finns** |
| `heglund-1988.pdf` | Heglund NC, Taylor CR (1988). Speed, stride frequency and energy cost per stride: how do they change with body size and gait? *J. Exp. Biol.* 138: 301–318 | travfarten `1,09 · M^0,222` m/s; stegfrekvensen vid föredragen trav `3,35 · M^−0,130` steg/s (tabell 3) och steglängden ur dem (`docs/bilden.md` 13.2) | **finns** |
| `alexander-1979.pdf` | Alexander RMcN, Jayes AS, Maloiy GMO, Wathuta EM (1979). Allometry of the limb bones of mammals from shrews to elephant. *J. Zool.* 189: 305–314 | räckvidden ∝ M^⅓; benens längd och grovlek (`docs/bilden.md` 13.2) | ingen åtkomst |
| `savage-2007.pdf` | Savage VM, West GB (2007). A quantitative, theoretical framework for understanding mammalian sleep. *PNAS* 104: 1051–1056 (PMC1783362) | sömnen `9,47 · M^−0,159` h | **finns** |
| `allison-1976.pdf` | Allison T, Cicchetti DV (1976). Sleep in mammals: ecological and constitutional correlates. *Science* 194: 732–734. Skannad, utan textlager | sömnens dataset | **finns** |
| `siegel-2005.pdf` | Siegel JM (2005). Clues to the functions of mammalian sleep. *Nature* 437: 1264–1271. Författarmanuset (NIHMS1770336) | växtätare sover minst | **finns** |
| `cluttonbrock-1983.pdf` | Clutton-Brock TH, Harvey PH (1983). The functional significance of variation in body size among mammals. I Eisenberg & Kleiman (red.) *Advances in the Study of Mammalian Behavior* | kontrollvärde för munnens bredd, 8,0 · M^0,33 | valfri (bok) |
| — | **källa saknas i dokumentet:** återhämtningen efter hårt arbete (råtta 0–1 h och 1–24 h, öring 0,23 och 2,1 h), `docs/synens-axlar.md` §10b | tröttheten, 0264 | ska letas fram |

### 2. Det byggda: kroppen och floran

| fil | referens | förankrar | status |
|---|---|---|---|
| `clauss-2013.pdf` | Clauss M, Steuer P, Müller DWH, Codron D, Hummel J (2013). Herbivory and body size: allometries of diet quality and gastrointestinal physiology, and implications for herbivore ecology and dinosaur gigantism. *PLoS ONE* 8: e68714 | tarmens fyllnad, avläst ur figur 6 | **finns** |
| `parra-1978.pdf` | Parra R (1978). Comparison of foregut and hindgut fermentation in herbivores. I Montgomery (red.) *The Ecology of Arboreal Folivores*, s. 205–229 | tarmen ∝ M¹ | valfri (bok; täcks av `muller-2013`) |
| `taylor-1982.pdf` | Taylor CR, Heglund NC, Maloiy GMO (1982). Energetics and mechanics of terrestrial locomotion I. *J. Exp. Biol.* 97: 1–21 | transportkostnaden M^−0,316 | ingen åtkomst |
| `garland-1983.pdf` | Garland T (1983). Scaling the ecological cost of transport to body mass in terrestrial mammals. *Am. Nat.* 121: 571–587 | dagsvandringen ∝ M^0,25 | **finns** |
| `smith-1974.pdf` | Smith CC, Fretwell SD (1974). The optimal balance between size and number of offspring. *Am. Nat.* 108: 499–506 | fröets inre optimum | **finns** |
| `schwinning-1998.pdf` | Schwinning S, Weiner J (1998). Mechanisms determining the degree of size asymmetry in competition among plants. *Oecologia* 113: 447–455 | asymmetrisk ljuskonkurrens | ingen åtkomst |
| `weiner-1990.pdf` | Weiner J (1990). Asymmetric competition in plant populations. *TREE* 5: 360–364 | samma | ingen åtkomst |
| `bloom-1985.pdf` | Bloom AJ, Chapin FS, Mooney HA (1985). Resource limitation in plants — an economic analogy. *Annu. Rev. Ecol. Syst.* 16: 363–392 | rot mot skott | **finns** |
| `brouwer-1963.pdf` | Brouwer R (1963). Some aspects of the equilibrium between overground and underground plant parts. *Jaarboek IBS Wageningen* 1963: 31–39. Filen är hela årsboken (66 s.), artikeln börjar på s. 31 | rot mot skott | **finns** |

### 3. Marken och regleringen

| fil | referens | förankrar | status |
|---|---|---|---|
| `heimsath-1997.pdf` | Heimsath AM, Dietrich WE, Nishiizumi K, Finkel RC (1997). The soil production function and landscape equilibrium. *Nature* 388: 358–361 | jordbildningen (`docs/geologin-och-vattnet.md` 7.2, 7.8) | ingen åtkomst |
| `ballerini-2008.pdf` | Ballerini M m.fl. (2008). Interaction ruling animal collective behavior depends on topological rather than metric distance. *PNAS* 105: 1232–1237 (PMC2234121) | flockningen | **finns** |

### 4. Bladen, stammen och höjden (`docs/vaxternas-livscykel.md` 10.1)

| fil | referens | förankrar | status |
|---|---|---|---|
| `wright-2004.pdf` | Wright IJ m.fl. (2004). The worldwide leaf economics spectrum. *Nature* 428: 821–827 | specifik bladarea, 5–50 m²/kg | **finns** |
| `niklas-2001.pdf` | Niklas KJ, Enquist BJ (2001). Invariant scaling relationships for interspecific plant biomass production rates and body size. *PNAS* 98: 2922–2927 | höjden mot massan | **finns** |
| `moles-2009.pdf` | Moles AT m.fl. (2009). Global patterns in plant height. *J. Ecol.* 97: 923–932 | höjdens fördelning | **finns** |
| `poorter-2012.pdf` | Poorter H m.fl. (2012). Biomass allocation to leaves, stems and roots: meta-analyses of interspecific variation and environmental control. *New Phytol.* 193: 30–50 (publicerad online 2011) | blad, stam och rot mot plantans storlek | **finns** |
| `monteith-1977.pdf` | Monteith JL (1977). Climate and the efficiency of crop production in Britain. *Phil. Trans. R. Soc. B* 281: 277–294 | ljusutnyttjandet ε, g torrsubstans per MJ PAR (10.2) | ingen åtkomst — talet citeras i `ruimy-1995` s. 17 |
| `monsi-1953.pdf` | Monsi M, Saeki T (1953). Über den Lichtfaktor in den Pflanzengesellschaften und seine Bedeutung für die Stoffproduktion. *Jap. J. Bot.* 14: 22–52 (engelsk översättning: *Ann. Bot.* 95: 549–567, 2005) | ljusets utsläckning k (10.2) | **finns** — filen är översättningen från 2005 |
| `scurlock-2002.pdf` | Scurlock JMO, Johnson K, Olson RJ (2002). Estimating net primary productivity from grassland biomass dynamics measurements. *Global Change Biol.* 8: 736–753 | gräsmarkens nettoprimärproduktion att mäta mot (10.2) | **finns** |
| `niklas-1992.txt` | Niklas KJ (1992). *Plant Biomechanics: An Engineering Approach to Plant Form and Function*. University of Chicago Press | stjälkens böjstyvhet (10.3); ved: E 5,0–14,5 GN/m² och ρ 353–977 kg/m³ för 33 arter (tabell 2.3), E_L 11,3 ± 4,4 GN/m² (tabell 6.4), grön ved `E = 1,36·10¹⁰ · g` N/m² i böjning (tabell 6.5), E/ρ ungefär konstant (kap. 8, efter ekv. 8.7); vitlökens blomstängel E 3,55·10⁸ N/m² (tabell 7.3); säkerhetsfaktorn ~2 för ettåriga stjälkar, 3–4 för vedartade, ≥4 för trädstammar (kap. 7, efter ekv. 7.36) | **finns** — som text, utan sidnummer; hänvisa med kapitel och ekvation |
| — | källa för bladens kompensationspunkt för ljus | kronan ur ljuset (10.3) | **täcks av `monsi-1953`** (s. 559 och 564 i översättningen) |
| — | ljusutnyttjandet ε, ersättning för `monteith-1977` | 10.2 | **täcks av `ruimy-1995`** |
| — | djurets dragkraft mot kroppsmassan, för att böja en stjälk | styvheten (10.3) | ska letas fram |
| `allen-1998.pdf` | Allen RG, Pereira LS, Raes D, Smith M (1998). *Crop evapotranspiration — Guidelines for computing crop water requirements*. FAO Irrigation and Drainage Paper 56. FAO, Rom | instrålningen: `Ra` ekv. 21–25 (s. 46), Ångström ekv. 35 (s. 50, `a_s` 0,25, `b_s` 0,50), Hargreaves ekv. 50 (s. 60, `kRs` 0,16 inland, 0,19 kust) (10.2) | **finns** — hela rapporten |
| `steduto-2012.pdf` | Steduto P, Hsiao TC, Fereres E, Raes D (2012). *Crop yield response to water*. FAO Irrigation and Drainage Paper 66. FAO, Rom | vattnets produktivitet normerad mot ET₀, WP* = B / Σ(Tr/ET₀) (ekv. 5, s. 24): nästan konstant oavsett vattenstress när näringen räcker; 14–20 g/m² för C3, ~30 för C4 (s. 240) (10.6) | **finns** — hämtad från fao.org |
| `mccree-1972.pdf` | McCree KJ (1972). Test of current definitions of photosynthetically active radiation against leaf photosynthesis data. *Agric. Meteorol.* 10: 443–453 | PAR-bandet 400–700 nm och 4,57 mol fotoner per MJ | valfri — talen citeras i `noriegagardea-2021` och `proutsos-2022` |
| `morenocuenca-2025.pdf` | Moreno-Cuenca L, Navas-Guzmán F, Doppler L, Foyo Moreno I (2025). Evaluation of the partition of global solar radiation into UVA, PAR, and NIR components in a rural environment. *Remote Sens.* 17: 3439 | PAR/Rs = 0,433 ± 0,044 i energienheter, åtta år vid Lindenberg (52°N); högst sommartid och vid mulet väder (sammanfattningen) | **finns** |
| `proutsos-2022.pdf` | Proutsos ND, Liakatas A, Alexandris SG, Tsiros IX, Tigkas D, Halivopoulos G (2022). Atmospheric factors affecting global solar and photosynthetically active radiation relationship in a Mediterranean forest site. *Atmosphere* 13: 1207 | PAR/Rs = 0,446 (sommar 0,462, höst 0,432), Grekland 2009–2014 (sammanfattningen) | **finns** |
| `noriegagardea-2021.pdf` | Noriega Gardea MMA, Corral Martínez LF, Anguiano Morales M, Trujillo Schiaffino G, Salas Peimbert DP (2021). Modeling photosynthetically active radiation: a review. *Atmósfera* 34: 357–370 | översikt: PAR/Rs 0,40–0,55; 4,57 ± 0,1 µmol/J (McCree) | **finns** |
| `ruimy-1995.pdf` | Ruimy A, Jarvis PG, Baldocchi DD, Saugier B (1995). CO2 fluxes over plant canopies and solar radiation: a review. *Adv. Ecol. Res.* 26: 1–68 | ljusutnyttjandet: Monteith 1977:s 3 g TS per MJ absorberad PAR (s. 17); daglig lutning 0,020 mol CO2 per mol fotoner (tabell 2.2); gräsmarkernas initiala lutning 0,025 (tabell 2.1) | **finns** — ersätter `monteith-1977` |

| `new-2002.pdf` | New M, Lister D, Hulme M, Makin I (2002). A high-resolution data set of surface climate over global land areas. *Clim. Res.* 21: 1–25 | CRU CL 2.0: 10'-rutnät av normaler 1961–90 (solskensandel från 4 792 stationer, temperatur, dygnsspann, nederbörd). Datafilerna hämtas från crudata.uea.ac.uk till `runs/hamtat-cru` (10.2c) | **finns** |
| `dai-1999.pdf` | Dai A, Trenberth KE, Karl TR (1999). Effects of clouds, soil moisture, precipitation, and water vapor on diurnal temperature range. *J. Climate* 12: 2451–2473 | molnen bestämmer dygnsspannets geografi och minskar det med 25–50 % (sammanfattningen); Hargreaves väg är därför cirkulär (10.2c) | **finns** |
### 5. Markens kväve (10.2a)

| fil | referens | förankrar | status |
|---|---|---|---|
| `booth-2005.pdf` | Booth MS, Stark JM, Rastetter E (2005). Controls on nitrogen cycling in terrestrial ecosystems: a synthetic analysis of literature data. *Ecol. Monogr.* 75: 139–157 | mineraliseringens takt mot markens kvävehalt | **finns** |
| `post-1985.pdf` | Post WM, Pastor J, Zinke PJ, Stangenberger AG (1985). Global patterns of soil nitrogen storage. *Nature* 317: 613–616 | markens kväveförråd per biom | ingen åtkomst |
| `parton-1987.pdf` | Parton WJ, Schimel DS, Cole CV, Ojima DS (1987). Analysis of factors controlling soil organic matter levels in Great Plains grasslands. *Soil Sci. Soc. Am. J.* 51: 1173–1179 | markens organiska förråd (CENTURY) | ingen åtkomst |
| `cleveland-1999.pdf` | Cleveland CC, Townsend AR, Schimel DS, Fisher H, Howarth RW, Hedin LO, Perakis SS, Latty EF, von Fischer JC, Elseroad A, Wasson MF (1999). Global patterns of terrestrial biological nitrogen fixation in natural ecosystems. *Global Biogeochem. Cycles* 13: 623–645 | fixeringen i tempererad gräsmark 0,23–0,31 g N/m²·år, mest icke-symbiotisk (tabell 5b); fixeringen mot avdunstningen (figur 1) (geologin 7.9) | **finns** |
| `schmidt-2011.pdf` | Schmidt MWI m.fl. (2011). Persistence of soil organic matter as an ecosystem property. *Nature* 478: 49–56 | humusens omsättning: år till decennier i ytjorden (figur 1), 1 000–10 000 år på djupet (geologin 7.9) | **finns** |
| `galloway-2004.pdf` | Galloway JN, Dentener FJ, Capone DG, Boyer EW, Howarth RW, Seitzinger SP, Asner GP, Cleveland CC, Green PA, Holland EA, Karl DM, Michaels AF, Porter JH, Townsend AR, Vörösmarty CJ (2004). Nitrogen cycles: past, present, and future. *Biogeochemistry* 70: 153–226 | nedfallet: 50–100 mg N/m²·år i avlägsna landområden 1860, över 750 i stora delar av Europa i början av 1990-talet (s. 172–173) (geologin 7.9) | **finns** |
| — | fixeringens kostnad i kol för symbiotisk fixering, 2,5–4 g C per g N (till exempel Holland m.fl. 2023, *New Phytol.*) | en framtida fixerande växtegenskap (geologin 7.9) | ska letas fram; behövs inte för förslaget |
| — | jordens skrymdensitet och matjordens djup, för att räkna Booths halter per kg till förråd per m² | geologin 7.9 | ska letas fram |

### 6. Facit för floran: årstiden, kylan, förnan (A9, `docs/vaxternas-livscykel.md` 10.6a)

| fil | referens | förankrar | status |
|---|---|---|---|
| `wingler-2016.pdf` | Wingler A, Hennessy D (2016). Limitation of grassland productivity by low temperature and seasonality of growth. *Front. Plant Sci.* 7: 1130. doi:10.3389/fpls.2016.01130 (översikt, fri åtkomst) | produktionens årstid: högst sen vår och försommar, avtagande under sommaren (s. 2, Hurtado-Uria 2013a), CO₂-upptaget högst april–maj (s. 4, Peichl 2011); kylan begränsar **tillväxten och inte fotosyntesen** (sink-begränsning, s. 2), upptaget fortsätter året runt även under 0 °C (s. 2, Skinner 2007); bladens förlängning låg ned till 0 °C och kraftigt stigande över 5 °C (s. 2, Peacock 1975, Nagelmüller 2016); markens temperatur på 50–100 mm styr våren (tabell 1, s. 4) | **finns** |
| — | Hurtado-Uria C m.fl. (2013a), grästillväxt och väder vid Moorepark 1982–2010 (*Grass Forage Sci.*), primärkällan för årstidens kurva i kg TS/ha·dygn | årstidens kurva i tal | ska letas fram |
| `peacock-1975-I.pdf` | Peacock JM (1975). Temperature and leaf growth in *Lolium perenne*. I. The thermal microclimate: its measurement and relation to crop growth. *J. Appl. Ecol.* 12: 99–114 | bladförlängningen mot dygnsmedeltemperaturen i fält, våren 1969: `y = α + β e^(k t)` mm/dygn (s. 107), konstanterna i tabell 3 (s. 110): luft 5 cm α −2,16, β 3,19, k 0,14 (r 0,95); markytan −0,15, 1,26, 0,23 (r 0,96); 2 cm djup 0,89, 0,59, 0,32. **Ingen tröskeltemperatur** (s. 111, fig. 9). Högsta takt 32,2 mm/dygn vid dag/natt 22,9/12,0 °C (s. 111, tabell 2) | **finns** |
| `peacock-1975-II.pdf` | Peacock JM (1975). … II. The site of temperature perception. *J. Appl. Ecol.* 12: 115–123 | temperaturen verkar vid stamspetsen (skottets tillväxtpunkt, vid markytan hos gräs), inte allmänt i mark eller luft (sammanfattningen) | **finns** |
| `peacock-1975-III.pdf` | Peacock JM (1975). … III. Factors affecting seasonal differences. *J. Appl. Ecol.* 12: 685–697 | vid samma temperatur växer bladen fortare på våren än på hösten: 20 % vid 5 °C, 50 % vid 10 °C och 100 % vid 14 °C (s. 688, fig. 1). Skillnaden är endogen och kopplad till övergången till blomning (sammanfattningen) | **finns** |
| `peacock-1976.pdf` | Peacock JM (1976). Temperature and leaf growth in four grass species. *J. Appl. Ecol.* 13: 225–232 | bladförlängningen mot stamspetsens temperatur är **linjär inom varje fas** och brantare efter blomanläggningen (tabell 1, s. 229): *L. perenne* vegetativ `−1,13 + 0,75 T` (noll vid 1,5 °C), reproduktiv `−8,21 + 1,75 T` (4,7 °C); *Festuca arundinacea* V 0,86/°C (4,5 °C), *Phleum pratense* V 0,52/°C (1,5 °C), *L. multiflorum* V 0,64/°C (−1,7 °C). I vegetativ fas skiljer arterna sig i lutning, i reproduktiv inte (sammanfattningen). 1975 års exponentiella kurva är alltså delvis fasbytet sett över säsongen | **finns** |
| `gallagher-2015.pdf` | Gallagher JA, Cairns AJ, Thomas D, Timms-Taravella E, Skøt K, Charlton A, Williams P, Turner LB (2015). Fructan synthesis, accumulation and polymer traits. II. Fructan pools in populations of perennial ryegrass (*Lolium perenne* L.) … *Front. Plant Sci.* 6: 864. doi:10.3389/fpls.2015.00864 (fri åtkomst) | förrådets storlek: vattenlösliga kolhydrater 87–286 mg/g TS i yngsta bladet på våren och 20–250 mg/g i hela skottet, säsongsmedel 109–163 mg/g (inledningen, s. 2, med Turner 2006, Farrar 2012 och Gallagher 2015a). Förbehåll: förädlade populationer, valda för hög halt | **finns** |
| `echchatir-2025.pdf` | Ech-Chatir L, Er-Raki S, Rodriguez JC, Meddich A (2025). Advances in crop growth modeling: a review of perennial crop and beneficial soil microorganism approaches. *Agric. Water Manage.* 315: 109548 | översikt över 44 grödmodeller, 45 studier av fleråriga vall- och energigräs (tabell 3): fleråriga växter kräver förråd för övervintring och återväxt (avsnitt 4); pekar på BASGRA, LINGRA och CATIMO för vallgräs | **finns** |
| `hoglind-2016.pdf` | Höglind M, Van Oijen M, Cameron D, Persson T (2016). Process-based simulation of growth and overwintering of grassland using the BASGRA model. *Ecol. Model.* 335: 1–15 (accepterat manus, NERC NORA) | **förrådets modell i en etablerad vallmodell:** källan är fotosyntes plus omfördelat förråd, och sänkorna (avhärdning, förrådet, blad, stam, rot) har styrkor utan källbegränsning (s. 7, rad 137–149 och 229–249); bladens sänka följer en bladförlängning som är linjär i temperaturen enligt Peacock 1976 (rad 254–260); förrådet är kolet i de vattenlösliga kolhydraterna, uppmätt 0,15 g/g i medel (tabell 2) och 13–28 % av biomassan i december–januari (rad 335–337) | **finns** |
| `martinezvilalta-2016.pdf` | Martínez-Vilalta J, Sala A, Asensio D, Galiano L, Hoch G, Palacio S, Piper FI, Lloret F (2016). Dynamics of non-structural carbohydrates in terrestrial plants: a global synthesis. *Ecol. Monogr.* 86: 495–516 (accepterat manus, UAB:s arkiv) | **kolförrådets tak (0385):** de icke-strukturella kolhydraterna är omkring 10 % av torrvikten i medel, högst i bladen och lägst i stammen (sammanfattningen, rad 39); örterna ligger högre än vedväxterna i alla organ (hypotes 2, fig. 3, rad 439–447); säsongens minimum är i medel 46 % av maximum, och förrådet töms sällan (rad 45 och 826–831) | **finns** |
| — | Poorter H, Remkes C (1990). Leaf area ratio and net assimilation rate of 24 wild species differing in relative growth rate. *Oecologia* 83: 553–559 | RGR 113–356 mg/g·dygn hos groddplantor vid optimal näring (sammanfattningen). Gäller groddplantor; ett etablerat bestånds relativa tillväxt är en tiopotens lägre (10.7) | sammanfattningen läst; fulltext vid behov |
| — | Grime JP, Hunt R (1975). Relative growth-rate: its range and adaptive significance in a local flora. *J. Ecol.* 63: 393–422 | RGRmax för 132 arter (groddplantor) | vid behov (JSTOR) |
| — | förnans och den stående döda massans mängd i tempererad fuktig gräsmark, g/m² | facit för förnan | inte funnen: Matthews 1997 och Holland m.fl. (ORNL DAAC 1244) täcker mest skog |
| — | plantor per m² | facit för antalet | kräver först ett beslut om vad en modellplanta motsvarar (genet, skott, tuva; A8) |

### 7. Granskningens åtgärder: vattnet, kvävet och rötterna (`rapporter/2026-11-30-heuristik-granskning.md`)

| fil | referens | förankrar | status |
|---|---|---|---|
| `dura-2024.pdf` | Dura V, Evin G, Favre A-C, Penot D (2024). Spatial variability in the seasonal precipitation lapse rates in complex topographical regions – application in France. *Hydrol. Earth Syst. Sci.* 28: 2579–2601 (fri åtkomst) | nederbördens höjdgradient: 4,7 % per 100 m på vintern och 2,8 % på sommaren, medel över 23 massiv i de franska Alperna på delregional skala (s. 2592, tabell 3 s. 2593) | **finns** |
| `beck-2013.pdf` | Beck HE, van Dijk AIJM, Miralles DG, de Jeu RAM, Bruijnzeel LA, McVicar TR, Schellekens J (2013). Global patterns in base flow index and recession based on streamflow observations from 3394 catchments. *Water Resour. Res.* 49: 7843–7863 (ANU:s arkiv) | basflödet som linjärt magasin `Q = κ S` (ekv. 1, s. 7845); κ i median 0,08 per dygn för Köppen Cf och 0,05 för Df (tabell 4, s. 7856) | **finns** |
| `vergutz-2012.pdf` | Vergutz L, Manzoni S, Porporato A, Novais RF, Jackson RB (2012). Global resorption efficiencies and concentrations of carbon and nutrients in leaves of terrestrial plants. *Ecol. Monogr.* 82: 205–220 | gröna blads N: örter 2,12 %, gräs 1,94 %, alla 1,84 % av TS; C 44 % (tabell 2, s. 210); N-återtagning 62,1 % i medel och 74,6 % för gräs (s. 211, fig. 4) | **finns** |
| `gordon-2000.pdf` | Gordon WS, Jackson RB (2000). Nutrient concentrations in fine roots. *Ecology* 81: 275–280 | fina rötters (< 2 mm) N 11,0 g/kg och rötter 2–5 mm 6,5 g/kg; C:N 43 och 79; levande och döda fina rötter har samma N, alltså knappt någon återtagning (sammanfattningen, s. 275) | **finns** |
| `elser-2000.pdf` | Elser JJ, Fagan WF, Denno RF, Dobberfuhl DR, Folarin A, Huberty A, Interlandi S, Kilham SS, McCauley E, Schulz KL, Siemann EH, Sterner RW (2000). Nutritional constraints in terrestrial and freshwater food webs. *Nature* 408: 578–580 | bladens C:N i medel 36 mot insekternas omkring 6, med 46–48 % C (fig. 1, s. 578; metoden s. 580) — växt och djur behöver var sin stökiometri | **finns** |
| `gill-2000.pdf` | Gill RA, Jackson RB (2000). Global patterns of root turnover for terrestrial ecosystems. *New Phytol.* 147: 13–31 | fina rötters omsättning i gräsmark 53 % per år och Q10 1,6 mot årsmedeltemperaturen (sammanfattningen, s. 13) | **finns** |
| `lloyd-1994.pdf` | Lloyd J, Taylor JA (1994). On the temperature dependence of soil respiration. *Funct. Ecol.* 8: 315–323 | markrespirationens (nedbrytningens) temperatur: `R = R10 · exp(308,56 · (1/56,02 − 1/(T − 227,13)))`, T i K (ekv. 11) | **finns** |
| `sierra-2015.pdf` | Sierra CA, Trumbore SE, Davidson EA, Vicca S, Janssens I (2015). Sensitivity of decomposition rates of soil organic matter with respect to simultaneous changes in temperature and moisture. *J. Adv. Model. Earth Syst.* 7: 335–356 (Max Planck, fri) | ersätter Parton 1987: nedbrytningens temperatur- och fuktfunktioner i CENTURY, DAYCENT, Lloyd & Taylor m.fl., med formlerna (tabell 2), och deras känslighet | **finns** |
| — | Parton WJ m.fl. (1987), CENTURY (*SSSAJ* 51) | pooler och lignin i nedbrytningen | ingen åtkomst; fuktfunktionen via Sierra 2015 |
| — | Ryan MG (1991), plant respiration (*Ecol. Appl.* 1) | underhållsrespiration per kväve; formen (linjär i N, Q10 ~2) citeras i CLM 4.0 och 5.0, men bastaktens värde med enhet hittades inte i fria källor | ingen åtkomst |
| `reich-2008.pdf` | Reich PB, Tjoelker MG, Pregitzer KS, Wright IJ, Oleksyn J, Machado J-L (2008). Scaling of respiration to nitrogen in leaves, stems and roots of higher land plants. *Ecol. Lett.* 11: 793–801 | ersätter Ryan 1991: mörkrespiration mot vävnadens N, `log10 R = a + b · log10 N` (R nmol CO₂ g⁻¹ s⁻¹, N mmol g⁻¹), justerad till 20 °C med Tjoelkers temperaturmodell (s. 795); örters blad a 0,911, b 1,078, örters rötter a 1,079, b 1,343 (tabell 1, s. 797). Vid samma N andas rötter och stammar mer än blad (s. 798). Förbehåll: mörkrespirationen innehåller också tillväxtrespiration | **finns** |
| `running-2015.pdf` | Running SW, Zhao M (2015). Daily GPP and annual NPP (MOD17A2/A3) products, NASA EOS MODIS Land Algorithm, User's Guide version 3.0 for Collection 6 (Univ. Hamburg ICDC) | bruttoproduktion och respiration per biom: GPP = εmax · f(TMIN) · f(VPD) · APAR (ekv. 1.1–1.3, IPAR = 0,45 · SW); gräsmark εmax 0,86 g C/MJ, TMIN-ramp −8 → 12,02 °C, VPD-ramp 650 → 5 300 Pa, underhållsrespiration blad 0,0098 och fina rötter 0,00819 kg C/kg C/dygn vid 20 °C, Q10 2,0 (rötter) och 3,22 − 0,046 T (blad, Tjoelker 2001), rotkvot 2,6, SLA 37,5 LAI/kg C (tabell 2.2 s. 12, ekv. 1.6–1.11); tillväxtrespiration 25 % av NPP (Ryan 1991, Cannell 2000), NPP = 0,8 · (GPP − Rm) (ekv. 1.12–1.13 s. 9) | **finns** |
| — | Renard KG m.fl. (1997), RUSLE, USDA Agriculture Handbook 703 | sedimentets transport ur avrinning, lutning och täckning | ska hämtas (fri) |

### 8. Livslängden och åldrandet (`docs/vaxternas-livscykel.md` 10.9)

| fil | referens | förankrar | status |
|---|---|---|---|
| `lines-2010.pdf` | Lines ER, Coomes DA, Purves DW (2010). Influences of forest structure, climate and species composition on tree mortality across the eastern US. *PLoS ONE* 5(10): e13212 | röterisken (0295): årlig dödlighet för 21 trädarter, U-formad mot stamdiametern; median vid 20 cm i artens eget klimat 0,5 % per år, spann 0,05–4 % (tabell 1, s. 7) | **finns** |
| `jones-2014.pdf` | Jones OR, Scheuerlein A, Salguero-Gómez R m.fl. (2014). Diversity of ageing across the tree of life. *Nature* 505: 169–173 (NIH-manus) | dödlighet och fertilitet mot ålder hos 46 arter, däribland 12 kärlväxter: stigande, konstant, sjunkande, puckelformad; arter med obestämd tillväxt (växter, reptiler, koraller) har ungefär konstant eller något sjunkande dödlighet med åldern (manus s. 6); *Quercus rugosa* först sjunkande, sedan konstant (s. 5) | **finns** |
| `loehle-1988.pdf` | Loehle C (1988). Tree life history strategies: the role of defenses. *Can. J. For. Res.* 18: 209–222 (inskannad; text via OCR i `runs/refs-text/loehle-1988.txt`) | 159 nordamerikanska trädarter: lång livslängd kräver investering i försvar (tjock bark, försvarskemi), som saktar tillväxten; snabb tillväxt kan ersätta försvaret men ger snabb nedgång vid mognaden; hos lövträd följer livslängden vedens volymetriska energiinnehåll (försvarsämnen), hos barrträd vedens rötresistens; tillväxttakt och livslängd negativt korrelerade; tidig mognad följer kort liv (sammanfattningen, s. 209; bilaga 1) | **finns** |
| `difilippo-2015.pdf` | Di Filippo A, Pederson N, Baliva M, Brunetti M, Dinella A, Kitamura K, Knapp HD, Schirone B, Piovesan G (2015). The longevity of broadleaf deciduous trees in Northern Hemisphere temperate forests: insights from tree-ring series. *Front. Ecol. Evol.* 3: 46 | lövträdens högsta ålder 300–400 år i tempererad gammelskog; långsam tillväxt ger längre liv, och storleken snarare än åldern begränsar livslängden; de äldsta träden levde mest i underordnad ställning (sammanfattningen, s. 1); kärnröta ökar med åldern (s. 2) | **finns** |
| — | Thomas H (2013). Senescence, ageing and death of the whole plant. *New Phytol.* 197: 696–711 | helplantans åldrande, monokarpi | ska hämtas |

### 11. Gräs, buske och träd: stjälkens mekanik (`docs/vaxternas-livscykel.md` 10.11)

| fil | referens | förankrar | status |
|---|---|---|---|
| — | Greenhill AG (1881). Determination of the greatest height consistent with stability that a vertical pole or mast can be made, and of the greatest height to which a tree of given proportions can grow. *Proc. Camb. Phil. Soc.* 4: 65–73 | den kritiska längden för en stjälk som bär sin egen vikt | saknas — formen citeras i `niklas-1992` kap. 8 (ekv. 8.10, 8.18a) och `niklas-1995` (eqn 1). Konstanten för en likformig pelare är 0,79 med diametern (1,26 med radien); textlagret i `niklas-1992` skriver 1,26 med `D`, vilket ger säkerhetsfaktorn 9,9 i stället för 6,2 mot `niklas-1995` tabell 1 (artikeln: 5,6) |
| — | McMahon TA (1973). Size and shape in biology. *Science* 179: 1201–1204 | elastisk likformighet, höjden mot diametern | saknas |
| `niklas-1995.pdf` | Niklas KJ (1995). Plant height and the properties of some herbaceous stems. *Ann. Bot.* 75: 133–142 | örtstjälkarnas styvhet och höjd mot den kritiska: tabell 1 (76 arter, D ≤ 0,6 cm) ger D, H, lignifierad volymandel VF (0,86–64 %), färsk bulkdensitet ρ (833–1 390 kg/m³) och E (0,049–1,96 GN/m²); tabell 2 ger `E/ρ ∝ VF^0,98±0,04` (r² 0,89, E/ρ i m, alltså E/ρg), `H ∝ D^1,53`, `H_crit ∝ D^1,19`; säkerhetsfaktorn `H_crit/H` är 5,6 i medel och faller som `D^−0,34` (s. 139); ihålig stjälk 26 % högre vid samma biomassa (s. 140) | **finns** — skannad, utan textlager; läs sidorna som bild |
| `chave-2009.pdf` | Chave J, Coomes D, Jansen S, Lewis SL, Swenson NG, Zanne AE (2009). Towards a worldwide wood economics spectrum. *Ecol. Lett.* 12: 351–366 | vedens densitet och styvhet som ekonomisk axel: densiteten är torrmassa per grön volym, 0,1–1,5 g/cm³, E 500–30 000 MPa (tabell 1); styvheten stiger med densiteten (fig. 3, 520 arter); medel ~0,5 g/cm³ i tempererade regioner (tabell 2); densitet mot höjd blandat (avsnitt 3A); tät ved ger lägre dödlighet, r² 0,13–0,19 för plantor 1–5 cm (fig. 5b), och kostar volym per kg (avsnitt 3C) | **finns** |
| `givnish-1982.pdf` | Givnish TJ (1982). On the adaptive significance of leaf height in forest herbs. *Am. Nat.* 120: 353–381 (JSTOR; ekvationerna saknas i textlagret, läs sidorna som bild) | höjden som kapprustning om ljuset: bladandelen av ovanjordsmassan `f(h) = 0,832 − 0,0082·h`, h i cm (ekv. 5, 18 försommarörter, r² 0,85, fig. 3); ESS-höjden `−f′(h*)/f(h*) = g′(0)/g(0)` (ekv. 4); maxhöjden fördubblas per 7 procentenheter örttäckning, `log₂ h[dm] = −4,03 + 0,138·täckning[%]` (fig. 2b); klonen som n skott, `Z = n·(P + S + V)` (ekv. 1) | **finns** |
| `falster-2003.pdf` | Falster DS, Westoby M (2003). Plant height and evolutionary games. *Trends Ecol. Evol.* 18: 337–343 (accepterat manus, 26 s.) | samma, som evolutionärt spel: höjdens kostnad betalas alltid, vinsten bara bland grannar, så ESS-höjden stiger med beståndets bladarea (manus s. 5); höjder samexisterar bara om kostnaden att hålla blad på en höjd växer accelererande med höjden (Iwasa m.fl. 1985, manus s. 6); fyra villkor för en blandning av strategier, där (d) är att den som vinner hierarkin kräver en högre basnivå för att bestå (manus s. 7–8) | **finns** |
| `westoby-1998.pdf` | Westoby M (1998). A leaf-height-seed (LHS) plant ecology strategy scheme. *Plant Soil* 199: 213–227 | livsformerna som punkter längs bladens, höjdens och fröets axlar; höjden vid mognad uttrycker hur mycket tillväxt som hinns mellan störningarna, och loppet om ljuset startar om efter varje störning (s. 219) | **finns** |
| — | Iwasa Y, Cohen D, Leon JA (1985). Tree height and crown shape, as results of competitive games. *J. Theor. Biol.* 112: 279–297 | den enda modellen där höjder samexisterar: kostnaden att hålla blad på en höjd växer accelererande med höjden (enligt Falster & Westoby 2003) | saknas |

### 10. Växter i vatten (`docs/vaxternas-livscykel.md` 10.10)

| fil | referens | förankrar | status |
|---|---|---|---|
| — | Armstrong W (1979). Aeration in higher plants. *Adv. Bot. Res.* 7: 225–332 | syrets väg genom plantan till rötterna, och rotens syrebrist i vattenmättad mark | saknas |
| `justin-1987.pdf` | Justin SHFW, Armstrong W (1987). The anatomical characteristics of roots and plant response to soil flooding. *New Phytol.* 106: 465–495 (JSTOR) | 91 arter i dränerad och dränkt kompost, minst en månad. **Porositet:** dränkta landarter har gasandel under 0,07, med ökning högst 0,032 (s. 468); hälften av arterna ökar mer än 0,05 och en femtedel mer än 0,10 vid översvämning, riset 0,20 (s. 469); roten flyter vid 0,05 (s. 470). **Rotdjup:** under gasandelen 0,065 stannar rötterna i översta 50 mm, över den når de 50–200 mm (s. 474, fig. 4, modellkurvor efter Armstrong 1979 med andningen 30 och 120 mg O₂ m⁻³ s⁻¹). **Tålighet:** oskadda 48 % av landarterna, 77 % av mellanformerna, 90 % av våtmarksarterna (färskvikt, s. 493). **Kostnad** bara kvalitativ: kubiskt cellmönster ger upp till 0,21 men svagare rot än hexagonalt 0,09 (s. 465, 484–485); förkorkning kan avgöra mer än porositeten (s. 485). Redox +600 → −100 till −300 mV i dränkt jord (s. 489) | **finns** |
| `colmer-2003.pdf` | Colmer TD (2003). Long-distance transport of gases in plants: a perspective on internal aeration and radial oxygen loss from roots. *Plant Cell Environ.* 26: 17–36 | gas diffunderar ~10 000 gånger långsammare i vatten än i luft (s. 17). **Porositet** kontroll mot syrebrist (tabell 1, s. 19): vete 3–6 → 13–22 %, ärt 1 → 4 %, ris 15–30 → 32–45 %, vass 43 → 52 %; högst ~55 % (s. 18); i ris 9 % vid spetsen, 45 % i mogna delar. *Rumex* med ~5 % når 100 mm, med ~30 % 400 mm (Laan 1989, återgivet s. 18). Aerenkymrötter andas mindre per volym men inte per vävnadsmassa (s. 22); upp till 30–40 % av syret förloras radiellt (s. 22, tabell 4 s. 25); barriären mot förlusten avgör djupet vid samma porositet (s. 26) och kostar radiell vattenledning (0,2–0,5 av majsens) och kväveupptag (~30 %, s. 27). Kol per rotvolym framgår inte | **finns** |
| `baileyserres-2008.pdf` | Bailey-Serres J, Voesenek LACJ (2008). Flooding stress: acclimations and genetic diversity. *Annu. Rev. Plant Biol.* 59: 313–339 | energikrisen: glykolys utan syre ger 2–4 mol ATP per mol hexos mot 30–36 med syre (s. 315, 319); kritiskt syretryck ~0,8 % (s. 327). **Fly eller tåla:** flykten (skjuta upp över vattnet) lönar sig vid grunda och långvariga översvämningar, vilan (spara kolhydrat, ingen tillväxt) vid djupa eller korta (s. 316); flykten kan döda om reserven tar slut före ytan (s. 315); stärkelsen måste gå att mobilisera (s. 319), ljus under vatten höjer överlevnaden (s. 326); bladskaftens aerenkym korrelerar med överlevnaden hos 14 arter (s. 329). Gränser i cm eller dagar anges inte | **finns** |
| `voesenek-2015.pdf` | Voesenek LACJ, Bailey-Serres J (2015). Flood adaptive traits and processes: an overview. *New Phytol.* 206: 57–73 | flykt och vila är ändpunkter på ett kontinuum (s. 58); aerenkym är en avvägning mot mekanisk styrka och radiell transport, utan tal (s. 60), och bildas också vid kväve-, fosfor- och svavelbrist (s. 60); ~10 % porositet i bladskaften räcker för att föra syre ned (s. 60); flyktens kolkostnad begränsar den till grunda och långa översvämningar (s. 62), djupvattenris sträcker sig 25 cm/d (s. 62); ljuset avtar exponentiellt med djupet (s. 64), gasfilm på bladen ger 1,5–6 gånger mer fotosyntes under vatten (s. 65) | **finns** |

**Användbart** (läst 4 december). Rotens porositet går att göra till ett
ärftligt drag med uppmätta gränser: landarter 1–7 %, våtmarksarter 30–55 %
(Colmer tabell 1, Justin s. 468), och gasandelen kring 0,065 skiljer rötter
som stannar i ytan från rötter som når 50–200 mm ned i vattenmättad jord
(Justin s. 474). Vinsten är rotens djup och överlevnad i dränkt jord,
priset mekaniskt och radiellt (upptag), inte uttryckt i kol; som
vävnadsandel blir det `1 − porositet` per rotvolym, en härledning och inget
uppmätt tal. Energikrisen ger ett fysiologiskt tal, 2–4 mot 30–36 mol ATP
per mol hexos. Fly eller tåla är ett kontinuum som avgörs av djup och
varaktighet, men ingen av källorna ger gränser i cm eller dagar.
Armstrong 1979 saknas fortfarande.

### 9. Bilden i realtid (`docs/bilden.md` del II)

| fil | referens | förankrar | status |
|---|---|---|---|
| `li-1992.pdf` | Li X, Strahler AH (1992). Geometric-optical bidirectional reflectance modeling of the discrete crown vegetation canopy: effect of crown shape and mutual shadowing. *IEEE Trans. Geosci. Remote Sens.* 30: 276–292 | kronskiktets fyra komponenter (solbelyst och skuggad krona och mark) ur kronornas täthet, höjd och form; gapet mellan kronor mot siktvinkeln (9.1, 9.6). Kronan är en sfäroid med vertikal halvaxel `b`, horisontell radie `R` och centrumhöjd `h`; den solbelysta marken följer den Booleska modellen `K_g = exp(−λπR²[sec θi′ + sec θv′ − O])` (ekv. 3), med `θ′ = arctan(b/R · tan θ)`; formparametrar barrträd b 10, h 20, R 3 m, savann 2,5 / 12,5 / 5, buske 0,5 / 0,5 / 0,25 (tabellen s. 280) | **finns** |
| — | Wanner W, Li X, Strahler AH (1995). On the derivation of kernels for kernel-driven models of bidirectional reflectance. *J. Geophys. Res.* 100: 21077–21089 | Ross-Thick och Li-Sparse, hotspot och motljus (9.2) | saknas |
| `lucht-2000.pdf` | Lucht W, Schaaf CB, Strahler AH (2000). An algorithm for the retrieval of albedo from space using semiempirical BRDF models. *IEEE Trans. Geosci. Remote Sens.* 38: 977–998 | MODIS BRDF/albedo, kärnornas parametrar (9.2): Ross-Thick–Li-Sparse, albedons beroende av solens zenitvinkel som polynom | **finns** |
| — | Nilson T (1971). A theoretical analysis of the frequency of gaps in plant stands. *Agric. Meteorol.* 8: 25–38 | luckfrekvensen mot siktvinkeln (9.1) | saknas |
| — | Koschmieder H (1924). Theorie der horizontalen Sichtweite. *Beitr. Phys. freien Atmos.* 12: 33–53, 171–181 | kontrastens avtagande och sikten `V = 3,912/σ` (9.3) | saknas |
| `bruneton-2008.pdf` | Bruneton E, Neyret F (2008). Precomputed atmospheric scattering. *Comput. Graph. Forum* 27: 1079–1086 (HAL inria-00288758) | atmosfärens ljusspridning i realtid (12) | **finns** |
| — | Hillaire S (2020). A scalable and production ready sky and atmosphere rendering technique. *Comput. Graph. Forum* 39: 13–22 | samma, billigare (12) | saknas (fri) |
| `jacquemoud-1990.pdf` | Jacquemoud S, Baret F (1990). PROSPECT: a model of leaf optical properties spectra. *Remote Sens. Environ.* 34: 75–91 | bladens reflektans, gröna och vissnade (12): reflektans och transmittans 400–2 500 nm ur mesofyllets struktur `N`, klorofyllhalten `C_a+b` och vattenhalten `C_w`; enkimbladiga blad har `N` nära 1 | **finns** |
| `oke-1987.pdf` | Oke TR (1987). *Boundary Layer Climates*, 2:a uppl. Methuen, London (Routledge e-bok 2002, 460 s.) | albedo per marktäcke (9.2, 12), tabell 1.1 s. 12 (en bild, läs sidan som bild): mark mörk och våt 0,05, ljus och torr 0,40; gräs långt (1,0 m) 0,16, kort (0,02 m) 0,26; grödor och tundra 0,18–0,25; lövskog kal 0,15, lövad 0,20; barrskog 0,05–0,15; vatten 0,03–0,10 vid liten zenitvinkel; nysnö 0,95. Kortvågsljuset i ett bestånd avtar enligt Beer i bladarean räknad från toppen (ekv. 4.13, s. 130), samma form som floran 3.6 (0342) | **finns** |

**Djurets förlaga** (`docs/djurens-anatomi.md` 4). Användaren nådde inga av artiklarna 4 december.
Förlagan ritas därför själv efter kattschemat och Heglund & Taylor 1988
(avsnitt 1).

| fil | referens | förankrar | status |
|---|---|---|---|
| — | "Scheme cat anatomy", Wikimedia Commons, CC BY-SA 2.5 | kroppens delar, som gräsplantans schema för floran | att hämta som bild |
| `silva-1998.pdf` | Silva M (1998). Allometric scaling of body length: elastic or geometric similarity in mammalian design. *J. Mammal.* 79: 20–32 | kroppslängden ∝ M^0,359 (enligt sammanfattningen) | ingen åtkomst |
| `prothero-1992.pdf` | Prothero J (1992). Scaling of bodily proportions in adult terrestrial mammals. *Am. J. Physiol.* 262: R492–R503 | bålens längd och omfång | ingen åtkomst |
| `fischer-2002.pdf` | Fischer MS, Schilling N, Schmidt M, Haarhaus D, Witte H (2002). Basic limb kinematics of small therian mammals. *J. Exp. Biol.* 205: 1315 | det tresegmentade benet i sicksack och rörelsen vid skulderbladet och höften | ingen åtkomst |

### 13. Varför däggdjur skiljer sig: ben, hals och skalle (`docs/djurens-anatomi.md` 5–6)

Underlag för ett eventuellt ärftligt drag för rörelseapparaten, i
faunans kropp. Sökt och hämtat 4 december. Det som var fritt och gick att
hämta ligger här.

| fil | referens | förankrar | status |
|---|---|---|---|
| `kilbourne-2013.pdf` | Kilbourne BM, Hoffman LC (2013). Scale effects between body size and limb design in quadrupedal mammals. *PLoS ONE* 8: e78392 | benens längd ∝ M^0,40 och massa ∝ M^1,0 i 44 arter (sammanfattningen); data på Dryad (doi:10.5061/dryad.296h2, Kilbourne & Hoffman 2015) | **finns** |
| `garland-1993.pdf` | Garland T, Janis CM (1993). Does metatarsal/femur ratio predict maximal running speed in cursorial mammals? *J. Zool.* 229: 133–151 | bakbenets längd förklarar 16 % av toppfarten i 32 springande arter, kvoten mellanfot/lårben ingenting | **finns** |
| `basu-2021.pdf` | Basu C, Hutchinson JR (2021). Low effective mechanical advantage of giraffes' limbs during walking reveals trade-off between limb length and locomotor performance. bioRxiv 10.1101/2021.04.29.441773 (förtryck; den granskade versionen är inte kontrollerad) | långa ben ger låg effektiv mekanisk fördel, giraffen 0,34 | **finns** |
| `hedrick-2020.pdf` | Hedrick BP, Dickson BV, Dumont ER, Pierce SE (2020). The evolutionary diversity of locomotor innovation in rodents is not linked to proximal limb morphology. *Sci. Rep.* 10: 717 | bara grävande gnagare har byggt om de övre benen | **finns** |
| `moralesgarcia-2021.pdf` | Morales-García NM, Gill PG, Janis CM, Rayfield EJ (2021). Jaw shape and mechanical advantage are indicative of diet in Mesozoic mammals. *Commun. Biol.* 4: 242 | käkens längd och hävstänger mot födan i 70 nu levande däggdjur | **finns** |
| `belyaev-2025.txt` | Belyaev RI, Boeskorov GG, Kuznetsov AN, Rotonda M, Prilepskaya NE (2025). Comparative study of the body proportions in Elephantidae and other large herbivorous mammals. *J. Anat.* (PMC11684385), text ur Europe PMC | huvud och hals mot benens längd hos hovdjuren, omkring 65 % mot 85–95 % av bålen | **finns** (text) |
| `pontzer-2007.pdf` | Pontzer H (2007). Effective limb length and the scaling of locomotor cost in terrestrial animals. *J. Exp. Biol.* 210: 1752–1761 | LiMb-modellen `COT = k[1 + tan(φ/2)] / (L_E sin(φ/2)) + C_limb` (ekv. 1, s. 1753). Skattat: nettotransportkostnaden `COT = 90,28 · L_E^−0,77` J kg⁻¹ m⁻¹ med L_E i cm, r² = 0,98, N = 28 (fig. 2A, tabell 4, s. 1757), mot `11,26 · M^−0,26` med r² = 0,94 (fig. 2B); massan har ingen egen verkan när L_E hålls fast (s. 1758). L_E är höftens höjd i stående, trochanter till mark (s. 1755); skelettlängden överskattar den hos små hukande djur. Råtta 0,20 kg: L_E 4,9 cm, COT 19,5 (tabell 1). *Förbehåll:* inom arter ger längre ben inte alltid lägre kostnad (tabell 2, fig. 5, s. 1759); mätt i löpning eller trav | **finns** |
| `christiansen-2002.pdf` | Christiansen P (2002). Locomotion in terrestrial mammals: the influence of body mass, limb length and bone proportions on speed. *Zool. J. Linn. Soc.* 136: 685–714 | 76 springande arter, minst 3,4 kg; små däggdjur uteslutna (s. 695). Ingen allometri för toppfarten: log fart mot log massa inte signifikant (s. 695), polynomet i tabell 5 (s. 699) har sin topp kring 72 kg. Enskilda benmått förklarar svagt, R 0,24–0,60, med fylogeni 0,07–0,38 (tabell 4, s. 696). Slutsatsen: benen optimeras för kostnaden, inte toppfarten (s. 701–703); vid dynamisk likformighet fart ∝ L^0,5 (s. 702). Farterna osäkra | **finns** |
| `hutchinson-2021.pdf` | Hutchinson JR (2021). The evolutionary biomechanics of locomotor function in giant land animals. *J. Exp. Biol.* 224: jeb217463 | effektiv mekanisk fördel `log EMA = −0,56 + 0,26 log M` upp till 274 kg (fig. 3A, s. 8, efter Biewener 2005), alltså ~0,22 vid 0,4 kg; benen rakare med storleken (s. 4). Toppfarten `log V = 0,9778 + 0,2170 log M − 0,06015 (log M)²`, m/s och kg, N = 150, R² = 0,76 (fig. 5, s. 10): räknat 2,0 m/s vid 0,01 kg, 7,6 vid 0,4 kg, 14,9 vid 50 kg. Morfologin optimerar kostnaden vid marschfart (s. 5) | **finns** |

**Användbart** (läst 4 december).
- **Höftens höjd.** Pontzer ger underlaget som `docs/djurens-anatomi.md`
  4.3 väntar på. Den effektiva benlängden är höftens höjd i stående, och små
  djur går hukade, så skelettets längd överskattar den. Råttan på 0,20 kg
  har höften 4,9 cm. Förlagans `h = λ/2` ger 9,2 cm vid samma massa, nästan
  dubbelt (räknat).
- **Transportkostnaden.** Den följer av höften: `COT = 90,28 · L_E^−0,77`
  (fig. 2A). Ett ärftligt benlängdsdrag får alltså en kostnad med källa.
  Pontzer varnar dock för att längre ben inom en art inte alltid ger lägre
  kostnad.
- **Toppfarten ur massan.** Hutchinsons kurva (fig. 5) ger 7,6 m/s vid
  0,4 kg.
- **Christiansen** säger mest att benen optimeras för kostnaden och inte för
  toppfarten. Hans urval börjar vid 3,4 kg.

**Att nå högt: vinsten och priset** (4 december). Underlag för om räckvidden
uppåt ska ge tillgång till bladen.

| fil | referens | förankrar | status |
|---|---|---|---|
| `seymour-2025.txt` | Seymour RS, Snelling EP (2025). How long limbs reduce the energetic burden on the heart of the giraffe. *J. Exp. Biol.* 228: jeb251092 (PMC12582410), text ur Europe PMC | priset för att hålla huvudet högt: 77 mmHg blodtryck per meter höjd över hjärtat; vänster kammare 16 % av vilometabolismen hos giraffen mot 8,9 % utan lång hals, 21 % om höjden nåtts med halsen ensam; kammarens andel `4,08 · M^0,12` % i 22 arter | **finns** (text) |
| `cameron-2007.pdf` | Cameron EZ, du Toit JT (2007). Winning by a neck: tall giraffes avoid competing with shorter browsers. *Am. Nat.* 169: 130–135 (Tasmaniens universitetsarkiv) | inhägnade och öppna *Acacia nigrescens*, 7 par, två säsonger (s. 131). Bladmassa per giraffuggan (144 mm kvist) efter inhägnaden, avläst ur fig. 2A (s. 133): 1 m inhägnat ~1,7 g mot öppet ~0,48 g; 2,5 m ~1,6 mot ~0,8; 4 m ~1,67 mot ~1,73. Inhägnade träd skilde inte mellan höjderna (P = 0,98), öppna gjorde det (P < 0,01). Andel betade skott vid 1 m: 0 inhägnat, ~0,40 öppet (fig. 2B). Slutsats: höjdskillnaden skapas av de små betarna, inte av trädet (s. 134). Kvalitet mättes inte | **finns** |
| `dutoit-1990.pdf` | du Toit JT (1990). Feeding-height stratification among African browsing ruminants. *Afr. J. Ecol.* 28: 55–61 | höjden skiljer i fält bara giraffen från de mindre; kudu, impala och steenbok överlappar (sammanfattningen) | saknas |
| `woolnough-2001.pdf` | Woolnough AP, du Toit JT (2001). Vertical zonation of browse quality in tree canopies exposed to a size-structured guild of African browsing ungulates. *Oecologia* 129: 585–590 | bladens torrmassa per tugga vid 0,5 / 1,5 / 2,5 m (tabell 2, s. 588): Tshokwane 0,35 / 0,56 / 0,59 g, Pilanesberg 0,25 / 0,40 / 0,48, Borakalalo 0,05 / 0,19 / 0,26. Råprotein, NDF och tanniner skiljer **inte** mellan höjderna; vinsten högre upp är större tuggor, inte bättre föda. Andel betade skott 13,7 / 30,7 / 51,0 % (Tshokwane). Inhägnaderna förstördes av elefanter (s. 589) | **finns** |
| `wilkinson-2012.pdf` | Wilkinson DM, Ruxton GD (2012). Understanding selection for long necks in different taxa. *Biol. Rev.* 87: 616–630 | långa halsar förklaras oftast av födosöket; hos giraffen troligen högt bete, hos kamel, vadare och strutsfåglar var benen målet och halsen följde (sammanfattningen) | saknas |

**Användbart** (läst 4 december). Båda studierna säger att vinsten med att
nå högre är **mer** blad per tugga, inte **bättre** blad. Kvaliteten är
densamma på alla höjder (Woolnough tabell 2). Skillnaden skapas av att de
mindre betarna tar bladen lågt, eftersom inhägnade träd har lika mycket
blad på alla höjder (Cameron fig. 2A). Det passar modellens mekanism: en
räckvidd uppåt lönar sig bara där andra har betat under. Höjderna är meter
och djuren 10–1 000 kg; för modellens räckvidder, 0,2–0,9 m, finns inget
mätt.

### 12. Planeten och topografin (`docs/geologin-och-vattnet.md` 2.2)

| fil | referens | förankrar | status |
|---|---|---|---|
| `eakins-2012.pdf` | Eakins BW, Sharman GF (2012). *Hypsographic Curve of Earth's Surface from ETOPO1.* NOAA National Geophysical Data Center, Boulder. 3 s.; histogrammet i tabell 1 | den hypsografiska kurvan som skorpan kalibreras mot; två toppar, kontinenterna några hundra meter över havet och djuphavsslätterna kring −4 300 m (s. 1) | **finns** |
| `gagnon-2006.pdf` | Gagnon J-S, Lovejoy S, Schertzer D (2006). Multifractal earth topography. *Nonlin. Processes Geophys.* 13: 541–570 | spektrumet från planetens skala till 50 cm: isotrop skalning ned till omkring 40 m, multifraktal (α 1,79, C1 0,12), H 0,66 för kontinenterna, 0,77 för kontinentalranden och 0,46 för havsbottnen (sammanfattningen) | **finns** |
| `messager-2016.pdf` | Messager ML, Lehner B, Grill G, Nedeva I, Schmitt O (2016). Estimating the volume and age of water stored in global lakes using a geo-statistical approach. *Nat. Commun.* 7: 13603. HydroLAKES | sjöarnas andel: naturliga sjöar över 10 ha täcker 1,8 % av landytan (sammanfattningen); dataset för sjöandel per landskap | **finns** |
| `verpoorter-2014.pdf` | Verpoorter C, Kutser T, Seekell DA, Tranvik LJ (2014). A global inventory of lakes based on high-resolution satellite imagery. *Geophys. Res. Lett.* 41: 6396–6402 | sjöar över 0,002 km² täcker 3,7 % av landytan utanför glaciärerna, 3,5 % utan Kaspiska havet (sammanfattningen, s. 3) | **finns** |
| `perron-2008.pdf` | Perron JT, Kirchner JW, Dietrich WE (2008). Spectral signatures of characteristic spatial scales and nonfractal structure in landscapes. *J. Geophys. Res.* 113: F04003, doi:10.1029/2007JF000866 | analysens metod: fönstring, trendavdrag och spektrumets normering på en höjdmodell; karakteristiska skalor | **finns** |
| `amante-2009.pdf` | Amante C, Eakins BW (2009). *ETOPO1 1 Arc-Minute Global Relief Model: Procedures, Data Sources and Analysis.* NOAA Tech. Memo. NESDIS NGDC-24 | höjdmodellen bakom kurvan | **finns** |

**Data för analysen** (inte källor, laddas ned av analysskriptet till en
egen katalog under `runs/`):

- **Copernicus DEM GLO-30 och GLO-90**, globala höjdmodeller i 30 och 90 m,
  fritt på AWS utan konto (`s3://copernicus-dem-30m/`, `-90m/`), i rutor om
  1°×1° som molnoptimerad GeoTIFF. Prövad 3 december. Gör det möjligt att
  dra många slumpvis valda landskap.
- **ETOPO 2022**, global höjd- och djupmodell i 60 bågsekunder, NOAA
  (THREDDS, `global/ETOPO2022/60s/`). Prövad 3 december. För planetens skala
  och den hypsografiska kurvan.
- **HydroLAKES** (`messager-2016`), sjöpolygoner över 10 ha, för sjöandelen
  i samma fönster som spektrumet.

### 14. Sikten och kontaktropet (`docs/synens-axlar.md` 4)

| fil | referens | förankrar | status |
|---|---|---|---|
| `green-2020.pdf` | Green DM, Mull N, Scolman T, Griffiths G, Pasch B (2020). Active space of grasshopper mouse vocalizations (*Onychomys*) in relation to woody plant encroachment. *Behaviour*, doi:10.1163/1568539X-bja10046 (NSF:s öppna arkiv, par.nsf.gov 10298330) | ropets nivå 85,7 ± 2,0 dB SPL på 1 m (3.1), hörseltröskeln 28,3 ± 9,1 dB vid 10 kHz (3.2), 46,5 dB dämpning på de första 20 m och 26,6 dB kvar på 50 m med källa och mottagare 9 cm över marken (3.3); dämpningskurvan 1–60 m avläst ur figur 2; buskar och träd påverkade dämpningen föga | **finns** |
| `jakobsen-2021.pdf` | Jakobsen L, Christensen-Dalsgaard J, Juhl PM, Elemans CPH (2021). How loud can you go? Physical and physiological constraints to producing high sound pressures in animal vocalizations. *Front. Ecol. Evol.* 9: 657254 | de starkaste ropen i luft ökar inte med kroppens massa (figur 3B), högst omkring 120–125 dB re 20 µPa på 1 m | **finns** |
| `marten-1977.pdf` | Marten K, Marler P (1977). Sound transmission and its significance for animal vocalization. I. Temperate habitats. *Behav. Ecol. Sociobiol.* 2: 271–290 | överdämpningen `E.A.` med medelvärdet 14,7 dB/100 m (tabell 1, s. 278) och höjdeffekten: +9 dB/100 m vid marknivå (0,15 m) över alla platser (s. 279); i öppna fält omkring +17 vid 0,15 m, +6 vid 1 m och −6 vid 2 m (avläst ur figur 4A); räckviddens ekvation 1, `DROP = 20·log(d/d0) + E.A.·d/100` (s. 284) | **finns** (JSTOR, hämtad av användaren) |
| `aylor-1972.pdf` | Aylor D (1972). Noise reduction by vegetation and ground. *J. Acoust. Soc. Am.* 51: 197–205 | dämpningen i tät majs, omkring 6 dB per 100 fot och fördubbling av frekvensen mellan 500 och 4 000 Hz (sammanfattningen) | saknas, ingen fri åtkomst |
| `heffner-2007.pdf` | Heffner HE, Heffner RS (2007). Hearing ranges of laboratory animals. *J. Am. Assoc. Lab. Anim. Sci.* 46: 20–22 | 10 dB SPL ligger omkring en standardavvikelse över den mediana bästa känsligheten hos däggdjur (s. 20); hörseln avgränsas som det som hörs vid 60 respektive 10 dB | **finns** (hämtad av användaren) |

### 15. Sällskapet och flocken (`docs/synens-axlar.md` 11)

| fil | referens | förankrar | status |
|---|---|---|---|
| `matthews-2019.pdf` | Matthews GA, Tye KM (2019). Neural mechanisms of social homeostasis. *Ann. N.Y. Acad. Sci.* 1457: 5–25, doi:10.1111/nyas.14016 (Tye-labbets öppna kopia av den tidiga versionen; sidhänvisningarna avser filens sidor 1–21) | sällskap som homeostas: en detektor, ett börvärde och effektorer som återställer kontakten (figur 1); gnagare som isolerats 2–48 timmar ägnar mer tid åt socialt beteende (s. 6); "akut" isolering under en vecka, lång isolering ger i stället undvikande och aggression | **finns** |
| `matthews-2016.pdf` | Matthews GA m.fl. (2016). Dorsal raphe dopamine neurons represent the experience of social isolation. *Cell* 164: 617–631, doi:10.1016/j.cell.2015.12.040 (artikeln med tillägg) | bara en isoleringslängd prövad, 24 h (tilläggets metod): synapserna på dopaminneuronerna i dorsala raphe förstärks (AMPA/NMDA, fig. 1C, s. 619), inte i VTA (fig. 1A); starkare svar vid första kontakten efter isoleringen (fig. 2F). Hämning efter isolering sänker den sociala preferensen (fig. 6E, s. 627); hos kontrollerna bara en trend, ~320 → 345 s av 600 (avläst). Förstärkningen växer med antalet tidigare burkamrater, 2–5 (fig. 7B), och dominanta påverkas mest (fig. 7). Tidsförloppet framgår inte | **finns** |
| `marina-2024a.pdf` | Marina H, Nielsen PP, Fikse WF, Rönnegård L (2024). Multiple factors shape social contacts in dairy cows. *Appl. Anim. Behav. Sci.* 278: 106366, doi:10.1016/j.applanim.2024.106366 | 243 kor, två månader, kontakt = inom 2,5 m minst 10 min per dygn. Nätets täthet 0,15 per dygn (s. 4); nätet byts till stor del ut från ett dygn till nästa och når sin platå efter ~10 dygn (fig. 1, avläst); efter korrigering för gemensam platspreferens: född inom 7 dygn +23–49 % odds, förälder och avkomma +38–41 % (s. 5–6). Hälften av kontakterna består när ena kons datum slumpas om (s. 6), alltså uppstår många ur samma platsval | **finns** |
| `marina-2024b.pdf` | Marina H, Ren K, Hansson I, Fikse WF, Nielsen PP, Rönnegård L (2024). New insight into social relationships in dairy cows and how time of birth, parity, and relatedness affect spatial interactions later in life. *J. Dairy Sci.* 107: 1110–1123, doi:10.3168/jds.2023-23483 | 22–29 kontakter per ko och dygn i grupper om 73–76 (tabell 2, s. 1118); upprepbarhet 0,23–0,40, ärftlighet 0,08–0,17; i snitt 2,1–2,8 kontaktdagar per par av 14 (s. 1116). Odds att bilda eller behålla kontakt (STERGM, ekv. 2, s. 1118): född inom 7 dygn +15–123 %, helsyskon mot halvsyskon +30–58 %, samma laktationsnummer +14–67 %. Kalvarna gick i fasta grupper om 7–10 (s. 1111), och verkan syns ~4 år senare. Dygnlig sannolikhet att en kontakt består redovisas inte | **finns** |
| `pillot-2011.pdf` | Pillot M-H, Gautrais J, Arrufat P, Couzin ID, Bon R, Deneubourg J-L (2011). Scalable rules for coherent group motion in a gregarious vertebrate. *PLoS ONE* 6: e14487, doi:10.1371/journal.pone.0014487 | takten att följa ett uppbrott `μ(D,S) = α·D^β/S^γ` (ekvation 1), α = 0,19 s⁻¹, β = 1,16, γ = 0,6 (figur 3G, r² = 0,94); merinotackor i grupper om 2–8, en tränad individ bryter upp | **finns** |
| `conradt-2003.pdf` | Conradt L, Roper TJ (2003). Group decision-making in animals. *Nature* 421: 155–158, doi:10.1038/nature01294 | synkroniseringskostnaden är oftast högre när en individ bestämmer än när majoriteten gör det | **finns** (kopia från en kurssida vid Princeton) |
| `rands-2008.txt` | Rands SA, Cowlishaw G, Pettifor RA, Rowcliffe JM, Johnstone RA (2008). The emergence of leaders and followers in foraging pairs when the qualities of individuals differ. *BMC Evol. Biol.* 8: 51, doi:10.1186/1471-2148-8-51 | återger Rands 2003: synkronisering när det lönar sig att beta tillsammans, och en ledare utan särskilda egenskaper, där rollen följer reserverna; återger Fischhoff 2007: zebrahonor som leder har tillfälligt höga energibehov (Bakgrund) | **finns** som fulltext ur Europe PMC (PMC2276478) |
| `ginelli-2015.pdf` | Ginelli F, Peruani F, Pillot M-H, Chaté H, Theraulaz G, Bon R (2015). Intermittent collective dynamics emerge from conflicting imperatives in sheep herds. *PNAS* 112: 12729–12734, doi:10.1073/pnas.1503749112 | långsamma betesfaser där gruppen sprider sig, avbrutna av snabba packningar; avvägningen mellan betesyta och skydd (sammanfattningen) | saknas — öppen, men spärrad för automatisk hämtning |
| `gautrais-2007.pdf` | Gautrais J, Michelena P, Sibbald A, Bon R, Deneubourg J-L (2007). Allelomimetic synchronization in Merino sheep. *Anim. Behav.* 74: 1443–1454 | sannolikheten att bli aktiv ökar med antalet aktiva och minskar med antalet inaktiva (sammanfattningen) | saknas — HAL hal-00167537 spärrar automatisk hämtning |
| `rands-2003.pdf` | Rands SA, Cowlishaw G, Pettifor RA, Rowcliffe JM, Johnstone RA (2003). Spontaneous emergence of leaders and followers in foraging pairs. *Nature* 423: 432–434, doi:10.1038/nature01630 | se Rands 2008 | saknas |
| `arnold-1978.pdf` | Arnold GW, Dudzinski ML (1978). *Ethology of free-ranging domestic animals.* Elsevier | avståndet mellan närmaste grannar hos betande får 1,7–8,6 m efter ras (andrahandsuppgift) | saknas |
| `hamilton-1971.pdf` | Hamilton WD (1971). Geometry for the selfish herd. *J. Theor. Biol.* 31: 295–311 | den själviska flocken: att söka sig mot mitten under hot | saknas, inte sökt |
| `hansson-2023.pdf` | Hansson I, Silvera A, Ren K, Woudstra S, Skarin A, Fikse WF, Nielsen PP, Rönnegård L (2023). Cow characteristics associated with the variation in number of contacts between dairy cows. *J. Dairy Sci.* 106: 2685–2699, doi:10.3168/jds.2022-21915 | **kontaktens definition:** inom 2,5 m minst 10 min per dygn, position varje sekund i 14 dygn (s. 2688); 1,5 och 3,0 m eller 20–30 min ändrade inte resultatet (s. 2691, 2696). 1–3 kor inom 2,5 m vid en given tidpunkt (fig. 2–3); grupper om 87–100 kor. Sent i laktationen fler kontakter vid foderbordet (tabell 3, s. 2693), tolkat som längre tid i gruppen; brunst och sjukdom ger färre | **finns** |

**Användbart, korna och isoleringen** (läst 4 december).
- **Kontaktens definition** är inom 2,5 m minst 10 min per dygn. Den tål
  att ändras till 1,5–3,0 m och 20–30 min (Hansson s. 2688, 2691).
- **Nätet byts snabbt.** Det byts till stor del ut från ett dygn till nästa
  och når sin platå efter ungefär 10 dygn (Marina 2024a fig. 1). Samtidigt
  består band mellan kor som är födda samtidigt eller släkt i år
  (Marina 2024b). Det talar för två tidsskalor: en snabb för tillfälliga
  kontakter och en långsam för relationer.
- **Affinitetens tidskonstanter** (7,6 och 19 dygn) ligger mellan de två
  tidsskalorna, men ingen studie skattar dem. Den dygnliga sannolikheten att
  en kontakt består redovisas inte.
- **Mycket av närheten är platsval.** Hälften av kontakterna består när
  datumen slumpas om (Marina 2024a s. 6).
- **Matthews 2016 är svagare än sammanfattningen.** Den prövar bara
  24 timmars isolering, och hos kontrollerna ökar sällskapssökandet bara som
  en trend (fig. 6E). Sällskapsbehovets tidskonstant på ett dygn är alltså
  varken bekräftad eller motsagd. Effekten är störst hos dominanta djur
  (fig. 7).

### 16. Sömnens två processer (`docs/varldens-skala.md` 2.3, 0393)

| fil | referens | förankrar | status |
|---|---|---|---|
| `franken-2001.pdf` | Franken P, Chollet D, Tafti M (2001). The homeostatic regulation of sleep need is under genetic control. *J. Neurosci.* 21: 2610–2621 (PMC6762509, fri) | sömntryckets ekvationer (ekv. 1–2, s. 2611) och tidskonstanterna hos mus, τ_i 5,3–12,6 h och τ_d 1,5–1,9 h (tabell 1); musens massa 24–35 g, försök 1 (Methods, s. 2611); stress och aktivitet under sömnberövandet bidrar inte nämnvärt till återhämtningen, och deltaeffekten styr inte sömnens längd (Discussion, s. 2619–2620) | **finns** |
| `daan-1984.pdf` | Daan S, Beersma DGM, Borbély AA (1984). Timing of human sleep: recovery process gated by a circadian pacemaker. *Am. J. Physiol.* 246: R161–R183 | tvåprocessmodellen med trösklar som följer dygnsrytmen; avklingningen 0,238/h och uppbyggnaden 0,055/h, alltså 4,2 h och 18,2 h (avsnitt IIA); trösklarna L = 0,17 och H = L + 0,50 i medel, amplituden 0,12, en skev sinus med minimum kl. 05 och maximum kl. 14 (IIIA); brus i trösklarna, sd 0,022 per halvtimme (IIIB); uppvaknandet spritt mindre än insomningen (IIIC) | **finns** |
| `borbely-1982.pdf` | Borbély AA (1982). A two process model of sleep regulation. *Hum. Neurobiol.* 1: 195–204 | modellens form; efter sömnberövande förlängs sömnen inte mycket, eftersom S klingar av exponentiellt (s. 199–200); råttans deltaeffekt avtar exponentiellt i ljusfasen (s. 201) | **finns** |

### 17. Växternas fenologi: blomning, fröfall, groning, fröbank (diskussion, inget beslutat)

Litteratursökningen 7 december inför diskussionen om växternas fenologi
(användaren: mekanismer ska vara verklighetsförankrade och grundas på
utvalda källor). Ännu inget grunddokument. Filerna samlas i
`refs/inkommande/` tills de läses och flyttas hit. "[S]" betyder att bara
sammanfattningen är läst.

| fil | referens | förankrar | status |
|---|---|---|---|
| `kingroughgarden-1982.pdf` | King D, Roughgarden J (1982). Graded allocation between vegetative and reproductive growth for annual plants in growing seasons of random length. *Theor. Popul. Biol.* 22: 1–16. doi:10.1016/0040-5809(82)90032-6 | när bytet till reproduktion sker och hur tvärt: graderat vid slumpmässig säsongslängd, ett tvärt byte vid fast [S] | **ingen åtkomst** (7 december) |
| `cohen-1971.pdf` | Cohen D (1971). Maximizing final yield when growth is limited by time or by limiting resources. *J. Theor. Biol.* 33: 299–307. doi:10.1016/0022-5193(71)90068-3 | bang-bang-bytet vid känd säsong | **finns** i `refs/inkommande/` |
| `wilczek-2009.pdf` | Wilczek AM m.fl. (2009). Effects of genetic perturbation on seasonal life history plasticity. *Science* 323: 930–934. doi:10.1126/science.1165826 | blomningen som en utvecklingsklocka: modifierade fototermiska enheter, gradtimmar gånger en faktor för dagslängden (styckvis linjär, kritisk kort dag ~10 h hos Ler) och för vernaliseringen, mot en tröskel på 2604 enheter gemensam för alla miljöer och genotyper (s. 932, fig. 2); genotyperna skiljer sig i känsligheten, inte i tröskeln; kort dag ger 63–69 % av den långa dagens takt (s. 933); 92 % av variansen i blomningsdag förklarad över nio fältsådder (s. 933). Parametrarna står i tilläggets tabell S3, som inte finns här. Rättelse 2012 (sista sidan): små ändringar i S2–S3 | **finns** i `refs/inkommande/` (bytte namn från `wilzekscience2009.pdf`) |
| `wilczek-2009-som.pdf` | Wilczek m.fl. (2009), Supporting Online Material, 40 s. Originalversionen (pdf skapad januari 2009), inte den rättade från 2012 | ekvationerna (s. 9): `mptu = Vern · Phot · Thrm` (ekv. 3), gradtimmar över Tb (ekv. 4), dagslängdens brutna linje (ekv. 5), vernaliseringen (ekv. 6–7); tabell S3 (s. 33–34): Tb = 3 °C, CSDL 10 h, CLDL 14 h, D_SD 0,626 (Col) och 0,687 (Ler), Th 2604 och 2392 gradtimmar, CV 8,5–10,8 %; bara dagens timmar i värmesumman (s. 12); tabell S6 (s. 37): dagar till blomning mot dagslängd 6–16 h | **finns** i `refs/inkommande/` (bytte namn från `wilczek.som.pdf`) |
| `rathcke-1985.pdf` | Rathcke B, Lacey EP (1985). Phenological patterns of terrestrial plants. *Annu. Rev. Ecol. Syst.* 16: 179–214. doi:10.1146/annurev.es.16.110185.001143 | översikten: groning, blomning, fruktsättning och spridning [S] | **finns** i `refs/inkommande/` |
| `finchsavage-2006.pdf` | Finch-Savage WE, Leubner-Metzger G (2006). Seed dormancy and the control of germination. *New Phytol.* 171: 501–523. doi:10.1111/j.1469-8137.2006.01787.x | dormansens klasser (s. 505); hydrotermisk tid `θHT = (Ψ − Ψb(g))·(T − Tb)·t(g)`, Ψb normalfördelad mellan frön, dormansen som förskjutning av Ψb50 (s. 516–517, fig. 7) | **finns** i `refs/inkommande/` |
| `bradford-2002.pdf` | Bradford KJ (2002). Applications of hydrothermal time to quantifying and modeling seed germination and dormancy. *Weed Sci.* 50: 248–260. doi:10.1614/0043-1745(2002)050[0248:AOHTTQ]2.0.CO;2 | den hydrotermiska tidens parametrar [S] | **finns** i `refs/inkommande/` |
| `durr-2015.pdf` | Dürr C, Dickie JB, Yang X-Y, Pritchard HW (2015). Ranges of critical temperature and water potential values for the germination of species worldwide. *Agric. For. Meteorol.* 200: 222–232. doi:10.1016/j.agrformet.2014.09.024 (data doi:10.1594/PANGAEA.829536, öppen) | intervallen för Tb, Topt, Tmax och Ψb över arter [S] | **finns** i `refs/inkommande/` |
| `venable-1988.pdf` | Venable DL, Brown JS (1988). The selective interactions of dispersal, dormancy, and seed size as adaptations for reducing risk in variable environments. *Am. Nat.* 131: 360–384. doi:10.1086/284795 | dormans, spridning och fröstorlek som delvis utbytbara sätt att sprida risk [S] | **finns** i `refs/inkommande/` |
| `cohen-1966.pdf` | Cohen D (1966). Optimizing reproduction in a randomly varying environment. *J. Theor. Biol.* 12: 119–129. doi:10.1016/0022-5193(66)90188-3 | den optimala groningsandelen mellan år | **finns** i `refs/inkommande/` |
| `rees-1994.pdf` | Rees M (1994). Delayed germination of seeds: a look at the effects of adult longevity, the timing of reproduction, and population age/stage structure. *Am. Nat.* 144: 43–64. doi:10.1086/285660 | Cohens modell återgiven och utvidgad: groningsandelen mot de vuxnas livslängd | **finns** i `refs/inkommande/` (White Rose eprints) |
| `gremer-2016.pdf` | Gremer JR, Kimball S, Venable DL (2016). Within- and among-year germination in Sonoran Desert winter annuals. *Ecol. Lett.* 19: 1209–1218. doi:10.1111/ele.12655 | groningsandelen 0,09–0,69 för tolv ökenannueller (tabell 1); fröbankens överlevnad uppdelad i nya frön, äldre frön och vintern | **finns** i `refs/inkommande/` (eScholarship) |
| `thompson-1993.pdf` | Thompson K, Band SR, Hodgson JG (1993). Seed size and shape predict persistence in soil. *Funct. Ecol.* 7: 236–241. doi:10.2307/2389893 | persistenta frön är små och runda (massa och formindex Vs under ett tak) [S] | **finns** i `refs/inkommande/` |
| `saatkamp-2009.pdf` | Saatkamp A, Affre L, Dutoit T, Poschlod P (2009). The seed bank longevity index revisited. *Ann. Bot.* 104. doi:10.1093/aob/mcp148 | varning: livslängdsindex följer fröproduktionen, inte överlevnaden i nedgrävningsförsök [S] | **finns** i `refs/inkommande/` |
| `eriksson-1991.pdf` | Eriksson O, Ehrlén J (1991). *Oecologia* 86: 463–470. doi:10.1007/BF00318311 | tiden från blomma till frukt skalar med fröets vikt (34 arter med köttig frukt) [S] | **finns** i `refs/inkommande/` |
| `may-2009.pdf` | May F, Grimm V, Jeltsch F (2009). Reversed effects of grazing on plant diversity: the role of below-ground competition and size symmetry. *Oikos* 118: 1830–1843. doi:10.1111/j.1600-0706.2009.17724.x | IBC-grass: fast kalender i veckor (frön vecka 16–21, två etableringsfönster, fröbank högst ett år) som jämförelse [titeln ska kontrolleras] | **ingen åtkomst** (7 december) |
| `smith-2014.pdf` | Smith B m.fl. (2014). Implications of incorporating N cycling and N limitations on primary production in an individual-based dynamic vegetation model. *Biogeosciences* 11: 2027–2054. doi:10.5194/bg-11-2027-2014 | LPJ-GUESS: 10 % av NPP som reproduktionskostnad utan frön; bladfenologi ur graddagar (bilaga B, s. 2047–2050) | **finns** i `refs/inkommande/` |
| `assouline-2014.pdf` | Assouline S, Or D (2014). The concept of field capacity revisited: defining intrinsic static and dynamic criteria for soil internal drainage dynamics. *Water Resources Research* 50: 4787–4802. doi:10.1002/2014WR015475 | van Genuchtens retentionskurva och 23 jordars parametrar (tabell 1, s. 4789); fältkapaciteten ur kurvan (ekv. 2, s. 4789). Ger vattenpotentialen ur hinken och ytskiktet (floran 10.13 del 3) | **finns** i `refs/inkommande/` |
| `richards-1954.pdf` | Richards LA (red.) (1954). *Diagnosis and improvement of saline and alkali soils*. USDA Agriculture Handbook 60 | vissningsgränsen som 15 atmosfärer (s. 22–23) | **finns** i `refs/inkommande/` |
| `bair-2006.pdf` | Bair NB, Meyer SE, Allen PS (2006). A hydrothermal after-ripening time model for seed dormancy loss in *Bromus tectorum* L. *Seed Sci. Res.* 16: 17–28. doi:10.1079/SSR2005237 | efterkantsmognaden som termisk tid (ekv. 5–6); θHT, Ψb50 och σ för mogna frön (tabell 1, s. 22) | **finns** i `refs/inkommande/` (USDA RMRS) |
| `meyer-2009.pdf` | Meyer SE, Allen PS (2009). Predicting seed dormancy loss and germination timing for *Bromus tectorum* in a semi-arid environment using hydrothermal time models. *Seed Sci. Res.* 19: 225–239. doi:10.1017/S0960258509990122 | θHT, σ och Ψb50 vid skörden och som moget för sex samlingar (tabell 1, s. 227); mognadens takt och bastemperatur (tabell 2, s. 228) | **finns** i `refs/inkommande/` (USDA RMRS) |
| (data) | Dürr m.fl. (2015), data doi:10.1594/PANGAEA.829536 | Tb, TT50 och Ψb per art; fördelningarna i floran 10.13 räknade ur bladen för träd, foder och vilda arter | hämtad 7 december, inte sparad |
| `evers-2006.pdf` | Evers JB, Vos J, Andrieu B, Struik PC (2006). Cessation of tillering in spring wheat in relation to light interception and red : far-red ratio. *Ann. Bot.* 97: 649–658. doi:10.1093/aob/mcl020 | R:FR vid markytan mot andelen uppfångad PAR i ett grässtånd: `R = c·exp(−d·Pint)`, ekv. 3, s. 651; c = 0,87, d = 2,32 i fullt ljus, c = 1,27, d = 2,20 i skugga (tabell 1). Sensorn 2 cm över marken, vågrät mot norr. Skottbildningen upphörde vid Pint 0,40–0,45 och R:FR 0,35–0,40 (sammanfattningen). Länken bladtäckning → R:FR för dvalan under bladverk | **finns** i `refs/inkommande/` |
| `mollard-2014.pdf` | Mollard FPO, Naeth MA (2014). Photoinhibition of germination in grass seed – implications for prairie revegetation. *J. Environ. Manage.* 142: 1–9. doi:10.1016/j.jenvman.2014.04.007 | ljus flyttar Ψb50 med +0,21 och +0,17 MPa (*Festuca hallii*, *Koeleria macrantha*) medan σ står nästan still (fig. 2b, d); mekanismen är långvarigt ljus, inte låg R:FR | **finns** i `refs/inkommande/` |
| `valio-2001.pdf` | Válio IFM, Scarpa FM (2001). Germination of seeds of tropical pioneer species under controlled and natural conditions. *Revista Brasil. Bot.* 24(1): 79–84 (doi ej kontrollerad) | groning i glänta mot under krona i fält (tabell 2) och vid R:FR 0,6 mot 0,1 (tabell 3); R:FR i glänta och under krona (metoderna, s. 80) | **finns** i `refs/inkommande/` |
| `hoyle-2023.pdf` | Hoyle GL, Stevens AV, Guja LK m.fl. (2023). Sunlight and red to far-red ratio impact germination of tropical montane cloud forest species. *Aust. J. Bot.* doi:10.1071/BT22126 | groning mot sju R:FR-nivåer, 0,11–1,14 (metoderna); *Dracophyllum sayeri* avläst ur fig. 3d, probit ungefär linjär i ln(R:FR) | **finns** i `refs/inkommande/` |
| `carrie-2023.pdf` | Carrié E, Grechi I, Boudon F m.fl. (2023). Modeling functional relationships between morphogenetically active radiation and photosynthetic photon flux density in mango tree crown. *Front. Ecol. Evol.* 11: 1046332. doi:10.3389/fevo.2023.1046332 | R:FR mot andelen genomsläppt PPFD i en trädkrona, ekv. 3, a = 10,54, b = 1,596, d = 1,104 (fig. 3, tabellen); R:FR faller först i djup skugga | **finns** i `refs/inkommande/` |
| `batlla-2014.pdf` | Batlla D, Benech-Arnold RL (2014). Weed seed germination and the light environment: implications for weed management. *Weed Biol. Manag.* 14: 77–87. doi:10.1111/wbm.12039 | översikt: fytokrom och R:FR i groningen; hämningen under vete vid LAI under 1 (s. 81) | **finns** i `refs/inkommande/` |

### 18. Fröbankens sammanslagning: superindivider och viktad omsampling (`frobank.py`, floran 10.13, 0501)

Utredningen i `rapporter/2026-12-07-frobankens-sammanslagning.md`. Sidorna är
pdf-sidor. De doi som inte står i pdf:en är kontrollerade via OpenAlex.

| fil | referens | förankrar | status |
|---|---|---|---|
| `scheffer-1995.pdf` | Scheffer M, Baveco JM, DeAngelis DL, Rose KA, van Nes EH (1995). Super-individuals: a simple solution for modelling large populations on an individual basis. *Ecol. Model.* 80: 161–170. doi:10.1016/0304-3800(94)00055-M | superindividen med ett "internal amount"; nedsampling med vikten 1/andel (s. 163); kloning minskar mångfalden (s. 165) | **finns** i `refs/inkommande/` |
| `douc-2005.pdf` | Douc R, Cappé O, Moulines E (2005). Comparison of resampling schemes for particle filtering. *Proc. ISPA 2005*. doi:10.1109/ISPA.2005.195385 | villkoret för väntevärdesriktig omsampling E[Nⁱ] = n·ωⁱ (ekv. 3, s. 2); stratifierad och residual har lägre varians (s. 4–5) | **finns** i `refs/inkommande/` |
| `shima-2009.pdf` | Shima S, Kusano K, Kawano A, Sugiyama T, Kawahara S (2009). The super-droplet method for the numerical simulation of clouds and precipitation: a particle-based and probabilistic microphysics model coupled with a nonhydrostatic model. *Q. J. R. Meteorol. Soc.* 135: 1307–1320. doi:10.1002/qj.441 | koalescens med exakt antal och massa (ekv. 12–18, s. 7); väntevärdesriktig sannolikhet, varians som växer med multipliciteten (ekv. 20, s. 7) | **finns** i `refs/inkommande/` |
| `zhang-2010.pdf` | Zhang BW, Jasnow D, Zuckerman DM (2010). The "weighted ensemble" path sampling method is statistically exact for a broad class of stochastic processes and binning procedures. *J. Chem. Phys.* 132: 054107. doi:10.1063/1.3306345 | kombinationen: hela vikten till en av två, med sannolikheten efter vikterna (s. 7) — regeln i bankens sammanslagning | **finns** i `refs/inkommande/` |
| `koskela-2020.pdf` | Koskela J, Jenkins PA, Johansen AM, Spanò D (2020). Asymptotic genealogies of interacting particle systems with an application to sequential Monte Carlo. *Ann. Statist.* 48: 560–583. doi:10.1214/19-AOS1823 | driften: parvis koalescens med takten Σwᵢ² per omsampling (Remark 3, s. 6) | **finns** i `refs/inkommande/` |
| `vranic-2015.pdf` | Vranic M, Grismayer T, Martins JL, Fonseca RA, Silva LO (2015). Particle merging algorithm for PIC codes. *Comput. Phys. Commun.* 191: 65–73. doi:10.1016/j.cpc.2015.01.020 | en utgående partikel kan inte bevara mer än vikten och ett linjärt moment; två kan (ekv. 2–3, s. 5) | **finns** i `refs/inkommande/` |
| `castellani-2013.pdf` | Castellani M, Våge S, Strand E, Thingstad TF, Giske J (2013). The Scaled Subspaces Method: a new trait-based approach to model communities of populations with largely inhomogeneous density. *Ecol. Model.* 251: 173–186. doi:10.1016/j.ecolmodel.2012.12.006 | valet av vilka superindivider som slås ihop är en urvalskraft för sällsynta typer (s. 2) | **finns** i `refs/inkommande/` |
| `deroos-2006.pdf` | de Roos AM (2006). *Escalator Boxcar Train, User's Manual* v4.1 | kohorter slås ihop med viktat medel bara inom en tolerans (s. 14) | **finns** i `refs/inkommande/` |
| `unterstrasser-2014.pdf` | Unterstrasser S, Sölch I (2014). Optimisation of the simulation particle number in a Lagrangian ice microphysical model. *Geosci. Model Dev.* 7: 695–709. doi:10.5194/gmd-7-695-2014 | SIPMERGE: närmaste grannar i storlek slås ihop med antalsviktat medel (avsnitt 4.2, s. 8) | **finns** i `refs/inkommande/` |
| `sasaki-2011.pdf` | Sasaki A, Dieckmann U (2011). Oligomorphic dynamics for analyzing the quantitative genetics of adaptive speciation. *J. Math. Biol.* 63: 601–635. doi:10.1007/s00285-010-0380-6 | medlets förflyttning ∝ variansen inom morfen (ekv. 25, s. 13): medelvärdesbildning stryker det urvalet verkar på | **finns** i `refs/inkommande/` (IIASA IR-11-020) |
| `parry-2008.pdf` | Parry HR, Evans AJ (2008). A comparative analysis of parallel processing and super-individual methods for improving the computational performance of a large individual-based model. *Ecol. Model.* 214: 141–152. doi:10.1016/j.ecolmodel.2008.02.002 | superindivider förvränger täthetsberoende dynamik över omkring 10 per superindivid (s. 5, 21) | **finns** i `refs/inkommande/` (författarversion) |
| `langan-2025a.pdf`, `langan-2025b.pdf` | Langan L, Scheiter S, Hickler T, Higgins SI (2025). Amazon forest resistance to drought is increased by diversity in hydraulic traits. *Nat. Commun.* doi:10.1038/s41467-025-63600-1; b är Supplementary Information | aDGVM2: fröbanken som enskilda frön med förälderns egenskaper, 720 000 platser, högst 200 frön per planta (SI s. 44, avsnitt S3.10) | **finns** i `refs/inkommande/` |
| `marechaux-2025.pdf` | Maréchaux I, Fischer FJ, Schmitt S, Chave J (2025). TROLL 4.0: representing water and carbon fluxes, leaf phenology, and intraspecific trait variation in a mixed-species individual-based forest dynamics model – Part 1: Model description. *Geosci. Model Dev.* 18: 5143–5204. doi:10.5194/gmd-18-5143-2025 | fröbanken per art och plats (s. 17–18); variationen inom arten inte ärftlig (s. 7) | **finns** i `refs/inkommande/` |
