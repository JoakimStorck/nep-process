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
| — | Justin SHFW, Armstrong W (1987). The anatomical characteristics of roots and plant response to soil flooding. *New Phytol.* 106: 465–495 | rötternas porositet hos våtmarks- och landarter, och sambandet med tåligheten mot översvämning | saknas |
| — | Colmer TD (2003). Long-distance transport of gases in plants: a perspective on internal aeration and radial oxygen loss from roots. *Plant Cell Environ.* 26: 17–36 | aerenkymet som gasväg och dess kostnad | saknas |
| — | Bailey-Serres J, Voesenek LACJ (2008). Flooding stress: acclimations and genetic diversity. *Annu. Rev. Plant Biol.* 59: 313–339 | översvämningens stress: syrebrist, energikris, och strategierna att fly eller tåla | saknas |
| — | Voesenek LACJ, Bailey-Serres J (2015). Flood adaptive traits and processes: an overview. *New Phytol.* 206: 57–73 | dragen som skiljer tåliga från känsliga växter | saknas |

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
| `pontzer-2007.pdf` | Pontzer H (2007). Effective limb length and the scaling of locomotor cost in terrestrial animals. *J. Exp. Biol.* 210: 1752–1761 | benlängden förklarar 98 % av transportkostnadens variation | saknas (fri hos tidskriften, stoppar skript) |
| `christiansen-2002.pdf` | Christiansen P (2002). Locomotion in terrestrial mammals: the influence of body mass, limb length and bone proportions on speed. *Zool. J. Linn. Soc.* 136: 685–714 | djuren optimerar för rörelsens kostnad, inte toppfart | saknas (RERO-kopian är nedlagd) |
| `hutchinson-2021.pdf` | Hutchinson JR (2021). The evolutionary biomechanics of locomotor function in giant land animals. *J. Exp. Biol.* 224: jeb217463 | översikt: benens proportioner, mekanisk fördel, fart | saknas (fri hos tidskriften, stoppar skript) |

**Att nå högt: vinsten och priset** (4 december). Underlag för om räckvidden
uppåt ska ge tillgång till bladen.

| fil | referens | förankrar | status |
|---|---|---|---|
| `seymour-2025.txt` | Seymour RS, Snelling EP (2025). How long limbs reduce the energetic burden on the heart of the giraffe. *J. Exp. Biol.* 228: jeb251092 (PMC12582410), text ur Europe PMC | priset för att hålla huvudet högt: 77 mmHg blodtryck per meter höjd över hjärtat; vänster kammare 16 % av vilometabolismen hos giraffen mot 8,9 % utan lång hals, 21 % om höjden nåtts med halsen ensam; kammarens andel `4,08 · M^0,12` % i 22 arter | **finns** (text) |
| `cameron-2007.pdf` | Cameron EZ, du Toit JT (2007). Winning by a neck: tall giraffes avoid competing with shorter browsers. *Am. Nat.* 169: 130–135 | vinsten: i inhägnade träd skilde sig bladmassan per skott inte mellan höjderna, i öppna träd gjorde den det; giraffen äter högt för att undvika de kortare (sammanfattningen) | saknas |
| `dutoit-1990.pdf` | du Toit JT (1990). Feeding-height stratification among African browsing ruminants. *Afr. J. Ecol.* 28: 55–61 | höjden skiljer i fält bara giraffen från de mindre; kudu, impala och steenbok överlappar (sammanfattningen) | saknas |
| `woolnough-2001.pdf` | Woolnough AP, du Toit JT (2001). Vertical zonation of browse quality in tree canopies exposed to a size-structured guild of African browsing ungulates. *Oecologia* 129: 585–590 | mer blad per skott på 1,5 och 2,5 m än på 0,5 m; de stora får större tuggor ovanför de små (enligt sekundärkälla) | saknas |
| `wilkinson-2012.pdf` | Wilkinson DM, Ruxton GD (2012). Understanding selection for long necks in different taxa. *Biol. Rev.* 87: 616–630 | långa halsar förklaras oftast av födosöket; hos giraffen troligen högt bete, hos kamel, vadare och strutsfåglar var benen målet och halsen följde (sammanfattningen) | saknas |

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
| `matthews-2016.txt` | Matthews GA m.fl. (2016). Dorsal raphe dopamine neurons represent the experience of social isolation. *Cell* 164: 617–631, doi:10.1016/j.cell.2015.12.040 | 24 timmars isolering förstärker synapserna på dopaminneuronerna i dorsala raphe (figur 1), som behövs för att sällskapssökandet ska öka efter isoleringen | **finns** som fulltext ur Europe PMC (PMC4752823), inte som pdf |
| `marina-2024a.pdf` | Marina H, Nielsen PP, Fikse WF, Rönnegård L (2024). Multiple factors shape social contacts in dairy cows. *Appl. Anim. Behav. Sci.* 278: 106366, doi:10.1016/j.applanim.2024.106366 | kontakterna mellan kor formas av lika platspreferens, laktationsnummer, födelse nära i tid ("dagisverkan") och släktskap | saknas — SLU:s arkiv (research.slu.se/files/19289421) spärrar automatisk hämtning |
| `marina-2024b.pdf` | Marina H, Ren K, Hansson I, Fikse WF, Nielsen PP, Rönnegård L (2024). New insight into social relationships in dairy cows and how time of birth, parity, and relatedness affect spatial interactions later in life. *J. Dairy Sci.* 107, doi:10.3168/jds.2023-23483 | lika kor knyter kontakt oftare och kontakterna består längre; underlag för affinitetens livslängd | saknas — öppen hos tidskriften men spärrad för automatisk hämtning |
| `pillot-2011.pdf` | Pillot M-H, Gautrais J, Arrufat P, Couzin ID, Bon R, Deneubourg J-L (2011). Scalable rules for coherent group motion in a gregarious vertebrate. *PLoS ONE* 6: e14487, doi:10.1371/journal.pone.0014487 | takten att följa ett uppbrott `μ(D,S) = α·D^β/S^γ` (ekvation 1), α = 0,19 s⁻¹, β = 1,16, γ = 0,6 (figur 3G, r² = 0,94); merinotackor i grupper om 2–8, en tränad individ bryter upp | **finns** |
| `conradt-2003.pdf` | Conradt L, Roper TJ (2003). Group decision-making in animals. *Nature* 421: 155–158, doi:10.1038/nature01294 | synkroniseringskostnaden är oftast högre när en individ bestämmer än när majoriteten gör det | **finns** (kopia från en kurssida vid Princeton) |
| `rands-2008.txt` | Rands SA, Cowlishaw G, Pettifor RA, Rowcliffe JM, Johnstone RA (2008). The emergence of leaders and followers in foraging pairs when the qualities of individuals differ. *BMC Evol. Biol.* 8: 51, doi:10.1186/1471-2148-8-51 | återger Rands 2003: synkronisering när det lönar sig att beta tillsammans, och en ledare utan särskilda egenskaper, där rollen följer reserverna; återger Fischhoff 2007: zebrahonor som leder har tillfälligt höga energibehov (Bakgrund) | **finns** som fulltext ur Europe PMC (PMC2276478) |
| `ginelli-2015.pdf` | Ginelli F, Peruani F, Pillot M-H, Chaté H, Theraulaz G, Bon R (2015). Intermittent collective dynamics emerge from conflicting imperatives in sheep herds. *PNAS* 112: 12729–12734, doi:10.1073/pnas.1503749112 | långsamma betesfaser där gruppen sprider sig, avbrutna av snabba packningar; avvägningen mellan betesyta och skydd (sammanfattningen) | saknas — öppen, men spärrad för automatisk hämtning |
| `gautrais-2007.pdf` | Gautrais J, Michelena P, Sibbald A, Bon R, Deneubourg J-L (2007). Allelomimetic synchronization in Merino sheep. *Anim. Behav.* 74: 1443–1454 | sannolikheten att bli aktiv ökar med antalet aktiva och minskar med antalet inaktiva (sammanfattningen) | saknas — HAL hal-00167537 spärrar automatisk hämtning |
| `rands-2003.pdf` | Rands SA, Cowlishaw G, Pettifor RA, Rowcliffe JM, Johnstone RA (2003). Spontaneous emergence of leaders and followers in foraging pairs. *Nature* 423: 432–434, doi:10.1038/nature01630 | se Rands 2008 | saknas |
| `arnold-1978.pdf` | Arnold GW, Dudzinski ML (1978). *Ethology of free-ranging domestic animals.* Elsevier | avståndet mellan närmaste grannar hos betande får 1,7–8,6 m efter ras (andrahandsuppgift) | saknas |
| `hamilton-1971.pdf` | Hamilton WD (1971). Geometry for the selfish herd. *J. Theor. Biol.* 31: 295–311 | den själviska flocken: att söka sig mot mitten under hot | saknas, inte sökt |
| `hansson-2023.pdf` | Hansson I, Silvera A, Ren K, Woudstra S, Skarin A, Fikse WF, Nielsen PP, Rönnegård L (2023). Cow characteristics associated with the variation in number of contacts between dairy cows. *J. Dairy Sci.* 106: 2685–2699, doi:10.3168/jds.2022-21915 | antalet kontakter per dag beror på laktationsstadium och laktationsnummer; kontaktens definition (avstånd och tid) | saknas — som ovan |
