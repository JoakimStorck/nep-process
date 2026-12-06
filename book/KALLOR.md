# Bokens källor: läget

*Härledd fil. Skrivs om av `tools/kallstatus.py` vid varje `make`; redigera
`kallor.tsv` (läsnivå, granskning) eller lägg filen i `refs/`. Arbetsgången
står i `README.md` under Källor.*

## Sammanfattning

| | antal |
|---|---|
| citerade källor | 725 |
| … granskade mot fulltext i `refs/` (inget märke) | 95 |
| … fulltext finns, inte granskad (‡) | 238 |
| … ingen fulltext hos oss (†) | 392 |
| poster i `book-extra.bib` som ingen text citerar | 303 |

Läsnivån hos de citerade källor som saknar fil (vad ett källpass har läst
på nätet; ingen fil är sparad och ingen människa har sett texten):

| läsnivå | antal |
|---|---|
| fulltext | 113 |
| hamtverktyg | 8 |
| sammanfattning | 164 |
| post | 107 |
| okand | 0 |

## Per kapitel

| kapitel | citerade | utan märke | ‡ | † |
|---|---|---|---|---|
| 01 | 33 | 5 | 13 | 15 |
| 02 | 28 | 2 | 9 | 17 |
| 03 | 19 | 0 | 9 | 10 |
| 04 | 25 | 4 | 8 | 13 |
| 05 | 22 | 1 | 12 | 9 |
| 06 | 24 | 9 | 8 | 7 |
| 07 | 19 | 0 | 7 | 12 |
| 08 | 20 | 0 | 9 | 11 |
| 09 | 18 | 1 | 12 | 5 |
| 10 | 43 | 0 | 13 | 30 |
| 11 | 21 | 0 | 3 | 18 |
| 12 | 24 | 0 | 18 | 6 |
| 13 | 33 | 6 | 1 | 26 |
| 14 | 31 | 8 | 2 | 21 |
| 15 | 30 | 5 | 9 | 16 |
| 16 | 48 | 10 | 7 | 31 |
| 17 | 48 | 19 | 3 | 26 |
| 18 | 43 | 14 | 11 | 18 |
| 19 | 60 | 17 | 19 | 24 |
| 20 | 48 | 9 | 19 | 20 |
| 21 | 38 | 16 | 10 | 12 |
| 22 | 34 | 10 | 10 | 14 |
| 23 | 42 | 14 | 12 | 16 |
| 24 | 37 | 1 | 17 | 19 |
| 25 | 23 | 8 | 9 | 6 |
| 26 | 20 | 2 | 8 | 10 |
| 27 | 4 | 3 | 0 | 1 |

## Att hämta och granska: citerade källor med märke

Sorterade så att de som bär mest kommer först: flest kapitel, sedan nyckel.

| | nyckel | kapitel | källa | läsnivå | fil | länk | anm. |
|---|---|---|---|---|---|---|---|
| ‡ | `reynolds-1987` | 01, 04, 09, 23 | Reynolds (1987). Flocks, Herds and Schools: A Distributed Behavioral Model | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1145/37401.37406) | maskingranskad 6 dec (omg. 12): ja: tre regler om "nearby flockmates" ordagrant; maskingranskad 6 dec (omg. 14): ja: limited, localized view; sfärisk zon med radie och exponent; bär även O(N²) och bins |
| ‡ | `courant-1928` | 02, 03, 15 | Courant m.fl. (1928). Über die partiellen Differenzengleichungen der mathematischen Physik | fulltext | inkommande | [doi](https://doi.org/10.1007/BF01448839) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 2; maskingranskad 6 dec (omg. 11): ja: s. 32-33 och 61 stämmer; konvergens bara när maskförhållandet uppfyller olikhet (κ<1 konvergerar inte); maskingranskad 6 dec (omg. 13): ja: s. 33 och 61 stämmer (tyska, OCR) |
| ‡ | `grimm-2005` | 01, 10, 12 | Grimm m.fl. (2005). Pattern-oriented modeling of agent-based complex systems: lessons f… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1126/science.1116681) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 1; maskingranskad 6 dec (omg. 12): ja: s. 987–989; 5 mönster, 557 uppsättningar, 10 klarade alla; de tre exemplen och "independent" är kapitlets |
| ‡ | `adams-2015` | 02, 11 | Adams (2015). Simulation Principles from Dwarf Fortress | fulltext | inkommande | [doi](https://doi.org/10.1201/b18373-49) | maskingranskad 6 dec (omg. 11): anm: citat och s. 520 stämmer; rådet står under principen Don't Overcomplicate, är inte själva principen |
| † | `allen-1987` | 03, 04 | Allen & Tildesley (1987). Computer Simulation of Liquids | post (gissad) | – |  | maskingranskad 6 dec (omg. 13): anm: läst s. 23-31 (OCR av refs/inkommande/Allen_Tildesley.pdf); bär periodisk rand s. 24, inte fältens randvillkor; flytta hänvisningen |
| † | `beddington-1975` | 24, 26 | Beddington (1975). Mutual Interference Between Parasites or Predators and its Effect o… | sammanfattning | – | [doi](https://doi.org/10.2307/3866) | maskingranskad 6 dec (omg. 8): mot sammanfattningen; rovdjur/parasiter (deklarerat); maskingranskad 6 dec (omg. 10): r. 105–108: prövad mot sammanfattningen; gäller parasiter och rovdjur |
| † | `botkin-1972` | 01, 10 | Botkin m.fl. (1972). Some ecological consequences of a computer model of forest growth | fulltext (gissad) | – | [doi](https://doi.org/10.2307/2258570) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 1; maskingranskad 6 dec (omg. 12): ja: bara sammanfattning och Crossref: namn, år, north-east North America; modellens detaljer bärs av deangelis-2014; läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 10 |
| † | `couzin-2002` | 09, 23 | Couzin m.fl. (2002). Collective Memory and Spatial Sorting in Animal Groups | fulltext (gissad) | – | [doi](https://doi.org/10.1006/jtbi.2002.3065) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 9 |
| ‡ | `couzin-2005` | 23, 26 | Couzin m.fl. (2005). Effective leadership and decision-making in animal groups on the move | fulltext | inkommande | [doi](https://doi.org/10.1038/nature03236) | maskingranskad 6 dec (omg. 7): s. 513; maskingranskad 6 dec (omg. 10): r. 208–212: s. 513 ordagrant i sammanfattningen |
| † | `deangelis-1975` | 24, 26 | DeAngelis m.fl. (1975). A Model for Trophic Interaction | sammanfattning | – | [doi](https://doi.org/10.2307/1936298) | maskingranskad 6 dec (omg. 8): mot sammanfattningen; maskingranskad 6 dec (omg. 10): r. 105–108: prövad mot sammanfattningen |
| ‡ | `deangelis-2014` | 01, 10 | DeAngelis & Grimm (2014). Individual-based models in ecology after four decades | fulltext (gissad) | inkommande | [doi](https://doi.org/10.12703/p6-39) | maskingranskad 6 dec: stämmer; maskingranskad 6 dec (omg. 12): anm: s. 1 stämmer (en tillståndsvariabel, skuggning, typiskt 1000 m2); "in the models that followed" står inte i källan |
| ‡ | `diaz-2016` | 18, 19 | Díaz m.fl. (2016). The global spectrum of plant form and function | fulltext | inkommande | [doi](https://doi.org/10.1038/nature16489) | maskingranskad 6 dec (omg. 2): anmärkning, rättad eller noterad; maskingranskad 6 dec (omg. 3): stämmer |
| † | `epstein-1996` | 01, 10 | Epstein & Axtell (1996). Growing Artificial Societies: Social Science from the Bottom Up | sammanfattning (gissad) | – | [doi](https://doi.org/10.7551/mitpress/3374.001.0001) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 1 |
| † | `epstein-1999` | 01, 10 | Epstein (1999). Agent-based computational models and generative social science | fulltext (gissad) | – | [doi](https://doi.org/10.1002/(SICI)1099-0526(199905/06)4:5<41::AID-CPLX9>3.0.CO;2-F) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 1; maskingranskad 6 dec (omg. 12): ja: fulltext; s. 42 mottot med slutet "its emergence"; "candidate explanation"; läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 10 |
| † | `gregory-2018` | 02, 04 | Gregory (2018). Game Engine Architecture | post (gissad) | – | [doi](https://doi.org/10.1201/9781315267845) |  |
| † | `grimm-2006` | 06, 10 | Grimm m.fl. (2006). A standard protocol for describing individual-based and agent-based… | fulltext (gissad) | – | [doi](https://doi.org/10.1016/j.ecolmodel.2006.04.023) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 10 |
| † | `grimm-2014` | 05, 06 | Grimm m.fl. (2014). Towards better modelling and decision support: documenting model de… | post (gissad) | – | [doi](https://doi.org/10.1016/j.ecolmodel.2014.01.018) | maskingranskad 6 dec (omg. 15): anm: finns som refs/inkommande/2014Grimmetal.pdf, läst; 'have a format' överdriver bruket (s. 129, 131); noten kan strykas |
| † | `heimsath-1997` | 16, 26 | Heimsath m.fl. (1997). The soil production function and landscape equilibrium | post | – |  |  |
| † | `huston-1988` | 01, 10 | Huston m.fl. (1988). New computer models unify ecological theory | fulltext (gissad) | – | [doi](https://doi.org/10.2307/1310870) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 1; läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 10 |
| ‡ | `hutchinson-2007` | 02, 24 | Hutchinson & Waser (2007). Use, misuse and extensions of ``ideal gas'' models of animal encounter | fulltext | inkommande | [doi](https://doi.org/10.1111/j.1469-185x.2007.00014.x) | maskingranskad 6 dec (omg. 8): ekv. 32 (förtrycket): 2ρavt/π; båda håll följer av integralen; maskingranskad 6 dec (omg. 11): ja: ekv. 32 = 2ρavt/π åt båda håll; ρv/π åt ett håll stämmer; raka spår, likformig riktning, konstant fart |
| ‡ | `kirchner-2006` | 01, 06 | Kirchner (2006). Getting the right answers for the right reasons: linking measuremen… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1029/2005WR004362) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 1; maskingranskad 6 dec (omg. 12): ja: fulltext (refs/inkommande); "right answers for the right reasons" s. 1; läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 6; maskingranskad 6 dec (omg. 16): ja: rad 20–23 och 138; [2] s. 1, [10], [13], [20] |
| † | `leveque-2002` | 02, 03 | LeVeque (2002). Finite Volume Methods for Hyperbolic Problems | post (gissad) | – | [doi](https://doi.org/10.1017/CBO9780511791253) | maskingranskad 6 dec (omg. 13): anm: bara innehållsförteckning; kap. 7 'Boundary Conditions and Ghost Cells' s. 129 |
| ‡ | `lotka-1925` | 10, 24 | Lotka (1925). Elements of Physical Biology | fulltext (gissad) | inkommande |  | läsnivå höjd 6 dec (post → fulltext), källpass kap. 10 |
| ‡ | `mcmahon-1973` | 18, 21 | McMahon (1973). Size and shape in biology | post | inkommande |  |  |
| † | `nicholson-1954` | 24, 26 | Nicholson (1954). An outline of the dynamics of animal populations | sammanfattning | – | [doi](https://doi.org/10.1071/zo9540009) | maskingranskad 6 dec (omg. 8): mot sammanfattningen: självreglering stämmer; scramble/contest går inte att finna (deklarerat i noten); maskingranskad 6 dec (omg. 10): r. 103–105: GÅR INTE ATT FINNA — sammanfattningen nämner inte scramble/contest |
| † | `nystrom-2014` | 02, 04 | Nystrom (2014). Game Programming Patterns | fulltext (gissad) | – | [url](https://gameprogrammingpatterns.com/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 2; maskingranskad 6 dec (omg. 11): ja: Game Loop: extrapolation framåt; variabelt steg 'non-deterministic and unstable'; maskingranskad 6 dec (omg. 14): ja: kap. Component (komponenter i stället för arv) och Spatial Partition (O(n²), rutnät med lista per cell) |
| ‡ | `oreskes-1994` | 01, 06 | Oreskes m.fl. (1994). Verification, validation, and confirmation of numerical models in t… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1126/science.263.5147.641) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 1; maskingranskad 6 dec (omg. 12): ja: verifiering omöjlig i öppna system; "at best confirmation"; framtida observationer; maskingranskad 6 dec (omg. 16): ja: avsnittet Calibration of Numerical Models; fil utan sidnummer |
| † | `perlin-1985` | 02, 13 | Perlin (1985). An image synthesizer | sammanfattning | – | [doi](https://doi.org/10.1145/325165.325247) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 2 |
| † | `pulliam-1988` | 02, 24 | Pulliam (1988). Sources, sinks, and population regulation | post (gissad) | – | [doi](https://doi.org/10.1086/284880) | maskingranskad 6 dec (omg. 8): mot sammanfattningen |
| ‡ | `randall-2007` | 05, 06 | Randall m.fl. (2007). Climate models and their evaluation | fulltext (gissad) | inkommande | [url](https://www.ipcc.ch/site/assets/uploads/2018/02/ar4-wg1-chapter8.pdf) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 5; maskingranskad 6 dec (omg. 15): anm: s. 607 'a few centuries', 'partially adjust'; 'for this reason' är kapitlets; maskingranskad 6 dec (omg. 16): ja: s. 591, 596, 607, 619; värme, vatten, rörelsemängd; 'most' |
| ‡ | `smith-2001` | 05, 10 | Smith m.fl. (2001). Representation of Vegetation Dynamics in the Modelling of Terrestri… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1046/j.1466-822x.2001.t01-1-00256.x) | maskingranskad 6 dec (omg. 15): ja: s. 627, 2000 år från bar mark |
| ‡ | `stanley-2002` | 09, 24 | Stanley & Miikkulainen (2002). Evolving Neural Networks through Augmenting Topologies | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/106365602320169811) | maskingranskad 6 dec (omg. 8): avsnitt 2.2 nästan ordagrant |
| † | `stephens-2009` | 20, 24 | Stephens m.fl. (2009). Capital breeding and income breeding: their meaning, measurement, a… | sammanfattning | – | [doi](https://doi.org/10.1890/08-1369.1) | maskingranskad 6 dec (omg. 8): mot sammanfattningen (k20/oa) |
| ‡ | `taylor-2016` | 08, 12 | Taylor m.fl. (2016). Open-Ended Evolution: Perspectives from the OEE Workshop in York | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/artl_a_00210) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 8 |
| † | `vanderploeg-1999` | 16, 19 | van der Ploeg m.fl. (1999). On the Origin of the Theory of Mineral Nutrition of Plants and the … | sammanfattning | – | [doi](https://doi.org/10.2136/sssaj1999.6351055x) |  |
| † | `volterra-1926` | 10, 24 | Volterra (1926). Fluctuations in the Abundance of a Species Considered Mathematically | post (gissad) | – | [doi](https://doi.org/10.1038/118558a0) |  |
| † | `watson-1983` | 10, 11 | Watson & Lovelock (1983). Biological Homeostasis of the Global Environment: The Parable of Da… | fulltext (gissad) | – | [doi](https://doi.org/10.1111/j.1600-0889.1983.tb00031.x) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 10 |
| ‡ | `aben-2018` | 22 | Aben m.fl. (2018). A call for viewshed ecology: Advancing our understanding of the eco… | fulltext | inkommande | [doi](https://doi.org/10.1111/2041-210X.12902) | maskingranskad 6 dec (omg. 6): 'Geographers' (r. 123) finns inte i källan (GIS, samhällsplanering, arkeologi); åtta/två stämmer |
| ‡ | `adami-1994` | 08 | Adami & Brown (1994). Evolutionary Learning in the 2D Artificial Life System ``Avida'' | fulltext (gissad) | inkommande | [doi](https://doi.org/10.7551/mitpress/1428.003.0049) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 8 |
| † | `adams-2006` | 11 | Adams & Adams (2006). Dwarf Fortress | fulltext (gissad) | – | [url](https://www.bay12games.com/dwarves/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 11 |
| ‡ | `adams-2017` | 12 | Adams m.fl. (2017). Formal Definitions of Unbounded Evolution and Innovation Reveal Uni… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1038/s41598-017-00810-8) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 12 |
| ‡ | `adams-2017b` | 19 | Adams m.fl. (2017). A multi-species synthesis of physiological mechanisms in drought-in… | fulltext | inkommande | [doi](https://doi.org/10.1038/s41559-017-0248-x) | maskingranskad 6 dec (omg. 3): stämmer |
| ‡ | `adler-2007` | 19 | Adler m.fl. (2007). A niche for neutrality | fulltext | inkommande | [doi](https://doi.org/10.1111/j.1461-0248.2006.00996.x) | maskingranskad 6 dec (omg. 3): anmärkning, rättad eller noterad |
| † | `aerts-1997` | 16 | Aerts (1997). Climate, Leaf Litter Chemistry and Leaf Litter Decomposition in Ter… | sammanfattning | – | [doi](https://doi.org/10.2307/3546886) |  |
| ‡ | `aguera-2024` | 12 | Agüera y Arcas m.fl. (2024). Computational Life: How Well-Formed, Self-Replicating Programs Emer… | fulltext (gissad) | inkommande |  | läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 12 |
| † | `airy-1855` | 13 | Airy (1855). On the Computation of the Effect of the Attraction of Mountain-Mass… | sammanfattning | – | [doi](https://doi.org/10.1098/rstl.1855.0003) |  |
| † | `alexander-1979` | 21 | Alexander m.fl. (1979). Allometry of the limb bones of mammals from shrews to elephant | post | – |  |  |
| † | `alexander-1983` | 21 | Alexander & Jayes (1983). A dynamic similarity hypothesis for the gaits of quadrupedal mammals | sammanfattning | – | [doi](https://doi.org/10.1111/j.1469-7998.1983.tb04266.x) |  |
| † | `alpert-2005` | 20 | Alpert (2005). A limit on the energy transfer rate from the human fat store in hyp… | sammanfattning | – | [doi](https://doi.org/10.1016/j.jtbi.2004.08.029) |  |
| † | `amdahl-1967` | 04 | Amdahl (1967). Validity of the single processor approach to achieving large scale … | sammanfattning (gissad) | – | [doi](https://doi.org/10.1145/1465482.1465560) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 4; maskingranskad 6 dec (omg. 14): anm: bara första stycket (OpenAlex), som inte har argumentet; namn och år stämmer; saken belagd via hill-2008 s. 34 och gustafson-1988 |
| ‡ | `andreassen-2021` | 26 | Andreassen m.fl. (2021). Population cycles and outbreaks of small rodents: ten essential que… | fulltext | inkommande | [doi](https://doi.org/10.1007/s00442-020-04810-w) | maskingranskad 6 dec (omg. 10): r. 99–101: stämmer (s. 601, 602, 610); 3–5 år gäller norra halvklotet, särskilt Nordeuropa |
| † | `angstrom-1924` | 14 | Ångström (1924). Solar and terrestrial radiation. Report to the international commis… | post | – | [doi](https://doi.org/10.1002/qj.49705021008) |  |
| † | `anscombe-1973` | 02 | Anscombe (1973). Graphs in statistical analysis | post (gissad) | – | [doi](https://doi.org/10.1080/00031305.1973.10478966) |  |
| ‡ | `aoki-1982` | 09 | Aoki (1982). A Simulation Study on the Schooling Mechanism in Fish | fulltext | inkommande | [doi](https://doi.org/10.2331/suisan.48.1081) |  |
| † | `arakawa-1966` | 02 | Arakawa (1966). Computational design for long-term numerical integration of the equ… | post (gissad) | – | [doi](https://doi.org/10.1016/0021-9991(66)90015-5) |  |
| ‡ | `arcement-1989` | 15 | Arcement & Schneider (1989). Guide for Selecting Manning's Roughness Coefficients for Natural Ch… | fulltext | inkommande | [doi](https://doi.org/10.3133/wsp2339) | maskingranskad 6 dec: stämmer |
| ‡ | `arditti-2000` | 19 | Arditti & Ghani (2000). Tansley Review No. 110: Numerical and physical properties of orchid… | fulltext | inkommande | [doi](https://doi.org/10.1046/j.1469-8137.2000.00587.x) | maskingranskad 6 dec (omg. 3): stämmer |
| † | `arnold-1978` | 23 | Arnold & Dudzinski (1978). Ethology of free-ranging domestic animals | post | – |  |  |
| † | `assouline-2014` | 15 | Assouline & Or (2014). The Concept of Field Capacity Revisited: Defining Intrinsic Static … | sammanfattning | – | [doi](https://doi.org/10.1002/2014WR015475) |  |
| † | `austin-1980` | 18 | Austin m.fl. (1980). Genetic improvements in winter wheat yields since 1900 and associat… | sammanfattning | – | [doi](https://doi.org/10.1017/S0021859600028665) |  |
| † | `axtell-2002` | 10 | Axtell m.fl. (2002). Population Growth and Collapse in a Multiagent Model of the Kayenta… | post (gissad) | – | [doi](https://doi.org/10.1073/pnas.092080799) |  |
| † | `aylor-1972` | 22 | Aylor (1972). Noise reduction by vegetation and ground | post | – |  |  |
| ‡ | `bailey-1996` | 22 | Bailey m.fl. (1996). Mechanisms That Result in Large Herbivore Grazing Distribution Patt… | fulltext | inkommande | [doi](https://doi.org/10.2307/4002919) | maskingranskad 6 dec (omg. 6): s. 390 och 392 stämmer; källans förbehåll om 12 h utelämnat |
| ‡ | `baker-2015` | 05 | Baker m.fl. (2015). A new ensemble-based consistency test for the Community Earth Syste… | fulltext | inkommande | [doi](https://doi.org/10.5194/gmd-8-2829-2015) | maskingranskad 6 dec (omg. 15): anm: s. 2831 'quite important'; s. 2829 'same machine and processor counts' — bär inte ändrat processorantal eller omstart; statistiska testet stämmer |
| † | `bandai-2025` | 11 | Bandai (2025). History of Tamagotchi | fulltext | – | [url](https://tamagotchi-official.com/us/history/) |  |
| † | `banks-2015` | 22 | Banks m.fl. (2015). Why do animal eyes have pupils of different shapes? | fulltext | – | [doi](https://doi.org/10.1126/sciadv.1500391) | maskingranskad 6 dec (omg. 6): stämmer; 'grazing' bör vara 'herbivorous' (r. 40) |
| † | `banzhaf-2016` | 12 | Banzhaf m.fl. (2016). Defining and simulating open-ended novelty: requirements, guideline… | sammanfattning (gissad) | – | [doi](https://doi.org/10.1007/s12064-016-0229-7) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 12 |
| ‡ | `barnes-2014` | 15 | Barnes m.fl. (2014). Priority-Flood: An Optimal Depression-Filling and Watershed-Labelin… | fulltext | inkommande | [doi](https://doi.org/10.1016/j.cageo.2013.04.024) | maskingranskad 6 dec: stämmer |
| † | `baron-2019` | 17 | Bar-On & Milo (2019). The global mass and average rate of rubisco | fulltext | – | [doi](https://doi.org/10.1073/pnas.1816654116) |  |
| † | `barrett-2015` | 17 | Barrett (2015). Influences of clonality on plant sexual reproduction | sammanfattning | – | [doi](https://doi.org/10.1073/pnas.1501712112) |  |
| † | `barricelli-1962` | 08 | Barricelli (1962). Numerical Testing of Evolution Theories. Part I: Theoretical Introd… | post (gissad) | – | [doi](https://doi.org/10.1007/BF01556771) |  |
| ‡ | `bateman-1948` | 24 | Bateman (1948). Intra-sexual selection in Drosophila | fulltext | inkommande | [doi](https://doi.org/10.1038/hdy.1948.21) | maskingranskad 6 dec (omg. 8): s. 366–367, D. melanogaster, A. J. Bateman |
| ‡ | `bedau-1997` | 01 | Bedau (1997). Weak emergence | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1111/0029-4624.31.s11.17) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 1; maskingranskad 6 dec (omg. 12): ja: förtryck; "As far as anyone knows", "underivability except by finite simulation" |
| ‡ | `bedau-2000` | 12 | Bedau m.fl. (2000). Open Problems in Artificial Life | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/106454600300103683) | maskingranskad 6 dec: stämmer |
| ‡ | `beer-1992` | 09 | Beer & Gallagher (1992). Evolving Dynamical Neural Networks for Adaptive Behavior | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1177/105971239200100105) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 9 |
| † | `befus-2017` | 15 | Befus m.fl. (2017). The Rapid yet Uneven Turnover of Earth's Groundwater | fulltext | – | [doi](https://doi.org/10.1002/2017GL073322) |  |
| † | `berlekamp-1982` | 07 | Berlekamp m.fl. (1982). Winning Ways for Your Mathematical Plays | post (gissad) | – |  |  |
| ‡ | `bertalanffy-1957` | 20 | von Bertalanffy (1957). Quantitative Laws in Metabolism and Growth | fulltext | inkommande | [doi](https://doi.org/10.1086/401873) | maskingranskad 6 dec (omg. 4): stämmer |
| ‡ | `bertile-2016` | 20 | Bertile m.fl. (2016). The Safety Limits Of An Extended Fast: Lessons from a Non-Model Org… | fulltext | inkommande | [doi](https://doi.org/10.1038/srep39008) | maskingranskad 6 dec (omg. 4): anmärkning, rättad eller noterad |
| † | `bettner-2001` | 02 | Bettner & Terrano (2001). 1500 Archers on a 28.8: Network Programming in Age of Empires and B… | fulltext (gissad) | – | [url](https://www.gamedeveloper.com/programming/1500-archers-on-a-28-8-network-programming-in-age-of-empires-and-beyond) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 2; maskingranskad 6 dec (omg. 11): ja: hjorten, out-of-sync, identiska kommandon stämmer |
| ‡ | `beven-2006` | 01 | Beven (2006). A manifesto for the equifinality thesis | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1016/j.jhydrol.2005.07.007) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 1; maskingranskad 6 dec (omg. 12): ja: förtryck; strukturer och parameteruppsättningar med godtagbar passning; "hydrologist" inte som titel; termen äldre än Beven |
| ‡ | `beven-2021` | 15 | Beven (2021). The Era of Infiltration | fulltext | inkommande | [doi](https://doi.org/10.5194/hess-25-851-2021) | maskingranskad 6 dec: anmärkning, rättad eller noterad |
| ‡ | `bezanson-2017` | 04 | Bezanson m.fl. (2017). Julia: A Fresh Approach to Numerical Computing | fulltext | inkommande | [doi](https://doi.org/10.1137/141000671) | maskingranskad 6 dec (omg. 14): ja: arXiv s. 1 och 4: prototype … rewrite; The Two Language Problem |
| † | `biewener-1989` | 21 | Biewener (1989). Scaling Body Support in Mammals: Limb Posture and Muscle Mechanics | sammanfattning | – | [doi](https://doi.org/10.1126/science.2740914) |  |
| † | `birch-2007` | 03 | Birch m.fl. (2007). Rectangular and hexagonal grids used for observation, experiment an… | post (gissad) | – | [doi](https://doi.org/10.1016/j.ecolmodel.2007.03.041) |  |
| ‡ | `blackman-1919` | 19 | Blackman (1919). The Compound Interest Law and Plant Growth | fulltext | inkommande | [doi](https://doi.org/10.1093/oxfordjournals.aob.a089727) | maskingranskad 6 dec (omg. 3): stämmer |
| † | `bohannon-2008` | 11 | Bohannon (2008). Flunking Spore | post (gissad) | – | [doi](https://doi.org/10.1126/science.322.5901.531b) |  |
| ‡ | `booth-2009` | 02 | Booth (2009). The AI Systems of Left 4 Dead | fulltext (gissad) | inkommande | [url](https://cdn.fastly.steamstatic.com/apps/valve/2009/ai_systems_of_l4d_mike_booth.pdf) | maskingranskad 6 dec: anmärkning, rättad eller noterad; läsnivå höjd 6 dec (post → fulltext), källpass kap. 2; maskingranskad 6 dec (omg. 11): anm: bild 57, 59, 79, 92 och båda citaten stämmer; 'its designer' obelagt (bara 'Michael Booth, Valve'); 'each Survivor', inte 'each player'; bild 69 stärker rad 111-112 |
| ‡ | `borbely-2016` | 23 | Borbély m.fl. (2016). The two-process model of sleep regulation: a reappraisal | fulltext | inkommande | [doi](https://doi.org/10.1111/jsr.12371) | maskingranskad 6 dec (omg. 7): citat och avsn. 3.2, 3.4–3.6 stämmer |
| † | `borges-1946` | 01 | Borges (1946). Del rigor en la ciencia | post (gissad) | – |  |  |
| † | `borlaug-1970` | 18 | Borlaug (1970). The Green Revolution, Peace, and Humanity | fulltext | – | [url](https://www.nobelprize.org/prizes/peace/1970/borlaug/lecture/) |  |
| † | `botkin-1972ibm` | 10 | Botkin m.fl. (1972). Rationale, Limitations, and Assumptions of a Northeastern Forest Gr… | sammanfattning (gissad) | – | [doi](https://doi.org/10.1147/rd.162.0101) |  |
| † | `box-1979` | 01 | Box (1979). Robustness in the strategy of scientific model building | post (gissad) | – | [doi](https://doi.org/10.1016/B978-0-12-438150-6.50018-2) |  |
| ‡ | `bracis-2015` | 22 | Bracis m.fl. (2015). Memory Effects on Movement Behavior in Animal Foraging | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pone.0136057) | maskingranskad 6 dec (omg. 6): stämmer |
| † | `braitenberg-1984` | 09 | Braitenberg (1984). Vehicles: Experiments in Synthetic Psychology | post (gissad) | – |  |  |
| † | `braun-2013` | 13 | Braun & Willett (2013). A Very Efficient O(n), Implicit and Parallel Method to Solve the St… | post | – | [doi](https://doi.org/10.1016/j.geomorph.2012.10.008) |  |
| † | `bremer-1990` | 11 | Bremer (1990). SimEarth: The Living Planet. User Manual | post (gissad) | – |  |  |
| ‡ | `brienen-2025` | 19 | Brienen m.fl. (2025). Contrasting pathways to tree longevity in gymnosperms and angiosperms | fulltext | inkommande | [doi](https://doi.org/10.1038/s41467-025-67619-2) | maskingranskad 6 dec (omg. 3): stämmer |
| † | `briggs-1912` | 15 | Briggs & Shantz (1912). The Wilting Coefficient for Different Plants and Its Indirect Deter… | fulltext | – | [doi](https://doi.org/10.5962/bhl.title.64958) |  |
| † | `briggs-1914` | 17 | Briggs & Shantz (1914). Relative Water Requirement of Plants | fulltext | – | [url](https://archive.org/details/in.ernet.dli.2015.41347) |  |
| † | `brody-1945` | 20 | Brody (1945). Bioenergetics and Growth | fulltext | – |  | maskingranskad 6 dec (omg. 4): anmärkning, rättad eller noterad |
| ‡ | `brooks-1986` | 22 | Brooks (1986). A robust layered control system for a mobile robot | fulltext | inkommande | [doi](https://doi.org/10.1109/JRA.1986.1087032) | maskingranskad 6 dec (omg. 6): stämmer; filen är MIT-memot 1985, bibposten artikeln 1986 |
| ‡ | `brouwer-1962` | 18 | Brouwer (1962). Nutritive influences on the distribution of dry matter in the plant | fulltext | inkommande | [doi](https://doi.org/10.18174/njas.v10i5.17581) | maskingranskad 6 dec (omg. 2): stämmer |
| † | `brown-1977` | 24 | Brown & Kodric-Brown (1977). Turnover Rates in Insular Biogeography: Effect of Immigration on Ex… | sammanfattning | – | [doi](https://doi.org/10.2307/1935620) | maskingranskad 6 dec (omg. 8): mot sammanfattningen; 'small' står inte där ('insular populations') |
| † | `budyko-1974` | 15 | Budyko (1974). Climate and Life | post | – |  |  |
| ‡ | `bullock-2017` | 19 | Bullock m.fl. (2017). A synthesis of empirical plant dispersal kernels | fulltext | inkommande | [doi](https://doi.org/10.1111/1365-2745.12666) | maskingranskad 6 dec (omg. 3): stämmer |
| † | `burks-1969` | 07 | Burks (1969). Von Neumann's Self-Reproducing Automata | fulltext (gissad) | – |  |  |
| † | `cameron-2009` | 23 | Cameron m.fl. (2009). Social bonds between unrelated females increase reproductive succes… | sammanfattning | – | [doi](https://doi.org/10.1073/pnas.0900639106) |  |
| ‡ | `campione-2012` | 21 | Campione & Evans (2012). A universal scaling relationship between body mass and proximal lim… | fulltext | inkommande | [doi](https://doi.org/10.1186/1741-7007-10-60) | maskingranskad 6 dec (omg. 5): stämmer |
| ‡ | `canadell-1996` | 18 | Canadell m.fl. (1996). Maximum rooting depth of vegetation types at the global scale | fulltext | inkommande | [doi](https://doi.org/10.1007/BF00329030) | maskingranskad 6 dec (omg. 2): stämmer |
| † | `capellini-2008` | 23 | Capellini m.fl. (2008). Phylogenetic analysis of the ecology and evolution of mammalian sleep | fulltext | – | [doi](https://doi.org/10.1111/j.1558-5646.2008.00392.x) | maskingranskad 6 dec (omg. 7): 61 arter; ingen korrelation med massa; diet och sovplats |
| † | `carbone-2005` | 21 | Carbone m.fl. (2005). How Far Do Animals Go? Determinants of Day Range in Mammals | sammanfattning | – | [doi](https://doi.org/10.1086/426790) |  |
| † | `carranza-2004` | 20 | Carranza m.fl. (2004). Disposable-soma senescence mediated by sexual selection in an ungulate | sammanfattning | – | [doi](https://doi.org/10.1038/nature03004) |  |
| † | `castellini-1992` | 20 | Castellini & Rea (1992). The biochemistry of natural fasting at its limits | sammanfattning | – | [doi](https://doi.org/10.1007/BF01920242) |  |
| † | `caussan-2025` | 11 | Caussan (2025). The Bibites: Digital Life | fulltext (gissad) | – | [url](https://store.steampowered.com/app/2736860/The_Bibites_Digital_Life/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 11 |
| ‡ | `chamberlin-1890` | 06 | Chamberlin (1890). The method of multiple working hypotheses | fulltext | inkommande | [doi](https://doi.org/10.1126/science.ns-15.366.92) | maskingranskad 6 dec (omg. 16): anm: s. 93; bär flera hypoteser samtidigt, 'some … will die', snarare än 'hypotheses that can fail' |
| ‡ | `chan-2019` | 12 | Chan (2019). Lenia: Biology of Artificial Life | fulltext (gissad) | inkommande | [doi](https://doi.org/10.25088/complexsystems.28.3.251) | maskingranskad 6 dec: stämmer |
| ‡ | `chan-2020` | 12 | Chan (2020). Lenia and Expanded Universe | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/isal_a_00297) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 12 |
| † | `chapin-2003` | 17 | Chapin (2003). Effects of Plant Traits on Ecosystem and Regional Processes: a Conc… | hamtverktyg | – | [doi](https://doi.org/10.1093/aob/mcg041) |  |
| † | `chapin-2011` | 16 | Chapin m.fl. (2011). Principles of Terrestrial Ecosystem Ecology | post | – | [doi](https://doi.org/10.1007/978-1-4419-9504-9) |  |
| † | `charnov-1976` | 22 | Charnov (1976). Optimal foraging, the marginal value theorem | post | – | [doi](https://doi.org/10.1016/0040-5809(76)90040-X) |  |
| † | `chesson-2000` | 19 | Chesson (2000). Mechanisms of Maintenance of Species Diversity | sammanfattning | – | [doi](https://doi.org/10.1146/annurev.ecolsys.31.1.343) |  |
| ‡ | `chirichella-2021` | 20 | Chirichella m.fl. (2021). Dentition and body condition: tooth wear as a correlate of weight l… | fulltext | inkommande | [doi](https://doi.org/10.1186/s12983-021-00433-w) | maskingranskad 6 dec (omg. 4): stämmer |
| † | `christensen-1995` | 13 | Christensen & Mooney (1995). Seismic Velocity Structure and Composition of the Continental Crust… | sammanfattning | – | [doi](https://doi.org/10.1029/95JB00259) |  |
| † | `cime-testing` | 05 | developers (u.å.). System Testing | fulltext (gissad) | – | [url](https://esmci.github.io/cime/versions/master/html/system_testing.html) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 5; maskingranskad 6 dec (omg. 15): ja: ERS, ERP, PEM, baselines |
| † | `clark-1976` | 25 | Clark (1976). Hierarchical geometric models for visible surface algorithms | sammanfattning | – | [doi](https://doi.org/10.1145/360349.360354) | maskingranskad 6 dec (omg. 9): prövad mot sammanfattningen; "versions of each object" står inte i den |
| ‡ | `clark-1998` | 19 | Clark m.fl. (1998). Reid's Paradox of Rapid Plant Migration: Dispersal theory and inter… | fulltext | inkommande | [doi](https://doi.org/10.2307/1313224) | maskingranskad 6 dec (omg. 3): stämmer |
| † | `clark-2007` | 19 | Clark m.fl. (2007). Are Plant Populations Seed Limited? A Critique and Meta-Analysis of… | sammanfattning | – | [doi](https://doi.org/10.1086/518565) |  |
| † | `cliff-1999` | 11 | Cliff & Grand (1999). The Creatures Global Digital Ecosystem | sammanfattning (gissad) | – | [doi](https://doi.org/10.1162/106454699568683) |  |
| † | `cluttonbrock-1989` | 24 | Clutton-Brock m.fl. (1989). Fitness costs of gestation and lactation in wild mammals | sammanfattning | – | [doi](https://doi.org/10.1038/337260a0) | maskingranskad 6 dec (omg. 8): mot sammanfattningen (PubMed); citatet ordagrant, kronhjort |
| † | `cockram-1994` | 23 | Cockram m.fl. (1994). The behavioural, endocrine and immune responses of sheep to isolation | sammanfattning | – | [doi](https://doi.org/10.1017/s0003356100007339) |  |
| † | `codling-2008` | 22 | Codling m.fl. (2008). Random walk models in biology | sammanfattning | – | [doi](https://doi.org/10.1098/rsif.2008.0014) |  |
| † | `collalti-2019` | 17 | Collalti & Prentice (2019). Is NPP proportional to GPP? Waring's hypothesis 20 years on | sammanfattning | – | [doi](https://doi.org/10.1093/treephys/tpz034) |  |
| † | `comita-2014` | 19 | Comita m.fl. (2014). Testing predictions of the Janzen--Connell hypothesis: a meta-analy… | fulltext | – | [doi](https://doi.org/10.1111/1365-2745.12232) |  |
| ‡ | `cook-2004` | 07 | Cook (2004). Universality in Elementary Cellular Automata | fulltext (gissad) | inkommande | [doi](https://doi.org/10.25088/ComplexSystems.15.1.1) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 7 |
| † | `cordonnier-2016` | 13 | Cordonnier m.fl. (2016). Large Scale Terrain Generation from Tectonic Uplift and Fluvial Ero… | sammanfattning | – | [doi](https://doi.org/10.1111/cgf.12820) |  |
| † | `cornwell-2008` | 16 | Cornwell m.fl. (2008). Plant species traits are the predominant control on litter decompos… | sammanfattning | – | [doi](https://doi.org/10.1111/j.1461-0248.2008.01219.x) |  |
| ‡ | `cotrufo-2013` | 26 | Cotrufo m.fl. (2013). The Microbial Efficiency-Matrix Stabilization (MEMS) framework inte… | fulltext | inkommande | [doi](https://doi.org/10.1111/gcb.12113) | maskingranskad 6 dec (omg. 10): r. 31–33: hypotes/ramverk; 'appears to be' rimligt garderat |
| † | `coughenour-1985` | 18 | Coughenour (1985). Graminoid Responses to Grazing by Large Herbivores: Adaptations, Ex… | sammanfattning | – | [doi](https://doi.org/10.2307/2399227) |  |
| † | `courant-1967` | 15 | Courant m.fl. (1967). On the Partial Difference Equations of Mathematical Physics | fulltext | – | [doi](https://doi.org/10.1147/rd.112.0215) |  |
| † | `cox-2000` | 10 | Cox m.fl. (2000). Acceleration of global warming due to carbon-cycle feedbacks in a c… | post (gissad) | – | [doi](https://doi.org/10.1038/35041539) |  |
| ‡ | `cramer-2001` | 10 | Cramer m.fl. (2001). Global Response of Terrestrial Ecosystem Structure and Function to … | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1046/j.1365-2486.2001.00383.x) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 10 |
| ‡ | `crnokrak-1999` | 24 | Crnokrak & Roff (1999). Inbreeding depression in the wild | fulltext | inkommande | [doi](https://doi.org/10.1038/sj.hdy.6885530) | maskingranskad 6 dec (omg. 8): stämmer |
| † | `csr-nd` | 13 | Research (u.å.). Earth's Gravity Definition | fulltext | – | [url](https://web.archive.org/web/2019/http://www2.csr.utexas.edu/grace/gravity/gravity_definition.html) |  |
| † | `culling-1960` | 13 | Culling (1960). Analytical Theory of Erosion | sammanfattning | – | [doi](https://doi.org/10.1086/626663) |  |
| † | `curcio-1990` | 25 | Curcio m.fl. (1990). Human photoreceptor topography | sammanfattning | – | [doi](https://doi.org/10.1002/cne.902920402) | maskingranskad 6 dec (omg. 9): prövad mot sammanfattningen; 199 000 är medel av topptätheten (100 000–324 000) |
| ‡ | `danis-2024` | 20 | Danis & Rokas (2024). The evolution of gestation length in eutherian mammals | fulltext | inkommande | [doi](https://doi.org/10.1098/rspb.2024.1412) | maskingranskad 6 dec (omg. 4): stämmer |
| † | `danowitz-2015` | 21 | Danowitz m.fl. (2015). Fossil evidence and stages of elongation of the emphGiraffa camelop… | fulltext | – | [doi](https://doi.org/10.1098/rsos.150393) | maskingranskad 6 dec (omg. 5): stämmer |
| ‡ | `darwin-1859` | 19 | Darwin (1859). On the Origin of Species by Means of Natural Selection, or the Pres… | fulltext | inkommande | [url](http://darwin-online.org.uk/content/frameset?itemID=F373&viewtype=text&pageseq=1) | maskingranskad 6 dec (omg. 3): stämmer |
| ‡ | `davidson-2006` | 16 | Davidson & Janssens (2006). Temperature sensitivity of soil carbon decomposition and feedbacks … | fulltext | inkommande | [doi](https://doi.org/10.1038/nature04514) | maskingranskad 6 dec: stämmer |
| † | `daviesbarnard-2020` | 16 | Davies-Barnard & Friedlingstein (2020). The Global Distribution of Biological Nitrogen Fixation in Terrestr… | sammanfattning | – | [doi](https://doi.org/10.1029/2019gb006387) |  |
| † | `dawkins-1986` | 08 | Dawkins (1986). The Blind Watchmaker | post (gissad) | – |  |  |
| † | `dawkins-1989` | 08 | Dawkins (1989). The Evolution of Evolvability | post (gissad) | – |  |  |
| † | `dawkins-2015` | 08 | Dawkins (2015). This Is My Vision of ``Life'' | fulltext | – | [url](https://www.edge.org/conversation/richard_dawkins-this-is-my-vision-of-life) |  |
| † | `day-2007` | 21 | Day & Jayne (2007). Interspecific scaling of the morphology and posture of the limbs du… | sammanfattning | – | [doi](https://doi.org/10.1242/jeb.02703) |  |
| † | `deangelis-1992` | 10 | DeAngelis & Gross (1992). Individual-Based Models and Approaches in Ecology | post (gissad) | – | [doi](https://doi.org/10.1007/978-1-4757-0869-1) |  |
| ‡ | `decoret-2003` | 25 | Décoret m.fl. (2003). Billboard clouds for extreme model simplification | fulltext | inkommande | [doi](https://doi.org/10.1145/882262.882326) | maskingranskad 6 dec (omg. 9): stämmer |
| † | `demagalhaes-2007` | 20 | de Magalh~aes m.fl. (2007). An Analysis of the Relationship Between Metabolism, Developmental S… | fulltext | – | [doi](https://doi.org/10.1093/gerona/62.2.149) | läst ur Wayback-kopia av PMC (agenten gick runt spärr); filen inte införd, hämtas för hand; maskingranskad 6 dec (omg. 4): stämmer |
| † | `demment-1985` | 20 | Demment & Van Soest (1985). A Nutritional Explanation for Body-Size Patterns of Ruminant and No… | sammanfattning | – | [doi](https://doi.org/10.1086/284369) |  |
| ‡ | `deussen-1998` | 25 | Deussen m.fl. (1998). Realistic modeling and rendering of plant ecosystems | fulltext | inkommande | [doi](https://doi.org/10.1145/280814.280898) | maskingranskad 6 dec (omg. 9): stämmer; "a few" är bokens ord (56 representanter i ett exempel) |
| † | `dewdney-1984` | 08 | Dewdney (1984). Computer Recreations: In the Game Called Core War Hostile Programs … | post (gissad) | – | [doi](https://doi.org/10.1038/scientificamerican0584-14) |  |
| † | `dewit-1958` | 17 | de Wit (1958). Transpiration and crop yields | fulltext | – | [url](https://edepot.wur.nl/186445) |  |
| † | `dewitte-2010` | 17 | de Witte & Stöcklin (2010). Longevity of clonal plants: why it matters and how to measure it | hamtverktyg | – | [doi](https://doi.org/10.1093/aob/mcq191) |  |
| † | `dewoody-2008` | 17 | DeWoody m.fl. (2008). ``Pando'' Lives: Molecular Genetic Evidence of a Giant Aspen Clone … | sammanfattning | – | [doi](https://doi.org/10.3398/1527-0904-68.4.493) |  |
| ‡ | `dick-2017` | 21 | Dick & Clemente (2017). Where Have All the Giants Gone? How Animals Deal with the Problem o… | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pbio.2000473) | maskingranskad 6 dec (omg. 5): stämmer |
| ‡ | `dixon-1895` | 18 | Dixon & Joly (1895). On the ascent of sap | fulltext | inkommande | [doi](https://doi.org/10.1098/rstb.1895.0012) | maskingranskad 6 dec (omg. 2): stämmer |
| † | `dobzhansky-1973` | 10 | Dobzhansky (1973). Nothing in Biology Makes Sense except in the Light of Evolution | post | – | [doi](https://doi.org/10.2307/4444260) |  |
| ‡ | `dodds-2001` | 20 | Dodds m.fl. (2001). Re-examination of the ``3/4-law'' of Metabolism | fulltext | inkommande | [doi](https://doi.org/10.1006/jtbi.2000.2238) | maskingranskad 6 dec (omg. 4): stämmer |
| † | `dolman-2014` | 14 | Dolman m.fl. (2014). Fifty years since Monteith's 1965 seminal paper: the emergence of g… | sammanfattning | – | [doi](https://doi.org/10.1002/eco.1505) |  |
| ‡ | `dolson-2019` | 12 | Dolson m.fl. (2019). The MODES Toolbox: Measurements of Open-Ended Dynamics in Evolving … | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/artl_a_00280) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 12 |
| ‡ | `donohue-2007` | 15 | Donohue m.fl. (2007). On the Importance of Including Vegetation Dynamics in Budyko's Hydr… | fulltext | inkommande | [doi](https://doi.org/10.5194/hess-11-983-2007) | maskingranskad 6 dec: stämmer |
| † | `dorfman-2022` | 22 | Dorfman m.fl. (2022). A guide to area-restricted search: a foundational foraging behaviour | fulltext | – | [doi](https://doi.org/10.1111/brv.12883) | maskingranskad 6 dec (omg. 6): stämmer |
| † | `doughty-2016` | 16 | Doughty m.fl. (2016). Global nutrient transport in a world of giants | hamtverktyg | – | [doi](https://doi.org/10.1073/pnas.1502549112) |  |
| ‡ | `douhard-2016` | 24 | Douhard m.fl. (2016). Allometric scaling of the elevation of maternal energy intake durin… | fulltext | inkommande | [doi](https://doi.org/10.1186/s12983-016-0164-y) | maskingranskad 6 dec (omg. 8): s. 2: +45 % och +270 %, möss, andra hand [21], energiintag |
| ‡ | `drepper-2007` | 04 | Drepper (2007). What Every Programmer Should Know About Memory | fulltext (gissad) | inkommande | [url](https://www.akkadia.org/drepper/cpumemory.pdf) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 4; maskingranskad 6 dec (omg. 14): ja: s. 51–54: få medlemmar används, dela posten; SIMD 2, 4, 8 värden åt gången; orden structure of arrays står inte |
| † | `dumont-2000` | 23 | Dumont & Boissy (2000). Grazing behaviour of sheep in a situation of conflict between feedi… | sammanfattning | – | [doi](https://doi.org/10.1016/s0376-6357(00)00082-6) |  |
| ‡ | `dungan-2002` | 03 | Dungan m.fl. (2002). A balanced view of scale in spatial statistical analysis | fulltext | inkommande | [doi](https://doi.org/10.1034/j.1600-0587.2002.250510.x) | maskingranskad 6 dec (omg. 13): ja: s. 626 och 629 stämmer; fulltext |
| † | `dunne-1970` | 15 | Dunne & Black (1970). Partial Area Contributions to Storm Runoff in a Small New England W… | sammanfattning | – | [doi](https://doi.org/10.1029/WR006i005p01296) |  |
| † | `durant-1988` | 08 | Durant (1988). Ways of Being Dead | fulltext (gissad) | – | [url](https://www.lrb.co.uk/the-paper/v10/n02/john-durant/ways-of-being-dead) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 8 |
| † | `dutoit-1990` | 21 | du Toit (1990). Feeding-height stratification among African browsing ruminants | post | – |  |  |
| ‡ | `dvoretskii-2022` | 09 | Dvoretskii m.fl. (2022). Braitenberg Vehicles as Developmental Neurosimulation | fulltext | inkommande | [doi](https://doi.org/10.1162/artl_a_00384) |  |
| † | `earle-2019` | 13 | Earle (2019). Physical Geology | fulltext | – | [url](https://opentextbc.ca/physicalgeology2ed/) |  |
| † | `ebert-2003` | 02 | Ebert m.fl. (2003). Texturing and Modeling: A Procedural Approach | post (gissad) | – |  |  |
| † | `edgeloe-2022` | 17 | Edgeloe m.fl. (2022). Extensive polyploid clonality was a successful strategy for seagras… | fulltext | – | [doi](https://doi.org/10.1098/rspb.2022.0538) |  |
| ‡ | `edwards-2007` | 22 | Edwards m.fl. (2007). Revisiting L'evy flight search patterns of wandering albatrosses, b… | fulltext | inkommande | [doi](https://doi.org/10.1038/nature06199) | maskingranskad 6 dec (omg. 6): citat stämmer; 'some of those who had proposed it' bara belagt för Viswanathan |
| † | `ehleringer-1977` | 17 | Ehleringer & Björkman (1977). Quantum Yields for COtextsubscript2 Uptake in Ctextsubscript3 and C… | sammanfattning | – | [doi](https://doi.org/10.1104/pp.59.1.86) |  |
| † | `elgar-1989` | 22 | Elgar (1989). Predator vigilance and group size in mammals and birds: a critical … | sammanfattning | – | [doi](https://doi.org/10.1111/j.1469-185X.1989.tb00636.x) |  |
| ‡ | `eloy-2011` | 18 | Eloy (2011). Leonardo's Rule, Self-Similarity, and Wind-Induced Stresses in Trees | fulltext | inkommande | [doi](https://doi.org/10.1103/PhysRevLett.107.258101) | maskingranskad 6 dec (omg. 2): anmärkning, rättad eller noterad |
| ‡ | `elser-2007` | 16 | Elser m.fl. (2007). Global analysis of nitrogen and phosphorus limitation of primary pr… | fulltext | inkommande | [doi](https://doi.org/10.1111/j.1461-0248.2007.01113.x) | maskingranskad 6 dec: anmärkning, rättad eller noterad |
| † | `elton-1942` | 01 | Elton & Nicholson (1942). The Ten-Year Cycle in Numbers of the Lynx in Canada | sammanfattning | – | [doi](https://doi.org/10.2307/1358) | maskingranskad 6 dec (omg. 12): anm: bara sammanfattning; 206 år, 9,6 år, svält stämmer; källan har "Hudson's Bay Company and some other records"; bib har bara första sidan |
| † | `enquist-1983` | 24 | Enquist & Leimar (1983). Evolution of fighting behaviour: Decision rules and assessment of r… | post | – | [doi](https://doi.org/10.1016/0022-5193(83)90376-4) |  |
| ‡ | `epstein-2006` | 01 | Epstein (2006). Remarks on the Foundations of Agent-Based Generative Social Science | fulltext | inkommande | [doi](https://doi.org/10.1016/S1574-0021(05)02034-4) | maskingranskad 6 dec (omg. 12): ja: WP s. 4 mottot i kapitlets lydelse; s. 8–9 omvändningen, flera-till-en, kandidat |
| † | `epstein-2008` | 01 | Epstein (2008). Why Model? | fulltext | – | [url](https://www.jasss.org/11/4/12.html) | maskingranskad 6 dec (omg. 12): ja: JASSS st. 1.10: plattektoniken och jordbävningarna |
| † | `erisman-2008` | 16 | Erisman m.fl. (2008). How a century of ammonia synthesis changed the world | fulltext | – | [doi](https://doi.org/10.1038/ngeo325) |  |
| † | `etienne-2004` | 22 | Etienne & Jeffery (2004). Path integration in mammals | sammanfattning | – | [doi](https://doi.org/10.1002/hipo.10173) |  |
| † | `evans-2012` | 01 | Evans (2012). Modelling ecological systems in a changing world | sammanfattning | – | [doi](https://doi.org/10.1098/rstb.2011.0172) | maskingranskad 6 dec (omg. 12): ja: bara sammanfattning; ordalydelsen stämmer; Evans "such models" omfattar även enkla analytiska modeller |
| † | `fabian-2018` | 04 | Fabian (2018). Data-Oriented Design: Software Engineering for Limited Resources an… | fulltext (gissad) | – | [url](https://www.dataorienteddesign.com/dodbook/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 4; maskingranskad 6 dec (omg. 14): ja: node9: SoA och SIMD; förbehållet (inte cachevänligt i sig, bara när fälten inte läses som enhet) stämmer |
| ‡ | `falconer-1960` | 24 | Falconer (1960). Introduction to Quantitative Genetics | fulltext | inkommande |  | maskingranskad 6 dec (omg. 8): s. 68–69 stämmer; boken tar bara inavelstakten, källan 'sampling variance or the rate of inbreeding' |
| ‡ | `fanelli-2010` | 06 | Fanelli (2010). ``Positive'' results increase down the hierarchy of the sciences | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pone.0010068) | maskingranskad 6 dec (omg. 16): ja: 2434; 2045 (84 %) 'positive or partial support'; s. 1, 3, 7 |
| † | `fatichi-2012` | 14 | Fatichi m.fl. (2012). Investigating Interannual Variability of Precipitation at the Globa… | sammanfattning | – | [doi](https://doi.org/10.1175/JCLI-D-11-00356.1) |  |
| † | `feng-2013` | 14 | Feng & Fu (2013). Expansion of global drylands under a warming climate | fulltext | – | [doi](https://doi.org/10.5194/acp-13-10081-2013) |  |
| † | `fiedler-2004` | 02 | Fiedler (2004). Fix Your Timestep! | fulltext (gissad) | – | [url](https://gafferongames.com/post/fix_your_timestep/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 2; maskingranskad 6 dec (omg. 11): ja: variabelt steg beror på bildtakten och kan explodera; interpolation mellan två tillstånd |
| † | `fiedler-2014` | 02 | Fiedler (2014). Deterministic Lockstep | fulltext | – | [url](https://gafferongames.com/post/deterministic_lockstep/) | maskingranskad 6 dec (omg. 11): anm: citatet 'Exact down to the bit-level' stämmer; texten gäller nätverkad fysik, nämner inte strategispel |
| † | `field-1998` | 17 | Field m.fl. (1998). Primary Production of the Biosphere: Integrating Terrestrial and Oc… | fulltext | – | [doi](https://doi.org/10.1126/science.281.5374.237) |  |
| † | `fischer-2002` | 21 | Fischer m.fl. (2002). Basic limb kinematics of small therian mammals | post | – |  |  |
| ‡ | `fischer-2011` | 22 | Fischer & Zinner (2011). Communication and Cognition in Primate Group Movement | fulltext | inkommande | [doi](https://doi.org/10.1007/s10764-011-9542-7) | maskingranskad 6 dec (omg. 6): stämmer; källan '>1600 calls', boken 'some 1 600'; andrahand (Cheney & Seyfarth 1996) |
| ‡ | `fisher-1930` | 24 | Fisher (1930). The Genetical Theory of Natural Selection | fulltext | inkommande |  | maskingranskad 6 dec (omg. 8): s. 141–143 stämmer (half the ancestry, parental expenditure) |
| ‡ | `fisher-2018` | 10 | Fisher m.fl. (2018). Vegetation Demographics in Earth System Models: A Review of Progres… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1111/gcb.13910) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 10 |
| † | `fishkind-1993` | 11 | Fishkind (1993). SimLife | fulltext (gissad) | – | [url](https://www.atarimagazines.com/compute/issue155/93_SimLife.php) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 11 |
| ‡ | `floudas-2012` | 19 | Floudas m.fl. (2012). The Paleozoic Origin of Enzymatic Lignin Decomposition Reconstructe… | fulltext | inkommande | [doi](https://doi.org/10.1126/science.1221748) | maskingranskad 6 dec (omg. 3): stämmer |
| † | `foley-1996` | 10 | Foley m.fl. (1996). An integrated biosphere model of land surface processes, terrestria… | sammanfattning (gissad) | – | [doi](https://doi.org/10.1029/96gb02692) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 10 |
| † | `foley-2008` | 26 | Foley m.fl. (2008). Severe drought and calf survival in elephants | sammanfattning | – | [doi](https://doi.org/10.1098/rsbl.2008.0370) | maskingranskad 6 dec (omg. 10): r. 212–216: prövad mot sammanfattningen, stämmer; parken namnges inte (Tanzania); 'the study usually cited' obelagt |
| † | `ford-1992` | 13 | Ford & Pettengill (1992). Venus Topography and Kilometer-Scale Slopes | sammanfattning | – | [doi](https://doi.org/10.1029/92JE01085) |  |
| ‡ | `forrest-2016` | 08 | Forrest & Mitchell (2016). Adaptive Computation: The Multidisciplinary Legacy of John H. Holland | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1145/2964342) |  |
| † | `fournier-1982` | 13 | Fournier m.fl. (1982). Computer Rendering of Stochastic Models | sammanfattning | – | [doi](https://doi.org/10.1145/358523.358553) |  |
| † | `fowler-2013` | 16 | Fowler m.fl. (2013). The global nitrogen cycle in the twenty-first century | hamtverktyg | – | [doi](https://doi.org/10.1098/rstb.2013.0164) |  |
| ‡ | `frankham-1995` | 24 | Frankham (1995). Effective population size/adult population size ratios in wildlife:… | fulltext | inkommande | [doi](https://doi.org/10.1017/s0016672300034455) | maskingranskad 6 dec (omg. 8): rad 49–50: en tiondel gäller de fullständiga skattningarna (<1/3 av 192), medel över alla 0,34; variablerna stämmer |
| † | `fraser-1957` | 08 | Fraser (1957). Simulation of Genetic Systems by Automatic Digital Computers. I. In… | sammanfattning (gissad) | – | [doi](https://doi.org/10.1071/BI9570484) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 8 |
| ‡ | `fristoe-2015` | 20 | Fristoe m.fl. (2015). Metabolic heat production and thermal conductance are mass-independ… | fulltext | inkommande | [doi](https://doi.org/10.1073/pnas.1521662112) | maskingranskad 6 dec (omg. 4): anmärkning, rättad eller noterad |
| † | `gabriel-1962` | 14 | Gabriel & Neumann (1962). A Markov chain model for daily rainfall occurrence at Tel Aviv | sammanfattning | – | [doi](https://doi.org/10.1002/qj.49708837511) |  |
| ‡ | `galilei-1638` | 21 | Galilei (1914). Dialogues Concerning Two New Sciences | fulltext | inkommande |  | maskingranskad 6 dec (omg. 5): stämmer |
| † | `galin-2019` | 13 | Galin m.fl. (2019). A Review of Digital Terrain Modeling | fulltext | – | [doi](https://doi.org/10.1111/cgf.13657) |  |
| † | `gardner-1970` | 07 | Gardner (1970). Mathematical Games: The Fantastic Combinations of John Conway's New… | post (gissad) | – | [doi](https://doi.org/10.1038/scientificamerican1070-120) |  |
| † | `gardner-1971` | 07 | Gardner (1971). Mathematical Games | post (gissad) | – | [doi](https://doi.org/10.1038/scientificamerican0271-112) |  |
| ‡ | `garland-1983b` | 21 | Garland (1983). The relation between maximal running speed and body mass in terrest… | fulltext | inkommande | [doi](https://doi.org/10.1111/j.1469-7998.1983.tb02087.x) | maskingranskad 6 dec (omg. 5): anmärkning, rättad eller noterad |
| ‡ | `gascoigne-2009` | 24 | Gascoigne m.fl. (2009). Dangerously few liaisons: a review of mate-finding Allee effects | fulltext | inkommande | [doi](https://doi.org/10.1007/s10144-009-0146-4) | maskingranskad 6 dec (omg. 8): s. 355, citatet ordagrant |
| † | `gautrais-2007` | 23 | Gautrais m.fl. (2007). Allelomimetic synchronization in Merino sheep | post | – |  |  |
| † | `gear-1984` | 03 | Gear & Wells (1984). Multirate linear multistep methods | post (gissad) | – | [doi](https://doi.org/10.1007/BF01934907) |  |
| ‡ | `genovart-2010` | 24 | Genovart m.fl. (2010). The Young, the Weak and the Sick: Evidence of Natural Selection by … | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pone.0009774) | maskingranskad 6 dec (omg. 8): 122 och 506, medelhavstrut, tränade rovfåglar |
| † | `gersani-2001` | 18 | Gersani m.fl. (2001). Tragedy of the commons as a result of root competition | sammanfattning | – | [doi](https://doi.org/10.1046/j.0022-0477.2001.00609.x) |  |
| ‡ | `gilbert-1877` | 13 | Gilbert (1877). Report on the Geology of the Henry Mountains | fulltext | inkommande | [doi](https://doi.org/10.3133/70038096) | maskingranskad 6 dec: stämmer |
| † | `gillespie-1977` | 03 | Gillespie (1977). Exact stochastic simulation of coupled chemical reactions | sammanfattning (gissad) | – | [doi](https://doi.org/10.1021/j100540a008) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 3; maskingranskad 6 dec (omg. 13): anm: stämmer mot sammanfattningen; algoritmen först 1976 enligt gillespie-2001 not 1 |
| ‡ | `gillespie-2001` | 03 | Gillespie (2001). Approximate accelerated stochastic simulation of chemically reactin… | fulltext | inkommande | [doi](https://doi.org/10.1063/1.1378322) | maskingranskad 6 dec (omg. 13): anm: ekv. 12 stämmer; 'fixed step' och utan 'in some circumstances' går längre än källan |
| ‡ | `ginelli-2015` | 23 | Ginelli m.fl. (2015). Intermittent collective dynamics emerge from conflicting imperative… | post | inkommande | [doi](https://doi.org/10.1073/pnas.1503749112) |  |
| ‡ | `ginoux-2017` | 10 | Ginoux (2017). The Paradox of Vito Volterra's Predator-Prey Model | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1007/s40329-017-0200-6) | maskingranskad 6 dec: stämmer |
| ‡ | `giorgi-2015` | 03 | Giorgi & Gutowski (2015). Regional Dynamical Downscaling and the CORDEX Initiative | fulltext | inkommande | [doi](https://doi.org/10.1146/annurev-environ-102014-021217) | maskingranskad 6 dec (omg. 13): ja: s. 468, 470, 471 stämmer |
| † | `giorgi-2019` | 03 | Giorgi (2019). Thirty years of regional climate modeling: where are we and where a… | sammanfattning (gissad) | – | [doi](https://doi.org/10.1029/2018JD030094) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 3; maskingranskad 6 dec (omg. 13): anm: bara sammanfattning; bär årtalet (trettio år 2019), inte buffertzonen |
| ‡ | `glazier-2022` | 20 | Glazier (2022). Variable metabolic scaling breaks the law: from `Newtonian' to `Dar… | fulltext | inkommande | [doi](https://doi.org/10.1098/rspb.2022.1605) | maskingranskad 6 dec (omg. 4): stämmer |
| † | `goldberg-1991` | 04 | Goldberg (1991). What every computer scientist should know about floating-point arit… | fulltext (gissad) | – | [doi](https://doi.org/10.1145/103162.103163) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 4; maskingranskad 6 dec (omg. 14): ja: Oracles omtryck: (x+y)+z = 1 mot 0; enkel summa störd upp till nε; 'last binary digits' är läsning av gränsen |
| ‡ | `gompertz-1825` | 20 | Gompertz (1825). On the nature of the function expressive of the law of human mortal… | fulltext | inkommande | [doi](https://doi.org/10.1098/rstl.1825.0026) | maskingranskad 6 dec (omg. 4): stämmer |
| † | `good-2015` | 15 | Good m.fl. (2015). Hydrologic Connectivity Constrains Partitioning of Global Terrestri… | sammanfattning | – | [doi](https://doi.org/10.1126/science.aaa5931) |  |
| † | `gordon-1988` | 21 | Gordon & Illius (1988). Incisor Arcade Structure and Diet Selection in Ruminants | sammanfattning | – | [doi](https://doi.org/10.2307/2389455) |  |
| ‡ | `grand-1997` | 11 | Grand m.fl. (1997). Creatures: Artificial Life Autonomous Software Agents for Home Ente… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1145/267658.267663) |  |
| ‡ | `gravett-2017` | 23 | Gravett m.fl. (2017). Inactivity/sleep in two wild free-roaming African elephant matriarc… | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pone.0171903) | maskingranskad 6 dec (omg. 7): −0,14, P = 0,0611; 8,4 i kg riktigt; 35 d, 2 h, 46 h; 7 h 31 min, 95,7 min |
| † | `greenhill-1881` | 18 | Greenhill (1881). Determination of the greatest height consistent with stability that… | post | – |  |  |
| † | `grime-1975` | 19 | Grime & Hunt (1975). Relative growth-rate: its range and adaptive significance in a loca… | post | – |  |  |
| † | `grime-1977` | 19 | Grime (1977). Evidence for the Existence of Three Primary Strategies in Plants an… | sammanfattning | – | [doi](https://doi.org/10.1086/283244) |  |
| † | `grimm-1999` | 10 | Grimm (1999). Ten years of individual-based modelling in ecology: what have we le… | post (gissad) | – | [doi](https://doi.org/10.1016/s0304-3800(98)00188-4) |  |
| † | `grimm-2005book` | 10 | Grimm & Railsback (2005). Individual-Based Modeling and Ecology | post (gissad) | – | [doi](https://doi.org/10.1515/9781400850624) |  |
| † | `grimm-2010` | 10 | Grimm m.fl. (2010). The ODD Protocol: A Review and First Update | post (gissad) | – | [doi](https://doi.org/10.1016/j.ecolmodel.2010.08.019) |  |
| † | `grimm-2012` | 10 | Grimm & Railsback (2012). Pattern-Oriented Modelling: A `Multi-Scope' for Predictive Systems … | post (gissad) | – | [doi](https://doi.org/10.1098/rstb.2011.0180) |  |
| ‡ | `grimm-2020` | 10 | Grimm m.fl. (2020). The ODD Protocol for Describing Agent-Based and Other Simulation Mo… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.18564/jasss.4259) | maskingranskad 6 dec: stämmer |
| † | `grubb-1977` | 19 | Grubb (1977). The Maintenance of Species-Richness in Plant Communities: The Impor… | sammanfattning | – | [doi](https://doi.org/10.1111/j.1469-185x.1977.tb01347.x) |  |
| ‡ | `gunther-2016` | 03 | Günther & Sandu (2016). Multirate generalized additive Runge Kutta methods | fulltext | inkommande | [doi](https://doi.org/10.1007/s00211-015-0756-z) | maskingranskad 6 dec (omg. 13): ja: avsn. 2.1 bär flertaktsmeningen |
| † | `hadley-1735` | 14 | Hadley (1735). Concerning the cause of the general trade-winds | fulltext | – | [doi](https://doi.org/10.1098/rstl.1735.0014) |  |
| † | `hairston-1960` | 26 | Hairston m.fl. (1960). Community Structure, Population Control, and Competition | sammanfattning | – | [doi](https://doi.org/10.1086/282146) | maskingranskad 6 dec (omg. 10): r. 87–91: prövad mot sammanfattningen; citatet ordagrant, förnamnen rätt |
| ‡ | `haldane-1927` | 21 | Haldane (1927). On Being the Right Size | fulltext | inkommande |  | maskingranskad 6 dec (omg. 5): stämmer |
| † | `hamilton-1971` | 23 | Hamilton (1971). Geometry for the selfish herd | post | – |  |  |
| ‡ | `hamon-2025` | 12 | Hamon m.fl. (2025). Discovering sensorimotor agency in cellular automata using diversit… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1126/sciadv.adp0834) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 12 |
| † | `hanski-1999` | 02 | Hanski (1999). Metapopulation Ecology | post (gissad) | – | [doi](https://doi.org/10.1093/oso/9780198540663.001.0001) |  |
| ‡ | `harfoot-2014` | 10 | Harfoot m.fl. (2014). Emergent Global Patterns of Ecosystem Structure and Function from a… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1371/journal.pbio.1001841) | maskingranskad 6 dec: stämmer |
| † | `harper-1965` | 19 | Harper m.fl. (1965). The Behaviour of Seeds in Soil: I. The Heterogeneity of Soil surfac… | sammanfattning | – | [doi](https://doi.org/10.2307/2257975) |  |
| ‡ | `harpole-2011` | 19 | Harpole m.fl. (2011). Nutrient co-limitation of primary producer communities | fulltext | inkommande | [doi](https://doi.org/10.1111/j.1461-0248.2011.01651.x) | maskingranskad 6 dec (omg. 3): stämmer |
| † | `harris-2008` | 11 | Harris (2008). Interview: The Making of Dwarf Fortress | fulltext (gissad) | – | [url](https://www.gamedeveloper.com/design/interview-the-making-of-dwarf-fortress) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 11 |
| ‡ | `harris-2020` | 04 | Harris m.fl. (2020). Array programming with NumPy | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1038/s41586-020-2649-2) | maskingranskad 6 dec: anmärkning, rättad eller noterad; läsnivå höjd 6 dec (post → fulltext), källpass kap. 4; maskingranskad 6 dec (omg. 14): anm: s. 358 (NumPy sköter loopen) och 361 (performance of C) stämmer; 'interpreted' står på s. 359 |
| ‡ | `hasnesbeninson-2024` | 01 | Hasnes-Beninson (2024). A strategy to what end? ``The strategy of model building in populat… | fulltext | inkommande | [doi](https://doi.org/10.1007/s40656-024-00646-2) | maskingranskad 6 dec (omg. 12): anm: s. 4, 5, 6, 27 stämmer; s. 8 säger emot "cannot be ... all at once" (rad 36–38); "set aside" (rad 71) står inte; utkastet s. 27 odaterat |
| † | `hatch-1966` | 17 | Hatch & Slack (1966). Photosynthesis by sugar-cane leaves. A new carboxylation reaction a… | sammanfattning | – | [doi](https://doi.org/10.1042/bj1010103) |  |
| ‡ | `heath-1983` | 15 | Heath (1983). Basic Ground-Water Hydrology | fulltext | inkommande | [doi](https://doi.org/10.3133/wsp2220) | maskingranskad 6 dec: stämmer |
| † | `hecker-2008` | 11 | Hecker m.fl. (2008). Real-Time Motion Retargeting to Highly Varied User-Created Morpholo… | post (gissad) | – | [doi](https://doi.org/10.1145/1360612.1360626) |  |
| † | `hector-2012` | 20 | Hector & Nakagawa (2012). Quantitative analysis of compensatory and catch-up growth in divers… | sammanfattning | – | [doi](https://doi.org/10.1111/j.1365-2656.2011.01942.x) |  |
| † | `hedin-1995` | 16 | Hedin m.fl. (1995). Patterns of Nutrient Loss from Unpolluted, Old-Growth Temperate For… | sammanfattning | – | [doi](https://doi.org/10.2307/1941208) |  |
| † | `held-2006` | 14 | Held & Soden (2006). Robust Responses of the Hydrological Cycle to Global Warming | fulltext | – | [doi](https://doi.org/10.1175/JCLI3990.1) |  |
| † | `helfield-2001` | 16 | Helfield & Naiman (2001). Effects of Salmon-Derived Nitrogen on Riparian Forest Growth and Im… | sammanfattning | – | [doi](https://doi.org/10.1890/0012-9658(2001)082[2403:eosdno]2.0.co;2) |  |
| † | `hellriegel-1888` | 16 | Hellriegel & Wilfarth (1888). Untersuchungen über die Stickstoffnahrung der Gramineen und Legumin… | post | – | [doi](https://doi.org/10.5962/bhl.title.27102) |  |
| ‡ | `helm-2010` | 23 | Helm & Visser (2010). Heritable circadian period length in a wild bird population | fulltext | inkommande | [doi](https://doi.org/10.1098/rspb.2010.0871) | maskingranskad 6 dec (omg. 7): 23,83 h; h² 0,86 ± 0,24; 0,5 lux |
| † | `henery-2001` | 19 | Henery & Westoby (2001). Seed mass and seed nutrient content as predictors of seed output va… | sammanfattning | – | [doi](https://doi.org/10.1034/j.1600-0706.2001.920309.x) |  |
| † | `herbertread-2011` | 23 | Herbert-Read m.fl. (2011). Inferring the rules of interaction of shoaling fish | sammanfattning | – | [doi](https://doi.org/10.1073/pnas.1109355108) |  |
| † | `hetherington-2003` | 17 | Hetherington & Woodward (2003). The role of stomata in sensing and driving environmental change | sammanfattning | – | [doi](https://doi.org/10.1038/nature01843) |  |
| ‡ | `higham-2002` | 04 | Higham (2002). Accuracy and Stability of Numerical Algorithms | post (gissad) | inkommande | [doi](https://doi.org/10.1137/1.9780898718027) | maskingranskad 6 dec: anmärkning, rättad eller noterad |
| ‡ | `higham-2008` | 03 | Higham (2008). Modeling and Simulating Chemical Reactions | fulltext | inkommande | [doi](https://doi.org/10.1137/060666457) | maskingranskad 6 dec (omg. 13): ja: s. 354, 366 och 355-356 stämmer |
| † | `hilderbrand-1999` | 16 | Hilderbrand m.fl. (1999). Role of Brown Bears (emphUrsus arctos) in the Flow of Marine Nitrog… | sammanfattning | – | [doi](https://doi.org/10.1007/s004420050961) |  |
| ‡ | `hill-2008` | 04 | Hill & Marty (2008). Amdahl's Law in the Multicore Era | fulltext | inkommande | [doi](https://doi.org/10.1109/MC.2008.209) | maskingranskad 6 dec (omg. 14): ja: s. 34: modern version, applies broadly, gräns 1/(1−f); bär även Amdahls fall 1967 i andra hand |
| ‡ | `hillaire-2020` | 25 | Hillaire (2020). A scalable and production ready sky and atmosphere rendering technique | post | inkommande |  |  |
| † | `hirose-2005` | 17 | Hirose (2005). Development of the Monsi--Saeki Theory on Canopy Structure and Func… | hamtverktyg | – | [doi](https://doi.org/10.1093/aob/mci047) |  |
| † | `hjulstrom-1935` | 16 | Hjulström (1935). Studies of the Morphological Activity of Rivers as Illustrated by t… | fulltext | – |  |  |
| † | `hoeks-2020` | 10 | Hoeks m.fl. (2020). Mechanistic insights into the role of large carnivores for ecosyste… | sammanfattning (gissad) | – | [doi](https://doi.org/10.1111/ecog.05191) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 10 |
| ‡ | `holdo-2009` | 26 | Holdo m.fl. (2009). A Disease-Mediated Trophic Cascade in the Serengeti and its Implica… | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pbio.1000210) | maskingranskad 6 dec (omg. 10): r. 94–96: Author Summary, 'eradicated in the 1960s' |
| † | `holland-1962` | 08 | Holland (1962). Outline for a Logical Theory of Adaptive Systems | post (gissad) | – | [doi](https://doi.org/10.1145/321127.321128) |  |
| † | `holland-1975` | 08 | Holland (1975). Adaptation in Natural and Artificial Systems: An Introductory Analy… | post (gissad) | – |  |  |
| ‡ | `holland-2007` | 03 | Holland m.fl. (2007). Landscape as a Model: The Importance of Geometry | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pcbi.0030200) | maskingranskad 6 dec (omg. 13): ja: s. 1981, tabell 1 och fig. 4 stämmer; 'spread' är standardavvikelse |
| † | `holling-1959b` | 24 | Holling (1959). Some Characteristics of Simple Types of Predation and Parasitism | sammanfattning | – | [doi](https://doi.org/10.4039/ent91385-7) | maskingranskad 6 dec (omg. 8): mot sammanfattningen |
| † | `horton-1933` | 15 | Horton (1933). The R^ole of Infiltration in the Hydrologic Cycle | sammanfattning | – | [doi](https://doi.org/10.1029/TR014i001p00446) |  |
| † | `hou-2008` | 20 | Hou m.fl. (2008). Energy Uptake and Allocation During Ontogeny | fulltext | – | [doi](https://doi.org/10.1126/science.1162302) | maskingranskad 6 dec (omg. 4): stämmer |
| ‡ | `houlton-2018` | 16 | Houlton m.fl. (2018). Convergent Evidence for Widespread Rock Nitrogen Sources in Earth's… | fulltext | inkommande | [doi](https://doi.org/10.1126/science.aan4399) | maskingranskad 6 dec: stämmer |
| † | `howard-1983` | 13 | Howard & Kerby (1983). Channel Changes in Badlands | sammanfattning | – | [doi](https://doi.org/10.1130/0016-7606(1983)94<739:CCIB>2.0.CO;2) |  |
| † | `hsu-2006` | 24 | Hsu m.fl. (2006). Modulation of aggressive behaviour by fighting experience: mechanis… | sammanfattning | – | [doi](https://doi.org/10.1017/s146479310500686x) | maskingranskad 6 dec (omg. 8): mot sammanfattningen |
| † | `huang-1989` | 13 | Huang & Turcotte (1989). Fractal Mapping of Digitized Images: Application to the Topography … | sammanfattning | – | [doi](https://doi.org/10.1029/JB094iB06p07491) |  |
| ‡ | `huberman-1993` | 03 | Huberman & Glance (1993). Evolutionary games and computer simulations | fulltext | inkommande | [doi](https://doi.org/10.1073/pnas.90.16.7716) | maskingranskad 6 dec (omg. 13): anm: 99 x 99, hundra generationer, förnamn stämmer (förtryck); 'in nature' ska vara 'natural social systems'; 'well-known' är kapitlets ord |
| ‡ | `hudson-2013` | 20 | Hudson m.fl. (2013). The relationship between body mass and field metabolic rate among i… | fulltext | inkommande | [doi](https://doi.org/10.1111/1365-2656.12086) | maskingranskad 6 dec (omg. 4): stämmer |
| ‡ | `hughes-2024` | 12 | Hughes m.fl. (2024). Position: Open-Endedness Is Essential for Artificial Superhuman Int… | fulltext (gissad) | inkommande |  |  |
| ‡ | `hunicke-2004` | 02 | Hunicke m.fl. (2004). MDA: A Formal Approach to Game Design and Game Research | fulltext | inkommande | [url](https://aaai.org/papers/ws04-04-001-mda-a-formal-approach-to-game-design-and-game-research/) | maskingranskad 6 dec (omg. 11): anm: citat stämmer; källan 'can imagine ways', två vägar varav kapitlet nämner en |
| ‡ | `huston-1992` | 10 | Huston (1992). Individual-Based Forest Succession Models and the Theory of Plant C… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1007/978-1-4757-0869-1_18) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 10 |
| ‡ | `huxley-1932` | 21 | Huxley (1932). Problems of Relative Growth | fulltext | inkommande |  | maskingranskad 6 dec (omg. 5): anmärkning, rättad eller noterad |
| ‡ | `iooss-2015` | 06 | Iooss & Lemaître (2015). A review on global sensitivity analysis methods | fulltext | inkommande | [doi](https://doi.org/10.1007/978-1-4899-7547-8_5) | maskingranskad 6 dec (omg. 16): ja: läst i förtrycket arXiv 1404.2405v1, s. 1 |
| † | `iwasa-1985` | 18 | Iwasa m.fl. (1985). Tree height and crown shape, as results of competitive games | post | – |  |  |
| ‡ | `jackson-1996` | 18 | Jackson m.fl. (1996). A global analysis of root distributions for terrestrial biomes | fulltext | inkommande | [doi](https://doi.org/10.1007/BF00333714) | maskingranskad 6 dec (omg. 2): stämmer |
| † | `jakobsson-2000` | 19 | Jakobsson & Eriksson (2000). A comparative study of seed number, seed size, seedling size and re… | sammanfattning | – | [doi](https://doi.org/10.1034/j.1600-0706.2000.880304.x) |  |
| † | `jasechko-2013` | 15 | Jasechko m.fl. (2013). Terrestrial Water Fluxes Dominated by Transpiration | sammanfattning | – | [doi](https://doi.org/10.1038/nature11983) |  |
| † | `jasechko-2016` | 15 | Jasechko m.fl. (2016). Substantial Proportion of Global Streamflow Less than Three Months Old | fulltext | – | [doi](https://doi.org/10.1038/ngeo2636) |  |
| † | `jenkins-1998` | 11 | Jenkins (1998). From Creatures to Androids | fulltext | – | [url](https://www.gamedeveloper.com/design/from-creatures-to-androids) |  |
| † | `jenson-1988` | 15 | Jenson & Domingue (1988). Extracting Topographic Structure from Digital Elevation Data for Ge… | fulltext | – |  |  |
| † | `jonsson-1997` | 24 | Jönsson (1997). Capital and Income Breeding as Alternative Tactics of Resource Use … | sammanfattning | – | [doi](https://doi.org/10.2307/3545800) | maskingranskad 6 dec (omg. 8): mot sammanfattningen |
| † | `judson-1994` | 10 | Judson (1994). The rise of the individual-based model in ecology | post (gissad) | – | [doi](https://doi.org/10.1016/0169-5347(94)90225-9) |  |
| ‡ | `kahl-2017` | 19 | Kahl m.fl. (2017). Wood decay rates of 13 temperate tree species in relation to wood p… | fulltext | inkommande | [doi](https://doi.org/10.1016/j.foreco.2017.02.012) | maskingranskad 6 dec (omg. 3): stämmer |
| ‡ | `kallenbach-2016` | 26 | Kallenbach m.fl. (2016). Direct evidence for microbial-derived soil organic matter formation… | fulltext | inkommande | [doi](https://doi.org/10.1038/ncomms13630) | maskingranskad 6 dec (omg. 10): r. 28–31: s. 2, 18 månader och citatet stämmer; 'sugars' är två av fyra substrat (även syringol och växtlöst DOC) |
| † | `kareiva-1983` | 22 | Kareiva & Shigesada (1983). Analyzing insect movement as a correlated random walk | post | – | [doi](https://doi.org/10.1007/BF00379695) |  |
| ‡ | `katz-2011` | 23 | Katz m.fl. (2011). Inferring the structure and dynamics of interactions in schooling fish | fulltext | inkommande | [doi](https://doi.org/10.1073/pnas.1107583108) | maskingranskad 6 dec (omg. 7): citatet ordagrant; två- och trefiskstim |
| † | `kelly-1994` | 11 | Kelly (1994). Out of Control: The New Biology of Machines, Social Systems, and th… | fulltext | – | [url](https://kk.org/mt-files/outofcontrol/ch13-b.html) |  |
| † | `king-1990` | 18 | King (1990). The Adaptive Significance of Tree Height | sammanfattning | – | [doi](https://doi.org/10.1086/285075) |  |
| ‡ | `king-2012` | 23 | King m.fl. (2012). Selfish-herd behaviour of sheep under threat | fulltext | inkommande | [doi](https://doi.org/10.1016/j.cub.2012.05.008) | maskingranskad 6 dec (omg. 7): s. R561, n = 46 |
| † | `kingsolver-2001` | 19 | Kingsolver m.fl. (2001). The Strength of Phenotypic Selection in Natural Populations | sammanfattning | – | [doi](https://doi.org/10.1086/319193) |  |
| ‡ | `kingsolver-2012` | 19 | Kingsolver m.fl. (2012). Synthetic analyses of phenotypic selection in natural populations: … | fulltext | inkommande | [doi](https://doi.org/10.1007/s10682-012-9563-5) | maskingranskad 6 dec (omg. 3): anmärkning, rättad eller noterad |
| † | `kirkwood-1977` | 20 | Kirkwood (1977). Evolution of ageing | sammanfattning | – | [doi](https://doi.org/10.1038/270301a0) |  |
| ‡ | `kleiber-1932` | 06 | Kleiber (1932). Body size and metabolism | fulltext (gissad) | inkommande | [doi](https://doi.org/10.3733/hilg.v06n11p315) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 6; maskingranskad 6 dec (omg. 16): ja: januari 1932; 0,74/0,73, '¾ power'; ringduva 0,15 kg till stut 679 kg |
| ‡ | `kleiber-1947` | 20 | Kleiber (1947). Body Size and Metabolic Rate | fulltext | inkommande | [doi](https://doi.org/10.1152/physrev.1947.27.4.511) | maskingranskad 6 dec (omg. 4): stämmer |
| † | `klein-1968` | 24 | Klein (1968). The Introduction, Increase, and Crash of Reindeer on St. Matthew Is… | sammanfattning | – | [doi](https://doi.org/10.2307/3798981) | maskingranskad 6 dec (omg. 8): mot sammanfattningen: rad 376–377 'eliminated from the winter diet' — källan 'completely eliminated as a significant component'; övrigt stämmer (38 %/43 %) |
| ‡ | `klein-1987` | 24 | Klein (1987). Vegetation Recovery Patterns following Overgrazing by Reindeer on S… | fulltext | inkommande | [doi](https://doi.org/10.2307/3898732) | maskingranskad 6 dec (omg. 8): s. 336: infertil hane; lavarna 'only 10%' (slutsatsen s. 338 'less than 10%') |
| † | `knuth-1974` | 04 | Knuth (1974). Structured programming with textttgo to statements | post (gissad) | – | [doi](https://doi.org/10.1145/356635.356640) |  |
| † | `koch-2004` | 18 | Koch m.fl. (2004). The limits to tree height | sammanfattning | – | [doi](https://doi.org/10.1038/nature02417) |  |
| † | `kopp-2011` | 14 | Kopp & Lean (2011). A new, lower value of total solar irradiance: Evidence and climate … | sammanfattning | – | [doi](https://doi.org/10.1029/2010GL045777) |  |
| † | `koppen-1936` | 14 | Köppen (1936). Das geographische System der Klimate | post | – |  |  |
| † | `koschmieder-1924` | 25 | Koschmieder (1924). Theorie der horizontalen Sichtweite | post | – |  |  |
| † | `koster-2017` | 02 | Koster (2017). Ultima Online's influence | fulltext | – | [url](https://www.raphkoster.com/2017/09/28/ultima-onlines-influence/) | maskingranskad 6 dec (omg. 11): ja: failed closed economy, more typical faucet-drain; 'designers' belagt |
| † | `kottek-2006` | 14 | Kottek m.fl. (2006). World Map of the Köppen-Geiger climate classification updated | fulltext | – | [doi](https://doi.org/10.1127/0941-2948/2006/0130) |  |
| ‡ | `krebs-2001` | 24 | Krebs m.fl. (2001). What drives the 10-year cycle of snowshoe hares? | fulltext | inkommande | [doi](https://doi.org/10.1641/0006-3568(2001)051[0025:wdtyco]2.0.co;2) | maskingranskad 6 dec (omg. 8): s. 29 (95 %), s. 30 (citatet ordagrant) |
| ‡ | `kumar-2025` | 12 | Kumar m.fl. (2025). Automating the Search for Artificial Life With Foundation Models | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/artl.a.8) | maskingranskad 6 dec: stämmer |
| † | `kushner-2008` | 11 | Kushner (2008). Engineering Spore | fulltext (gissad) | – | [url](https://spectrum.ieee.org/engineering-spore) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 11 |
| † | `lague-2014` | 13 | Lague (2014). The Stream Power River Incision Model: Evidence, Theory and Beyond | fulltext | – | [doi](https://doi.org/10.1002/esp.3462) |  |
| † | `lam-2015` | 04 | Lam m.fl. (2015). Numba: a LLVM-based Python JIT compiler | sammanfattning (gissad) | – | [doi](https://doi.org/10.1145/2833157.2833162) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 4; maskingranskad 6 dec (omg. 14): anm: bara sammanfattning: subset of the language into efficient machine code; 'softens the problem' står inte — flytta hänvisningen |
| ‡ | `lande-1983` | 19 | Lande & Arnold (1983). The Measurement of Selection on Correlated Characters | fulltext | inkommande | [doi](https://doi.org/10.1111/j.1558-5646.1983.tb00236.x) | maskingranskad 6 dec (omg. 3): stämmer |
| † | `langton-1984` | 07 | Langton (1984). Self-Reproduction in Cellular Automata | fulltext (gissad) | – | [doi](https://doi.org/10.1016/0167-2789(84)90256-2) |  |
| † | `langton-1986` | 07 | Langton (1986). Studying Artificial Life with Cellular Automata | fulltext (gissad) | – | [doi](https://doi.org/10.1016/0167-2789(86)90237-X) |  |
| † | `langton-1989` | 07 | Langton (1989). Artificial Life: Proceedings of an Interdisciplinary Workshop on th… | post (gissad) | – |  |  |
| ‡ | `langton-1990` | 07 | Langton (1990). Computation at the Edge of Chaos: Phase Transitions and Emergent Co… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1016/0167-2789(90)90064-V) | maskingranskad 6 dec: stämmer |
| † | `larman-2003` | 27 | Larman & Basili (2003). Iterative and incremental development: a brief history | post (gissad) | – | [doi](https://doi.org/10.1109/MC.2003.1204375) |  |
| ‡ | `laundre-2010` | 22 | Laundre m.fl. (2010). The Landscape of Fear: Ecological Implications of Being Afraid | fulltext | inkommande | [doi](https://doi.org/10.2174/1874213001003030001) | maskingranskad 6 dec (omg. 6): r. 140: källan 'female elk', inte 'deer'; 'of their time' står inte; 73 %/6 % mule deer stämmer; s. 2 och 5 rätt |
| † | `law-2015` | 05 | Law (2015). Simulation Modeling and Analysis | post (gissad) | – |  |  |
| † | `lebauer-2008` | 16 | LeBauer & Treseder (2008). Nitrogen Limitation of Net Primary Productivity in Terrestrial Ecos… | fulltext | – | [doi](https://doi.org/10.1890/06-2057.1) |  |
| † | `lee-1991` | 20 | Lee m.fl. (1991). Growth, weaning and maternal investment from a comparative perspective | sammanfattning | – | [doi](https://doi.org/10.1111/j.1469-7998.1991.tb03804.x) |  |
| † | `lee-2015` | 05 | Lee m.fl. (2015). The complexities of agent-based modeling output analysis | fulltext | – | [doi](https://doi.org/10.18564/jasss.2897) | maskingranskad 6 dec (omg. 15): anm: st. 1.3, 2.13, bilaga B stämmer; formeln har s²/δ, bär inte kvadratlagen; 'of little use' och 'its uncertainty' står inte |
| † | `lee-2021` | 23 | Lee m.fl. (2021). The neural circuitry of social homeostasis: Consequences of acute v… | fulltext | – | [doi](https://doi.org/10.1016/j.cell.2021.02.028) | maskingranskad 6 dec (omg. 7): akut mot kronisk; börvärdet som hypotes |
| ‡ | `lehdonvirta-2008` | 02 | Lehdonvirta (2008). Real-Money Trade of Virtual Assets: New Strategies for Virtual Worl… | fulltext | inkommande | [url](https://ora.ox.ac.uk/objects/uuid:84d66abc-c96d-4e7b-9660-e42a0f5419d9) | maskingranskad 6 dec (omg. 11): ja: förtryck s. 5: komplex realistisk ekonomi, kriser, faucet-drain; ordet 'closed' står inte här |
| ‡ | `lehman-2008` | 12 | Lehman & Stanley (2008). Exploiting Open-Endedness to Solve Problems Through the Search for … | fulltext (gissad) | inkommande |  |  |
| ‡ | `lehman-2011` | 12 | Lehman & Stanley (2011). Abandoning Objectives: Evolution Through the Search for Novelty Alone | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/evco_a_00025) |  |
| † | `lehmann-2015` | 16 | Lehmann & Kleber (2015). The contentious nature of soil organic matter | fulltext | – | [doi](https://doi.org/10.1038/nature16069) |  |
| † | `lehtonen-2012` | 24 | Lehtonen m.fl. (2012). The many costs of sex | sammanfattning | – | [doi](https://doi.org/10.1016/j.tree.2011.09.016) | maskingranskad 6 dec (omg. 8): mot sammanfattningen; kostnadens källa är där en öppen fråga |
| † | `lenski-2003` | 08 | Lenski m.fl. (2003). The Evolutionary Origin of Complex Features | fulltext (gissad) | – | [doi](https://doi.org/10.1038/nature01568) |  |
| ‡ | `leopold-1953` | 15 | Leopold & Maddock (1953). The Hydraulic Geometry of Stream Channels and Some Physiographic Im… | fulltext | inkommande | [doi](https://doi.org/10.3133/pp252) | maskingranskad 6 dec: anmärkning, rättad eller noterad |
| ‡ | `lepetit-2023` | 16 | Lepetit & Brouquisse (2023). Control of the rhizobium–legume symbiosis by the plant nitrogen dem… | fulltext | inkommande | [doi](https://doi.org/10.3389/fpls.2023.1114840) | maskingranskad 6 dec: stämmer |
| ‡ | `leutbecher-2008` | 01 | Leutbecher & Palmer (2008). Ensemble forecasting | fulltext | inkommande | [doi](https://doi.org/10.1016/j.jcp.2007.02.014) | maskingranskad 6 dec (omg. 12): anm: prövad mot ECMWF Tech. Memo 514 (feb 2007, förtrycket): 50 störda + 1 ostörd, två gånger dagligen; centrets namn omskrivet i kapitlet |
| † | `leveque-2007` | 03 | LeVeque (2007). Finite Difference Methods for Ordinary and Partial Differential Equ… | post (gissad) | – | [doi](https://doi.org/10.1137/1.9780898717839) | maskingranskad 6 dec (omg. 13): anm: bara innehållsförteckning; rubriker finns, ordalydelsen ej prövad |
| † | `levin-1992` | 03 | Levin (1992). The problem of pattern and scale in ecology: the Robert H. MacArthu… | sammanfattning (gissad) | – | [doi](https://doi.org/10.2307/1941447) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 3; maskingranskad 6 dec (omg. 13): ja: stämmer mot sammanfattningen (ordagrant); fulltext saknas |
| † | `levins-1966` | 01 | Levins (1966). The strategy of model building in population biology | post (gissad) | – | [url](https://www.jstor.org/stable/27836590) |  |
| † | `levins-1969` | 24 | Levins (1969). Some Demographic and Genetic Consequences of Environmental Heteroge… | sammanfattning | – | [doi](https://doi.org/10.1093/besa/15.3.237) | maskingranskad 6 dec (omg. 8): mot sammanfattningen: metapopulation/fläcknätverk går inte att finna (deklarerat i noten) |
| ‡ | `levy-1992b` | 08 | Levy (1992). Artificial Life | fulltext | inkommande | [url](https://wholeearth.info/p/whole-earth-review-fall-1992) |  |
| † | `likens-1970` | 16 | Likens m.fl. (1970). Effects of Forest Cutting and Herbicide Treatment on Nutrient Budge… | sammanfattning | – | [doi](https://doi.org/10.2307/1942440) |  |
| ‡ | `lima-1990` | 22 | Lima & Dill (1990). Behavioral decisions made under the risk of predation: a review and… | fulltext | inkommande | [doi](https://doi.org/10.1139/z90-092) | maskingranskad 6 dec (omg. 6): s. 625–627 stämmer (OCR) |
| † | `linder-2018` | 18 | Linder m.fl. (2018). Global grass (Poaceae) success underpinned by traits facilitating c… | sammanfattning | – | [doi](https://doi.org/10.1111/brv.12388) |  |
| † | `lindstedt-1981` | 20 | Lindstedt & Calder (1981). Body Size, Physiological Time, and Longevity of Homeothermic Animals | sammanfattning | – | [doi](https://doi.org/10.1086/412080) |  |
| † | `llopis-2010` | 04 | Llopis (2010). Managing Data Relationships | fulltext | – | [url](https://gamesfromwithin.com/managing-data-relationships/) | maskingranskad 6 dec (omg. 14): ja: index + räknare som höjs vid återbruk; handtaget har även typfält och fler skäl |
| † | `lorenz-1963` | 01 | Lorenz (1963). Deterministic nonperiodic flow | sammanfattning (gissad) | – | [doi](https://doi.org/10.1175/1520-0469(1963)020<0130:DNF>2.0.CO;2) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 1; maskingranskad 6 dec (omg. 12): ja: bara sammanfattning; "considerably different states", "cellular convection" |
| ‡ | `losasso-2004` | 25 | Losasso & Hoppe (2004). Geometry clipmaps: terrain rendering using nested regular grids | fulltext | inkommande | [doi](https://doi.org/10.1145/1015706.1015799) | maskingranskad 6 dec (omg. 9): stämmer |
| † | `lotka-1920` | 10 | Lotka (1920). Analytical Note on Certain Rhythmic Relations in Organic Systems | post (gissad) | – | [doi](https://doi.org/10.1073/pnas.6.7.410) |  |
| † | `lotka-1920b` | 10 | Lotka (1920). Undamped Oscillations Derived from the Law of Mass Action | post | – | [doi](https://doi.org/10.1021/ja01453a010) |  |
| † | `lovelock-1972` | 10 | Lovelock (1972). Gaia as Seen through the Atmosphere | post (gissad) | – | [doi](https://doi.org/10.1016/0004-6981(72)90076-5) |  |
| † | `lovelock-1974` | 10 | Lovelock & Margulis (1974). Atmospheric Homeostasis by and for the Biosphere: The Gaia Hypothesis | post (gissad) | – | [doi](https://doi.org/10.3402/tellusa.v26i1-2.9731) |  |
| † | `ludgate-2011` | 02 | Ludgate (2011). The F-Words Of MMOs: Faucets | fulltext | – | [url](https://www.gamedeveloper.com/design/the-f-words-of-mmos-faucets) | maskingranskad 6 dec (omg. 11): anm: faucets/drains, monster och uppdrag (Stites ord), karet stämmer; 'fees and wear' och 'neither empties' finns inte i källan |
| ‡ | `ludwiczak-2021` | 20 | Ludwiczak m.fl. (2021). Reproductive Performance of Hycole Rabbit Does, Growth of Kits and … | fulltext | inkommande | [doi](https://doi.org/10.3390/ani11092608) | maskingranskad 6 dec (omg. 4): anmärkning, rättad eller noterad |
| † | `lynch-1986` | 24 | Lynch & Hill (1986). Phenotypic evolution by neutral mutation | sammanfattning | – | [doi](https://doi.org/10.1111/j.1558-5646.1986.tb00561.x) | maskingranskad 6 dec (omg. 8): mot sammanfattningen; 'lies between' fastare än 'unlikely to be much less than 2NVm or more than 4NVm' |
| † | `malungo-2021` | 23 | Malungo m.fl. (2021). Sleep in two free-roaming blue wildebeest (Connochaetes taurinus), … | fulltext | – | [doi](https://doi.org/10.1016/j.ibneur.2021.02.005) | maskingranskad 6 dec (omg. 7): 34 = NREM-episoder (REM 9,7 till); två hanar i hägn |
| † | `mandelbrot-1967` | 13 | Mandelbrot (1967). How Long Is the Coast of Britain? Statistical Self-Similarity and F… | sammanfattning | – | [doi](https://doi.org/10.1126/science.156.3775.636) |  |
| ‡ | `manske-1999` | 18 | Manske (1999). General Description of Grass Growth Development | fulltext | inkommande | [url](https://ndsu.edu/agriculture/sites/default/files/2022-10/General_Description_of_Grass_Growth_Development.pdf) | maskingranskad 6 dec (omg. 2): stämmer |
| † | `mariotti-2008` | 16 | Mariotti m.fl. (2008). Converting Nitrogen into Protein---Beyond 6.25 and Jones' Factors | sammanfattning | – | [doi](https://doi.org/10.1080/10408390701279749) |  |
| † | `martin-2007` | 04 | Martin (2007). Entity Systems are the future of MMOG development -- Part 1 | fulltext (gissad) | – | [url](https://t-machine.org/index.php/2007/09/03/entity-systems-are-the-future-of-mmog-development-part-1/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 4; maskingranskad 6 dec (omg. 14): ja: del 1: entity/component systems i spelutveckling, Dungeon Siege; talar om spel, inte ordagrant engines |
| ‡ | `matsumoto-1998` | 05 | Matsumoto & Nishimura (1998). Mersenne twister: a 623-dimensionally equidistributed uniform pseud… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1145/272991.272995) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 5; maskingranskad 6 dec (omg. 15): ja: svagt: period och frö tekniskt; förtryck |
| † | `matthew-1995` | 18 | Matthew m.fl. (1995). A Modified Self-thinning Equation to Describe Size/Density Relation… | sammanfattning | – | [doi](https://doi.org/10.1006/anbo.1995.1135) |  |
| † | `mattson-1980` | 16 | Mattson (1980). Herbivory in Relation to Plant Nitrogen Content | sammanfattning | – | [doi](https://doi.org/10.1146/annurev.es.11.110180.001003) |  |
| ‡ | `maxis-1992` | 11 | Maxis (1992). SimLife Overview | fulltext (gissad) | inkommande | [url](https://tcm.computerhistory.org/CHMfiles/Sim%20Art%20-%20SimLife%20Computer%20Games%201992.pdf) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 11 |
| † | `maxis-2008` | 11 | Maxis (2008). Spore | fulltext (gissad) | – | [url](https://store.steampowered.com/app/17390/SPORE/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 11 |
| † | `maynardsmith-1973` | 24 | Maynard Smith & Price (1973). The Logic of Animal Conflict | post | – | [doi](https://doi.org/10.1038/246015a0) |  |
| † | `maynardsmith-1974` | 24 | Maynard Smith (1974). The theory of games and the evolution of animal conflicts | post | – | [doi](https://doi.org/10.1016/0022-5193(74)90110-6) |  |
| † | `mccree-1970` | 17 | McCree (1970). An equation for the respiration of white clover plants grown under … | post | – |  |  |
| † | `mcdonnell-2009` | 15 | McDonnell (2009). Classics in Physical Geography Revisited: Hewlett, J. D. and Hibber… | fulltext | – | [doi](https://doi.org/10.1177/0309133309338118) |  |
| ‡ | `mcdowell-2008` | 19 | McDowell m.fl. (2008). Mechanisms of plant survival and mortality during drought: why do s… | fulltext | inkommande | [doi](https://doi.org/10.1111/j.1469-8137.2008.02436.x) | maskingranskad 6 dec (omg. 3): stämmer |
| † | `mcfarland-1975` | 22 | McFarland & Sibly (1975). The behavioural final common path | sammanfattning | – | [doi](https://doi.org/10.1098/rstb.1975.0009) |  |
| † | `mcgill-2006` | 04 | McGill m.fl. (2006). Rebuilding community ecology from functional traits | sammanfattning (gissad) | – | [doi](https://doi.org/10.1016/j.tree.2006.02.002) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 4; maskingranskad 6 dec (omg. 14): ja: bara sammanfattning (PubMed): funktionella egenskaper i stället för parvisa artinteraktioner; samhällsekologi i allmänhet, inte särskilt växter |
| † | `mckinnon-2013` | 14 | McKinnon m.fl. (2013). The Spatial Structure of the Annual Cycle in Surface Temperature: A… | sammanfattning | – | [doi](https://doi.org/10.1175/JCLI-D-13-00021.1) |  |
| † | `meentemeyer-1978` | 16 | Meentemeyer (1978). Macroclimate and Lignin Control of Litter Decomposition Rates | sammanfattning | – | [doi](https://doi.org/10.2307/1936576) |  |
| ‡ | `melder-2013` | 02 | Melder (2013). A Rubber-Banding System for Gameplay and Race Management | fulltext | inkommande | [doi](https://doi.org/10.1201/b16725-48) | maskingranskad 6 dec (omg. 11): ja: s. 507 stämmer |
| ‡ | `merkle-2014` | 22 | Merkle m.fl. (2014). A memory-based foraging tactic reveals an adaptive mechanism for re… | fulltext | inkommande | [doi](https://doi.org/10.1111/ele.12294) | maskingranskad 6 dec (omg. 6): s. 924 stämmer |
| ‡ | `meyer-1992` | 05 | Meyer (1992). Applying ``design by contract'' | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1109/2.161279) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 5; maskingranskad 6 dec (omg. 15): ja: förnamn, metod, historikrutan stämmer |
| ‡ | `miller-2005` | 24 | Miller m.fl. (2005). St. Matthew Island reindeer crash revisited: Their demise was not n… | fulltext | inkommande | [doi](https://doi.org/10.7557/2.25.4.1783) | maskingranskad 6 dec (omg. 8): s. 185 stämmer |
| † | `mink-1981` | 22 | Mink m.fl. (1981). Ratio of central nervous system to body metabolism in vertebrates: … | sammanfattning | – | [doi](https://doi.org/10.1152/ajpregu.1981.241.3.R203) |  |
| ‡ | `mitchell-1993` | 07 | Mitchell m.fl. (1993). Revisiting the Edge of Chaos: Evolving Cellular Automata to Perform… | fulltext (gissad) | inkommande |  |  |
| ‡ | `mitchell-1999` | 08 | Mitchell & Taylor (1999). Evolutionary Computation: An Overview | fulltext | inkommande | [doi](https://doi.org/10.1146/annurev.ecolsys.30.1.593) |  |
| † | `mokany-2006` | 18 | Mokany m.fl. (2006). Critical analysis of root:shoot ratios in terrestrial biomes | sammanfattning | – | [doi](https://doi.org/10.1111/j.1365-2486.2005.001043.x) |  |
| † | `moles-2004` | 19 | Moles & Westoby (2004). Seedling survival and seed size: a synthesis of the literature | sammanfattning | – | [doi](https://doi.org/10.1111/j.0022-0477.2004.00884.x) |  |
| † | `moles-2005` | 19 | Moles m.fl. (2005). A Brief History of Seed Size | sammanfattning | – | [doi](https://doi.org/10.1126/science.1104863) |  |
| ‡ | `monniaux-2008` | 05 | Monniaux (2008). The pitfalls of verifying floating-point computations | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1145/1353445.1353446) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 5; maskingranskad 6 dec (omg. 15): ja: s. 1, 12, 14 (arXiv v5) |
| † | `monteith-1965` | 14 | Monteith (1965). Evaporation and environment | post | – |  |  |
| † | `monteith-1977` | 17 | Monteith (1977). Climate and the efficiency of crop production in Britain | post | – |  |  |
| † | `montgomery-2007` | 16 | Montgomery (2007). Soil erosion and agricultural sustainability | hamtverktyg | – | [doi](https://doi.org/10.1073/pnas.0611508104) |  |
| † | `moorcroft-2001` | 10 | Moorcroft m.fl. (2001). A Method for Scaling Vegetation Dynamics: The Ecosystem Demography … | post (gissad) | – | [doi](https://doi.org/10.1890/0012-9615(2001)071[0557:amfsvd]2.0.co;2) |  |
| ‡ | `mooshammer-2014` | 16 | Mooshammer m.fl. (2014). Adjustment of microbial nitrogen use efficiency to carbon:nitrogen … | fulltext | inkommande | [doi](https://doi.org/10.1038/ncomms4694) | maskingranskad 6 dec: anmärkning, rättad eller noterad |
| † | `moran-2015` | 22 | Moran m.fl. (2015). The energetic cost of vision and the evolution of eyeless Mexican c… | fulltext | – | [doi](https://doi.org/10.1126/sciadv.1500363) | maskingranskad 6 dec (omg. 6): stämmer; 15 %/5 % står i abstract/fig. 4G, inte tabell 1 |
| † | `mordvintsev-2020` | 12 | Mordvintsev m.fl. (2020). Growing Neural Cellular Automata | fulltext (gissad) | – | [doi](https://doi.org/10.23915/distill.00023) |  |
| ‡ | `mousseau-1987` | 24 | Mousseau & Roff (1987). Natural selection and the heritability of fitness components | fulltext | inkommande | [doi](https://doi.org/10.1038/hdy.1987.113) | maskingranskad 6 dec (omg. 8): tabell 2: 1120; 0,262/0,302/0,461; wild, outbred |
| † | `mukherjee-2013` | 24 | Mukherjee & Heithaus (2013). Dangerous prey and daring predators: a review | sammanfattning | – | [doi](https://doi.org/10.1111/brv.12014) | maskingranskad 6 dec (omg. 8): mot sammanfattningen; 'it appears' struket |
| † | `mullerlandau-2006` | 18 | Muller-Landau m.fl. (2006). Testing metabolic ecology theory for allometric scaling of tree siz… | sammanfattning | – | [doi](https://doi.org/10.1111/j.1461-0248.2006.00904.x) |  |
| † | `mullerlandau-2010` | 19 | Muller-Landau (2010). The tolerance--fecundity trade-off and the maintenance of diversity… | sammanfattning | – | [doi](https://doi.org/10.1073/pnas.0911637107) |  |
| † | `musgrave-1989` | 13 | Musgrave m.fl. (1989). The Synthesis and Rendering of Eroded Fractal Terrains | sammanfattning | – | [doi](https://doi.org/10.1145/74334.74337) |  |
| † | `nelsen-2016` | 19 | Nelsen m.fl. (2016). Delayed fungal evolution did not cause the Paleozoic peak in coal p… | sammanfattning | – | [doi](https://doi.org/10.1073/pnas.1517943113) |  |
| † | `niklas-2004` | 18 | Niklas & Spatz (2004). Growth and hydraulic (not mechanical) constraints govern the scalin… | sammanfattning | – | [doi](https://doi.org/10.1073/pnas.0405857101) |  |
| † | `niklas-2010` | 18 | Niklas & Spatz (2010). Worldwide correlations of mechanical properties and green wood density | sammanfattning | – | [doi](https://doi.org/10.3732/ajb.1000150) |  |
| † | `nilson-1971` | 25 | Nilson (1971). A theoretical analysis of the frequency of gaps in plant stands | post | – |  |  |
| ‡ | `nishita-1993` | 25 | Nishita m.fl. (1993). Display of the earth taking into account atmospheric scattering | fulltext | inkommande | [doi](https://doi.org/10.1145/166117.166140) | maskingranskad 6 dec (omg. 9): läst som bild; s. 176 och 177 stämmer |
| † | `noaa-2023` | 14 | Oceanic & Administration (2023). Global Atmospheric Circulations | post (gissad) | – | [url](https://www.noaa.gov/jetstream/global/global-atmospheric-circulations) |  |
| † | `noaa-nd` | 13 | Oceanic & Administration (u.å.). What is the geoid? | fulltext | – | [url](https://oceanservice.noaa.gov/facts/geoid.html) |  |
| † | `nobelprize-1961` | 17 | Outreach (u.å.). The Nobel Prize in Chemistry 1961 | fulltext | – | [url](https://www.nobelprize.org/prizes/chemistry/1961/summary/) |  |
| † | `north-1981` | 13 | North m.fl. (1981). Energy Balance Climate Models | fulltext | – | [doi](https://doi.org/10.1029/RG019i001p00091) |  |
| † | `nowak-1992` | 03 | Nowak & May (1992). Evolutionary games and spatial chaos | post | – | [doi](https://doi.org/10.1038/359826a0) | maskingranskad 6 dec (omg. 13): anm: prövad i andra hand genom huberman-1993; stämmer där |
| † | `nussey-2013` | 20 | Nussey m.fl. (2013). Senescence in natural populations of animals: Widespread evidence a… | fulltext | – | [doi](https://doi.org/10.1016/j.arr.2012.07.004) | maskingranskad 6 dec (omg. 4): stämmer |
| † | `nygard-2011` | 06 | Nygard (2011). Documenting Architecture Decisions | fulltext (gissad) | – | [url](https://www.cognitect.com/blog/2011/11/15/documenting-architecture-decisions) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 6; maskingranskad 6 dec (omg. 16): anm: problemet är förlorade skäl bakom beslut; 'architecturally significant' beslut, inte varje |
| ‡ | `oberkampf-2002` | 05 | Oberkampf & Trucano (2002). Verification and Validation in Computational Fluid Dynamics | fulltext | inkommande | [doi](https://doi.org/10.2172/793406) | maskingranskad 6 dec (omg. 15): ja: åtskillnaden s. 14, 18; Patrick s. 5; frasen 'equations right' och 'usually credited' finns inte |
| ‡ | `ofria-2004` | 08 | Ofria & Wilke (2004). Avida: A Software Platform for Research in Computational Evolutiona… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/106454604773563612) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 8 |
| † | `olson-1963` | 16 | Olson (1963). Energy Storage and the Balance of Producers and Decomposers in Ecol… | post | – | [doi](https://doi.org/10.2307/1932179) |  |
| ‡ | `oneill-2014` | 05 | ONeill (2014). PCG: A Family of Simple Fast Space-Efficient Statistically Good Alg… | fulltext (gissad) | inkommande | [url](https://www.cs.hmc.edu/tr/hmc-cs-2014-0905.pdf) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 5; maskingranskad 6 dec (omg. 15): ja: tryckt s. 7 |
| † | `orzack-1993` | 01 | Orzack & Sober (1993). A Critical Assessment of Levins's The Strategy of Model Building in… | sammanfattning | – | [doi](https://doi.org/10.1086/418301) | maskingranskad 6 dec (omg. 12): ja: bara sammanfattning (OpenAlex): "no necessary conflict among them"; namn och år även H-B s. 8 |
| ‡ | `otero-2018` | 16 | Otero m.fl. (2018). Seabird colonies as important global drivers in the nitrogen and ph… | fulltext | inkommande | [doi](https://doi.org/10.1038/s41467-017-02446-8) | maskingranskad 6 dec: stämmer |
| † | `packard-1988` | 07 | Packard (1988). Adaptation Toward the Edge of Chaos | post (gissad) | – |  |  |
| † | `packard-2019a` | 12 | Packard m.fl. (2019). Open-Ended Evolution and Open-Endedness: Editorial Introduction to … | sammanfattning (gissad) | – | [doi](https://doi.org/10.1162/artl_e_00282) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 12 |
| ‡ | `packard-2019b` | 12 | Packard m.fl. (2019). An Overview of Open-Ended Evolution: Editorial Introduction to the … | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/artl_a_00291) | maskingranskad 6 dec: stämmer |
| ‡ | `park-2023` | 26 | Park m.fl. (2023). Generative Agents: Interactive Simulacra of Human Behavior | fulltext | inkommande | [doi](https://doi.org/10.1145/3586183.3606763) | maskingranskad 6 dec (omg. 10): r. 189–196, 235–238: allt stämmer (s. 1, 2, 15, 17); citatet 'do not imply genuine agency' står i fotnot 1 på s. 2 |
| † | `parton-1992` | 16 | Parton m.fl. (1992). Development of Simplified Ecosystem Models for Applications in Eart… | fulltext | – | [url](https://ntrs.nasa.gov/citations/19940026124) |  |
| † | `patankar-1980` | 02 | Patankar (1980). Numerical Heat Transfer and Fluid Flow | post (gissad) | – | [doi](https://doi.org/10.1201/9781482234213) |  |
| † | `peck-2004` | 01 | Peck (2004). Simulation as experiment: a philosophical reassessment for biologic… | post (gissad) | – | [doi](https://doi.org/10.1016/j.tree.2004.07.019) |  |
| ‡ | `peel-2007` | 14 | Peel m.fl. (2007). Updated world map of the Köppen-Geiger climate classification | fulltext | inkommande | [doi](https://doi.org/10.5194/hess-11-1633-2007) | maskingranskad 6 dec: anmärkning, rättad eller noterad |
| ‡ | `pendergrass-2018` | 14 | Pendergrass & Knutti (2018). The Uneven Nature of Daily Precipitation and Its Change | fulltext | inkommande | [doi](https://doi.org/10.1029/2018GL080298) | maskingranskad 6 dec: stämmer |
| † | `penman-1948` | 14 | Penman (1948). Natural evaporation from open water, bare soil and grass | sammanfattning | – | [doi](https://doi.org/10.1098/rspa.1948.0037) |  |
| † | `peters-1983` | 06 | Peters (1983). The Ecological Implications of Body Size | post (gissad) | – | [doi](https://doi.org/10.1017/CBO9780511608551) |  |
| ‡ | `phillips-2010` | 23 | Phillips m.fl. (2010). Mammalian Sleep Dynamics: How Diverse Features Arise from a Common … | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pcbi.1000826) | maskingranskad 6 dec (omg. 7): 0,29 gäller icke-primater; alla 17 arter 0,28 |
| ‡ | `pierce-2017` | 19 | Pierce m.fl. (2017). A global method for calculating plant CSR ecological strategies app… | fulltext | inkommande | [doi](https://doi.org/10.1111/1365-2435.12722) | maskingranskad 6 dec (omg. 3): anmärkning, rättad eller noterad |
| † | `piersma-1998` | 20 | Piersma & Gill (1998). Guts Don't Fly: Small Digestive Organs in Obese Bar-Tailed Godwits | sammanfattning | – | [doi](https://doi.org/10.2307/4089124) |  |
| † | `pineau-2024` | 17 | Pineau m.fl. (2024). Mosaic of somatic mutations in one of Earth's largest organisms, Pando | sammanfattning | – | [doi](https://doi.org/10.1101/2024.10.19.619233) |  |
| ‡ | `plantec-2023` | 12 | Plantec m.fl. (2023). Flow-Lenia: Towards Open-Ended Evolution in Cellular Automata throu… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/isal_a_00651) | maskingranskad 6 dec: stämmer |
| ‡ | `plantec-2025` | 12 | Plantec m.fl. (2025). Flow-Lenia: Emergent Evolutionary Dynamics in Mass Conservative Con… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/artl_a_00471) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 12 |
| † | `platt-1964` | 06 | Platt (1964). Strong inference | post (gissad) | – | [doi](https://doi.org/10.1126/science.146.3642.347) |  |
| † | `portenga-2011` | 13 | Portenga & Bierman (2011). Understanding Earth's Eroding Surface with textsuperscript10Be | fulltext | – | [doi](https://doi.org/10.1130/G111A.1) |  |
| † | `powell-1875` | 13 | Powell (1875). Exploration of the Colorado River of the West and Its Tributaries: … | fulltext | – | [doi](https://doi.org/10.3133/70039238) |  |
| † | `pratt-1855` | 13 | Pratt (1855). On the Attraction of the Himalaya Mountains, and of the Elevated Re… | sammanfattning | – | [doi](https://doi.org/10.1098/rstl.1855.0002) |  |
| ‡ | `prusinkiewicz-1990` | 25 | Prusinkiewicz & Lindenmayer (1990). The Algorithmic Beauty of Plants | fulltext | inkommande | [doi](https://doi.org/10.1007/978-1-4613-8476-2) | maskingranskad 6 dec (omg. 9): AVVIKER rad 144–146: "in two rows" står inte på s. 99–100; källan: lateral organs, bara spiralmönster |
| † | `purves-2013` | 10 | Purves m.fl. (2013). Time to Model All Life on Earth | post (gissad) | – | [doi](https://doi.org/10.1038/493295a) |  |
| † | `quasar-2018` | 11 | Quasar (2018). Species: Artificial Life, Real Evolution | fulltext (gissad) | – | [url](https://store.steampowered.com/app/774541/Species_Artificial_Life_Real_Evolution/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 11 |
| ‡ | `raes-2012` | 17 | Raes m.fl. (2012). AquaCrop Version 4.0 Reference Manual. Chapter 3: Calculation proce… | fulltext | inkommande | [url](https://www.fao.org/fileadmin/user_upload/faowater/docs/AquaCropV40Chapter3.pdf) | maskingranskad 6 dec: stämmer |
| ‡ | `rafler-2011` | 12 | Rafler (2011). Generalization of Conway's ``Game of Life'' to a Continuous Domain … | fulltext (gissad) | inkommande |  | läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 12 |
| † | `rasmussen-1990` | 08 | Rasmussen m.fl. (1990). The Coreworld: Emergence and Evolution of Cooperative Structures in… | post (gissad) | – | [doi](https://doi.org/10.1016/0167-2789(90)90070-6) |  |
| ‡ | `rattenborg-2008` | 23 | Rattenborg m.fl. (2008). Sleeping outside the box: electroencephalographic measures of sleep… | fulltext | inkommande | [doi](https://doi.org/10.1098/rsbl.2008.0203) | maskingranskad 6 dec (omg. 7): tre honor, BCI Panama, 9,63 mot 15,85 h |
| ‡ | `ray-1991` | 08 | Ray (1991). An Approach to the Synthesis of Life | fulltext (gissad) | inkommande |  | läsnivå höjd 6 dec (post → fulltext), källpass kap. 8 |
| ‡ | `rayleigh-1899` | 25 | Rayleigh (1899). On the transmission of light through an atmosphere containing small… | fulltext | inkommande | [doi](https://doi.org/10.1080/14786449908621276) | maskingranskad 6 dec (omg. 9): citatet ordagrant (s. 375) |
| † | `redfield-1958` | 16 | Redfield (1958). The Biological Control of Chemical Factors in the Environment | fulltext | – | [url](https://www.jstor.org/stable/27827150) |  |
| ‡ | `reid-1955` | 20 | Reid m.fl. (1955). Some Relationships Among the Major Chemical Components of the Bovin… | fulltext | inkommande | [doi](https://doi.org/10.3168/jds.S0022-0302(55)95117-1) | maskingranskad 6 dec (omg. 4): stämmer |
| ‡ | `reynolds-1999` | 09 | Reynolds (1999). Steering Behaviors For Autonomous Characters | fulltext | inkommande | [url](https://www.red3d.com/cwr/papers/1999/gdc99steer.html) |  |
| † | `reynolds-nd` | 09 | Reynolds (u.å.). Boids: Background and Update | fulltext (gissad) | – | [url](https://www.red3d.com/cwr/boids/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 9 |
| ‡ | `richards-1954` | 15 | Staff (1954). Diagnosis and Improvement of Saline and Alkali Soils | fulltext | inkommande | [url](https://www.ars.usda.gov/ARSUserFiles/20360500/hb60_pdf/hb60complete.pdf) | maskingranskad 6 dec: anmärkning, rättad eller noterad |
| † | `richards-1985` | 17 | Richards & Caldwell (1985). Soluble Carbohydrates, Concurrent Photosynthesis and Efficiency in … | sammanfattning | – | [doi](https://doi.org/10.2307/2403239) |  |
| † | `richardson-1984` | 14 | Richardson & Wright (1984). WGEN: A Model for Generating Daily Weather Variables | fulltext | – | [url](https://support.goldsim.com/hc/en-us/article_attachments/115026531468) |  |
| † | `ridley-1930` | 19 | Ridley (1930). The Dispersal of Plants Throughout the World | fulltext | – | [url](https://archive.org/details/TheDispersalOfPlantsThroughoutTheWorld) |  |
| † | `roache-1998a` | 05 | Roache (1998). Verification and Validation in Computational Science and Engineering | post (gissad) | – |  |  |
| † | `roache-1998b` | 05 | Roache (1998). Verification of codes and calculations | post (gissad) | – | [doi](https://doi.org/10.2514/2.457) |  |
| † | `rodell-2015` | 15 | Rodell m.fl. (2015). The Observed State of the Water Cycle in the Early Twenty-First Cen… | fulltext | – | [doi](https://doi.org/10.1175/JCLI-D-14-00555.1) |  |
| † | `roe-2005` | 14 | Roe (2005). Orographic Precipitation | fulltext | – | [doi](https://doi.org/10.1146/annurev.earth.33.092203.122541) |  |
| † | `rolfe-1997` | 20 | Rolfe & Brown (1997). Cellular energy utilization and molecular origin of standard metabo… | sammanfattning | – | [doi](https://doi.org/10.1152/physrev.1997.77.3.731) |  |
| † | `rosenthal-1979` | 06 | Rosenthal (1979). The file drawer problem and tolerance for null results | post (gissad) | – | [doi](https://doi.org/10.1037/0033-2909.86.3.638) |  |
| † | `rosinski-1997` | 05 | Rosinski & Williamson (1997). The accumulation of rounding errors and port validation for global … | sammanfattning (gissad) | – | [doi](https://doi.org/10.1137/S1064827594275534) | maskingranskad 6 dec (omg. 15): ja: bara sammanfattning; avrundningsfelens tillväxt stämmer |
| † | `rossi-2010` | 25 | Rossi & Roorda (2010). The relationship between visual resolution and cone spacing in the … | fulltext | – | [doi](https://doi.org/10.1038/nn.2465) | maskingranskad 6 dec (omg. 9): stämmer; gäller med adaptiv optik |
| † | `sage-2004` | 17 | Sage (2004). The evolution of Ctextsubscript4 photosynthesis | sammanfattning | – | [doi](https://doi.org/10.1111/j.1469-8137.2004.00974.x) |  |
| ‡ | `sala-1988` | 17 | Sala m.fl. (1988). Primary Production of the Central Grassland Region of the United St… | fulltext | inkommande | [doi](https://doi.org/10.2307/1943158) | maskingranskad 6 dec: anmärkning, rättad eller noterad |
| ‡ | `salisbury-1942` | 19 | Salisbury (1942). The Reproductive Capacity of Plants | fulltext | inkommande | [url](https://archive.org/details/in.ernet.dli.2015.474924) | maskingranskad 6 dec (omg. 3): stämmer |
| † | `sallon-2020` | 19 | Sallon m.fl. (2020). Origins and insights into the historic Judean date palm based on ge… | fulltext | – | [doi](https://doi.org/10.1126/sciadv.aax0384) |  |
| ‡ | `salmon-2011` | 05 | Salmon m.fl. (2011). Parallel random numbers: as easy as 1, 2, 3 | fulltext | inkommande | [doi](https://doi.org/10.1145/2063384.2063405) | maskingranskad 6 dec (omg. 15): anm: s. 1 seriellt beroende; slutsatsen om upprepning är kapitlets |
| † | `saltelli-2008` | 06 | Saltelli m.fl. (2008). Global Sensitivity Analysis: The Primer | post (gissad) | – | [doi](https://doi.org/10.1002/9780470725184) |  |
| † | `samet-2006` | 04 | Samet (2006). Foundations of Multidimensional and Metric Data Structures | post (gissad) | – |  |  |
| ‡ | `sandve-2013` | 05 | Sandve m.fl. (2013). Ten simple rules for reproducible computational research | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1371/journal.pcbi.1003285) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 5; maskingranskad 6 dec (omg. 15): ja: regel 3 och 4, s. 2 |
| ‡ | `sargent-2010` | 05 | Sargent (2010). Verification and validation of simulation models | fulltext | inkommande | [doi](https://doi.org/10.1109/WSC.2010.5679166) | maskingranskad 6 dec (omg. 15): ja: s. 166 definitionerna; ej citerad i kapitlet |
| † | `sargent-2013` | 05 | Sargent (2013). Verification and validation of simulation models | sammanfattning (gissad) | – | [doi](https://doi.org/10.1057/jos.2012.20) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 5; maskingranskad 6 dec (omg. 15): anm: bara sammanfattning; bär inte definitionerna, citera sargent-2010 (s. 166) |
| ‡ | `savage-2008` | 20 | Savage m.fl. (2008). Sizing Up Allometric Scaling Theory | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pcbi.1000171) | maskingranskad 6 dec (omg. 4): stämmer |
| † | `scb-2025` | 13 | centralbyrån (2025). Land- och vattenareal per den 1 januari efter region och arealtyp. … | fulltext | – | [url](https://api.scb.se/OV0104/v1/doris/sv/ssd/MI/MI0802/Areal2012NN) |  |
| † | `schelling-1971` | 10 | Schelling (1971). Dynamic Models of Segregation | sammanfattning (gissad) | – | [doi](https://doi.org/10.1080/0022250x.1971.9989794) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 1 |
| ‡ | `schenk-2002` | 18 | Schenk & Jackson (2002). The global biogeography of roots | fulltext | inkommande | [doi](https://doi.org/10.1890/0012-9615(2002)072[0311:TGBOR]2.0.CO;2) | maskingranskad 6 dec (omg. 2): stämmer |
| † | `schlaepfer-2014` | 15 | Schlaepfer m.fl. (2014). Terrestrial Water Fluxes Dominated by Transpiration: Comment | fulltext | – | [doi](https://doi.org/10.1890/ES13-00391.1) |  |
| ‡ | `schmidt-2017` | 06 | Schmidt m.fl. (2017). Practice and philosophy of climate model tuning across six US model… | fulltext | inkommande | [doi](https://doi.org/10.5194/gmd-10-3207-2017) | maskingranskad 6 dec (omg. 16): ja: s. 3207 och 3219; närliggande parameterindelning s. 3208 |
| † | `schneider-2006` | 14 | Schneider (2006). The General Circulation of the Atmosphere | fulltext | – | [doi](https://doi.org/10.1146/annurev.earth.34.031405.125144) |  |
| † | `schnyder-1999` | 17 | Schnyder & de Visser (1999). Fluxes of Reserve-Derived and Currently Assimilated Carbon and Nitr… | sammanfattning | – | [doi](https://doi.org/10.1104/pp.119.4.1423) |  |
| ‡ | `scholander-1950` | 20 | Scholander m.fl. (1950). Heat Regulation in Some Arctic and Tropical Mammals and Birds | fulltext | inkommande | [doi](https://doi.org/10.2307/1538741) | maskingranskad 6 dec (omg. 4): stämmer |
| ‡ | `schulze-2005` | 15 | Schulze m.fl. (2005). Simulating River Flow Velocity on Global Scale | fulltext | inkommande | [doi](https://doi.org/10.5194/adgeo-5-133-2005) | maskingranskad 6 dec: stämmer |
| ‡ | `schumann-2007` | 16 | Schumann & Huntrieser (2007). The Global Lightning-Induced Nitrogen Oxides Source | fulltext | inkommande | [doi](https://doi.org/10.5194/acp-7-3823-2007) | maskingranskad 6 dec: anmärkning, rättad eller noterad |
| † | `schwinning-1998` | 17 | Schwinning & Weiner (1998). Mechanisms determining the degree of size asymmetry in competition … | post | – |  |  |
| ‡ | `scurlock-2001` | 17 | Scurlock m.fl. (2001). Worldwide Historical Estimates of Leaf Area Index, 1932--2000 | fulltext | inkommande | [doi](https://doi.org/10.2172/814100) | maskingranskad 6 dec: anmärkning, rättad eller noterad |
| ‡ | `segel-1989` | 03 | Segel & Slemrod (1989). The quasi-steady-state assumption: a case study in perturbation | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1137/1031091) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 3; maskingranskad 6 dec (omg. 13): anm: s. 446, 450 stämmer; 'holds when' är hos källan nödvändigt villkor; 'Chemists' = biochemistry |
| † | `seitzinger-2006` | 16 | Seitzinger m.fl. (2006). Denitrification across Landscapes and Waterscapes: A Synthesis | sammanfattning | – | [doi](https://doi.org/10.1890/1051-0761(2006)016[2064:dalawa]2.0.co;2) |  |
| ‡ | `shaikh-2020` | 09 | Shaikh & Ra~no (2020). Braitenberg Vehicles as Computational Tools for Research in Neurosc… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.3389/fbioe.2020.565963) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 9 |
| ‡ | `shinozaki-1964` | 18 | Shinozaki m.fl. (1964). A quantitative analysis of plant form -- the pipe model theory. I. … | fulltext | inkommande | [doi](https://doi.org/10.18960/seitai.14.3_97) | maskingranskad 6 dec (omg. 2): stämmer |
| † | `shugart-1977` | 10 | Shugart & West (1977). Development of an Appalachian Deciduous Forest Succession Model and… | post (gissad) | – |  |  |
| † | `shugart-1980` | 10 | Shugart & West (1980). Forest Succession Models | fulltext (gissad) | – | [doi](https://doi.org/10.2307/1307854) |  |
| ‡ | `shugart-2018` | 10 | Shugart m.fl. (2018). Gap Models and Their Individual-Based Relatives in the Assessment o… | fulltext | inkommande | [doi](https://doi.org/10.1088/1748-9326/aaaacc) |  |
| † | `silk-2010` | 23 | Silk m.fl. (2010). Strong and Consistent Social Bonds Enhance the Longevity of Female … | sammanfattning | – | [doi](https://doi.org/10.1016/j.cub.2010.05.067) |  |
| † | `silva-1998` | 21 | Silva (1998). Allometric scaling of body length: elastic or geometric similarity … | post | – |  |  |
| † | `simmons-1996` | 21 | Simmons & Scheepers (1996). Winning by a Neck: Sexual Selection in the Evolution of Giraffe | sammanfattning | – | [doi](https://doi.org/10.1086/285955) |  |
| ‡ | `sims-1991` | 08 | Sims (1991). Artificial Evolution for Computer Graphics | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1145/122718.122752) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 8 |
| ‡ | `sims-1994a` | 09 | Sims (1994). Evolving Virtual Creatures | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1145/192161.192167) |  |
| ‡ | `sims-1994b` | 09 | Sims (1994). Evolving 3D Morphology and Behavior by Competition | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1162/artl.1994.1.4.353) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 9 |
| † | `sinclair-2003` | 26 | Sinclair m.fl. (2003). Patterns of predation in a diverse predator--prey system | sammanfattning | – | [doi](https://doi.org/10.1038/nature01934) | maskingranskad 6 dec (omg. 10): r. 91–94: prövad mot PubMed-sammanfattningen; 'counts' bör vara 'data' |
| ‡ | `singh-2017` | 25 | Singh m.fl. (2017). 60 years of UK visibility measurements: impact of meteorology and a… | fulltext | inkommande | [doi](https://doi.org/10.5194/acp-17-2085-2017) | maskingranskad 6 dec (omg. 9): s. 2089: 3,912, 2 %, 2–5 % stämmer; egna tal 88/77/52 stämmer |
| ‡ | `sitch-2003` | 10 | Sitch m.fl. (2003). Evaluation of Ecosystem Dynamics, Plant Geography and Terrestrial C… | sammanfattning (gissad) | inkommande | [doi](https://doi.org/10.1046/j.1365-2486.2003.00569.x) |  |
| ‡ | `smith-2014` | 10 | Smith m.fl. (2014). Implications of Incorporating N Cycling and N Limitations on Primar… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.5194/bg-11-2027-2014) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 10 |
| ‡ | `smuts-1935` | 20 | Smuts (1935). The Relation Between the Basal Metabolism and the Endogenous Nitrog… | fulltext | inkommande | [doi](https://doi.org/10.1093/jn/9.4.403) | maskingranskad 6 dec (omg. 4): anmärkning, rättad eller noterad |
| † | `snydermackler-2020` | 23 | Snyder-Mackler m.fl. (2020). Social determinants of health and survival in humans and other animals | fulltext | – | [doi](https://doi.org/10.1126/science.aax9553) | maskingranskad 6 dec (omg. 7): minst fyra ordningar |
| † | `speakman-2005` | 20 | Speakman (2005). Body size, energy metabolism and lifespan | sammanfattning | – | [doi](https://doi.org/10.1242/jeb.01556) |  |
| † | `speakman-2010` | 20 | Speakman & Krol (2010). Maximal heat dissipation capacity and hyperthermia risk: neglected … | sammanfattning | – | [doi](https://doi.org/10.1111/j.1365-2656.2010.01689.x) |  |
| ‡ | `stanley-2005` | 09 | Stanley m.fl. (2005). Real-Time Neuroevolution in the NERO Video Game | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1109/TEVC.2005.856210) | läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 9 |
| † | `stanley-2015` | 12 | Stanley & Lehman (2015). Why Greatness Cannot Be Planned: The Myth of the Objective | post (gissad) | – | [doi](https://doi.org/10.1007/978-3-319-15524-1) |  |
| † | `stanley-2017` | 12 | Stanley m.fl. (2017). Open-endedness: The last grand challenge you've never heard of | fulltext | – | [url](https://www.oreilly.com/radar/open-endedness-the-last-grand-challenge-youve-never-heard-of/) |  |
| † | `stanley-2019` | 09 | Stanley m.fl. (2019). Designing Neural Networks through Neuroevolution | sammanfattning (gissad) | – | [doi](https://doi.org/10.1038/s42256-018-0006-z) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 9 |
| † | `statfi-2025` | 13 | Finland (2025). Finland in Figures 2025 | fulltext | – | [url](https://otos.stat.fi/bitstreams/f814d535-d394-411b-b813-daea6e78ead3/download) |  |
| † | `stepney-2024` | 12 | Stepney & Hickinbotham (2024). On the Open-Endedness of Detecting Open-Endedness | sammanfattning (gissad) | – | [doi](https://doi.org/10.1162/artl_a_00399) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 12 |
| † | `still-2003` | 17 | Still m.fl. (2003). Global distribution of Ctextsubscript3 and Ctextsubscript4 vegetati… | sammanfattning | – | [doi](https://doi.org/10.1029/2001GB001807) |  |
| ‡ | `stillman-2015` | 01 | Stillman m.fl. (2015). Making Predictions in a Changing World: The Benefits of Individual-… | fulltext | inkommande | [doi](https://doi.org/10.1093/biosci/biu192) | maskingranskad 6 dec (omg. 12): ja: s. 145–146 stämmer (fem kalibreringsvintrar, sex senare år, förutsägelse före belägg); källan "density dependent"; "more likely" s. 143, 145 |
| † | `stine-2009` | 14 | Stine m.fl. (2009). Changes in the phase of the annual cycle of surface temperature | fulltext | – | [doi](https://doi.org/10.1038/nature07675) |  |
| † | `stock-1999` | 13 | Stock & Montgomery (1999). Geologic Constraints on Bedrock River Incision Using the Stream Pow… | sammanfattning | – | [doi](https://doi.org/10.1029/98JB02139) |  |
| ‡ | `stonebraker-2005` | 04 | Stonebraker m.fl. (2005). C-Store: A Column-oriented DBMS | fulltext | inkommande | [url](https://www.vldb.org/archives/website/2005/program/paper/thu/p553-stonebraker.pdf) | maskingranskad 6 dec (omg. 14): ja: s. 553: kolumnvis lagring, läser bara de kolumner frågan behöver |
| † | `strandburgpeshkin-2015` | 23 | Strandburg-Peshkin m.fl. (2015). Shared decision-making drives collective movement in wild baboons | fulltext | – | [doi](https://doi.org/10.1126/science.aaa5099) | maskingranskad 6 dec (omg. 7): 25 babianer, GPS varje sekund |
| ‡ | `strauss-2022` | 24 | Strauss m.fl. (2022). The centennial of the pecking order: current state and future prosp… | fulltext | inkommande | [doi](https://doi.org/10.1098/rstb.2020.0432) | maskingranskad 6 dec (omg. 8): s. 1–3 stämmer; elefantsälar/pappersgetingar/hyenor och primater förenklat |
| † | `strong-2025` | 11 | Play (2025). Tamagotchi | fulltext (gissad) | – | [url](https://www.museumofplay.org/games/tamagotchi/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 11 |
| ‡ | `strutt-1871` | 25 | Strutt (1871). On the light from the sky, its polarization and colour | fulltext | inkommande | [doi](https://doi.org/10.1080/14786447108640452) | maskingranskad 6 dec (omg. 9): stämmer |
| † | `subalusky-2017` | 16 | Subalusky m.fl. (2017). Annual mass drownings of the Serengeti wildebeest migration influen… | sammanfattning | – | [doi](https://doi.org/10.1073/pnas.1614778114) |  |
| ‡ | `sugiyama-2008` | 01 | Sugiyama m.fl. (2008). Traffic jams without bottlenecks---experimental evidence for the ph… | fulltext | inkommande | [doi](https://doi.org/10.1088/1367-2630/10/3/033001) | maskingranskad 6 dec (omg. 12): ja: s. 4–5: 22 bilar, 230 m, samma hastighet, bakåt ca 20 km/h; s. 2 föraren och bilen framför |
| ‡ | `sunshine-hill-2013` | 02 | Sunshine-Hill (2013). Phenomenal AI Level-of-Detail Control with the LOD Trader | fulltext | inkommande | [url](http://www.gameaipro.com/GameAIPro/GameAIPro_Chapter14_Phenomenal_AI_Level-of-Detail_Control_with_the_LOD_Trader.pdf) | maskingranskad 6 dec (omg. 11): ja: s. 185 stämmer, tio meter, lägre takt utom synhåll, borttagning |
| ‡ | `sutherland-2000` | 24 | Sutherland m.fl. (2000). Scaling of Natal Dispersal Distances in Terrestrial Birds and Mammals | fulltext | inkommande | [doi](https://doi.org/10.5751/es-00184-040116) | maskingranskad 6 dec (omg. 8): tabell 2: 1,45 M^0,54 km, H+O, median; 0,4 kg ger 0,88 km |
| † | `taylor-1982` | 20 | Taylor m.fl. (1982). Energetics and mechanics of terrestrial locomotion I | post | – |  |  |
| ‡ | `taylor-2002` | 19 | Taylor m.fl. (2002). Heartwood Formation and Natural Durability---A Review | fulltext | inkommande | [url](https://wfs.swst.org/index.php/wfs/article/view/539) | maskingranskad 6 dec (omg. 3): stämmer |
| ‡ | `taylor-2015` | 08 | Taylor m.fl. (2015). Digital Genesis: Computers, Evolution and Artificial Life | fulltext (gissad) | inkommande | [url](https://arxiv.org/abs/1512.02100) |  |
| † | `telewski-2002` | 19 | Telewski & Zeevaart (2002). The 120-yr period for Dr. Beal's seed viability experiment | sammanfattning | – | [doi](https://doi.org/10.3732/ajb.89.8.1285) |  |
| ‡ | `tempesti-1995` | 07 | Tempesti (1995). A New Self-Reproducing Cellular Automaton Capable of Construction a… | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1007/3-540-59496-5_325) |  |
| ‡ | `tennant-2014` | 21 | Tennant & MacLeod (2014). Snout Shape in Extant Ruminants | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pone.0112035) | maskingranskad 6 dec (omg. 5): stämmer |
| † | `thinmatrix-2018` | 11 | ThinMatrix (2018). Equilinox | fulltext (gissad) | – | [url](https://store.steampowered.com/app/853550/Equilinox/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 11 |
| † | `thom-1993` | 18 | Thom & Bryant (1993). Effects of Grazing Management on Grass Tiller Density Characteristi… | sammanfattning | – | [url](https://uknowledge.uky.edu/igc/1993/session21/21) |  |
| † | `thomas-2002` | 07 | Thomas (2002). Games, Life and the Game of Life | fulltext (gissad) | – | [url](https://plus.maths.org/content/games-life-and-game-life) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 7 |
| ‡ | `thompson-1917` | 21 | Thompson (1917). On Growth and Form | fulltext | inkommande | [doi](https://doi.org/10.5962/bhl.title.11332) | maskingranskad 6 dec (omg. 5): stämmer |
| † | `thompson-1979` | 19 | Thompson & Grime (1979). Seasonal Variation in the Seed Banks of Herbaceous Species in Ten C… | sammanfattning | – | [doi](https://doi.org/10.2307/2259220) |  |
| † | `thomson-2011` | 19 | Thomson m.fl. (2011). Seed dispersal distance is more strongly correlated with plant heig… | sammanfattning | – | [doi](https://doi.org/10.1111/j.1365-2745.2011.01867.x) |  |
| † | `thornley-2011` | 17 | Thornley (2011). Plant growth and respiration re-visited: maintenance respiration de… | fulltext | – | [doi](https://doi.org/10.1093/aob/mcr238) |  |
| † | `tinbergen-1951` | 22 | Tinbergen (1951). The Study of Instinct | post | – |  |  |
| ‡ | `togelius-2011` | 02 | Togelius m.fl. (2011). Search-Based Procedural Content Generation: A Taxonomy and Survey | fulltext | inkommande | [doi](https://doi.org/10.1109/TCIAIG.2011.2148116) | maskingranskad 6 dec (omg. 11): ja: förtryck s. 1: short description (parameterisation or seed), much smaller than expanded content; källan garderar med 'typically' |
| † | `tolkien-1977` | 26 | Tolkien (1977). The Silmarillion | post | – |  |  |
| † | `tolkien-1980` | 26 | Tolkien (1980). Unfinished Tales of N'umenor and Middle-earth | post | – |  |  |
| † | `tolman-1948` | 22 | Tolman (1948). Cognitive maps in rats and men | fulltext | – | [doi](https://doi.org/10.1037/h0061626) | maskingranskad 6 dec (omg. 6): citat s. 192 stämmer; mat/vatten-försöket var Spence & Lippitts, mätta råttor med mild belöning |
| † | `tomova-2020` | 23 | Tomova m.fl. (2020). Acute social isolation evokes midbrain craving responses similar to… | fulltext | – | [doi](https://doi.org/10.1038/s41593-020-00742-z) | maskingranskad 6 dec (omg. 7): rad 329–332 följer sammanfattningen men utelämnar: anatomisk SN/VTA ej signifikant (P = 0,50); mot baslinjen ingen höjning |
| ‡ | `toulet-2015` | 23 | Toulet m.fl. (2015). Imitation Combined with a Characteristic Stimulus Duration Results … | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pone.0140188) | maskingranskad 6 dec (omg. 7): 8, 16, 32; allt eller inget; stimulusens varaktighet |
| † | `trenberth-2003` | 14 | Trenberth m.fl. (2003). The Changing Character of Precipitation | sammanfattning | – | [doi](https://doi.org/10.1175/BAMS-84-9-1205) |  |
| † | `tufte-1983` | 02 | Tufte (1983). The Visual Display of Quantitative Information | post (gissad) | – |  |  |
| † | `turnbull-2000` | 19 | Turnbull m.fl. (2000). Are plant populations seed-limited? A review of seed sowing experim… | sammanfattning | – | [doi](https://doi.org/10.1034/j.1600-0706.2000.880201.x) |  |
| † | `twarakavi-2009` | 15 | Twarakavi m.fl. (2009). An Objective Analysis of the Dynamic Nature of Field Capacity | sammanfattning | – | [doi](https://doi.org/10.1029/2009WR007944) |  |
| ‡ | `uden-1982` | 20 | Uden & Van Soest (1982). Comparative digestion of timothy (emphPhleum pratense) fibre by rum… | fulltext | inkommande | [doi](https://doi.org/10.1079/BJN19820035) | maskingranskad 6 dec (omg. 4): stämmer |
| † | `valve-2008` | 02 | Valve (2008). Left 4 Dead Available at Retail Worldwide | fulltext | – | [url](https://store.steampowered.com/oldnews/2052) | maskingranskad 6 dec (omg. 11): ja: utgiven 21 november 2008 |
| ‡ | `vanderheijden-2015` | 26 | van der Heijden m.fl. (2015). Mycorrhizal ecology and evolution: the past, the present, and the f… | fulltext | inkommande | [doi](https://doi.org/10.1111/nph.13288) | maskingranskad 6 dec (omg. 10): r. 37–40: s. 1406 ordagrant i sammanfattningen |
| ‡ | `varelalasheras-2011` | 21 | Varela-Lasheras m.fl. (2011). Breaking evolutionary and pleiotropic constraints in mammals: On sl… | fulltext | inkommande | [doi](https://doi.org/10.1186/2041-9139-2-11) | maskingranskad 6 dec (omg. 5): stämmer |
| † | `veilleux-2014` | 22 | Veilleux & Kirk (2014). Visual Acuity in Mammals: Effects of Eye Size and Ecology | sammanfattning | – | [doi](https://doi.org/10.1159/000357830) |  |
| † | `venable-2007` | 19 | Venable (2007). Bet Hedging in a Guild of Desert Annuals | sammanfattning | – | [doi](https://doi.org/10.1890/06-1495) |  |
| ‡ | `vicsek-1995` | 09 | Vicsek m.fl. (1995). Novel Type of Phase Transition in a System of Self-Driven Particles | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1103/PhysRevLett.75.1226) | maskingranskad 6 dec: stämmer; läsnivå höjd 6 dec (post → fulltext), källpass kap. 9 |
| † | `vilcek-2016` | 14 | Vilček m.fl. (2016). Minimal change of thermal continentality in Slovakia within the per… | fulltext | – | [doi](https://doi.org/10.5194/esd-7-735-2016) |  |
| † | `violle-2007` | 04 | Violle m.fl. (2007). Let the concept of trait be functional! | sammanfattning (gissad) | – | [doi](https://doi.org/10.1111/j.0030-1299.2007.15559.x) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 4; maskingranskad 6 dec (omg. 14): ja: bara sammanfattning (Crossref): trait-based approaches, plant trait |
| † | `vitousek-1997` | 16 | Vitousek m.fl. (1997). Human Alteration of the Global Nitrogen Cycle: Sources and Conseque… | fulltext | – | [doi](https://doi.org/10.1890/1051-0761(1997)007[0737:HAOTGN]2.0.CO;2) |  |
| † | `vitousek-2013` | 16 | Vitousek m.fl. (2013). Biological nitrogen fixation: rates, patterns and ecological contro… | hamtverktyg | – | [doi](https://doi.org/10.1098/rstb.2013.0119) |  |
| ‡ | `voirin-2014` | 23 | Voirin m.fl. (2014). Ecology and Neurophysiology of Sleep in Two Wild Sloth Species | fulltext | inkommande | [doi](https://doi.org/10.5665/sleep.3584) | maskingranskad 6 dec (omg. 7): jämförelse mellan två arter/platser |
| † | `volterra-1928` | 10 | Volterra (1928). Variations and Fluctuations of the Number of Individuals in Animal … | post (gissad) | – | [doi](https://doi.org/10.1093/icesjms/3.1.3) |  |
| † | `vonneumann-1951` | 07 | von Neumann (1951). The General and Logical Theory of Automata | post (gissad) | – |  |  |
| ‡ | `vonneumann-1966` | 07 | von Neumann (1966). Theory of Self-Reproducing Automata | fulltext (gissad) | inkommande |  |  |
| † | `walker-1976` | 16 | Walker & Syers (1976). The fate of phosphorus during pedogenesis | post | – | [doi](https://doi.org/10.1016/0016-7061(76)90066-5) |  |
| ‡ | `walls-1942` | 22 | Walls (1942). The Vertebrate Eye and Its Adaptive Radiation | fulltext | inkommande |  | maskingranskad 6 dec (omg. 6): r. 36–37: citatet saknar två gradtecken (360°, 250°), s. 297; villkoret 'when he holds his head up' utelämnat; sidorna 296–297 |
| † | `walter-1950` | 09 | Walter (1950). An Imitation of Life | post (gissad) | – | [doi](https://doi.org/10.1038/scientificamerican0550-42) |  |
| ‡ | `wang-2019` | 12 | Wang m.fl. (2019). Paired Open-Ended Trailblazer (POET): Endlessly Generating Increasi… | fulltext (gissad) | inkommande |  | läsnivå höjd 6 dec (sammanfattning → fulltext), källpass kap. 12 |
| ‡ | `wang-2023` | 26 | Wang m.fl. (2023). Voyager: An Open-Ended Embodied Agent with Large Language Models | fulltext | inkommande |  | maskingranskad 6 dec (omg. 10): r. 192–198: sakuppgifterna stämmer (s. 2, prompten s. 4); AVVIKER lindrigt — 'Their makers are careful with the word will' gäller inte Wang ('self-driven', 'intrinsic motivation') |
| † | `wanner-1995` | 25 | Wanner m.fl. (1995). On the derivation of kernels for kernel-driven models of bidirectio… | post | – |  |  |
| † | `waring-1998` | 17 | Waring m.fl. (1998). Net primary production of forests: a constant fraction of gross pri… | sammanfattning | – | [doi](https://doi.org/10.1093/treephys/18.2.129) |  |
| † | `watson-1953` | 07 | Watson & Crick (1953). Molecular Structure of Nucleic Acids: A Structure for Deoxyribose N… | post | – | [doi](https://doi.org/10.1038/171737a0) |  |
| ‡ | `weaver-1919` | 18 | Weaver (1919). The Ecological Relations of Roots | fulltext | inkommande | [url](https://archive.org/details/ecologicalrelati00weav) | maskingranskad 6 dec (omg. 2): anmärkning, rättad eller noterad |
| † | `weedon-2009` | 19 | Weedon m.fl. (2009). Global meta-analysis of wood decomposition rates: a role for trait … | sammanfattning | – | [doi](https://doi.org/10.1111/j.1461-0248.2008.01259.x) |  |
| † | `wei-2017` | 15 | Wei m.fl. (2017). Revisiting the Contribution of Transpiration to Global Terrestrial … | fulltext | – | [doi](https://doi.org/10.1002/2016GL072235) |  |
| † | `weiner-2010` | 18 | Weiner m.fl. (2010). Evolutionary Agroecology: the potential for cooperative, high densi… | fulltext | – | [doi](https://doi.org/10.1111/j.1752-4571.2010.00144.x) |  |
| † | `weller-1987` | 18 | Weller (1987). A Reevaluation of the -3/2 Power Rule of Plant Self-Thinning | sammanfattning | – | [doi](https://doi.org/10.2307/1942637) |  |
| † | `west-1997` | 20 | West m.fl. (1997). A General Model for the Origin of Allometric Scaling Laws in Biology | sammanfattning | – | [doi](https://doi.org/10.1126/science.276.5309.122) |  |
| † | `white-1978` | 16 | White (1978). The importance of a relative shortage of food in animal ecology | sammanfattning | – | [doi](https://doi.org/10.1007/bf00376997) |  |
| † | `white-1992` | 13 | White m.fl. (1992). Oceanic Crustal Thickness from Seismic Measurements and Rare Earth … | sammanfattning | – | [doi](https://doi.org/10.1029/92JB01749) |  |
| † | `white-2003` | 20 | White & Seymour (2003). Mammalian basal metabolic rate is proportional to body mass$^2/3$ | fulltext | – | [doi](https://doi.org/10.1073/pnas.0436428100) | läst ur Wayback-kopia av PMC (agenten gick runt spärr); filen inte införd, hämtas för hand; maskingranskad 6 dec (omg. 4): anmärkning, rättad eller noterad |
| † | `white-2014` | 05 | White m.fl. (2014). Ecologists should not use statistical significance tests to interpr… | post (gissad) | – | [doi](https://doi.org/10.1111/j.1600-0706.2013.01073.x) |  |
| † | `wiens-1989` | 03 | Wiens (1989). Spatial scaling in ecology | sammanfattning (gissad) | – | [doi](https://doi.org/10.2307/2389612) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 3; maskingranskad 6 dec (omg. 13): anm: första stycket bär inte 'no single natural scale'; flytta eller formulera om |
| † | `wilkinson-2012` | 21 | Wilkinson & Ruxton (2012). Understanding selection for long necks in different taxa | post | – |  |  |
| ‡ | `williams-1957` | 20 | Williams (1957). Pleiotropy, Natural Selection, and the Evolution of Senescence | fulltext | inkommande | [doi](https://doi.org/10.2307/2406060) | maskingranskad 6 dec (omg. 4): anmärkning, rättad eller noterad |
| ‡ | `wilson-2014` | 05 | Wilson m.fl. (2014). Best practices for scientific computing | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pbio.1001745) | maskingranskad 6 dec (omg. 15): anm: s. 4 rätt; 'keeping the output of a known good run' står inte så |
| † | `winsberg-2003` | 01 | Winsberg (2003). Simulated Experiments: Methodology for a Virtual World | sammanfattning | – | [doi](https://doi.org/10.1086/367872) | maskingranskad 6 dec (omg. 12): ja: bara sammanfattning: "has lead many to characterize simulation as lying between theory and experiment" |
| † | `winsberg-2010` | 01 | Winsberg (2010). Science in the Age of Computer Simulation | sammanfattning (gissad) | – | [doi](https://doi.org/10.7208/chicago/9780226902050.001.0001) | läsnivå höjd 6 dec (post → sammanfattning), källpass kap. 1 |
| † | `wmo-2023` | 14 | Nations (2023). WMO Climatological Standard Normals for 1991--2020 (NCEI Accession … | fulltext | – | [doi](https://doi.org/10.25921/800j-vn07) |  |
| † | `wolff-1997` | 26 | Wolff (1997). Population Regulation in Mammals: An Evolutionary Perspective | sammanfattning | – | [doi](https://doi.org/10.2307/5959) | maskingranskad 6 dec (omg. 10): r. 96–99: prövad mot sammanfattningen (punkt 3 och 6); bibposten har bara startsidan |
| ‡ | `wolfram-1983` | 07 | Wolfram (1983). Statistical Mechanics of Cellular Automata | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1103/RevModPhys.55.601) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 7 |
| ‡ | `wolfram-1984` | 07 | Wolfram (1984). Universality and Complexity in Cellular Automata | fulltext (gissad) | inkommande | [doi](https://doi.org/10.1016/0167-2789(84)90245-8) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 7 |
| ‡ | `wolfram-1985` | 01 | Wolfram (1985). Undecidability and intractability in theoretical physics | fulltext | inkommande | [doi](https://doi.org/10.1103/PhysRevLett.54.735) | maskingranskad 6 dec (omg. 12): ja: s. 735 "No shortcut is possible" ordagrant; "whenever a physical system can act as a computer" |
| † | `wolfram-2002` | 07 | Wolfram (2002). A New Kind of Science | fulltext (gissad) | – |  | läsnivå höjd 6 dec (post → fulltext), källpass kap. 7 |
| † | `wood-2008` | 10 | Wood m.fl. (2008). Daisyworld: A Review | sammanfattning (gissad) | – | [doi](https://doi.org/10.1029/2006rg000217) |  |
| ‡ | `yaeger-1994` | 09 | Yaeger (1994). Computational Genetics, Physiology, Metabolism, Neural Systems, Lea… | fulltext (gissad) | inkommande |  |  |
| ‡ | `yang-2011` | 04 | Yang m.fl. (2011). Finding and understanding bugs in C compilers | fulltext | inkommande | [doi](https://doi.org/10.1145/1993498.1993532) | maskingranskad 6 dec (omg. 14): anm: In 1998, McKeeman coined the term stämmer; definitionen stämmer; 'compiler writers' är inte källans ord för användarna av termen |
| † | `yashina-2012` | 19 | Yashina m.fl. (2012). Regeneration of whole fertile plants from 30,000-y-old fruit tissue… | sammanfattning | – | [doi](https://doi.org/10.1073/pnas.1118386109) |  |
| † | `yetish-2015` | 23 | Yetish m.fl. (2015). Natural Sleep and Its Seasonal Variations in Three Pre-industrial S… | fulltext | – | [doi](https://doi.org/10.1016/j.cub.2015.09.046) | maskingranskad 6 dec (omg. 7): 3,3 h; Tsimane och Hadza en timme före; citatet ordagrant |
| † | `yoda-1963` | 18 | Yoda m.fl. (1963). Self-thinning in overcrowded pure stands under cultivated and natur… | post | – |  |  |
| ‡ | `young-1990` | 19 | Young (1990). Evolution of semelparity in Mount Kenya lobelias | fulltext | inkommande | [doi](https://doi.org/10.1007/BF02270913) | maskingranskad 6 dec (omg. 3): anmärkning, rättad eller noterad |
| † | `young-nd` | 13 | Young (u.å.). Distance to the Horizon | fulltext | – | [url](https://aty.sdsu.edu/explain/atmos_refr/horizon.html) |  |
| † | `zhang-2008` | 16 | Zhang m.fl. (2008). Rates of litter decomposition in terrestrial ecosystems: global pat… | hamtverktyg | – | [doi](https://doi.org/10.1093/jpe/rtn002) |  |
| ‡ | `zhao-2013` | 20 | Zhao m.fl. (2013). Energy Budget, Behavior and Leptin in Striped Hamsters Subjected to… | fulltext | inkommande | [doi](https://doi.org/10.1371/journal.pone.0054244) | maskingranskad 6 dec (omg. 4): stämmer |
| ‡ | `zhao-2016` | 20 | Zhao m.fl. (2016). Limits to sustained energy intake XXV: milk energy output and therm… | fulltext | inkommande | [doi](https://doi.org/10.1038/srep31626) | maskingranskad 6 dec (omg. 4): stämmer |
| † | `zhu-2008` | 17 | Zhu m.fl. (2008). What is the maximum efficiency with which photosynthesis can conver… | sammanfattning | – | [doi](https://doi.org/10.1016/j.copbio.2008.02.004) |  |
| † | `zimmer-2008` | 11 | Zimmer (2008). Gaming Evolves | fulltext (gissad) | – | [url](https://carlzimmer.com/gaming-evolves-394/) | läsnivå höjd 6 dec (post → fulltext), källpass kap. 11 |

## Granskade

| nyckel | kapitel | källa | granskad |
|---|---|---|---|
| `allen-1998` | 06, 14, 15, 17, 23 | Allen m.fl. (1998). Crop evapotranspiration — Guidelines for computing crop water requi… | modellen |
| `allison-1976` | 23 | Allison & Cicchetti (1976). Sleep in mammals: ecological and constitutional correlates | modellen |
| `amante-2009` | 02, 13 | Amante & Eakins (2009). ETOPO1 1 Arc-Minute Global Relief Model: Procedures, Data Sources a… | modellen |
| `ballerini-2008` | 09, 23 | Ballerini & others (2008). Interaction ruling animal collective behavior depends on topologica… | modellen |
| `basu-2021` | 21 | Basu & Hutchinson (2021). Low effective mechanical advantage of giraffes' limbs during walkin… | modellen |
| `beck-2013` | 06, 15 | Beck m.fl. (2013). Global patterns in base flow index and recession based on streamflo… | modellen |
| `belyaev-2025` | 21 | Belyaev m.fl. (2025). Comparative study of the body proportions in Elephantidae and other… | modellen |
| `bloom-1985` | 17, 18, 19 | Bloom m.fl. (1985). Resource limitation in plants — an economic analogy | modellen |
| `booth-2005` | 01, 16, 17, 26 | Booth m.fl. (2005). Controls on nitrogen cycling in terrestrial ecosystems: a synthetic… | modellen |
| `borbely-1982` | 23, 27 | Borbély (1982). A two process model of sleep regulation | modellen |
| `brouwer-1963` | 18 | Brouwer (1963). Some aspects of the equilibrium between overground and underground … | modellen |
| `bruneton-2008` | 25 | Bruneton & Neyret (2008). Precomputed atmospheric scattering | modellen |
| `cameron-2007` | 21 | Cameron & du Toit (2007). Winning by a neck: tall giraffes avoid competing with shorter browsers | modellen |
| `chave-2009` | 04, 18 | Chave m.fl. (2009). Towards a worldwide wood economics spectrum | modellen |
| `christiansen-2002` | 21 | Christiansen (2002). Locomotion in terrestrial mammals: the influence of body mass, limb… | modellen |
| `clauss-2013` | 20 | Clauss m.fl. (2013). Herbivory and body size: allometries of diet quality and gastrointe… | modellen |
| `cleveland-1999` | 06, 16, 19 | Cleveland m.fl. (1999). Global patterns of terrestrial biological nitrogen fixation in natu… | modellen |
| `conradt-2003` | 23 | Conradt & Roper (2003). Group decision-making in animals | modellen |
| `daan-1984` | 23, 27 | Daan m.fl. (1984). Timing of human sleep: recovery process gated by a circadian pacemaker | modellen |
| `dai-1999` | 14 | Dai m.fl. (1999). Effects of clouds, soil moisture, precipitation, and water vapor on… | modellen |
| `difilippo-2015` | 19 | Di Filippo m.fl. (2015). The longevity of broadleaf deciduous trees in Northern Hemisphere t… | modellen |
| `dura-2024` | 14 | Dura m.fl. (2024). Spatial variability in the seasonal precipitation lapse rates in co… | modellen |
| `eakins-2012` | 13 | Eakins & Sharman (2012). Hypsographic Curve of Earth's Surface from ETOPO1 | modellen |
| `elser-2000` | 16, 20 | Elser m.fl. (2000). Nutritional constraints in terrestrial and freshwater food webs | modellen |
| `falster-2003` | 18 | Falster & Westoby (2003). Plant height and evolutionary games | modellen |
| `franken-2001` | 23 | Franken m.fl. (2001). The homeostatic regulation of sleep need is under genetic control | modellen |
| `gagnon-2006` | 13 | Gagnon m.fl. (2006). Multifractal earth topography | modellen |
| `galloway-2004` | 05, 16 | Galloway m.fl. (2004). Nitrogen cycles: past, present, and future | modellen |
| `garland-1983` | 20, 21 | Garland (1983). Scaling the ecological cost of transport to body mass in terrestria… | modellen |
| `garland-1993` | 21 | Garland & Janis (1993). Does metatarsal/femur ratio predict maximal running speed in cursor… | modellen |
| `gill-2000` | 18 | Gill & Jackson (2000). Global patterns of root turnover for terrestrial ecosystems | modellen |
| `givnish-1982` | 17, 18 | Givnish (1982). On the adaptive significance of leaf height in forest herbs | modellen |
| `gordon-2000` | 16, 17, 18 | Gordon & Jackson (2000). Nutrient concentrations in fine roots | modellen |
| `green-2020` | 04, 22 | Green m.fl. (2020). Active space of grasshopper mouse vocalizations (emphOnychomys) in … | modellen |
| `hansson-2023` | 23 | Hansson m.fl. (2023). Cow characteristics associated with the variation in number of cont… | modellen |
| `heffner-2007` | 22 | Heffner & Heffner (2007). Hearing ranges of laboratory animals | modellen |
| `heglund-1988` | 06, 20, 21, 22, 25 | Heglund & Taylor (1988). Speed, stride frequency and energy cost per stride: how do they cha… | modellen |
| `hoglind-2016` | 17 | Höglind m.fl. (2016). Process-based simulation of growth and overwintering of grassland u… | modellen |
| `hutchinson-2021` | 21 | Hutchinson (2021). The evolutionary biomechanics of locomotor function in giant land a… | modellen |
| `illius-1987` | 06, 21 | Illius & Gordon (1987). The allometry of food intake in grazing ruminants | modellen |
| `jacquemoud-1990` | 25 | Jacquemoud & Baret (1990). PROSPECT: a model of leaf optical properties spectra | modellen |
| `jakobsen-2021` | 22 | Jakobsen m.fl. (2021). How loud can you go? Physical and physiological constraints to prod… | modellen |
| `jones-2014` | 19, 20 | Jones m.fl. (2014). Diversity of ageing across the tree of life | modellen |
| `kilbourne-2013` | 21 | Kilbourne & Hoffman (2013). Scale effects between body size and limb design in quadrupedal mammals | modellen |
| `li-1992` | 25 | Li & Strahler (1992). Geometric-optical bidirectional reflectance modeling of the discret… | modellen |
| `lines-2010` | 19 | Lines m.fl. (2010). Influences of forest structure, climate and species composition on … | modellen |
| `lloyd-1994` | 16, 19 | Lloyd & Taylor (1994). On the temperature dependence of soil respiration | modellen |
| `loehle-1988` | 19 | Loehle (1988). Tree life history strategies: the role of defenses | modellen |
| `lucht-2000` | 25 | Lucht m.fl. (2000). An algorithm for the retrieval of albedo from space using semiempir… | modellen |
| `marina-2024a` | 22 | Marina m.fl. (2024). Multiple factors shape social contacts in dairy cows | modellen |
| `marina-2024b` | 22, 23 | Marina m.fl. (2024). New insight into social relationships in dairy cows and how time of… | modellen |
| `marten-1977` | 22 | Marten & Marler (1977). Sound transmission and its significance for animal vocalization. I.… | modellen |
| `martinezvilalta-2016` | 17 | Martínez-Vilalta m.fl. (2016). Dynamics of non-structural carbohydrates in terrestrial plants: a g… | modellen |
| `matthews-2016` | 23 | Matthews & others (2016). Dorsal raphe dopamine neurons represent the experience of social is… | modellen |
| `matthews-2019` | 23 | Matthews & Tye (2019). Neural mechanisms of social homeostasis | modellen |
| `messager-2016` | 13, 15 | Messager m.fl. (2016). Estimating the volume and age of water stored in global lakes using… | modellen |
| `moles-2009` | 18 | Moles & others (2009). Global patterns in plant height | modellen |
| `monsi-1953` | 01, 17, 19, 22, 25 | Monsi & Saeki (1953). Über den Lichtfaktor in den Pflanzengesellschaften und seine Bedeut… | modellen |
| `moralesgarcia-2021` | 21 | Morales-García m.fl. (2021). Jaw shape and mechanical advantage are indicative of diet in Mesozo… | modellen |
| `morenocuenca-2025` | 14, 17 | Moreno-Cuenca m.fl. (2025). Evaluation of the partition of global solar radiation into UVA, PAR… | modellen |
| `muller-2013` | 20, 27 | Müller m.fl. (2013). Assessing the Jarman–Bell Principle: scaling of intake, digestibili… | modellen |
| `new-2002` | 06, 14, 17 | New m.fl. (2002). A high-resolution data set of surface climate over global land areas | modellen |
| `niklas-1992` | 18 | Niklas (1992). Plant Biomechanics: An Engineering Approach to Plant Form and Function | modellen |
| `niklas-1995` | 18 | Niklas (1995). Plant height and the properties of some herbaceous stems | modellen |
| `niklas-2001` | 18 | Niklas & Enquist (2001). Invariant scaling relationships for interspecific plant biomass pro… | modellen |
| `noriegagardea-2021` | 14, 17 | Noriega Gardea m.fl. (2021). Modeling photosynthetically active radiation: a review | modellen |
| `oke-1987` | 14, 25 | Oke (1987). Boundary Layer Climates | modellen |
| `peacock-1975-I` | 19 | Peacock (1975). Temperature and leaf growth in emphLolium perenne. I. The thermal m… | modellen |
| `peacock-1975-II` | 19 | Peacock (1975). … II. The site of temperature perception | modellen |
| `peacock-1975-III` | 19 | Peacock (1975). … III. Factors affecting seasonal differences | modellen |
| `perron-2008` | 02, 13, 15 | Perron m.fl. (2008). Spectral signatures of characteristic spatial scales and nonfractal… | modellen |
| `pillot-2011` | 23 | Pillot m.fl. (2011). Scalable rules for coherent group motion in a gregarious vertebrate | modellen |
| `pontzer-2007` | 06, 20, 21 | Pontzer (2007). Effective limb length and the scaling of locomotor cost in terrestr… | modellen |
| `poorter-2012` | 18 | Poorter & others (2012). Biomass allocation to leaves, stems and roots: meta-analyses of int… | modellen |
| `proutsos-2022` | 14 | Proutsos m.fl. (2022). Atmospheric factors affecting global solar and photosynthetically a… | modellen |
| `reich-2008` | 17 | Reich m.fl. (2008). Scaling of respiration to nitrogen in leaves, stems and roots of hi… | modellen |
| `ruimy-1995` | 17 | Ruimy m.fl. (1995). CO2 fluxes over plant canopies and solar radiation: a review | modellen |
| `running-2015` | 17 | Running & Zhao (2015). Daily GPP and annual NPP (MOD17A2/A3) products, NASA EOS MODIS Land… | modellen |
| `savage-2007` | 06, 23 | Savage & West (2007). A quantitative, theoretical framework for understanding mammalian s… | modellen |
| `schmidt-2011` | 16, 26 | Schmidt & others (2011). Persistence of soil organic matter as an ecosystem property | modellen |
| `scurlock-2002` | 01, 16, 17, 18 | Scurlock m.fl. (2002). Estimating net primary productivity from grassland biomass dynamics… | modellen |
| `seymour-2025` | 21 | Seymour & Snelling (2025). How long limbs reduce the energetic burden on the heart of the giraffe | modellen |
| `shipley-1994` | 20, 21, 22 | Shipley m.fl. (1994). The scaling of intake rate in mammalian herbivores | modellen |
| `siegel-2005` | 23 | Siegel (2005). Clues to the functions of mammalian sleep | modellen |
| `sierra-2015` | 16, 19 | Sierra m.fl. (2015). Sensitivity of decomposition rates of soil organic matter with resp… | modellen |
| `smith-1974` | 19, 24 | Smith & Fretwell (1974). The optimal balance between size and number of offspring | modellen |
| `spalinger-1992` | 22 | Spalinger & Hobbs (1992). Mechanisms of foraging in mammalian herbivores: new models of funct… | modellen |
| `steduto-2012` | 01, 06, 17 | Steduto m.fl. (2012). Crop yield response to water | modellen |
| `szymczak-2020` | 21 | Szymczak m.fl. (2020). Tall fescue sward structure affects the grazing process of sheep | modellen |
| `vergutz-2012` | 16, 17, 19, 20 | Vergutz m.fl. (2012). Global resorption efficiencies and concentrations of carbon and nut… | modellen |
| `verpoorter-2014` | 13, 15 | Verpoorter m.fl. (2014). A global inventory of lakes based on high-resolution satellite imagery | modellen |
| `westoby-1998` | 04, 18, 19 | Westoby (1998). A leaf-height-seed (LHS) plant ecology strategy scheme | modellen |
| `wingler-2016` | 01, 17, 19 | Wingler & Hennessy (2016). Limitation of grassland productivity by low temperature and seasona… | modellen |
| `woolnough-2001` | 21 | Woolnough & du Toit (2001). Vertical zonation of browse quality in tree canopies exposed to a s… | modellen |
| `wright-2004` | 04, 17, 19, 25 | Wright & others (2004). The worldwide leaf economics spectrum | modellen |

## Poster som ingen text citerar

`acton-2014`, `adair-2008`, `adami-2000`, `adams-2012`, `aguilar-2014`, `aharonson-2001`, `amthor-2000`, `amundson-2015`, `anderson-1999`, `andreassian-2019`, `anten-2005`, `argyle-2023`, `arnaudhaond-2012`, `asner-2003`, `augustine-2001`, `aureli-2008`, `batjes-1996`, `beck-2018`, `benhamou-2007`, `bennie-2014`, `berg-1993`, `berry-1978`, `berry-2004`, `blottner-1990`, `bobbink-2010`, `boehm-1981`, `bohannon-2010`, `borland-2007`, `bouwman-2013`, `box-1976`, `bradford-2016`, `briggs-1913`, `bugmann-2001`, `byl-1989`, `cacioppo-2009`, `campbell-1965`, `carlson-1984`, `castronova-2005`, `channon-2006`, `chapin-1990`, `chow-1959`, `cleveland-1984`, `cluttonbrock-1999`, `codd-1968`, `colwell-2008`, `conrad-1941`, `conrad-1946`, `conradt-1998`, `conradt-2005`, `cowan-1977`, `crameri-2020`, `dacosta-2004`, `damuth-2011`, `davidowitz-2002`, `davies-1976`, `deangelis-2005`, `delaware-1992`, `delucia-2007`, `dentener-2006`, `donald-1968`, `downing-2006`, `dybzinski-2011`, `ea-2008`, `ehleringer-1997`, `ellis-1979`, `enquist-1998`, `evenson-2003`, `fagan-2013`, `fanelli-2012`, `fiedler-2010`, `fogel-1998`, `fox-1985`, `frank-1994`, `frank-1997`, `gao-2005`, `gao-2024`, `gende-2002`, `gleeson-2016`, `gorczynski-1920`, `grand-1996`, `grand-1998`, `grand-2000`, `gustafson-1988`, `gutschick-1981`, `hack-1957`, `hack-1960`, `hairer-1996`, `harberd-1961`, `hardin-1968`, `harel-2016`, `harper-1977`, `hartig-2011`, `hassell-1975`, `hatton-1997`, `hedden-2003`, `hendry-1993`, `hewlett-1967`, `higham-1993`, `hoeks-2021`, `hoffman-2014`, `holland-1973`, `holland-1995`, `holland-2003`, `holloway-2002`, `hong-2013`, `hopcraft-2010`, `horton-1945`, `hosek-2012`, `hourdin-2017`, `howard-1994`, `hunicke-2004b`, `hunicke-2005`, `huxman-2004`, `iriartediaz-2002`, `jenkinson-1977`, `jetz-2004`, `jobbagy-2000`, `johanson-2018`, `jones-2019`, `kajiya-1986`, `karakotsios-1992`, `kays-1974`, `kelley-1988`, `kemeny-1955`, `kikusui-2006`, `kingsland-1985`, `kious-1996`, `kirchner-1989`, `klimes-1997`, `kloeden-1992`, `knapp-2001`, `komosinski-1999`, `koppen-1884`, `koppen-1900`, `koppen-2011`, `koppes-2009`, `kozlowski-2004`, `lambers-2008`, `lawson-2014`, `lax-1956`, `lax-1967`, `lecuyer-2007`, `lee-2016`, `lehdonvirta-2014`, `lehdonvirta-2014b`, `lehman-2020`, `lemoine-1998`, `lenski-1999`, `lenton-2001`, `lesku-2006`, `levy-1992`, `li-2001`, `lima-2005`, `lindsay-2006`, `lipson-2000`, `long-2006`, `lonsdale-1990`, `lopezsepulcre-2005`, `lorenz-1969`, `lynch-1988`, `lynch-2010`, `mandelbrot-1968`, `mandelbrot-1982`, `manning-1891`, `manzoni-2010`, `mark-1984`, `mauritsen-2012`, `may-1976`, `mcmahon-1975`, `mcnaughton-1997`, `melillo-1982`, `middleton-1952`, `middleton-1997`, `miller-1986`, `minamino-2014`, `minchin-2005`, `mitchell-1996`, `mock-2008`, `monteith-1972`, `montgomery-2002`, `mooney-1998`, `moritz-2000`, `morvanbertrand-2001`, `msu-2003`, `nagel-1992`, `nagy-2005`, `naiman-2002`, `nasa-2025`, `niklas-1994`, `niven-2008`, `noaa-1976`, `noymeir-1975`, `ocallaghan-1984`, `oki-2006`, `oksanen-1981`, `olson-2015`, `pacala-1996`, `parton-2007`, `pavlis-2012`, `peng-1999`, `peng-2011`, `penningdevries-1974`, `penningdevries-1975`, `perlin-2002`, `perron-2009`, `pesavento-1995`, `planchon-2002`, `polis-1996`, `pollock-1991`, `preetham-1999`, `prescott-1951`, `pulliam-1973`, `radford-2021`, `rattenborg-2017`, `reda-2008`, `rendell-2002`, `richards-1943`, `richardson-1981`, `ricklefs-2008`, `rigon-1996`, `roering-1999`, `rosenblatt-1994`, `rosenblueth-1945`, `ruimy-1994`, `ruimy-1999`, `ryan-1997`, `ryan-2006`, `rykiel-1996`, `saugier-2001`, `sausen-1988`, `saxton-2006`, `sayles-1978`, `scheffer-1995`, `schenk-2002b`, `schlesinger-2014`, `schneider-2001`, `schwember-2019`, `secor-2009`, `segal-2005`, `shanahan-2023`, `sheppard-2001`, `shugart-1984`, `sinclair-1984`, `smhi-nd`, `smil-2001`, `smith-1999`, `smith-2015`, `soros-2014`, `speakman-2008`, `stanley-2019b`, `steduto-2007`, `stefan-2018`, `sterner-2002`, `strahler-1957`, `strang-1968`, `sumers-2023`, `tanner-1983`, `tcherkez-2006`, `thornley-1970`, `thornley-1972`, `trenberth-2007`, `turchin-1998`, `turcotte-1997`, `turcotte-2002`, `turner-1989`, `uchmanski-1996`, `vanandel-1983`, `vangroenendael-1996`, `veihmeyer-1931`, `vezhnevets-2023`, `vitousek-1975`, `vitousek-1991`, `vitousek-2010`, `vonwehrden-2012`, `voss-1985`, `voss-1988`, `walker-2016`, `wang-2006`, `warner-1997`, `watt-1947`, `weaver-1926`, `west-1999`, `westoby-1984`, `whipple-1999`, `white-1993`, `whittaker-1975`, `whittaker-1975b`, `wiegand-2003`, `wilke-2001`, `wilks-1999`, `williams-1978`, `williams-2024`, `winter-1998`, `winter-2005`, `wolf-2013`, `wootters-1990`, `wright-1990`, `wright-2013`, `yedid-2002`, `zepelin-1974`, `zhang-2004`, `zhu-2010`, `zomer-2022`
