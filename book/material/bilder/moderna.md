# Bildpass kapitel 21 (och 20): moderna foton, röntgen, 3D och silhuetter under fria licenser

Sammanställt 8 december 2026. Kapitlet lästes i
`book/chapters/21-animal-form.tex` (radnummer nedan avser den filen) och
kapitel 20 skummades.

## Så här ska tabellerna läsas

- **Tryckkrav:** vid 300 dpi kräver 85 mm minst 1 004 px bredd och 178 mm
  minst 2 102 px bredd. "85 ja / 178 ja" i kolumnen upplösning betyder att
  pixelbredden räcker för den figurbredden utan beskärning.
- **Var licensen lästes:**
  - *filsida (wikitext)*: licensmallen lästes ur filsidans källtext
    (`action=raw`) på Commons.
  - *Commons API*: licens, upphov och storlek lästes ur Commons API
    (`imageinfo`/`extmetadata`), som återger filsidans licensmall.
    Filsidan öppnades inte i det fallet.
  - *Sketchfab API*: modellens licens lästes ur `api.sketchfab.com/v3/models/<uid>`.
  - *PhyloPic API*: licenslänken per bild lästes ur `api.phylopic.org/images`.
  - *Europe PMC*: licenstexten lästes ur artikelns fulltext-XML.
- **[vy ej granskad]:** jag har inte tittat på bilderna. Regeln var att inte
  ladda ner bilder, och därför är vinkeln (sidovy, framifrån) inte
  kontrollerad. Det som står om vyn kommer ur filsidans beskrivning eller
  ur bildformatet. Titta på bilden innan den väljs.
- **[ej kontrollerat]:** uppgiften har inte kontrollerats på någon sida
  eller i något API.
- Inga NC- eller ND-licenser har tagits med som förstaval. Där en sådan
  dök upp står den sist med en anmärkning.
- **CC BY-SA:** en bild under CC BY-SA kan tryckas i en kommersiell bok.
  Bilden och en bearbetning av den ska då ha samma licens. Själva boken
  påverkas inte, eftersom en bild som bara står i boken räknas som en
  samling och inte som en bearbetning. CC0, CC BY och public domain är
  enklast och står först i varje tabell när kvaliteten är likvärdig.

---

## 0. Den öppna frågan: licensen för "Scheme cat anatomy"

Svaret är att båda licenserna förekommer. Vilken som gäller beror på vilken
av filerna som avses.

| fil | upphov (enligt filsidan) | licens + var den lästes | upplösning | url |
|---|---|---|---|---|
| Scheme cat anatomy-en.svg (den engelska originalvektorn, 2007) | Original-PNG: en:User:Persian Poet Gal. SVG-version: Surachit | **Trippellicens:** GFDL, CC BY-SA 3.0 (migrated) och **CC BY-SA 2.5**, `{{Self\|GFDL\|Cc-by-sa-3.0-migrated\|cc-by-sa-2.5\|author=I, Surachit}}`. Läst på filsidan (wikitext). | SVG (vektor), nominellt 775×400. 85 ja / 178 ja | https://commons.wikimedia.org/wiki/File:Scheme_cat_anatomy-en.svg |
| Scheme cat anatomy.svg (flerspråkig, 2015) | Original-bitmap: Persian Poet Gal. Vektor: Surachit. Därtill ett trettiotal översättare som räknas upp (Whidou står för den flerspråkiga versionen). | **GFDL + CC BY-SA 3.0 (migrated)**. CC BY-SA 2.5 saknas. Läst på filsidan (wikitext). | SVG, nominellt 1040×432. 85 ja / 178 ja | https://commons.wikimedia.org/wiki/File:Scheme_cat_anatomy.svg |

**Slutsats:** "Commons-posten ger CC BY-SA 3.0" stämmer för båda filerna.
2.5 finns bara som ett alternativ för den engelska filen. Den som använder
en flerlicensierad fil får välja en av licenserna.

**Förslag till kreditering:** "Scheme cat anatomy, after Persian Poet Gal
and Surachit, Wikimedia Commons, CC BY-SA 3.0".

**Anmärkningar:**
- Schemat visar **organen**, inte skelettet. Det är en ritning från 2007
  och inget fotografi.
- Kapitlet säger att mallens delar är ritade "after a cat in a public
  anatomical diagram" (r. 364–365). Om figur 21-1 följer schemats konturer
  kan den vara en bearbetning, och då gäller CC BY-SA även för figuren. Om
  bara proportionerna är hämtade gäller det troligen inte. Det är en fråga
  att avgöra, inte ett juridiskt besked.

---

## 1. Kattskelett i sidovy

**Ställen i texten:**
- "the parts after a cat in a public anatomical diagram" (r. 364–365)
- "A cat as the model for a herbivore is an artistic liberty ... cats
  crouch at every size" (r. 382–384)
- "felids maintain a crouched posture, even at large body sizes" (r. 83–84)

| bild | upphov | licens + var den lästes | upplösning | ställe i texten | url |
|---|---|---|---|---|---|
| **Felis catus skeleton.JPG**: monterat kattskelett ur samlingen vid Moskvauniversitetets biologiska fakultet, 2012 [vy ej granskad; formatet 16:9 tyder på en helkroppsbild] | Kirill Tsukanov | **CC0**, `{{self\|cc-zero}}`. Filsida (wikitext). | 4912×2760. 85 ja / 178 ja | mallens förlaga, r. 364–365 | https://commons.wikimedia.org/wiki/File:Felis_catus_skeleton.JPG |
| Felis catus skeleton noBG.jpg: samma foto med bakgrunden borttagen (frilagd) | Kirill Tsukanov / frilagd av Auge=mit | CC BY-SA 4.0. Filsida (wikitext). | 4912×2760. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Felis_catus_skeleton_noBG.jpg |
| **Cat skeleton.jpg**: kattskelett i MAV-USP:s serie (se avsnitt 4, där samma fotograf har tagit häst, nötkreatur, eland, giraff, kanin, agouti och mus i samma stil) [vy ej granskad] | Museum of Veterinary Anatomy FMVZ USP / Wagner Souza e Silva | CC BY-SA 4.0 via mallen `{{MAV-FMVZ USP-license}}` (CC BY-SA 4.0, VRT-ärende 2016071210013681). Filsida (wikitext) och mallsidan. | 3872×2592. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Cat_skeleton.jpg |
| Felis catus, domestic cat, skeleton, Naturalis, Leiden (2020) [vy ej granskad] | Bj.schoenmakers | CC BY-SA 4.0. Filsida (wikitext). | 3661×2746. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Felis_catus,_domestic_cat,_skeleton,_Naturalis,_Leiden,_the_Netherlands.jpg |
| 3D: Domestic Cat (Felis catus), CT-rekonstruktion av hela kroppen. Kan renderas i exakt sidovy och i valfri upplösning. | The University of Edinburgh Open.Ed. CT: Dr Tobias Schwarz, beredd av Brian Mather | CC BY (CC Attribution). Sketchfab API. | 3D (~1,1 milj. ytor). Godtycklig | samma; ger också en "röntgenlik" bild | https://sketchfab.com/3d-models/7c99ca836d834c39872ecf5e9b5e2087 |
| Skeleton diagram of a cat.png: ritat diagram med benen numrerade (13 bröstkotor och så vidare) | Przemek Maksim | CC BY-SA 3.0. Filsida (wikitext). | 1170×827. 85 ja / 178 nej | alternativ till schemat, r. 365 | https://commons.wikimedia.org/wiki/File:Skeleton_diagram_of_a_cat.png |

**Röntgen av katt:** inget lateralt helkroppsfoto under fri licens hittades.
- Radiografia-lateral-gato.jpg är PD-self, 2928×2328, men visar bara
  bröstkorgen:
  https://commons.wikimedia.org/wiki/File:Radiografia-lateral-gato.jpg
- CT-modellen från Edinburgh (ovan) är det bästa röntgenalternativet.

---

## 2. Giraffens halskotor och helskelett

**Ställen i texten:**
- "a giraffe seven very long ones" (r. 335)
- "within it the front part of each vertebra lengthened first and the back
  part later" (r. 339–340)
- figur 21-8 (giraffen, elanden och "elaffen")

| bild | upphov | licens + var den lästes | upplösning | ställe i texten | url |
|---|---|---|---|---|---|
| **Skeleton of a giraffe, National Museum of Bosnia and Herzegovina** (2024) [vy ej granskad; stående format] | Bdx | **CC0**, `{{self\|cc-zero}}`. Filsida (wikitext). | 3024×4032. 85 ja / 178 ja | r. 335, figur 21-8 | https://commons.wikimedia.org/wiki/File:Skeleton_of_a_giraffe,_National_Museum_of_Bosnia_and_Herzegovina.jpg |
| Giraffe skeleton (39921295781).jpg, London 2017 [vy ej granskad] | Thomas Quine (Flickr) | **CC BY 2.0**. Filsida (wikitext), FlickreviewR godkänd. | 3648×5472. 85 ja / 178 ja | r. 335 | https://commons.wikimedia.org/wiki/File:Giraffe_skeleton_(39921295781).jpg |
| Kosmos (Pavia) giraffe.jpg: en giraff i skelett och en uppstoppad i samma sal [vy ej granskad] | Università di Pavia (Flickr) | **CC BY 2.0**. Filsida (wikitext), FlickreviewR godkänd. | 4160×6240. 85 ja / 178 ja | halsen och kroppen sida vid sida | https://commons.wikimedia.org/wiki/File:Kosmos_(Pavia)_giraffe.jpg |
| Giraffe and skeleton.jpg, Natural History Museum London (2022) | Michael Rowe | CC BY-SA 4.0. Filsida (wikitext). | 3120×4160. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Giraffe_and_skeleton.jpg |
| Taxidermied and skeletal mount of giraffes, NHM London | Jules Verne Times Two (Julesvernex2) | CC BY-SA 4.0. Filsida (wikitext). | 5577×4101. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Taxidermied_and_skeletal_mount_of_giraffes_(Giraffa_camelopardalis),_Natural_History_Museum,_London,_UK_julesvernex2.jpg |
| 3D: Giraffa camelopardalis 3d scan, Natural History Museum University of Pisa C 217 (STL, helskelett). Kan renderas i exakt sidovy. | Patrizia17 | CC BY-SA 4.0. Filsida (wikitext). | 3D. Godtycklig | r. 335, figur 21-8 | https://commons.wikimedia.org/wiki/File:Giraffa_camelopardalis_3d_scan_Natural_History_Museum_University_of_Pisa_C_217.stl |
| 3D: Giraffe Vertebra, en enskild halskota skannad (Artec Spider) | RISD Nature Lab | CC BY. Sketchfab API. | 3D. Godtycklig | "seven very long ones", r. 335 | https://sketchfab.com/3d-models/39017f1943a74cbf9508a4958a671f7b (även 7e699aec4321453490fcc3ce84cae155) |
| Giraffe MAV 01.jpg, MAV-USP (stående format) [vy ej granskad; beskrivningen säger bara "bone maceration on display"] | Wagner Souza e Silva / MAV-USP | CC BY-SA 4.0 via MAV-mallen. Filsida (wikitext). | 2592×3872. 85 ja / 178 ja | samma serie som eland och häst | https://commons.wikimedia.org/wiki/File:Giraffe_MAV_01.jpg |
| Giraffe skeleton.JPG, Museu de Ciências Naturais, Porto Alegre (hane) | Eugenio Hansen, OFS | CC BY-SA 3.0. Filsida (wikitext). | 3216×4288. 85 ja / 178 ja | r. 335 | https://commons.wikimedia.org/wiki/File:Giraffe_skeleton.JPG |

Halskotan C3 hos giraffdjur finns i Danowitz m.fl. 2015 under CC BY 4.0
(foton av kotor i flera vyer). Se avsnitt 10.

---

## 3. Elanden (Taurotragus oryx) i sidovy

**Ställen i texten:**
- "against 8.9 per cent in an eland scaled to its weight" (r. 349–350)
- figur 21-8 (r. 354–359)

| bild | upphov | licens + var den lästes | upplösning | ställe i texten | url |
|---|---|---|---|---|---|
| **Eland antelope posing in the grass.jpg** [vy ej granskad] | Joselodos | **CC0**, `{{self\|cc-zero}}`. Filsida (wikitext). | 9000×6000. 85 ja / 178 ja | r. 349–350, figur 21-8 | https://commons.wikimedia.org/wiki/File:Eland_antelope_posing_in_the_grass.jpg |
| Common Eland Africam.jpg, Africam Safari [vy ej granskad; plural i beskrivningen, alltså flera djur] | Mamj16 | **CC0**. Filsida (wikitext). | 3072×2304. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Common_Eland_Africam.jpg |
| Powerful eland bull (52029716407).jpg, Maasai Mara 2022 [vy ej granskad] | Kandukuru Nagarjun (Flickr) | **CC BY 2.0**. Filsida (wikitext), FlickreviewR godkänd. | 6000×3375. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Powerful_eland_bull_(52029716407).jpg |
| Common Eland (44433013122).jpg, Lion Country Safari [vy ej granskad] | Michael Seeley (Flickr) | **CC BY 2.0**. Filsida (wikitext), FlickreviewR godkänd. | 6720×4480. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Common_Eland_(44433013122).jpg |
| East African eland (T. o. pattersonianus) male, Serengeti. Commons *Quality Image* [vy ej granskad] | Charles J. Sharp | CC BY-SA 4.0 + `{{QualityImage}}`. Filsida (wikitext). | 6156×4104. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:East_African_eland_(Taurotragus_oryx_pattersonianus)_male_Serengeti.jpg |
| Taurotragus oryx – young bull – Etosha 2015. Engelska Wikipedias huvudbild för arten (pageimage enligt Wikipedia-API) | Yathin S Krishnappa | CC BY-SA 4.0. Commons API. | 2067×1378. 85 ja / 178 knappt (295 dpi) | samma | https://commons.wikimedia.org/wiki/File:Taurotragus_oryx_-_young_bull_-_Etosha_2015.jpg |
| **Eland skeleton at MAV-USP.jpg**, skelett (stående format) [vy ej granskad] | Museum of Veterinary Anatomy FMVZ USP / Wagner Souza e Silva | CC BY-SA 4.0 via MAV-mallen. Filsida (wikitext). | 2592×3126. 85 ja / 178 ja | elandens kropp mot giraffens | https://commons.wikimedia.org/wiki/File:Eland_skeleton_at_MAV-USP.jpg |
| Silhuett: Taurotragus oryx | Robert Hering | CC BY 3.0. PhyloPic API. | vektor | figur 21-8 | https://www.phylopic.org/images/48a2579c-5738-4b0c-839c-d39a1749b6e6 |
| Silhuett: Taurotragus oryx | Jan A. Venter, Herbert H. T. Prins, David A. Balfour & Rob Slotow (vektoriserad av T. Michael Keesey) | CC BY 3.0. PhyloPic API. | vektor | figur 21-8 | https://www.phylopic.org/images/7db171af-ac7a-4859-9c2b-66488a5a5c95 |
| Silhuett: giraff (Giraffa tippelskirchi) | Matthew Speight | **CC0**. PhyloPic API. | vektor | figur 21-8 | https://www.phylopic.org/images/7a0981e5-7614-4922-8e92-42098499cc8b |
| Silhuett: giraff (Giraffa) | Steven Traver | **CC0**. PhyloPic API. | vektor | figur 21-8 | https://www.phylopic.org/images/a0b3548c-3757-48e5-8b3f-5c42d212a4a8 |

Förlagan till figur 21-8 är själv CC BY 4.0 (Seymour & Snelling 2025,
fig. 1: giraffe, eland och "elaffe" i skala). Se avsnitt 10.

---

## 4. Litet hukande däggdjur mot stort med raka ben

**Ställen i texten:**
- "Small mammals run crouched, their skeleton folded so that they stand
  much lower than their bones are long, and larger ones stand on straighter
  legs" (r. 74–77)
- "In eight small species the leg is three segments folded in a zigzag"
  (r. 277–278)
- "the rat is the only one under four kilograms" (r. 310)

Det bästa paret, med samma museum, fotograf och stil, är MAV-USP:s serie.
Alla bilderna där har licensen CC BY-SA 4.0 via
`{{MAV-FMVZ USP-license}}`, och museet vill krediteras "Museum of
Veterinary Anatomy FMVZ USP / Wagner Souza e Silva".

| bild | upphov | licens + var den lästes | upplösning | ställe i texten | url |
|---|---|---|---|---|---|
| **White mouse at MAV-USP.jpg** [vy ej granskad; beskrivningen säger "White mouse. 'Ratus ratus'", så art eller vit labbråtta bör kontrolleras] | MAV FMVZ USP / Wagner Souza e Silva | CC BY-SA 4.0 (MAV-mallen). Filsida (wikitext). | 3788×2536. 85 ja / 178 ja | r. 74–77, r. 310 | https://commons.wikimedia.org/wiki/File:White_mouse_at_MAV-USP.jpg |
| **Horse skeleton at MAV-USP.jpg** [vy ej granskad] | MAV FMVZ USP (källan anger Wagner Souza e Silva) | CC BY-SA 4.0 (MAV-mallen). Filsida (wikitext). | 3872×2592. 85 ja / 178 ja | "larger ones stand on straighter legs" | https://commons.wikimedia.org/wiki/File:Horse_skeleton_at_MAV-USP.jpg |
| Bovine skeleton at MAV-USP.jpg [vy ej granskad] | MAV FMVZ USP | CC BY-SA 4.0. Commons API. | 3234×2592. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Bovine_skeleton_at_MAV-USP.jpg |
| Black Rat skeleton.jpg, Museum of Osteology (Oklahoma) [vy ej granskad] | Polyoutis | CC BY-SA 4.0. Filsida (wikitext). | 5184×3456. 85 ja / 178 ja | r. 74–77 | https://commons.wikimedia.org/wiki/File:Black_Rat_skeleton.jpg |
| **Rillieux-la-Pape – Musée Testut-Latarjet, squelette de cheval** [vy ej granskad] | Romainbehar | **CC0**. Commons API. | 4128×3096. 85 ja / 178 ja | rakbent stort djur | https://commons.wikimedia.org/wiki/File:Rillieux-la-Pape_-_Mus%C3%A9e_Testut-Latarjet,_squelette_de_cheval_(Equus_caballus).jpg |
| Skeleton of horse. Standing (Muybridge, 1880-talet, Library of Congress). Ett äldre foto, men tydligt i sidovy enligt titeln. | Eadweard Muybridge | **Public domain** (`{{PD-old-100-1923}}`). Filsida (wikitext). | 5165×4115. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Skeleton_of_horse._Standing_LCCN2009631275.jpg |
| 3D: Sicista betulina (northern birch mouse), mikro-CT av **hela skelettet** | Mammal Research Institute PAS, Polen | CC BY. Sketchfab API. Originalfilerna finns på openforestdata.pl, men den sidans licens kunde inte läsas (sidan kräver JavaScript) [ej kontrollerat]. | 3D. Godtycklig | litet hukande skelett, r. 74–77 | https://sketchfab.com/3d-models/b9b9c2efbb854aeca0ddacd87b738a5c |
| 3D: Sorex minutus (pygmy shrew), mikro-CT av hela skelettet | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D. Godtycklig | samma | https://sketchfab.com/3d-models/a179bb6602544945a1091b2dfa010f93 |
| 3D: Horse (Equus ferus caballus), CT-rekonstruktion | Univ. of Edinburgh Open.Ed (CT: Tobias Schwarz, beredd av Brian Mather) | CC BY. Sketchfab API. | 3D. Godtycklig | den stora motsvarigheten till kattens CT | https://sketchfab.com/3d-models/ea9a974658fc4cab9860b75024f51791 |
| 3D: Wistar Rat, anatomisk modell ur DICOM-undersökning av en hanråtta | tgbogdanov | CC BY. Sketchfab API. | 3D | r. 310 (råttan) | https://sketchfab.com/3d-models/983667a3c8b64f5787069e79dde466bd |
| 3D: Rat-skeleton (ingen beskrivning) | marta.rodriguez92 | CC BY. Sketchfab API. | 3D | samma | https://sketchfab.com/3d-models/5689bedba96b4529a8f51831d1ea1670 |

**Röntgen av hukande smådäggdjur:** inga röntgen- eller
cineradiografibilder av gående råttor eller sorkar under fri licens hittades
på Commons. Närmast kommer Bonnan m.fl. 2016 (CC BY, XROMM av gående
råttor), vars fig. 1 och 4 visar uppställningen och benmodellerna under ett
stegcykel. Fig. 2 i Dick & Clemente 2017 (CC BY) ritar hukande mot upprätt
hållning. Båda står i avsnitt 10.

---

## 5. Framtändernas båge hos idisslare: gräsätare mot lövätare

**Ställen i texten:**
- "Species that mostly eat grass have a broader, flatter arcade than
  leaf-eaters of the same size" (r. 143–145)
- Illius och Gordons bredd $8.6\,M^{0.36}$ (r. 134–137)
- "the outlines of the muzzle form a continuum with large overlap"
  (r. 145–147)

Ett färdigt fotopar som visar framtänderna framifrån eller ovanifrån hos en
gräsätare och en lövätare hittades inte. Det bästa är att rendera
3D-skallar i samma skala och vinkel. Mammal Research Institute PAS har
mikro-CT under CC BY av både visent (gräsätare) och rådjur (lövätare och
koncentratväljare).

| bild | upphov | licens + var den lästes | upplösning | ställe i texten | url |
|---|---|---|---|---|---|
| **3D: Bison bonasus (visent)**, skalle. Gräsätaren. | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D (1,85 milj. ytor). Godtycklig | r. 143–145 | https://sketchfab.com/3d-models/1c437c529fb34d2684186302e0b0ebdd |
| **3D: Capreolus capreolus (rådjur)**, skalle. Lövätaren. | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D (1,67 milj. ytor). Godtycklig | samma | https://sketchfab.com/3d-models/07d73c5ecfb543ecaf1086e05f7595cf |
| 3D: Antidorcas marsupialis (springbock), skalle. Blandätare. | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D | kontinuumet, r. 145–147 | https://sketchfab.com/3d-models/1bdc858a25804b60aa87a744cad5d60b |
| 3D: Dik-dik cranium (Madoqua), kranium utan underkäke, alltså utan framtänder [ej kontrollerat om underkäken saknas] | RISD Nature Lab | CC BY. Sketchfab API. | 3D | lövätare i dvärgformat | https://sketchfab.com/3d-models/6553bf9e7c5b4771bd8216069fa2b78e |
| Capreolus capreolus – cranium (inferior view). Rådjurets kranium underifrån, där mellankäken (premaxillan) syns. | MAKY.OREL (Karlsuniversitetet, Prag) | **CC0**. Filsida (wikitext). | 4608×2760. 85 ja / 178 ja | nosens kontur, r. 145–147 | https://commons.wikimedia.org/wiki/File:Capreolus_capreolus_-_cranium_(inferior_view).jpg |
| Bos primigenius f. taurus – cranium (nötkreatur) [vy ej granskad] | MAKY.OREL | **CC0**. Filsida (wikitext). | 4440×2640. 85 ja / 178 ja | gräsätarens nos | https://commons.wikimedia.org/wiki/File:Bos_primigenius_f._taurus_-_cranium.jpg |
| Bos primigenius f. taurus – cranium (nostrils detail) [vy ej granskad] | MAKY.OREL | **CC0**. Commons API. | 4608×3456. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Bos_primigenius_f._taurus_-_cranium_(nostrils_detail).jpg |
| Sheep skeleton / Goat skeleton at MAV-USP | MAV FMVZ USP / Wagner Souza e Silva | CC BY-SA 4.0. Commons API. | 3790×3032 resp. 3118×2327. 85 ja / 178 ja | helkropp, inte framtandsbågen | https://commons.wikimedia.org/wiki/File:Sheep_skeleton_at_MAV-USP.jpg |

Tennant & MacLeod 2014 (CC BY) visar modellerade konturer av mellankäken
underifrån (fig. 2 och 5). Se avsnitt 10.

**Till kapitel 20, tandslitage (r. 568–572):**
- Dints viye vatche.jpg, "Erased-off teeth of an old cow". Upphov: Lucyin.
  CC BY-SA 4.0, filsida (wikitext). 2799×2064.
  https://commons.wikimedia.org/wiki/File:Dints_viye_vatche.jpg
- Reh Zähne (1).jpg, vänster underkäke av en ettårig råbock. Upphov:
  Rollroboter. CC BY-SA 3.0, Commons API. 4251×1440.
  https://commons.wikimedia.org/wiki/File:Reh_Z%C3%A4hne_(1).jpg

---

## 6. Käkar hos insektsätare, rovdjur och växtätare

**Ställen i texten:**
- "insectivores have long jaws, carnivores medium to short, and herbivores
  short, with high mechanical advantage for both chewing muscles"
  (r. 175–177)
- "the source showed that herbivores have the short jaws, and the drawing
  was corrected" (r. 205–207)

Det bästa är en enhetlig 3D-serie från Mammal Research Institute PAS:
mikro-CT av skallar med underkäke, alla CC BY enligt Sketchfab API.

| bild | upphov | licens + var den lästes | upplösning | ställe i texten | url |
|---|---|---|---|---|---|
| **3D: Sorex araneus (näbbmus)**, insektsätare | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D | "insectivores have long jaws" | https://sketchfab.com/3d-models/8af10be359cc4921b5255e0defc1f5a7 |
| 3D: Talpa europaea (mullvad), insektsätare | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D | samma | https://sketchfab.com/3d-models/7e674dd8f7db4c1abc67c628859c78e2 |
| 3D: Erinaceus europaeus (igelkott), insektsätare | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D | samma | https://sketchfab.com/3d-models/896f6d316d814184ab195695afb8626a |
| **3D: Mustela putorius (iller)**, rovdjur | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D | "carnivores medium to short" | https://sketchfab.com/3d-models/cfeefe5bc7084fc295f26e76a0b2ed09 |
| 3D: Felis catus (tamkatt), rovdjur | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D | samma, och mallens katt | https://sketchfab.com/3d-models/ee8876449c5b48ecad78f89a26c2427c |
| **3D: Microtus arvalis (åkersork)**, växtätare | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D | "herbivores short" | https://sketchfab.com/3d-models/da178bc90c00442aafe4f4bb378e2b7c |
| 3D: Rattus norvegicus (brunråtta), skalle | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D | modellens råtta | https://sketchfab.com/3d-models/012623df191440e98c776b53eb113e4c |
| **British Insectivore Skulls**: urval av insektsätarskallar i World Museum Liverpool [vy ej granskad] | Vertebrate Zoology Curator (National Museums Liverpool) | **CC0**. Filsida (wikitext). | 4760×3264. 85 ja / 178 ja | r. 175–176 | https://commons.wikimedia.org/wiki/File:British_Insectivore_Skulls.jpg |
| **British Rodent Skulls World Museum** (2026) [vy ej granskad] | Vertebrate Zoology Curator | **CC0**. Filsida (wikitext). | 3573×2303. 85 ja / 178 ja | växtätarnas korta käkar | https://commons.wikimedia.org/wiki/File:British_Rodent_Skulls_World_Museum.jpg |
| **Carnivora – Vulpes vulpes, Felis domesticus, Martes martes (skulls)**: räv, katt och mård från vänster | MAKY.OREL | **CC0**. Filsida (wikitext). | 4320×1680. 85 ja / 178 ja | r. 175–176 | https://commons.wikimedia.org/wiki/File:Carnivora_-_Vulpes_vulpes,_Felis_domesticus,_Martes_martes_(skulls).jpg |
| Giant anteater at MAV-USP, helskelett av jättemyrslok (en extrem insektsätare) | MAV FMVZ USP / Wagner Souza e Silva | CC BY-SA 4.0 (MAV-mallen). Filsida (wikitext). | 4241×2386. 85 ja / 178 ja | långa käkar | https://commons.wikimedia.org/wiki/File:Giant_anteater_at_MAV-USP.jpg |

Morales-García m.fl. 2021 (CC BY 4.0) är själva källan till r. 175–177.
Fig. 2 visar en landmärkt käke och momentarmarna. Se avsnitt 10.

---

## 7. Dvärgantiloper och dykare ("leggy like a dwarf antelope")

**Ställe i texten:** "An earlier hip, at half a stride, made the animal
leggy like a dwarf antelope" (r. 311–312).

| bild | upphov | licens + var den lästes | upplösning | ställe i texten | url |
|---|---|---|---|---|---|
| **Blue Duiker skeleton.jpg**, Museum of Osteology. Samma fotograf och museum som råttskelettet i avsnitt 4. [vy ej granskad] | Polyoutis | CC BY-SA 4.0. Filsida (wikitext). | 5184×3456. 85 ja / 178 ja | r. 311–312, och par med råttan | https://commons.wikimedia.org/wiki/File:Blue_Duiker_skeleton.jpg |
| Brown Brocket skeleton at MAV-USP (Mazama gouazoubira, en liten hjort i dykarformat) | MAV FMVZ USP (bild redigerad av Rodrigo Tetsuo Argenton) | CC BY-SA 4.0 (MAV-mallen). Filsida (wikitext). | 3872×2592. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Brown_Brocket_skeleton_at_MAV-USP.jpg |
| **Common duiker kenya.jpg** (Mount Kenya Wildlife Conservancy, 2007) [vy ej granskad] | Chuckupd (en.wikipedia) | **Public domain**: "Released to public domain". Commons API. | 3008×2000. 85 ja / 178 ja | levande dykare | https://commons.wikimedia.org/wiki/File:Common_duiker_kenya.jpg |
| Madoqua kirkii – male (Namutoni). Engelska Wikipedias huvudbild för Kirks dikdik. [vy ej granskad] | Yathin S Krishnappa | CC BY-SA 3.0. Commons API. | 4515×3010. 85 ja / 178 ja | r. 311–312 | https://commons.wikimedia.org/wiki/File:Madoqua_kirkii_-_male_(Namutoni).jpg |
| Madoqua kirkii, Serengeti [vy ej granskad] | Stig Nygaard (Flickr) | **CC BY 2.0**. Commons API (sökresultat). | 3587×2391. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Madoqua_kirkii,_Serengeti.jpg |
| 025 Kirk's dik-dik in the Serengeti National Park (2024) [vy ej granskad] | Giles Laurent | CC BY-SA 4.0. Commons API. | 8110×5407. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:025_Kirk%27s_dik-dik_in_the_Serengeti_National_Park_Photo_by_Giles_Laurent.jpg |
| Suni at Karura Forest Kenya (2025) [vy ej granskad] | Omar David Sandoval Sida | CC BY-SA 4.0. Commons API. | 8256×5504. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Suni_at_Karura_Forest_Kenya.jpg |
| Silhuett: Madoqua kirkii | Kai Caspar | **CC0**. PhyloPic API. | vektor | samma | https://www.phylopic.org/images/0498d64e-cc5f-4bd6-b385-e7dbb19355b3 |
| Silhuett: Neotragus pygmaeus (dvärgantilop) | Matthew Speight | **CC0**. PhyloPic API. | vektor | samma | https://www.phylopic.org/images/0649c2fd-0b3d-4862-893d-fcb62141c9fc |
| Silhuett: Sylvicapra grimmia (dykare) | upphov saknas i API-svaret [ej kontrollerat] | **CC0**. PhyloPic API. | vektor | samma | https://www.phylopic.org/images/c9aaafb0-bbab-43b7-b2a8-077ae0799b96 |

---

## 8. Hare och kanin mot gnagare

**Ställe i texten:** "Hares and rabbits are on average more than four times
as fast as rodents of their size" (r. 250–251).

| bild | upphov | licens + var den lästes | upplösning | ställe i texten | url |
|---|---|---|---|---|---|
| **Rabbit skeleton at MAV-USP** (Oryctolagus cuniculus) [vy ej granskad] | MAV FMVZ USP / Wagner Souza e Silva | CC BY-SA 4.0 (MAV-mallen). Filsida (wikitext). | 3662×2418. 85 ja / 178 ja | r. 250–251 | https://commons.wikimedia.org/wiki/File:Rabbit_skeleton_at_MAV-USP.jpg |
| **Agouti skeleton at MAV-USP** (Dasyprocta aguti, en gnagare i kaninstorlek) [vy ej granskad] | MAV FMVZ USP / Wagner Souza e Silva | CC BY-SA 4.0 (MAV-mallen). Filsida (wikitext). | 3872×2592. 85 ja / 178 ja | samma; bildar par med kaninen | https://commons.wikimedia.org/wiki/File:Agouti_skeleton_at_MAV-USP.jpg |
| Hare skeleton at MAV-USP. Beskrivningen anger Caprolagus hispidus, vilket bör kontrolleras. | MAV FMVZ USP / Wagner Souza e Silva | CC BY-SA 4.0 (MAV-mallen). Filsida (wikitext). | 3872×2592. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Hare_skeleton_at_MAV-USP.jpg |
| Alaskan Hare Skeleton, Museum of Osteology (stående format) | Polyoutis | CC BY-SA 4.0. Commons API. | 3456×5184. 85 ja / 178 ja | par med Black Rat skeleton | https://commons.wikimedia.org/wiki/File:Alaskan_Hare_Skeleton.jpg |
| **Iepure de câmp alergând.jpg**: fälthare i språng (2021) | NGC 54 | **CC0**. Commons API. | 5184×3888. 85 ja / 178 ja | hararnas fart | https://commons.wikimedia.org/wiki/File:Iepure_de_c%C3%A2mp_alerg%C3%A2nd.jpg |
| Lepus europaeus (running) | Hans Hillewaert | CC BY-SA 4.0. Commons API (sökresultat). | 3522×2641. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Lepus_europaeus_(running).jpg |
| Microtus agrestis 01 (åkersork, Spanien 2010) | David Perez | **CC BY 3.0**. Commons API. | 3872×2592. 85 ja / 178 ja | gnagaren | https://commons.wikimedia.org/wiki/File:Microtus_agrestis_01_by-dpc.jpg |
| Bank vole (Clethrionomys glareolus), Drenthe | Charles J. Sharp | CC BY-SA 4.0. Commons API. | 6216×4144. 85 ja / 178 ja | samma | https://commons.wikimedia.org/wiki/File:Bank_vole_(Clethrionomys_glareolus)_Drenthe.jpg |
| 3D: Lepus europaeus (fälthare), skalle | Mammal Research Institute PAS | CC BY. Sketchfab API. | 3D | par med sorkens skalle (avsnitt 6) | https://sketchfab.com/3d-models/a0935e3129364d7082eef6006095a39a |
| 3D: Oryctolagus cuniculus, skalle | Museu de Ciències Naturals de Barcelona | CC BY. Sketchfab API. | 3D | samma | https://sketchfab.com/3d-models/6640c63cf58341758e99255cec1a8976 |
| Silhuetter: Lepus europaeus / Oryctolagus cuniculus | Ferran Sayol | **CC0**. PhyloPic API. | vektor | samma | https://www.phylopic.org/images/9ab9aa41-a1b2-4def-84e9-b86de786064a ; https://www.phylopic.org/images/ad7d2a9d-ef0d-46f2-895d-7c67bb8e6355 |
| Silhuett: Microtus arvalis | Titouan Montessuit | CC BY 4.0. PhyloPic API. | vektor | samma | https://www.phylopic.org/images/975b0734-0a15-48e6-b00d-cf27b2de2285 |
| Silhuett: Myodes glareolus | upphov saknas i API-svaret | **CC0**. PhyloPic API. | vektor | samma | https://www.phylopic.org/images/f7d6d04c-73fa-4bf3-8c94-48134e6857b9 |

---

## 9. Övriga silhuetter (PhyloPic) för storleksjämförelser

Alla licenser lästes i PhyloPic API (`_links.license`, build 564) och alla
bilderna är vektorer.

| art | upphov | licens | url |
|---|---|---|---|
| tamkatt (Felis lybica-silhuett, sökt som Felis catus) | Margot Michaud | CC0 | https://www.phylopic.org/images/08db8ea0-95b9-4729-8bdb-ee03f86f8464 |
| Felis silvestris | Ferran Sayol | CC0 | https://www.phylopic.org/images/cc22d71c-a014-41a9-aaf1-5f2cffad6121 |
| Rattus norvegicus | Arcadia Science | CC0 | https://www.phylopic.org/images/6b8ecf3f-a5c2-4ca4-adbc-1c7280c380d4 |
| Rattus norvegicus | Ryan Cupo | CC0 | https://www.phylopic.org/images/53f8f372-adc0-4247-bc66-0075e241fc95 |
| häst (Equus ferus przewalskii) | Andy Wilson | CC0 | https://www.phylopic.org/images/9f550f9e-b8df-43c4-9f00-396548507424 |
| uroxe/nötkreatur (Bos primigenius) | Ivan Iofrida | CC BY 4.0 | https://www.phylopic.org/images/0ebe16cb-4c74-4c77-9643-9e531a0840cc |
| Mus musculus | Matthew Schmitz | CC0 | https://www.phylopic.org/images/11ccace5-9ad4-409b-97fe-9320058280c7 |
| (rangordnas sist) Rattus norvegicus | Maija Karala | **CC BY-NC-SA 3.0, olämplig (NC)** | https://www.phylopic.org/images/828a8d15-6aa9-41ab-85a3-e9e06c0f1945 |
| (rangordnas sist) Giraffa | Cathy | **CC BY-NC-SA 3.0, olämplig (NC)** | https://www.phylopic.org/images/75d59e42-a606-4f26-b648-46d1098d99fa |

---

## 10. Figurer under CC BY i kapitlets egna källor

Dessa går att återge eller rita om med kreditering. Licensen lästes i Europe
PMC:s fulltext-XML för varje artikel.

| källa (bibnyckel) | figur | licens | ställe i texten | url |
|---|---|---|---|---|
| Seymour & Snelling 2025, J Exp Biol, doi 10.1242/jeb.251092 (`seymour-2025`) | **Fig. 1:** giraffe, eland och "elaffe" i skala med hjärtats läge. **Fig. 2:** vänster kammares kostnad mot hjärtats höjd. **Fig. 3:** giraffen dricker. | CC BY 4.0 ("Open Access ... Creative Commons Attribution License"; © 2025 The Company of Biologists) | figur 21-8, r. 348–352 | https://doi.org/10.1242/jeb.251092 (PMC12582410) |
| Danowitz m.fl. 2015, R Soc Open Sci, doi 10.1098/rsos.150393 (`danowitz-2015`) | **Fig. 1:** okapins C3 i fyra vyer. **Fig. 2/5:** C3 hos alla giraffdjur. **Fig. 3:** giraffens C3. | CC BY 4.0 | r. 339–340 | https://doi.org/10.1098/rsos.150393 (PMC4632521) |
| Dick & Clemente 2017, PLoS Biol, doi 10.1371/journal.pbio.2000473 (`dick-2017`) | **Fig. 2:** EMA och hållning, hukande mot upprätt. **Fig. 3:** kattdjurens ledvinklar över storlek. **Fig. 4:** toppfart mot massa. | CC BY | r. 71–85 | https://doi.org/10.1371/journal.pbio.2000473 (PMC5226675) |
| Hutchinson 2021, J Exp Biol, doi 10.1242/jeb.217463 (`hutchinson-2021`) | **Fig. 2:** extremiteter längs kontinuumet från löpare till tunga jättar (bilder av Oliver Demuth). **Fig. 3:** EMA mot massa. | CC BY 4.0 | r. 79–81 | https://doi.org/10.1242/jeb.217463 (PMC8214834) |
| Morales-García m.fl. 2021, Commun Biol, doi 10.1038/s42003-021-01757-3 (`moralesgarcia-2021`) | **Fig. 2:** landmärkt käke och momentarmar. **Fig. 3/6/7:** käkform och kost. | CC BY 4.0 | r. 174–177 | https://doi.org/10.1038/s42003-021-01757-3 (PMC7902851) |
| Tennant & MacLeod 2014, PLoS ONE, doi 10.1371/journal.pone.0112035 (`tennant-2014`) | **Fig. 2/5:** modellerade konturer av mellankäken längs axlarna (inga namngivna arter) | CC BY (läst både på PLOS och i Europe PMC) | r. 145–147 | https://doi.org/10.1371/journal.pone.0112035 |
| Kilbourne & Hoffman 2013, PLoS ONE, doi 10.1371/journal.pone.0078392 (`kilbourne-2013`) | **Fig. 1:** kostnaden att svinga benet. **Fig. 4/6:** benlängd mot massa. | CC BY | r. 64–66, 262–263 | https://doi.org/10.1371/journal.pone.0078392 |
| Bonnan m.fl. 2016, PLoS ONE, doi 10.1371/journal.pone.0149377 (inte citerad i kapitlet) | **Fig. 1:** XROMM-uppställning för gående råttor. **Fig. 4:** benmodeller under en stegcykel (hukande framben). | CC BY (läst på PLOS och i Europe PMC) | r. 74–77 | https://doi.org/10.1371/journal.pone.0149377 |
| Varela-Lasheras m.fl. 2011, EvoDevo, doi 10.1186/2041-9139-2-11 (`varelalasheras-2011`) | **Fig. 1:** sengångarnas halskotor. **Varning:** fig. 3–4 innehåller material "Reproduced with permission" och omfattas inte av CC BY. | CC BY 2.0 | r. 333–337 | https://doi.org/10.1186/2041-9139-2-11 |
| Campione & Evans 2012, BMC Biol, doi 10.1186/1741-7007-10-60 (`campione-2012`) | figurerna inte genomgångna [ej kontrollerat] | CC BY (Europe PMC-metadata) | r. 66–69 | https://doi.org/10.1186/1741-7007-10-60 |

---

## 11. Källor som prövades med litet utbyte

- **Smithsonian Open Access** (API med DEMO_KEY): NMNH Mammals har
  CC0-bilder i hög upplösning, omkring 5 500×4 400 px, av giraffskallar,
  Taurotragus oryx, Madoqua och Neotragus. Exempel:
  http://n2t.net/ark:/65665/3d99953fd-7dc5-4a4b-815a-4679762aafa8
  (giraffskalle, hane, 5715×4392). Vad bilderna visar (vy, etiketter) är
  ej granskat. De kan bli en CC0-väg till framtandsbågen om det finns vyer
  underifrån.
- **NHM London Data Portal:** sökningarna på Taurotragus, Giraffa, Madoqua
  och Felis catus gav nästan bara skannade sidor ur accessionsregistret
  (CC BY 4.0). Där fanns inga användbara föremålsfoton.
- **MorphoSource:** API:t gav tre CT-serier av råttskallar men inga
  licensfält. Det kontrollerades inte vidare [ej kontrollerat].
- **iNaturalist och Flickr** söktes inte direkt. Flickr-bilderna ovan nås
  via Commons, där FlickreviewR har bekräftat licensen.
- **USFWS och NPS:** inget relevant hittades i den här vinkeln. Sökningen
  var inte uttömmande.
