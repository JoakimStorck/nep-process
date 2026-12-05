# 28 Med AI som medarbetare — underlag

*Sammanställt 5 december 2026, läget vid 0417. **Endast fakta ur repot**,
inga omdömen: författaren skriver kapitlet i egen röst. Källor: `git log`
(696 commits), `patches/` (arkivet, ignoreras av git), CLAUDE.md,
KRONIKA.md, commitmeddelanden. Räkningarna kan göras om med kommandona
som anges.*

## Kapitlets bärande fråga

(Författarens att formulera.) Underlaget ger det som går att belägga i repot
om hur arbetet har gjorts: tre arbetslägen som syns i spåren, vilka regler
som uppstod ur vilka händelser, och vad som inte syns.

Kapitlet har inga avsnittsrubriker i `kapitel/28-med-ai.tex`. Underlaget är
ordnat efter period.

---

## 28.1 Februari–april: inget spår av AI i repot

**Vad repot visar.**
- 49 commits, 9 februari – 8 april 2026 (februari 27, mars 2, april 20).
- Författaren är projektets ägare i alla. Två commits har GitHub som
  committare (bland dem "Merge pull request #1 from
  …/genotype-phenotype-separation", 21 februari).
- Committitlarna är på engelska ("First functional version", "Added first
  functional genetics", "Body numerical guards (finite checks + clamps)").
  Den 5 april finns ett långt meddelande på svenska ("Biologisk logik
  Svältmekanismen fick sin slutliga form …"). Samma dag och 6–8 april
  titlar som "Complete manifesto phase 0: organism store and grid
  foundation", "Complete phase 1: world passes, abiotic module, and grid
  harmonization", "Start phase 1.5 world architecture …".
- Inga `Co-Authored-By`-rader. Inga patchfiler från perioden i `patches/`.

**Vad repot inte visar.** Om och hur AI användes under perioden. Underlaget
påstår ingenting om det.

## 28.2 Juli–augusti: patchfiler från en sandlåda

**Vad repot visar.**
- 248 commits, 28 juli – 13 augusti (juli 82, augusti 166). Alla med ägaren
  som författare och committare. Inga `Co-Authored-By`-rader.
- Titlarna är på svenska från 28 juli. 79 commits 28 juli – 1 augusti har
  titlar som börjar med "Commit: " ("Commit: Ersätt den kvadratiska
  geometrin med hex", "Commit: Slut näringskretsloppet").
- **`patches/`** har 239 filer: numrerade patchar 0005–0199, en serie
  1000–1016 (viewern), serien 7001–7024 (Steg 7, geologin och vattnet),
  några `.diff` och utkast (`UTKAST-tvastegsval-vatten.patch`). Filernas
  datum ligger 28 juli – 13 augusti, utom tre från december
  (bland dem `provat-sallskapsbehovet-2026-12-04.diff`, ett prövat och inte
  infört försök).
- **23 filer** har huvudet `From: Claude <claude@anthropic.com>`, i formen
  som `git format-patch` skriver (`From <hash> Mon Sep 17 00:00:00 2001`,
  `Subject: [PATCH] Commit: …`). Datumraderna ligger 29–31 juli 2026.
  Filerna: 0053–0075 (växternas livscykel, rotarean, näringens ekonomi,
  fröaxeln, instrumenteringen, faunans åldrande, betningen, bildrutorna).
  De övriga filerna är rena diffar utan avsändare.
  Räkna: `grep -l '^From: Claude' patches/* | wc -l`.
- Ett exempel på ett sådant meddelande (0054): "FÖRSTA I EN SERIE OM TRE
  (0054–0056). Underlag: docs/vaxternas-livscykel.md." följt av en
  förklaring av vad som var fel och varför.
- **KRONIKA.md talar om två maskiner**: "sandlådan" (tio förekomster),
  också "utvecklingsmiljön" och "utvecklingssandlådan", mot
  "referensmaskinen", "tolvkärningsmaskinen" och senare "den här maskinen".
  Belagda skillnader:
  - "Sandlådan har en kärna" (0117).
  - "Sandlådan hinner inte en giltig körning … 40 000 tick tar tjugo
    minuter" och "Sandlådan hinner inte fram till jämvikt inom sin
    tidsgräns" (sektioner om alignment och jämviktssådden).
  - Kompileringen gav 2,12 gånger "i utvecklingsmiljön" och 1,27 på
    referensmaskinen (0118): "Kvoter mellan njit och numpy bär alltså inte
    mellan maskiner."
  - Uppstarten 135 s i sandlådan (0199) mot 40,8 s "på den här maskinen"
    (september).
  - Banans sista bit skilde mellan "sandlådan med en kärna och den här
    maskinen med 24" (0204).
- **Överlämningen.** Planen fick 29 juli ett avsnitt "Överlämning — läget i
  Steg 4", med inledningen "Skrivet för att tråden ska vara utbytbar.
  Uppdatera när något av nedanstående ändras." (står kvar i KRONIKA.md).
- Juliplanen (överst i KRONIKA.md) säger "vi": "Arkitekturen rör sig åt rätt
  håll", "Vi behöver inte spekulera …".

**Vad repot inte visar.** Vilket verktyg eller vilken modell som skrev de
patchfiler som saknar avsändare; hur patcharna överfördes och tillämpades
(commitsen bär ägaren som författare); hur sandlådan var uppbyggd utöver
det KRONIKA nämner (en kärna, en tidsgräns).

## 28.3 Från 19 september: Claude Code direkt i trädet

**Vad repot visar.**
- 399 commits, 19 september – 5 december. **Alla bär en
  `Co-Authored-By`-rad**; ingen commit efter 19 september saknar den.
- Per modell (`git log --format='%ad|%(trailers:key=Co-Authored-By,valueonly)'`):

| modell i raden | commits | period |
|---|---|---|
| Claude Opus 5 | 63 | 19–21 september |
| Claude Opus 5.5 | 335 | 22 september – 5 december (september 47, oktober 5, november 70, december 213) |
| Claude Fable 5.2 | 1 | 30 november ("Rapport: floran under 500 år (slutlig)") |

- **Första commiten** (4e6a39a, 19 september, Opus 5): "Arbetsordningen i
  CLAUDE.md; patcharkivet ut ur roten". Meddelandet: "CLAUDE.md tas in som
  instruktion för arbetet i trädet. Mot repot rättat på tre punkter", bland
  dem att "det andra exemplet, buffertåteranvändning i tillväxtskalet, gick
  inte att hitta i TODO.md eller git-loggen och är struket", och att
  uppstarten anges som de 135 s som mättes i sandlådan, "inte ommätt här".
  Patchfilerna flyttades till `patches/`.
- **CLAUDE.md:s commitkonvention**: "Claude committar direkt i trädet — ingen
  diffleverans, inga meddelandefiler vid sidan av."
- **Titlarna:** 217 numrerade (`0201: …` till `0417: …`), 182 onumrerade.
  De onumrerade bär prefix som "Dokument:" (33), "Mätning:" (28),
  "Förslag:" (19), "Beslut:" (16), "Källor:" (15), "Mätt:" (13),
  "Falsifierat:" (6), "CLAUDE.md:" (5), "Rapport:" (3).
- **Rytmen:** 26 + 26 commits 19–20 september; 5 commits 10 oktober; sedan
  ingenting till 28 november; 61, 62 och 50 commits 3, 4 och 5 december.
- **"Användaren" i dokumenten.** Grunddokumenten, TODO och KRONIKA kallar
  ägaren "användaren" och daterar hans beslut ("användarens beslut 3
  december", "Användaren 4 december: betande djur står i princip stilla
  …"). Förekomster: KRONIKA 74, synens-axlar 26, varldens-skala 26, floran
  23, TODO 21, bilden 14, geologin 11.
- **Beslut och förslag är skilda i texten.** Ett förslag står som *Förslag*
  tills det beslutas; beslut får egna commits ("Beslut och plan: bilden i
  realtid (P9 …)", 2 december; "Beslut: världen är en planet …", 3
  december). TODO har en tabell "Beslut som väntar på användaren".
- **Idéer hålls isär.** `ideer/maiarna.md` (2 december) börjar: "Idédokument,
  skrivet 2 december 2026 efter ett samtal. Det här är varken plan eller
  sanning." Samma dag fick CLAUDE.md regeln om `ideer/`.
- **Maskinen.** `docs/bilden.md` 9.13 beskriver arbetsstationen: AMD Raphael
  (inbyggd grafik) som driver skärmen och RTX 5060 Ti som inte gör det;
  Firefox kan läggas på NVIDIA-kortet med PRIME. Sidan prövas "här" med
  Firefox utan fönster över WebDriver BiDi (`webbprov.py`, 0304), eftersom
  maskinen saknar node.

**Vad repot inte visar.** Samtalen; vem som föreslog vad, utom där
dokumenten säger "användaren" eller "förslag"; hur lång tid varje patch tog
att ta fram; avvisade förslag som aldrig skrevs ned.

## 28.4 Regler som uppstod ur händelser

Ur CLAUDE.md, med händelsen bakom (där den går att belägga):

| regel i CLAUDE.md | händelsen | belägg |
|---|---|---|
| "Mät före bygg … Amdahl-räkningen hade gått att göra i förväg" | 0117: parallelliseringen en procent långsammare på tolv kärnor, tillbakadragen 4 augusti | KRONIKA 0118–0119 |
| "Prestandabeslut fattas på mätningar gjorda här, i realistisk skala"; mikrobenchfynd från utvecklingssandlådan "billiga att ompröva på den här maskinen" | njit 2,12× i utvecklingsmiljön mot 1,27× på referensmaskinen | KRONIKA 0118 |
| Bitprovet mot HEAD; "vid minsta tvivel även sluttillståndets arrayer bitvis" | banan berodde på kärnantalet i sista biten (fastmath, parallella loopar); bitprovet görs med en tråd | KRONIKA 0204 |
| Numret i committiteln, "det tål omskrivning, vilket hashen inte gör" | numreringen avslutad och återinförd samma dag | commits 4e6a39a, 0e27ceb (19 september) |
| "Numba-cachen bakar in importerade konstanter … Symptomet 1 december var en näringsläcka i takt med florapasset" | en ändring av `NUTRIENT_PER_KG_LABILE` i `phenotype.py` läste kärnan inte, eftersom cachen bara ogiltigförklaras när kärnans egen fil ändras | commit e07c4a8 |
| "Varje fält har exakt en ägare; inget fält har två skrivare. Slotindex återanvänds, organism-id aldrig" | juli: "Ge flora och fauna en gemensam organism-id-rymd", "Gör gestationens ägarskap entydigt och envägs"; 0251 spegeln mellan kropp och store vid födseln | git log 28 juli; KRONIKA 0251 |
| "Lägga till nya världsfält eller pooler utan konsument ('write-only-ytan')" förbjudet | juliplanen: `nutrient` allokerat och orört, `transport_pass()` returnerar noll | KRONIKA, juliplanen Del B |
| `ESTABLISH_CROWD` är protes; tas bort sist, en ändring per körning | den saknade underhållsrespirationen | CLAUDE.md, floran 10 |
| Kroppens två vägar: `Body.step` äger semantiken, kärnan ska ge samma bitar; "bitprovet mot sig själv ser inte en ändring som bara gjorts i den ena" | 0405–0407, kroppen i numbakärna | commit a0b8ba3 (5 december) |
| TODO är planen, KRONIKA historiken | TODO.md hade vuxit till 9 700 rader, "planen framåt gick inte att läsa ut" | commit aa7943a (29 november) |
| Ett grunddokument per område; "revidera på plats, skriv inte ett nytt dokument bredvid" | tolv dokument arkiverades, 92 hänvisningar flyttades | commit 4abfd42 (25 september) |
| `refs/` med fulltext och namnregel; tal ur källa märks med var de står | källor som inte gick att kontrollera | commits 85a304c m.fl. (28 november) |
| Rökprovets tidsåtgång och "långkörningar startas i bakgrunden med nohup" | uppstarten uppmätt "på den här maskinen" | commits 9ea8522, aa62e8a (19 september) |
| "Rör aldrig omkringliggande kod 'i förbifarten' — följdrättelser är egna patchar"; "instrumentering och dynamikändring blandas aldrig" | (ingen enskild händelse belagd i repot) | CLAUDE.md |

**Fakta om CLAUDE.md själv:** 168 rader; 17 commits har ändrat filen mellan
19 september och 5 december (`git log -- CLAUDE.md`).

## Frågor författaren kan vilja besvara i kapitlet

1. Hur arbetade du i februari–april? Repot säger ingenting om verktyg.
2. Vad var "sandlådan" och "utvecklingsmiljön"? Hur kom patchfilerna till
   dig, och hur tillämpade du dem? Varför bär 23 av dem `From: Claude` och
   resten ingen avsändare?
3. Varför blev det patchfiler i juli–augusti och direkt arbete i trädet från
   19 september? Vad hände under pauserna (augusti–september, oktober–november)?
4. Var CLAUDE.md skriven före 19 september, och av vem? Commiten säger att
   den "tas in" och rättades mot repot.
5. Hur fördelades rollerna: vem föreslog mekanismer, vem beslöt, vem mätte?
   Dokumenten skiljer *Förslag* från *Beslutat* och daterar "användarens"
   beslut. Stämmer den bilden?
6. Vilka misstag gjorde AI:n som du minns, och vilka fångades av reglerna
   (bitprovet, invarianterna, mät före bygg)?
7. Vilka av reglerna i CLAUDE.md skrev du själv, och vilka föreslogs?
8. Hur upplevde du skillnaden mellan modellversionerna (Opus 5, Opus 5.5,
   den enda Fable-commiten)? Repot visar bara namnen.
9. Vad betyder det att dokumenten kallar dig "användaren"? Vill du behålla
   det ordet i boken?
10. Skurarna i december (50–62 commits om dagen): hur såg en arbetsdag ut?
    Hur mycket granskade du av varje patch?
11. Maiarna, en idé om varelser med en språkmodell som hjärna, uppstod "efter
    ett samtal" 2 december. Vill du knyta den till kapitlet?
12. Den här boken: underlaget i `book/underlag/` sammanställs av AI, texten
    skrivs av dig. Vill du säga det i boken, och hur?
13. Utanför repot: Claude Code för minnesfiler om projektet i
    `~/.claude/projects/` (inte en del av repot, inte sammanställda här). Vill
    du nämna dem?

## Figurer

| id | figur | typ | underlag i repot | läge |
|---|---|---|---|---|
| 28.1 | Commits per vecka, färgade efter arbetsläge (inget spår / patchfiler / Co-Authored-By per modell) | diagram | `git log` med trailers | går att göra |
| 28.2 | Huvudet på en patchfil från juli (`From: Claude`, `Subject: [PATCH] Commit: …`) | faksimil | `patches/0054-rotarean-och-naringens-ekonomi.patch` | finns |
| 28.3 | Ett commitmeddelande från december med mekanism, mätning och `Co-Authored-By` | faksimil | t.ex. 0263 eller 0398 | finns |
| 28.4 | CLAUDE.md:s rubriker som "kontrakt" | faksimil | CLAUDE.md | finns |

## Källor i kapitlet

Bara repot: `git log`, `patches/`, CLAUDE.md, KRONIKA.md, TODO.md,
`ideer/maiarna.md`, `docs/bilden.md` 9.13. Inga externa källor används i
underlaget. Om kapitlet ska säga något allmänt om AI i programmering eller
forskning behövs källor som inte finns i refs/.
