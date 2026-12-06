# 07–12 Konstgjort liv — stomme till underlag

*Ersatt 6 december 2026 av en underlagsfil per kapitel (`07-automata.md` …
`12-open-questions.md`), där varje rad är kontrollerad mot källorna och det
som var fel här är rättat. Stommen står kvar som historik, inte som underlag.*

*Sammanställt 5 december 2026. **Stomme, inte underlag:** listan är skriven
ur allmän kunskap och är inte kontrollerad mot källorna. Varje rad ska
verifieras (författare, år, titel, publikation) i ett forskningspass innan den
får bära något, och källorna läggas i `bok-egen.bib`. Delas upp i en fil per
kapitel när passet är gjort.*

Genomgående fråga för del II: vad ville de olika traditionerna förstå, och var
står nep-process bland dem? Modellen hör mindre till ALife-traditionen av
digital evolution (Tierra, Avida) än till ekologins individbaserade modeller
och vegetationsmodellerna — men med ALife:s ambition att låta mönstren uppstå.

## 07 Maskiner som gör sig själva

- John von Neumann: den självreproducerande automaten, föreläsningar 1948–49;
  postumt *Theory of Self-Reproducing Automata*, red. Arthur Burks (1966).
  Stanisław Ulam föreslog cellrutnätet.
- John Conways *Game of Life*, populariserat av Martin Gardner i *Scientific
  American* oktober 1970. Glidare, kanoner, universell beräkning.
- Christopher Langton: självreproducerande slingor (1984); "Computation at the
  edge of chaos" (1990); arrangören av den första ALife-konferensen, Los
  Alamos 1987, där begreppet *artificial life* fick sin programförklaring.
- Stephen Wolfram: de elementära cellautomaterna (1983–84), *A New Kind of
  Science* (2002).

## 08 Evolution i datorn

- John Holland: genetiska algoritmer, *Adaptation in Natural and Artificial
  Systems* (1975).
- Richard Dawkins: biomorferna i *The Blind Watchmaker* (1986) — urval med
  människan som miljö.
- A. K. Dewdney: *Core War* (Scientific American 1984).
- Thomas Ray: *Tierra* (1991), självkopierande maskinkod som tävlar om
  processortid och minne; parasiter uppstod.
- Avida (Adami, Ofria, Brown, 1990-talet); Lenski, Ofria, Pennock & Adami,
  "The evolutionary origin of complex features", *Nature* 2003.

## 09 Kroppar, hjärnor och flockar

- Valentino Braitenberg: *Vehicles* (1984) — enkla kopplingar som ser ut som
  avsikt.
- Craig Reynolds: *Boids*, SIGGRAPH 1987. **Används i modellen** (flockningen,
  `docs/synens-axlar.md` §11) — kapitlet kan knyta an till del III.
- Karl Sims: "Evolving virtual creatures", SIGGRAPH 1994.
- Larry Yaeger: *PolyWorld* (1994) — varelser med neurala nät, syn och
  metabolism i en värld med föda. **Närmast släkt med nep-process faunas
  uppbyggnad** (nät som hjärna, genom med vikter och drag).
- Framsticks (Komosinski och Ulatowski, från 1996).
- Neuroevolution: NEAT (Stanley & Miikkulainen 2002).

## 10 Ekologin i datorn

- Lotka (1925) och Volterra (1926): ekvationerna för rovdjur och byte —
  populationen som tal, inte individer.
- Skogens luckmodeller: JABOWA (Botkin, Janak & Wallis 1972), FORET
  (Shugart) — träd för träd.
- Den individbaserade vändningen: Huston, DeAngelis & Post (1988),
  DeAngelis & Gross (red., 1992), Grimm & Railsback, *Individual-based
  Modeling and Ecology* (2005).
- Daisyworld: Watson & Lovelock (1983) — reglering utan avsikt.
- Sugarscape: Epstein & Axtell, *Growing Artificial Societies* (1996).
  Echo: Holland, *Hidden Order* (1995).
- ODD-protokollet: Grimm m.fl. (2006, uppdaterat 2010 och 2020) — hur en
  individbaserad modell beskrivs. Mönsterorienterad modellering: Grimm m.fl.
  *Science* 2005. **Knyter an till del I** (metoden).
- Vegetationsmodellerna och ekosystemmodellerna som nep-process lånar ur:
  CENTURY (Parton 1987), LPJ (Sitch m.fl. 2003), MODIS MOD17 (Running & Zhao,
  `running-2015` i refs), BASGRA (`hoglind-2016` i refs), FAO:s grödmodeller.
- Madingley-modellen, en allmän ekosystemmodell för hela jorden (Harfoot
  m.fl. 2014), och Purves m.fl., "Time to model all life on Earth", *Nature*
  2013. **Den närmaste jämförelsen** för en bok om en ekologisk helhetsmodell.

## 11 Spelen

- *SimEarth* (1990) och *SimLife* (1992), Maxis.
- *Creatures* (Steve Grand, 1996): neurala nät och biokemi i husdjur.
- *Spore* (2008): evolution som berättelse snarare än process.
- Senare: *Species: Artificial Life, Real Evolution*, *The Bibites*,
  *Equilinox*; *Dwarf Fortress* för procedurellt genererad värld och historia.
- Kopplingen till del I, kapitel 02: vad spelen offrar för spelbarheten.

## 12 Öppna frågor

- Bedau m.fl., "Open problems in artificial life", *Artificial Life* 2000.
- Öppen evolution (open-endedness): Stanley och Lehman, *novelty search* och
  *Why Greatness Cannot Be Planned* (2015); tidskriftsnumret om
  open-endedness i *Artificial Life* (2019).
- Kontinuerliga cellautomater: Lenia (Bert Chan, 2019); växande neurala
  cellautomater (Mordvintsev m.fl., *Distill* 2020).
- Var nep-process ställer sin fråga: inte "kan liv uppstå", utan "räcker
  verklighetens mekanismer, rätt skalade, för att ett ekosystem ska bära sig".

## Att göra i forskningspasset

1. Verifiera varje rad och hämta fria källor (pdf) där det går.
2. Lägg posterna i `bok-egen.bib`.
3. Skriv underlaget per kapitel enligt mallen, med "I allmänhet" i stället
   för "I naturen" och med en rad per kapitel om var nep-process står.
