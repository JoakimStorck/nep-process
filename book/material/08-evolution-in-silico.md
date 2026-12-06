# 08 Evolution i datorn — underlag

*Sammanställt 6 december 2026. Underlag, inte sanning. Källorna verifierade
mot webben 6 december 2026; se bib-posternas note-fält.*

Bib-posterna ligger i `book/book-extra.bib` (införda 6 december; kontrollsidan i fältet `verifiedat`, inte i
`references.bib`). Märket **[ej verifierat]** betyder att uppgiften inte har
belagts i det här passet och inte får bära något i kapitlet förrän den är
kontrollerad. Där källans egen text har lästs anges sida eller avsnitt; där
bara den bibliografiska posten är kontrollerad står "(post)".

## Kapitlets bärande fråga

Vad händer när man sätter variation, arv och urval i en dator? Läsaren ska
förstå tre svar som bygger på varandra: den genetiska algoritmen, där
programmeraren bestämmer vad som är bra; biomorferna, där en människas öga
bestämmer; och Tierra och Avida, där ingen bestämmer — där det som kopierar
sig bäst helt enkelt blir fler. Den sista skillnaden, mellan *artificiellt*
och *naturligt* urval, är den som nep-process ärver.

---

## 8.1 Genetic algorithms

**I allmänhet.**

- **Tanken är lika gammal som datorn.** Under 1940- och 1950-talen tycks
  idén att låta en dator evolvera något ha uppstått oberoende så många som
  tio gånger (`taylor-2015`, s. 1, efter D. B. Fogel). Alan Turing beskrev
  1950 en lärande maskin med mutationer och drog uttryckligen parallellen
  till evolutionen (`taylor-2015`, s. 1).
- **Barricelli i Princeton.** De första verkliga försöken gjordes av Nils
  Aall Barricelli i von Neumanns grupp vid Institute for Advanced Study i
  Princeton 1953–1956. Han använde en endimensionell cellautomat av tal och
  såg samlingar av tal som kopierade sig själva — han kallade dem
  "symbioorganismer" — samt korsning mellan dem, parasitism och
  självunderhåll (`taylor-2015`, s. 1–2; `barricelli-1962`, post). Det är
  samma maskin och samma korridor som i kapitel 7. Den italienska uppsatsen
  från 1954 i *Methodos* (s. 45–68) är **[ej verifierad]** till band och
  nummer och står inte i bib-filen.
- **Genetikerna.** Alex Fraser i Australien simulerade 1957 genetiska system
  med urval på en automatisk räknemaskin, för genetikens egen skull
  (`fraser-1957`, post: *Australian Journal of Biological Sciences* 10:
  484–491; innehållet bara känt genom titeln).
- **Optimeringen tar över.** Från mitten av 1950-talet till mitten av
  1980-talet gällde det mesta av arbetet evolution som praktiskt verktyg för
  optimering, inte Barricellis och von Neumanns större frågor
  (`taylor-2015`, s. 2). De tyska evolutionsstrategierna (Rechenberg,
  Schwefel) och den amerikanska evolutionära programmeringen (L. J. Fogel,
  Owens och Walsh, 1966) hör hit: **[ej verifierade i det här passet —
  allmän kunskap, källa behövs; förslag: Mitchell 1996, kap. 1, eller
  D. B. Fogel (red.) 1998, *Evolutionary Computation: The Fossil Record*]**.
- **John Holland.** Holland tog 1959 vid University of Michigan vad som
  "arguably" var en av världens första doktorsexamina i datavetenskap och
  stannade vid universitetet i mer än femtio år (`forrest-2016`, s. 58).
  Han kom ur cybernetikens generation — von Neumann, Wiener, Ashby, Turing —
  och hans mål var en allmän teori för *anpassning*, sporrad av hans egna
  datormodeller av inlärning och av läsningen av R. A. Fishers *The
  Genetical Theory of Natural Selection* (s. 58–59). Att Arthur Burks, von
  Neumanns redaktör, var hans handledare är **[ej verifierat]**.
- **Algoritmen.** De genetiska algoritmerna uppfanns på 1960-talet
  (`forrest-2016`, s. 59; den tidiga uppsatsen är `holland-1962`, post) och
  fick sin samlade form i *Adaptation in Natural and Artificial Systems:
  An Introductory Analysis with Applications to Biology, Control, and
  Artificial Intelligence*, University of Michigan Press 1975
  (`holland-1975`; nyutgåva MIT Press 1992). Kännetecknen: sökning med en
  hel *population* av kandidater, slump i urvalet, och *korsning* mellan
  individer som den avgörande operationen (`forrest-2016`, s. 60). I den
  vanliga formen är varje kandidat en sträng av bitar, ett mått på
  duglighet (fitness) avgör vilka som får avkomma, och avkomman bildas genom
  korsning och enstaka mutationer [allmän kunskap — källa behövs; förslag:
  `mitchell-1996`, kap. 1, post kontrollerad men texten inte läst].
- **Byggstenarna.** Hollands bärande idé var att bra lösningar hittas i
  etapper: först byggstenar (building blocks), mängder av egenskaper som
  tillsammans ger duglighet, sedan korsningar som sätter ihop dem till
  bättre individer. Hans exempel ur biologin var citronsyracykeln, som är
  bevarad genom nästan allt levande (`forrest-2016`, s. 59).
- **Utforska eller utnyttja.** Han formulerade avvägningen som en
  "tvåarmad bandit": en spelautomat med två armar med okänd utdelning — hur
  fördelar man dragen? Hollands svar var att den arm som ser bäst ut ska få
  något mer än exponentiellt fler drag än den sämre, och att en population
  under urval gör just detta med sina byggstenar, underförstått och utan att
  någon för statistik ("implicit parallelism") (`forrest-2016`, s. 59–60).
  Hur väl detta beskriver vad genetiska algoritmer faktiskt gör är
  omstritt (s. 60).
- **Bron till kapitel 7.** Langton skrev sina uppsatser vid Hollands
  institution i Ann Arbor (`langton-1984`, `langton-1986`, adressraderna),
  och det var en genetisk algoritm som Packard och sedan Mitchell, Hraber
  och Crutchfield använde för att pröva "kaosets kant" (`mitchell-1993`).
  Holland var senare med och grundade Santa Fe Institute i mitten av
  1980-talet (University of Michigans minnesord, enligt sökträff:
  **[ej läst i fulltext]**).
- **Vad som saknas i en genetisk algoritm.** Dugligheten är en funktion som
  programmeraren har skrivit. Organismerna tävlar inte med varandra om
  något; de mäts mot en måttstock utifrån. Thomas Ray uttryckte det så att
  organismerna i sådana system inte är fria att uppfinna sina egna
  duglighetsfunktioner (`ray-1991`, inledningen, s. 372).

**Var nep-process står.** Modellen har genom, mutation och arv, men den
har ingen duglighetsfunktion. Ingenstans i koden står vad som är en bra
planta eller ett bra djur; den som får avkomma är den som har levt länge nog
och samlat nog för att få den (kapitel 1: struktur "arises from below
without being written in from above", och "complexity has a cost"). Det
skiljer den från den genetiska algoritmen och placerar den på Tierras sida
om gränsen (8.3). Djurens beslut fattas av ett litet neuralt nät vars
vikter ärvs (kapitel 1; stommen, kapitel 9) — det är neuroevolution utan
facit, och det hör hemma i nästa kapitel.

---

## 8.2 Biomorphs

**I allmänhet.**

- **Boken.** Richard Dawkins *The Blind Watchmaker* kom på Longman i
  september 1986 (332 s., ISBN 0-582-44694-5) och i USA på W. W. Norton
  (`dawkins-1986`; uppgifterna efter `durant-1988` och en anmälan i
  *Nature*). Bokens ärende är att visa att *kumulativt* urval, många små
  steg som vart och ett behålls, kan åstadkomma det som ett enda
  slumpsteg aldrig kan.
- **Vesslan.** Bokens första datorexempel låter en dator "avla" fram
  frasen METHINKS IT IS LIKE A WEASEL ur en slumpsträng genom att i varje
  generation behålla den muterade kopia som liknar målet mest. Det går på
  några tiotal generationer, där ren slump skulle kräva ofattbart lång tid.
  (Sidorna 43–48 och generationstalet — 43 i ett tryckt exempel enligt
  Wikipedia, 64 enligt en annan källa — är **[ej verifierade mot boken]**.)
  Dawkins påpekar själv svagheten: det finns ett mål, och urval i naturen
  har inget.
- **Biomorferna** är svaret på den svagheten. Dawkins skrev programmet i
  Pascal på en Macintosh (Dawkins egen återblick, `dawkins-watchmaker`
  **[webbsida, ingen bib-post]**). En biomorf är en förgrenad trädfigur som
  ritas av en enkel rekursiv regel, en "embryologi", och regeln styrs av
  **nio gener**, vart och ett ett tal (`durant-1988`; Dawkins återblick).
  Alla tänkbara biomorfer är punkter i en niodimensionell "genetisk rymd",
  och närmaste grannar skiljer sig med en enda mutation (`durant-1988`).
- **Urvalet är ögat.** Skärmen visar en förälder och dess muterade
  avkomlingar; människan vid datorn klickar på den hon tycker bäst om, den
  blir förälder till nästa kull, och så vidare generation efter generation
  (Dawkins återblick; `durant-1988`, som kallar det "a form of artificial
  selection"). Det finns inget mål och ingen duglighetsfunktion — bara ett
  godtycke som är konsekvent över generationerna.
- **Vad han fann.** Ur enkla träd kom på kort tid figurer som såg ut som
  något: Dawkins gav dem namn som "swallowtail", "caddis", "scorpion",
  "tree frog" och "fox" (`durant-1988`), och han beskriver hur former "came
  out looking like insects, and flowers and all sorts of things" som "a most
  extraordinary experience" (Dawkins återblick). Den brittiska utgåvan hade
  bara bilderna; den amerikanska såldes med programmet på diskett
  (`durant-1988`).
- **Lärdomen.** Durant sammanfattar: kumulativt urval är gradvist,
  oåterkalleligt och styrt av närmaste fördel, inte av långsiktig nytta
  (`durant-1988`). Biomorferna visar dessutom något om *embryologin*: vilka
  former som alls går att nå beror på hur gener översätts till kropp.
- **Evolverbarhet.** Dawkins tog upp just det vid Langtons konferens i Los
  Alamos 1987, i föredraget "The Evolution of Evolvability" (`dawkins-1989`,
  s. 201–220 i `langton-1989`; sidorna efter referenslistan i `ray-1991`).
  Senare utvidgade han programmet från nio till sexton gener, med gener för
  segmentering och symmetri, vilket öppnade nya formfamiljer; i *Climbing
  Mount Improbable* kom färg, och tillsammans med Ted Kaehler gjorde han
  "arthromorphs" med en leddjurslik embryologi (Dawkins återblick).
- **Efterföljare.** Samma grepp, urval med människan som miljö, förde Karl
  Sims in i datorgrafiken 1991 ("Artificial evolution for computer
  graphics", `sims-1991`, post; innehållet bara känt genom titeln —
  kapitel 9 tar upp Sims).

**Var nep-process står.** Biomorfernas två delar finns i modellen, men med
omvänd tyngd. *Embryologin* — vägen från gener till kropp — är hos Dawkins
en ritregel; i modellen är den fysiologi: plantans gener ställer in hur
kolet fördelas på blad, stam och rot, och kroppen följer av massbalansen
(del III). *Urvalet* är hos Dawkins ett öga; i modellen finns ingen som
väljer. Bilden av landskapet är ett mätinstrument som läser simuleringen
utan att skriva i den (kapitel 2, avsnitt 2.5) — betraktaren får inte avla.

---

## 8.3 Tierra and Avida

**I allmänhet.**

- **Core War.** I maj 1984 beskrev A. K. Dewdney i sin spalt Computer
  Recreations i *Scientific American* ett spel han utvecklat med studenten
  David Jones vid University of Western Ontario: "In the game called Core
  War hostile programs engage in a battle of bits" (`dewdney-1984`, 250(5):
  14–22). Två program skrivna i assemblerspråket Redcode läggs i en
  minnesring med 8 000 adresser; övervakaren MARS (Memory Array Redcode
  Simulator) låter dem utföra en instruktion i taget, och den förlorar som
  tvingas köra en instruktion som inte går att utföra. Exemplen: *Imp*, en
  enda rad (`MOV 0 1`) som kopierar sig själv ett steg framåt i varje drag;
  *Dwarf*, som bombar var femte adress; *Gemini*, som kopierar sig själv
  hundra adresser bort och hoppar dit (`dewdney-1984`, transkription).
  Dewdney nämner som föregångare spelet Darwin av M. Douglas McIlroy vid
  Bell Laboratories, beskrivet i *Software: Practice and Experience* 1972.
  (Uppgiften att Darwin skapades 1961 av Vyssotsky, McIlroy och Morris är
  **[ej verifierad]**.) I Core War finns kamp men ingen mutation: programmen
  skrivs av människor.
- **Coreworld.** Steen Rasmussen och hans kolleger i Los Alamos lät i
  stället slumpen verka i ett sådant minne och studerade vad som uppstod
  (`rasmussen-1990`, *Physica D* 42: 111–134, post: "The coreworld:
  emergence and evolution of cooperative structures in a computational
  chemistry"; simulatorn hette VENUS enligt `levy-1992`). Ray tyckte att de
  började onödigt tidigt i livets historia (`levy-1992`, utdraget).
- **Thomas Ray.** Ray var tropikekolog: doktor i biologi från Harvard, med
  fältarbete i Costa Ricas regnskog, och 1989 biträdande professor vid
  University of Delaware. En tanke från slutet av 1970-talet — en hackare
  vid MIT:s AI-laboratorium hade över ett parti go nämnt att program kan
  kopiera sig själva — vaknade när datorvirusen kom i nyheterna. Kollegerna
  i Delaware var ointresserade. Ray läste handlingarna från den första
  ALife-konferensen, reste till Los Alamos och träffade Langton, Farmer och
  de andra, som varnade honom: maskinkod är för skör, mutationer stoppar
  systemet, det kommer att ta år (`levy-1992`, utdraget i *Whole Earth
  Review*).
- **Maskinen.** Tierra ("jord" på spanska) är en virtuell dator, så att
  varelserna inte kan komma ut i den verkliga (`levy-1992`). Rays egen
  beskrivning (`ray-1991`):
  - Processortid är motsvarigheten till energi och minne till utrymme;
    program som kopierar sig själva tävlar om båda (s. 373–374).
  - "Soppan" är ett minnesblock på 60 000 byte, alltså 60 000 instruktioner
    (avsnittet "Memory allocation").
  - Språket har 32 instruktioner, som ryms i fem bitar, operander
    inräknade; storleksordningen är vald efter den genetiska kodens 64
    kodon och 20 aminosyror (avsnittet "The Tierran language").
  - Hopp adresseras inte med tal utan med *mallar*: instruktionen söker
    närmaste mönster som är komplementärt till dess eget, så som molekyler
    känner igen varandra på ytan. Det gör koden tålig mot mutationer (samma
    avsnitt).
  - "Skivaren" (the slicer) delar ut processortid i tur och ordning;
    "liemannen" (the reaper) börjar döda när minnet är fyllt till 80 procent,
    äldst först, och den som gör fel flyttas uppåt i kön (avsnitten "Time
    sharing" och "Mortality").
  - Mutationer: bitar i hela soppan slås om slumpvis, ungefär en per 10 000
    utförda instruktioner ("kosmisk strålning"), och i högre takt när en
    varelse kopierar sig (avsnittet "Mutation").
- **Förfadern.** Ray skrev en enda varelse för att prova simulatorn: 80
  instruktioner som mäter sin egen längd, begär minne och kopierar sig dit,
  och ingenting annat. Den första kopieringen kostar 839 utförda
  instruktioner och de följande 813 (`ray-1991`, avsnitten "The ancestor"
  och "Results"). "As it turns out, I never had to write another creature"
  (`levy-1992`).
- **Natten den 3 januari 1990.** Ray startade den första körningen på en
  bärbar Toshiba, vid ett bord i sovrummet medan hans hustru sov
  (`levy-1992`).
  Maskinen gjorde 12 miljoner Tierra-instruktioner i timmen (`ray-1991`,
  "Results"). Soppan fylldes på omkring 400 000 instruktioner med ungefär
  375 varelser av storlek 80. Sedan kom mutanterna: först en stam på 79
  instruktioner, sedan allt kortare (`levy-1992`).
- **Parasiterna.** Inom de första miljonerna instruktioner dök en varelse
  på 45 instruktioner upp. Den saknar kopieringsslingan och kan inte
  föröka sig ensam, men i närheten av en värd hittar dess mall värdens
  kopieringskod och kör den. Ray kallar den 0045aaa (namnet är storleken
  plus tre bokstäver) och förhållandet för parasitism (`ray-1991`,
  "Parasites"). Därefter, i hans körningar:
  - värdar som blev *immuna* (vissa stammar av storlek 79), och parasiter på
    51 instruktioner som kom runt immuniteten;
  - *hyperparasiter*: värdar som när en parasit lånar deras kod tar över
    parasitens processor, så att parasiten kopierar värden i stället;
    de drev parasiterna mot utrotning;
  - *sociala* varelser som bara kan kopiera sig i grupp, och *fuskare* som
    utnyttjar dem

  (`ray-1991`, inledningen och "Results"; `levy-1992`). Ingen av dessa
  relationer var inskriven. Varelserna optimerade sig också: kortare
  genom och snabbare kopiering. (Den ofta citerade minsta
  självkopieraren på 22 instruktioner är **[ej verifierad]** i det här
  passet; uppsatsens text var delvis oläslig i den hämtade kopian.)
- **Publiceringen.** "An approach to the synthesis of life" står i
  *Artificial Life II*, red. Langton, Taylor, Farmer och Rasmussen, Santa
  Fe Institute Studies in the Sciences of Complexity, band X,
  Addison-Wesley 1991, s. 371–408 (`ray-1991`; bandnumret X efter uppsatsens
  egen sidfot — somliga källor, också en av Rays egna listor, anger XI).
  Ray skriver att avsikten är att "synthesize rather than simulate life"
  och att målet är något som liknar den kambriska explosionen; det han fick
  kallar han själv en parallell till RNA-världen, långt därifrån (s. 371–372).
  Gabriel Yedid och Graham Bell publicerade 2002 makroevolutionsförsök med
  självkopierande program (`yedid-2002`, *Nature* 420: 810–812, post); att
  systemet var Tierra är **[ej verifierat]** mot texten.
- **Avida.** Chris Adami och C. Titus Brown vid Kellogg Radiation Laboratory
  på Caltech beskrev 1994 "a new tierra-inspired artificial life system":
  varelserna ligger i ett tvådimensionellt rutnät och samverkar bara med
  sina närmaste grannar, så som i en cellautomat, vilket gör systemet
  lättare att fördela på många processorer och gynnar mångfald
  (`adami-1994`, sammanfattningen och inledningen). Charles Ofria är inte
  medförfattare till den uppsatsen; att systemet ritades 1993 av Ofria,
  Adami och Brown står i Wikipedia och är **[ej verifierat]** därutöver.
  Den utförliga beskrivningen av Avida som forskningsplattform är Ofria och
  Wilke 2004 (`ofria-2004`, *Artificial Life* 10: 191–229, post).
- **Skillnaden mot Tierra.** I Avida kan en varelse förtjäna mer
  processortid genom att *räkna*: den som utför en logisk funktion på tal
  ur omgivningen får energi. Mutationens verkan bestäms av dess effekt på
  fenotypen i den miljö varelsen lever i — "the researcher does not specify
  a distribution of selection coefficients" (`lenski-2003`, s. 140).
- **Lenski, Ofria, Pennock och Adami 2003.** "The evolutionary origin of
  complex features" (`lenski-2003`, *Nature* 423: 139–144) är Avidas mest
  kända försök. Richard Lenski (mikrobiologi och molekylär genetik),
  Charles Ofria (datavetenskap) och Robert Pennock (filosofi) var vid
  Michigan State University, Christoph Adami vid Digital Life Laboratory på
  Caltech (`lenski-2003`, adressraderna). Frågan är Darwins om
  ögat: hur kan en komplex egenskap uppstå genom små steg?
  - *Uppställningen* (Methods, s. 143): varje population började med 3 600
    kopior av en handskriven förfader på 50 instruktioner, varav 15 behövs
    för kopieringen och 35 är tomma (nop). Språket har 26 instruktioner.
    Kopieringsfelen är 0,0025 per kopierad instruktion, och insättningar och
    strykningar 0,05 vardera per genom. Varje population gick 100 000
    "updates", 15 873 förfadersgenerationer.
  - *Belöningen* (tabell 1): nio logiska funktioner med ett eller två
    inargument ger energi, från NOT och NAND (faktor 2) över AND, OR, NOR,
    XOR (4–16) till EQU (faktor 32). Bara en instruktion i språket, nand, är
    en logisk operation; allt annat måste byggas av den. EQU kräver minst
    fem nand, och det kortaste program författarna själva kunde skriva var
    19 instruktioner (s. 140).
  - *Utfallet:* av 50 populationer under samma villkor fick **23** EQU
    (s. 141). I den population som följdes i detalj uppträdde EQU i steg 111
    längs härstamningslinjen; av de 111 stegen var 45 fördelaktiga, 48
    neutrala och 18 skadliga, och ett av de skadliga visade sig vara en
    förutsättning för det avgörande steget (s. 140–141). Den slutliga
    dominerande typen hade 83 instruktioner och utförde alla nio
    funktionerna (s. 140).
  - *Kontrollen:* när bara EQU belönades, och inga enklare funktioner,
    fick **ingen** av 50 populationer EQU (s. 143). När en eller två av
    de enklare funktionerna togs ur belöningen fick 124 av 360 populationer
    EQU: ingen enskild mellanform var nödvändig (s. 143).
  - *Slutsatsen*, i författarnas ord: komplexa funktioner utvecklades
    "by building on simpler functions that had evolved earlier, provided
    that these were also selectively favoured" (sammanfattningen).
- **Annat ur Avida** (poster kontrollerade, innehållet känt genom titlarna):
  genomets komplexitet och tålighet (`lenski-1999`, *Nature* 400: 661–664);
  biologisk komplexitet som information om miljön (`adami-2000`, *PNAS* 97:
  4463–4468); och att hög mutationstakt gynnar den "flataste" i stället för
  den bästa (`wilke-2001`, *Nature* 412: 331–333).
- **Vad digital evolution visade — och inte.** Den visade att urval utan
  facit räcker för parasiter, kapprustning och sammansatta funktioner. Den
  visade inte den obegränsade tillväxt i mångfald som Ray hoppades på;
  frågan om öppen evolution är fortfarande öppen (`taylor-2015`, s. 2;
  kapitel 12).

**Var nep-process står.** Det modellen delar med Tierra och Avida är
principen att urvalet är *naturligt*: ingen duglighetsfunktion, bara
resurser som tar slut och individer som får avkomma eller inte. Rays två
resurser, processortid och minne, är i modellen ljus, vatten och kväve för
plantorna och föda för djuren. Det som skiljer är nästan allt annat.

- Tierras varelser *är* sina program; i nep-process är genomet en
  uppsättning drag (och nätets vikter) som ställer in en kropp med fysik,
  och koden som räknar kroppen evolverar inte. Modellen är en
  individbaserad ekologisk modell, inte digital evolution av program.
- I Tierra är världen ett minne utan geografi; i modellen är världen
  huvudsaken — terräng, klimat, vatten, mark — och två tredjedelar av
  boken handlar om den.
- Avida mäter generationer i tiotusental; modellen räknar timmar, och ett
  sekel tar några timmars körning (kapitel 1). Den kan därför säga mer om
  ekologi än om makroevolution. Det bör kapitlet säga rent ut.
- Parasiter, immunitet och fusk uppstod i Tierra därför att varelserna
  kunde läsa varandras kod. I modellen kan organismer bara påverka
  varandra genom världen: skugga, bete, trängsel, strid. Vad som kan uppstå
  begränsas av de mekanismer som har byggts — "mekanism före heuristik" är
  både modellens styrka och dess tak.

---

## Figurer

| id | figur | typ | bredd | underlag | läge |
|---|---|---|---|---|---|
| 8.1 | Den genetiska algoritmens kretslopp: en population bitsträngar, mätning mot en duglighetsfunktion, urval, korsning i en punkt, mutation — med duglighetsfunktionen utritad som en ruta *utanför* populationen | schema | 1 spalt | `forrest-2016`, s. 59–60; allmän kunskap | måste ritas; går att rita själv |
| 8.2 | Biomorfer: ett eget släktträd framavlat med ett eget litet program med nio gener (rekursivt träd), förälder i mitten och kullen runt om, några generationer i följd | diagram | 2 spalter | regeln beskriven i `durant-1988` och Dawkins återblick | går att göra själv med ett kort skript; Dawkins egna figurer kräver rättighet (Longman/Norton) |
| 8.3 | Tierras tre varelser: förfadern (80), parasiten (45) och hyperparasiten som block av kod, med pilar för vems kopieringsslinga som körs | schema | 2 spalter | `ray-1991`, fig. 1 | går att rita om själv efter beskrivningen; originalfiguren kräver rättighet |
| 8.4 | Tre sorters urval sida vid sida: måttstock (genetisk algoritm), öga (biomorfer), ingen (Tierra, Avida, nep-process) | schema | 1 spalt | kapitlets egen tes | måste ritas; går att rita själv |
| 8.5 | Avida 2003: staplar för andelen populationer som fick EQU — 23 av 50 när allt belönas, 124 av 360 när en eller två enklare funktioner inte belönas, 0 av 50 när bara EQU belönas | diagram | 1 spalt | `lenski-2003`, s. 141–143 | går att rita själv ur talen; ingen rättighet (egna staplar på publicerade tal) |

## Ännu inte belagt

- Barricellis italienska uppsats 1954 (band, nummer) och datumet 3 mars
  1953 för hans första körning (står i en populär artikel, inte kontrollerat).
- Rechenberg 1973, Fogel, Owens och Walsh 1966, Goldberg 1989: inte
  kontrollerade; behövs bara om kapitlet nämner dem.
- Burks som Hollands handledare; Hollands roll vid Santa Fe Institute.
- Vesslans sidor och generationstal i *The Blind Watchmaker*, och bokens
  kapitelindelning; Nortons utgivningsdag (24 november 1986 enligt en
  sökträff).
- Darwin (Bell Labs 1961) och pseudonymen Aleph-Null för artikeln i
  *Software: Practice and Experience* 2(1): 93–96, 1972 (Crossref har
  posten utan författarnamn).
- Tierras minsta självkopierare (22 instruktioner) och konferensens datum
  (februari 1990, Santa Fe).
- Avidas tillkomstår (1993) och Ofrias roll i den första versionen.
- Sidorna för Adami och Brown 1994: MIT Press egen DOI-post anger 373–377,
  medan uppsatsen ofta citeras som 377–381. Bib-posten följer förlaget och
  säger det i note-fältet.

## Källor i kapitlet

Verifierade, i `partII-0708.bib`: `taylor-2015`, `barricelli-1962`,
`fraser-1957`, `holland-1962`, `holland-1975`, `forrest-2016`,
`mitchell-1996`, `dawkins-1986`, `dawkins-1989`, `durant-1988`, `sims-1991`,
`dewdney-1984`, `rasmussen-1990`, `ray-1991`, `levy-1992`, `yedid-2002`,
`adami-1994`, `ofria-2004`, `lenski-1999`, `adami-2000`, `wilke-2001`,
`lenski-2003`; ur kapitel 7 dessutom `langton-1984`, `langton-1986`,
`langton-1989`, `mitchell-1993`.

Lästa i fulltext i passet: `ray-1991` (författarens egen pdf, OCR med
luckor), `lenski-2003`, `forrest-2016`, `adami-1994` (arXiv), `taylor-2015`
(arXiv), `dewdney-1984` (transkription), `durant-1988`, utdraget ur
`levy-1992` i *Whole Earth Review* hösten 1992. Övriga är kontrollerade som
bibliografiska poster (Crossref, förlag, katalog).

Webbsida utan bib-post: Dawkins återblick på programmet,
`https://watchmakersuite.sourceforge.net/thisismyvisionoflife.html` (läst
6 december 2026).

Vägvisare som inte räknas som belägg: Wikipedia ("Weasel program", "Avida
(software)", "Core War").
