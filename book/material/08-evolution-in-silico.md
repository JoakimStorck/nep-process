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


---

# Kapitel 8 (evolution i datorn) — källpass 6 december 2026

Kapitel: `book/chapters/08-evolution-in-silico.tex` (195 rader, `\asof{0425}`).
Underlag: `book/material/08-evolution-in-silico.md`. Arbetsfiler: `k08/`
(Crossref-svar i `cr/`, OpenAlex i `oa/`, pdf i `pdf/`, text i `txt/`,
hämtlogg `hamtlogg.tsv`). Inget i projektet är ändrat utom nio nya pdf:er i
`refs/inkommande/` (lista i avsnitt 3); `adami-1994.pdf` låg där redan och är
bitvis lik min hämtning från arXiv, den är inte överskriven. Inga
simuleringar eller projektskript har körts.

Läsnivåer inom hakparentes: [läst i fulltext], [läst sammanfattningen],
[bara bibliografiskt belagd], [egen räkning], [andra hand],
[ej verifierat mot källan]. "Läst i fulltext" betyder att jag har texten och
har läst de ställen som anges med sida; ingen källa är läst från pärm till
pärm, och det jag påstår om dem är bara det som står på de angivna ställena.

Utfall i korthet. Kapitlet citerar 18 källor på 24 ställen. 8 lästa i
fulltext i det här passet (`taylor-2015`, `forrest-2016`, `ray-1991`,
`durant-1988`, `sims-1991`, `adami-1994`, `ofria-2004`, samt `levy-1992`
genom förlagets utdrag i *Whole Earth Review*), 2 i sammanfattning
(`fraser-1957`; `lenski-2003`, där dessutom artikelns Supplementary
Information är läst i fulltext men inte huvudtexten), 8 bara som post
(`barricelli-1962`, `holland-1962`, `holland-1975`, `mitchell-1996`,
`dawkins-1986`, `dawkins-1989`, `dewdney-1984`, `rasmussen-1990`).
8 nya poster: 6 lästa i fulltext, 2 bara som post.

Viktigast: (a) huvudtexten i `lenski-2003` gick inte att hämta under
reglerna (författarens sida spärrad av botskydd, Nature bakom betalvägg);
talen 3 600, 23 av 50, 0 av 50 och 45/48/18 är därför **inte prövade** i
det här passet mot artikelns text, men 111 steg, nand som enda logiska
instruktion, minst fem nand för EQU och 18 skadliga steg är belagda ur
artikelns egen bilaga. (b) Kapitlet har inga grova fel mot de lästa
källorna; avvikelserna är skärpningar och termfel (lista 5).

---

## 1. De redan citerade källorna, ställe för ställe

Kontroll av listan mot .tex-filen: 18 nycklar, 24 `\parencite`-ställen
(rad 20, 26 [två nycklar], 27, 30, 35, 37, 39, 42, 45, 58, 65, 70, 77, 85,
90, 92, 103, 107, 113 [levy], 113–114 [ray], 128, 138, 152 [två nycklar],
158). `taylor-2015` citeras tre gånger, `forrest-2016` tre, `ray-1991` tre,
`durant-1988` två, `levy-1992` två.

### taylor-2015 — rad 18–30
Läsnivå nu: **fulltext** (arXiv 1512.02100v1, 3 s., hämtad från arxiv.org).

- Rad 18–20, "as many as ten times … [p. 1]": **STÄMMER**. S. 1: "Over the
  1940s and 1950s the idea appears to have arisen, independently, as many
  as ten times (Fogel, 1998b, p.4)" [läst i fulltext]. Taylor har alltså
  talet i andra hand ur Fogels uppsats i *Fundamenta Informaticae* 35: 1–16
  (ny post `fogel-1998`, inte läst), inte ur Fogels bok *The Fossil Record*
  som underlaget gissade.
- Rad 20–22, Barricelli, von Neumanns grupp, IAS Princeton, 1953–1956:
  **STÄMMER**. S. 1: "it was not long until more substantial experiments
  with evolution on computers commenced. The first were conducted by Nils
  Aall Barricelli while working in von Neumann's group at the Institute of
  Advanced Studies (IAS) in Princeton over the period 1953–1956" [läst i
  fulltext]. Källan säger "the first" om "more substantial experiments"
  (efter Turings egna försök, som den nämner strax före); kapitlets "the
  first real experiments" ligger inom det. Källan skriver "Institute of
  Advanced Studies"; kapitlets "Institute for Advanced Study" är
  institutets egentliga namn men står inte så i källan.
- Rad 22–26, talraden, symbioorganismer, korsning, parasitism,
  "self-repair": **STÄMMER utom ett ord**. S. 1–2: "a one-dimensional
  cellular automaton … self-reproduction of certain collections of states
  (which he named 'symbioorganisms'), crossing of material between two
  symbioorganisms, spontaneous formation of symbioorganisms, parasitism,
  and self-maintaining symbioorganisms (Barricelli, 1962)" [läst i
  fulltext]. **AVVIKER**: källan säger "self-maintaining", inte
  "self-repair". Hänvisningen saknar sida (s. 1–2).
- Rad 27–30, mitten av 1950-talet till mitten av 1980-talet, optimering,
  [p. 2]: **STÄMMER**. S. 2: "From the mid-1950s to the mid-1980s, the
  majority of this research effort focussed on using evolution as a
  practical tool for optimisation rather than the more lofty goals of
  Barricelli and von Neumann" [läst i fulltext].

### barricelli-1962 — rad 26
Läsnivå: **post**. Springer lämnar bara en betalväggssida (HTML i stället
för pdf). **EJ PRÖVAD** mot texten; det kapitlet säger står i `taylor-2015`,
som anför just denna uppsats för listan. Crossref har titeln utan
undertitel; Taylor m.fl. ger "Part I. Theroetical [sic] introduction and
basic tests", *Acta Biotheoretica* XVI(1/2): 69–98, vilket stämmer med
bib-posten.

### fraser-1957 — rad 26–27
Läsnivå nu: **sammanfattning** (höjd från post; OpenAlex). CSIRO:s gamla
pdf-adress ger 404 och DOI:n leder till connectsci.au som svarar 403; se
lista 8.

- Rad 26–27, "Geneticists used the new machines for their own purposes":
  **STÄMMER** mot sammanfattningen: "Methods of setting automatic digital
  computers to simulate the algebraic aspects of reproduction, segregation,
  and selection are discussed. The application of these methods to the
  problem of the importance of linkage in multifactorial inheritance is
  illustrated by results from the SILLIAC" [läst sammanfattningen].
  Maskinen var alltså SILLIAC; kapitlet nämner den inte. Pluralen
  "geneticists" bärs av en enda uppsats.

### forrest-2016 — rad 32–58
Läsnivå nu: **fulltext** (författarens egen pdf, cs.unm.edu, 6 s.,
*CACM* 59(8): 58–63).

- Rad 32–34, 1959, "arguably one of the world's first doctorates in
  computer science": **STÄMMER**. S. 58: "he received what was arguably one
  of the world's first computer science Ph.D. degrees in 1959" [läst i
  fulltext].
- Rad 33–34, "at the University of Michigan": **GÅR INTE ATT FINNA**.
  Forrest och Mitchell säger inte var examen togs; belägget de ger är not 23
  (R. L. London, "Who Earned First Computer Science Ph.D.?", blog@cacm
  15 jan 2013), som svarade 403. Se lista 5 punkt 2.
- Rad 34, "stayed for more than fifty years": **STÄMMER i sak**. S. 58:
  "in Ann Arbor, MI, where he had served on the University of Michigan
  faculty for more than 50 years" [läst i fulltext]. Källan talar om tiden
  i lärarkåren, inte om att han "stannade" från 1959.
- Rad 35–36, "His aim was a general theory of adaptation": **STÄMMER**.
  S. 58: "Holland's broader motivation—to develop a general theory of
  adaptation in complex systems" [läst i fulltext].
- Rad 36–37, "Genetic algorithms were invented in the 1960s" (citerat till
  `holland-1962`): **STÄMMER** mot Forrest s. 58 ("Since their invention in
  the 1960s") och mot `mitchell-1999` s. 595 ("first invented by Holland in
  the 1960s") [läst i fulltext]. Mot `holland-1962` själv: **EJ PRÖVAD**.
  Forrest s. 60 skriver att formaliseringen i de tidiga uppsatserna (not 10
  = JACM 1962, not 11 = SIAM J. Comput. 1973) och boken 1975 "led to the
  invention of genetic algorithms"; att 1962 års uppsats innehåller
  algoritmen står alltså inte i det lästa.
- Rad 37–39, samlad form i boken 1975: **STÄMMER** mot Forrest s. 60
  ("his influential 1975 book") [läst i fulltext]; boken **EJ PRÖVAD**.
- Rad 39–42, kännetecknen, [p. 60]: **STÄMMER med två skärpningar**. S. 60:
  "genetic algorithms that featured stochastic population-based search, as
  well as crossover between individuals as a critical operation that allows
  successful building blocks to be recombined and tested in new contexts"
  [läst i fulltext]. Källan säger att *sökningen* är stokastisk, inte att
  slumpen ligger "in the selection"; och "critical", inte "decisive".
- Rad 48–50, byggstenarna i etapper: **STÄMMER**. S. 59: "building
  blocks—sets of traits that are the evolutionary 'atoms' of an
  individual's fitness … Successful individuals are discovered in stages,
  first by finding useful building blocks through stochastic sampling, and
  over time recombining them" [läst i fulltext].
- Rad 50–51, citronsyracykeln: **STÄMMER**. S. 59: "Holland often mentioned
  the Krebs cycle, a core cellular metabolic pathway that is highly
  conserved across living systems" [läst i fulltext]. "Through nearly
  everything alive" är kapitlets skärpning av "highly conserved across
  living systems".
- Rad 51–53, tvåarmad spelautomat: **STÄMMER**. S. 59: "Inspired by
  Bellman and others, Holland formalized the exploitation-vs.-exploration
  trade-off as an idealized 'two-armed bandit' problem. Given a slot
  machine with two arms, each of which has an unknown payoff probability,
  how should you allocate trials" [läst i fulltext]. Källan nämner
  Bellman som förlaga; kapitlet gör det inte.
- Rad 53–56, "slightly more than exponentially more pulls … without anyone
  keeping statistics": **STÄMMER**. S. 59–60: "the optimal strategy
  allocates trials to the observed best arm at a slightly higher rate than
  an exponential function of the trials allocated to the observed worse
  arm"; "There is no explicit mechanism that keeps statistics … nearly
  optimal building-block sampling occurs implicitly" [läst i fulltext].
- Rad 56–58, omstritt: **STÄMMER**. S. 60: "Most controversial is the
  extent to which it can be demonstrated, either empirically or
  mathematically, that the behavior of adaptive systems is actually
  governed by Holland's proposed principles" [läst i fulltext]. Källan
  talar om adaptiva system i allmänhet; "what genetic algorithms actually
  do" är kapitlets inskränkning.

### holland-1962 — rad 37
Läsnivå: **post**. dl.acm.org svarade 403 (OpenAlex anger "bronze", fri för
människa). **EJ PRÖVAD**. Se föregående punkt och lista 8.

### holland-1975 — rad 39
Läsnivå: **post** (förlagstexten till MIT Press nyutgåva 1992 finns i
OpenAlex: "the book that initiated this field of study" — en baksidestext,
inget belägg). **EJ PRÖVAD** mot boken.

### mitchell-1996 — rad 42–46
Läsnivå: **post** (bara förlagstexten i OpenAlex). **EJ PRÖVAD** mot boken.
Det meningen säger (bitsträng, duglighetsmått, korsning av två föräldrar,
enstaka mutation) **STÄMMER** mot Mitchells egen översikt `mitchell-1999`
s. 594–595, läst i fulltext; se avsnitt 2 och lista 5 punkt 4. Noten på
rad 45–46 kan lösas så.

### ray-1991 — rad 63–65, 113–123, 125–139 (och rad 145–147 utan hänvisning)
Läsnivå nu: **fulltext** (höjd från post; författarens egen skanning,
tomray.me, 38 s., tryckta sidor 371–408; textlagret är OCR med enstaka
fel, sidorna har jag bestämt per pdf-sida).

- Rad 63–65, "not free to invent their own fitness functions", [p. 372]:
  **STÄMMER**, ordagrant. S. 372: "Such artificial selection can never be
  as creative as natural selection. The organisms are not free to invent
  their own fitness functions" [läst i fulltext]. Ray säger det om "most
  evolutionary simulations" (stycket före), inte om genetiska algoritmer
  särskilt; kapitlets "In such systems" täcker det.
- Rad 113–114, "called it Tierra": **STÄMMER**. S. 375: "a virtual computer
  known as Tierra (Spanish for Earth)".
- Rad 114–115, virtuell dator så att inget kommer ut: **STÄMMER**.
  S. 374–375: "This potential argues strongly for creating evolution
  exclusively in programs that run only on virtual computers … Such
  programs would be nothing more than data on a real computer" [läst i
  fulltext]. (Enligt Levy, s. 24, var den virtuella datorn Langtons och
  Farmers förslag; se avsnitt 2.)
- Rad 115–116, processortid = energi, minne = utrymme: **STÄMMER**.
  S. 374: "CPU time is thought of as the analog of the energy resource, and
  memory as the analog of the spatial resource" [läst i fulltext].
- Rad 116–117, soppan 60 000 instruktioner: **STÄMMER**. S. 377: "In most
  of the work described here the soup consisted of 60,000 bytes, which can
  hold the same number of Tierran machine instructions" [läst i fulltext].
- Rad 117–121, 32 instruktioner, mallar, "which makes the code robust to
  mutation": **STÄMMER, med en skärpning**. S. 376: "the Tierran language
  consists of 32 instructions, which can be represented by five bits,
  operands included"; s. 376–377: "address by template … molecule A
  presents a template on its surface which is complementary to some
  surface on B … The system will search outward in both directions from
  the JMP instruction looking for the nearest occurrence of the
  complementary pattern" [läst i fulltext]. Ray anger *två* drag som
  "critical to the evolvability of the Tierran language" (s. 376–377):
  den lilla instruktionsmängden utan numeriska operander, och mallarna.
  Kapitlet lägger tåligheten på mallarna ensamma.
- Rad 121–122, liemannen, fyra femtedelar, äldst först: **STÄMMER i
  huvudsak**. S. 379: "a 'reaper' which begins 'killing' creatures when the
  memory fills to some specified level (e.g., 80%)"; s. 382: "the threshold
  level of 80% which starts the reaper". Ordningen: "When a creature is
  born, it enters the bottom of the queue. The reaper always kills the
  creature at the top of the queue. However, individuals may move up or
  down in the reaper queue" efter fel i utförandet (s. 379) [läst i
  fulltext]. "Oldest first" är alltså en förenkling.
- Rad 122–123, bitar slås om, oftare vid kopiering: **STÄMMER**. S. 379:
  "At some background rate, bits are randomly selected from the entire
  soup … and flipped … The copy mutation rate is the higher of the two"
  [läst i fulltext]. (Bakgrund: ca 1 bit per 10 000 utförda instruktioner;
  kopiering: 1 per 1 000–2 500 flyttade instruktioner.)
- Rad 125–127, förfadern, 80 instruktioner: **STÄMMER**. S. 380: "a single
  self-replicating program which is 80 instructions long … originally
  written for use during the debugging of the simulator. No functionality
  was designed into the ancestor beyond the ability to self-replicate";
  s. 381: "it subtracts the two to calculate its size, and allocates a
  block of memory of this size for a daughter cell. It then calls the copy
  procedure" [läst i fulltext].
- Rad 129, soppan fylldes med kopior: **STÄMMER**. S. 382: "The initial
  cell and its replicating daughters rapidly fill the soup memory to the
  threshold level of 80%" (omkring 400 000 instruktioner, omkring 375
  individer av storlek 80).
- Rad 129–131, 79, sedan kortare, sedan 45 "within the first few million
  instructions": **STÄMMER i sak, AVVIKER i tillskrivning**. Ordningen
  79 → mindre → 45 i den *första* körningen står hos Levy (utdraget
  s. 26–27), inte hos Ray. Ray s. 384 säger allmänt: "Typically, parasites
  begin to emerge within the first few million instructions of elapsed
  time in a run" [läst i fulltext] — ett typvärde för körningarna, inte en
  uppgift om natten den 3 januari. Se lista 5 punkt 7.
- Rad 131–133, "It lacks the copying loop …": **AVVIKER i term**. S. 384:
  "The daughter cell then, would not include the copy procedure. This
  daughter genotype, consisting of 45 instructions, is named 0045aaa.
  Genotype 0045aaa is not able to self-replicate in isolated culture … it
  will match templates, and send its instruction pointer to the copy code
  of 0080aaa" [läst i fulltext]. Ray skiljer "the reproduction loop" (som
  parasiten har kvar) från "the copy procedure" (som den saknar). Samma
  sak i figurtexten rad 141–143. Lista 5 punkt 8.
- Rad 133, "Ray called it a parasite": **STÄMMER** (s. 383–384).
- Rad 133–138, immunitet, kringgående, hyperparasiter, sociala, fuskare:
  **STÄMMER**. S. 383: "Some potential hosts have evolved immunity to the
  parasites, and some parasites have evolved to circumvent this immunity …
  hyper-parasites … subvert the parasites energy metabolism to augment
  their own reproduction … sociality in the sense of creatures that can
  only replicate when they occur in aggregations. These social
  aggregations are then invaded by hyper-hyper-parasite cheaters";
  s. 385: "it effectively seizes the instruction pointer from the parasite
  … the parasite thereafter replicates the hyper-parasite genome" [läst i
  fulltext]. Kapitlets "seize the processor" är Rays "seizes the
  instruction pointer"; Lehman m.fl. 2020 (s. 19 i arXiv-versionen, med
  Ray som medförfattare) skriver "Hyper-parasites stole the CPUs of
  parasites".
- Rad 138–139, "None of these relations was written in": **STÄMMER**.
  S. 373: "From a single rudimentary ancestral creature containing only
  the code for self-replication, interactions such as parasitism,
  immunity, hyper-parasitism, sociality, and cheating have emerged
  spontaneously" [läst i fulltext].
- Rad 145–147 (ingen hänvisning), syntes, kambriska explosionen, "naked
  self-copying molecules": **STÄMMER** mot s. 372–373: "The intent of this
  work is to synthesize rather than simulate life … aims to generate
  increasing diversity and complexity in a parallel to the Cambrian
  explosion"; "creating an artificial world which may roughly parallel the
  RNA world of self-replicating molecules (still falling far short of the
  Cambrian explosion)" [läst i fulltext]. "Naked" är kapitlets ord.
  Hänvisning saknas; lista 5 punkt 10.
- Datum: uppsatsen själv nämner inte natten den 3 januari. I bilaga C står
  förfaderns rad som "genotype: 80 aaa origin: 1-1-1990" i OCR-lagret
  [läst i fulltext, osäker OCR-läsning]; det är inte körningens datum och
  ska inte användas.

### levy-1992 — rad 109–113, 127–128
Läsnivå: boken **post**; utdraget ur boken i *Whole Earth Review* nr 76
(hösten 1992), s. 22–31, **läst i fulltext** i Internet Archives egen
skanning av numret, som utgivarens arkiv wholeearth.info länkar till (ny
post `levy-1992b`; sidnumren nedan är tidskriftens, inte bokens).
Utdraget säger sig vara "from Artificial Life: The Quest for a New
Creation (Pantheon, 1992)", "Reprinted by permission of Pantheon Books".

- Rad 109–110, tropikekolog, fältarbete i Costa Ricas regnskog:
  **STÄMMER**. S. 24: "He completed a doctorate in biology at Harvard, and
  did fieldwork in the rain forests of Costa Rica"; "he had a grant to
  study tropical ecologies"; s. 27: "ecologists such as Tom Ray" [läst i
  fulltext]. Ordet "tropical ecologist" står inte ordagrant.
- Rad 110–113, varningen i Los Alamos: **STÄMMER**. S. 24: "He arranged to
  go to New Mexico to visit Langton, Farmer, and the other T-13 a-life
  researchers"; s. 26 (Rays ord): "The Los Alamos people had told me it
  was going to be really hard to do what I wanted, that it would take
  years of work … They told me it wouldn't work with the type of
  instructions I used, because they're too brittle, mutations would stop
  the system" [läst i fulltext].
- Rad 113, "Ray built it anyway": **STÄMMER** (s. 26: "I believed that,
  too, but I wanted to try it").
- Rad 127–128, citatet: **STÄMMER**, ordagrant. S. 26: "But as it turns
  out, I never had to write another creature."
- Rad 128–129, natten den 3 januari 1990 (hänvisningen på rad 138 går till
  `ray-1991`, där datumet inte står): **STÄMMER** mot Levy s. 26: "soon
  after New Year's Day 1990 he was ready to begin the test runs … On
  January 3, working at night on a table in the bedroom of his apartment
  while his wife slept, Ray 'inoculated' the soup with his single test
  organism, eighty instructions long" [läst i fulltext].

### dawkins-1986 — rad 69–73
Läsnivå: **post**. **EJ PRÖVAD** mot boken. Året 1986 och bokens ärende
**STÄMMER** mot `durant-1988`: "Longman, 332 pp., £12.95, September 1986";
"'Cumulative selection', the building-up of large effects in many small
stages, is the key to the problem of good design" [läst i fulltext].
"Its best-known demonstration": Durant säger "By far the most engaging of
these programs"; "best-known" är kapitlets.

### durant-1988 — rad 73–77, 79–85
Läsnivå nu: **fulltext** (höjd från post; LRB:s egen sida, hela texten
visas utan inloggning). Rubriken är "Ways of Being Dead", "Vol. 10 No. 2 ·
21 January 1988" — bib-postens förbehåll om titeln kan strykas.

- Rad 73–75, förgrenad trädfigur, "simple recursive rule, an embryology",
  nio gener, "each a number": **STÄMMER delvis**. Durant: "nothing more
  than branching-tree structures based on simple mathematical rules, the
  details of which are specified by nine hypothetical 'genes'" [läst i
  fulltext]. "Embryology" och "each a number" står inte hos Durant men hos
  Dawkins själv (`dawkins-2015`: "an algorithm which I called its
  embryology, which was actually a tree-growing algorithm … genes which
  were nine numbers"). "Recursive": **GÅR INTE ATT FINNA** i någon läst
  källa.
- Rad 75–77, niodimensionell rymd, grannar en mutation isär: **STÄMMER**.
  "all possible biomorphs can be seen as located in a nine-dimensional
  space. In this space immediate neighbours are separated by single
  mutations" [läst i fulltext].
- Rad 79–81, skärmen, förälder och avkomma, klicket: **GÅR INTE ATT FINNA
  hos Durant** utöver "The operator then selects a particular individual as
  the ancestor of the next generation, and the process is repeated".
  Skärmbilden och musen står i `dawkins-2015`; se avsnitt 2.
- Rad 81–82, "no goal and no fitness function, only a whim that is
  consistent": **GÅR INTE ATT FINNA** i de lästa källorna; kapitlets egen
  analys. Durant kallar det "a form of artificial selection".
- Rad 82–85, "in a short time", namnen: **STÄMMER**. "Quite rapidly, the
  most rudimentary ancestors give way to all sorts of fantastic and often
  lifelike descendants – particular examples we are shown are named
  'swallowtail', 'caddis', 'scorpion', 'tree frog' and 'fox'" [läst i
  fulltext]. Kapitlet utelämnar "caddis".
- Rad 85–86, gradvist, oåterkalleligt, närmaste fördel (ingen hänvisning
  på meningen): **STÄMMER**. "that it is gradual, that it is irreversible,
  that it is constrained by local advantage (as opposed to long-term
  benefit)" [läst i fulltext].

### dawkins-1989 — rad 86–90
Läsnivå: **post**; ingen fri text funnen. **EJ PRÖVAD** mot uppsatsen.
Föredraget, titeln och Langton **STÄMMER** mot Dawkins egen återblick
(`dawkins-2015`): "I then went to the Artificial Life Conference,
organized by Chris Langton, and I gave a talk called 'The Evolution of
Evolvability', which I think was the first time the phrase had ever been
used" [läst i fulltext]. Året 1987 står i `taylor-2015` s. 2 ("a workshop
in 1987 (Langton, 1989)") och i Sims litteraturlista ("Artificial Life
Proceedings, 1987, pp. 201–220") [läst i fulltext]. Att föredraget
handlade om att nåbara former beror på embryologin stämmer med
återblicken: det byggde på utvidgningen från nio till sexton gener
(segmentering, symmetri). Dawkins kallar det "Conference"; Taylor och
bokens titel "Workshop".

### sims-1991 — rad 90–92
Läsnivå nu: **fulltext** (höjd från post; författarens egen pdf,
karlsims.com, 10 s.).

- **STÄMMER**. S. 319: "In The Blind Watchmaker, Dawkins has demonstrated
  the power of Darwinism with a simulated evolution of 2D branching
  structures made from a set of genetic parameters. The user selects the
  'biomorphs' that survive and reproduce … Variations on these techniques
  are used here"; sammanfattningen: "Interactive selection, based on visual
  perception of procedurally generated results, allows the user to direct
  simulated evolutions in preferred directions"; tacket: "Richard Dawkins
  for discussions and inspiration" [läst i fulltext]. Sims nämner Latham
  och Todd som föregångare i samma grepp ("Latham and Todd have applied
  these concepts to help generate computer sculptures"), så "Karl Sims
  soon carried the same device … into computer graphics" bör inte läsas
  som att han var först. Adressraden: Thinking Machines Corporation,
  Cambridge, MA.

### dewdney-1984 — rad 99–105
Läsnivå: **post**. *Scientific American* ligger bakom betalvägg; den
transkription förra passet läste ligger på en kurssida och får inte
användas här. **EJ PRÖVAD**: två program, minnesringen, en instruktion i
taget, förlustvillkoret och Imp. Månaden (maj 1984, 250(5): 14–22)
stämmer med Crossref. Delstöd i andra hand:
`ofria-2004` s. 192: "programs are written in a simplified assembly
language and made to compete in the simulated core memory of a computer.
The winning program is the one that manages to shut down all processes
associated with its competitors" [läst i fulltext]; rad 105–106, "Core War
has struggle but no mutation": `ray-1991` s. 372: "Core Wars programs,
computer viruses, and worms are capable of self-replication, but
fortunately, not evolution", och `ofria-2004` s. 192: "In the original
core war game, the diversity of organisms could not increase, and hence no
evolution was possible" [läst i fulltext].

### rasmussen-1990 — rad 106–107
Läsnivå: **post** (Elsevier, 403 på sammanfattningssidan). **EJ PRÖVAD**
mot uppsatsen. Andra hand: `ofria-2004` s. 192: "Rasmussen then designed a
system similar to core war in which the command that copied instructions
was flawed and would sometimes write a random instruction instead of the
one intended [16] … dubbed his new program the core world, created a
simple self-replicating ancestor, and let it run. Unfortunately, this
first experiment failed … the system collapsed into a nonliving state"
[läst i fulltext]. "A group at Los Alamos": Levy (utdraget s. 25) kallar
Rasmussen "the Danish physicist who was part of the Los Alamos T-13
group". OpenAlex adressrader för uppsatsen ger Rasmussen och Knudsen både
Los Alamos (CNLS och T-13) och Danmarks tekniske Universitet, Feldberg och
Hindsholm bara DTU [andra hand, ej verifierat mot uppsatsen]. Gruppen var
alltså till hälften dansk; lista 5 punkt 11.

### adami-1994 — rad 149–155
Läsnivå nu: **fulltext** (arXiv adap-org/9405003, 5 s.; pdf:en fanns i
`refs/inkommande/` och är densamma).

- Rad 149–152, 1994, Adami och Brown, Caltech, Tierra-inspirerat, rutnät,
  närmaste grannar: **STÄMMER**. Författarrad: "Chris Adami and C. Titus
  Brown, W.K. Kellogg Radiation Lab 106-38, California Institute of
  Technology". Sammanfattning: "a new tierra-inspired artificial life
  system with local interactions and two-dimensional geometry"; inledning:
  "an array of cells that interact only with their nearest neighbours"
  [läst i fulltext]. Preprinten är daterad 16 maj 1994.
- Rad 152–155, belöning för räkning: **STÄMMER i sak, AVVIKER i detalj**
  mot 1994 års uppsats, där uppgiften är att addera heltal och belöningen
  är extra tidsskivor: "distribute bonus time-slices as reward for the
  correct execution of user-specified tasks"; "Suppose … that adding
  integer numbers results in a bonus" [läst i fulltext]. De *logiska*
  funktionerna hör till senare Avida (`ofria-2004`, `lenski-2003`).
- Tacket: "Charles Ofria for collaboration in the design of avida" — se
  nästa källa.

### ofria-2004 — rad 152
Läsnivå nu: **fulltext** (höjd från post; CaltechAUTHORS, förlagets pdf,
39 s., *Artificial Life* 10(2): 191–229).

- Stöder rad 149–155: s. 193: "In 1992, Chris Adami began research on
  evolutionary adaptation with Ray's Tierra system … If an output ever was
  the sum of two inputs, the successful organisms would receive extra CPU
  cycles as a bonus … In the summer of 1993, Charles Ofria and C. Titus
  Brown joined Adami to develop a new digital life software platform, the
  Avida system" [läst i fulltext]. Därmed är underlagets öppna punkt
  "Avidas tillkomstår (1993) och Ofrias roll" belagd. Kapitlets "described
  in 1994 by Chris Adami and Titus Brown" **STÄMMER**, men utelämnar Ofria
  som medkonstruktör.
- "Rewarded with energy": Ofria och Wilke talar om "merit" och andel av
  processorcyklerna: "More resources imply a higher merit, which in turn
  grants the organisms a larger share of the CPU cycles". De logiska
  uppgifterna räknas upp: "nand, and, orn, or, andn, nor, xor, equ (all
  possible two-input logic tasks)"; exempelfilen ger AND faktor 4 och EQU
  faktor 32 ("REACTION EQU equ process:type=mult:value=32.0", s. 210)
  [läst i fulltext]. Uppräkningen av uppgifterna står s. 208
  (avsnittet om miljöfilen); parasiterna s. 205.

### lenski-2003 — rad 157–171
Läsnivå i det här passet: **sammanfattning** (nature.com och
CaltechAUTHORS, likalydande) plus artikelns **Supplementary Information i
fulltext** (CaltechAUTHORS, `nature01568-s1.pdf`, 5 s.). Huvudtexten gick
inte att hämta: författarens sida (lenski.mmg.msu.edu) svarade med
botskydd (Incapsula), Nature har betalvägg, och kopian förra passet läste
ligger på en kurssida. `kallor.tsv` har nyckeln som fulltext sedan förut;
den nivån kan jag inte bekräfta eller höja här.

- Rad 157–158, Darwins fråga om ögat: **EJ PRÖVAD** mot artikeln.
  Sammanfattningen: "A long-standing challenge to evolutionary theory has
  been whether it can explain the origin of complex organismal features"
  [läst sammanfattningen]. MSU:s pressmeddelande (`msu-2003`): "Lenski
  uses the human eye as an example … Since Charles Darwin, biologists
  have concluded that such features must have arisen through lots of
  intermediates" [läst i fulltext].
- Rad 158–161, författarna, 3 600 kopior, förfader som bara kopierar sig:
  författarna **STÄMMER** (Crossref, pressmeddelandet). "3 600": **EJ
  PRÖVAD**. Förfadern: bilagan avsnitt IV, steg 0, har ett genom på 50
  tecken och 0 på alla nio funktioner [läst i fulltext, egen räkning av
  genomets längd] — **STÄMMER** att den inte utför någon funktion.
- Rad 161–162, nio funktioner, från fördubbling till trettiotvå gånger:
  nio funktioner **STÄMMER** (bilagan IV: "nine logic functions: NOT, NAND,
  AND, OR_N, OR, AND_N, NOR, XOR, and EQU"). Faktorerna: **EJ PRÖVADE**
  mot artikelns tabell 1; stöd: `ofria-2004` ger EQU ×32, och i bilagans
  härstamningslinje ger första NAND (steg 17) och första OR_N (steg 20)
  relativ duglighet 2,01 [läst i fulltext, egen avläsning].
- Rad 163–164, en enda logisk instruktion, EQU kräver minst fem:
  **STÄMMER**. Bilagan I listar 26 instruktioner, där "(p) nand — Perform
  a bitwise NAND" är den enda logiska; bilagan II: "The bottom rows
  indicate the minimum number of nand computations required to perform
  each operation, proven through exhaustive search", EQU: 5 [läst i
  fulltext]. Bilagan III: kortaste handskrivna EQU-programmet har 19
  instruktioner.
- Rad 164, 23 av 50: **EJ PRÖVAD**.
- Rad 165–167, 111 steg, 45/48/18, ett skadligt steg som förutsättning:
  111 **STÄMMER** (bilagan IV:s rubrik: "through the origin of the EQU
  function at step 111"). 45/48/18: **EJ PRÖVAD** mot texten; bilagans
  tabell, med relativ duglighet avrundad till två decimaler, ger 44 steg
  över 1, 49 lika med 1,00 och 18 under 1 [egen räkning] — förenligt med
  45/48/18, och 18 skadliga stämmer exakt. Steg 110 har duglighet 0,49
  (NAND går förlorad) och steg 111 har 8,00 (EQU vinns, AND förloras:
  32/4) [egen avläsning]; sammanfattningen: "In some cases, mutations that
  were deleterious when they appeared served as stepping-stones" [läst
  sammanfattningen]. **STÄMMER** så långt bilagan räcker.
- Rad 167–169, kontrollen, 0 av 50: **EJ PRÖVAD**. Sammanfattningen bär
  villkoret ("provided that these were also selectively favoured") men
  inte talet.
- Rad 169–171, slutsatsen: **STÄMMER**, nära ordagrant mot
  sammanfattningen: "Complex functions evolved by building on simpler
  functions that had evolved earlier, provided that these were also
  selectively favoured" [läst sammanfattningen].

### Sammanräkning
47 prövade ställen: **STÄMMER** 33 (varav 6 med angiven skärpning),
**AVVIKER** 4 (rad 25 "self-repair"; rad 129–131 tillskrivningen; rad
131–133 "copying loop"; rad 152–155 logisk funktion i 1994 års uppsats),
**GÅR INTE ATT FINNA** 4 (rad 33–34 Michigan som lärosäte för examen; rad
74 "recursive"; rad 79–81 hos Durant; rad 81–82 "no goal"), **EJ PRÖVAD**
6 hela ställen (barricelli-1962, holland-1962, dewdney-1984 rad 99–105,
rasmussen-1990, och i lenski-2003 talen 3 600, 23/50, 0/50) samt böckerna
holland-1975, mitchell-1996, dawkins-1986 och uppsatsen dawkins-1989, där
kapitlets påståenden i stället är prövade mot andra lästa källor.

---

## 2. Underlag ur nya källor, per ämne

**Genetiska algoritmens vanliga form (löser noten rad 45–46).**
Mitchell och Taylor 1999, s. 594–595: den enklaste genetiska algoritmen
har (1) "A population of candidate solutions … each encoded according to a
chosen representation scheme (e.g., a bit string …)", (2) "A fitness
function that assigns a numerical value to each chromosome", (3)
operatorer: "selection, in which the fittest chromosomes are chosen to
produce offspring; crossover, in which two parent chromosomes recombine
their genes …; and mutation, in which one or more genes in an offspring
are modified in some random fashion" [läst i fulltext]. Föräldrarna väljs
med "the probability of selection increasing as a function of fitness"
(s. 594) [läst i fulltext]. En körning är typiskt "50 to 500 or more
generations" (s. 595) [läst i fulltext].

**Historien: fler än Holland.** S. 595: "In the 1950s and the 1960s
several computer scientists independently invented different evolutionary
computation methods. In the 1960s, Rechenberg introduced evolution
strategies … Fogel, Owens, & Walsh developed evolutionary programming …
The techniques called genetic algorithms (GAs) were first invented by
Holland in the 1960s … GAs typically worked on strings of bits … Holland's
goal was not to design algorithms to solve specific problems, but rather
to formally study the phenomenon of adaptation as it occurs in nature"
[läst i fulltext]. Det belägger underlagets punkt om Rechenberg och Fogel,
som kapitlet inte tar upp, och stöder rad 27–30.

**"Ten times".** Uppgiften går tillbaka på D. B. Fogel, "Unearthing a
Fossil from the History of Evolutionary Computation", *Fundamenta
Informaticae* 35: 1–16, s. 4, enligt `taylor-2015` s. 1 [andra hand;
`fogel-1998` bara bibliografiskt belagd].

**Tvåarmade banditen.** Hollands egen uppsats är "Genetic Algorithms and
the Optimal Allocation of Trials", *SIAM Journal on Computing* 2(2):
88–105, 1973 (Forrest och Mitchell not 11) [`holland-1973` bara
bibliografiskt belagd].

**Biomorfernas program, i Dawkins egna ord** (`dawkins-2015`, Edge,
30 april 2015): "I wrote a computer program for the Macintosh, which
presented on the screen a range of phenotypes which were built by an
algorithm which I called its embryology, which was actually a tree-growing
algorithm … There were nine genes I think in the first version, and so
what the user saw on the screen was a 'parent' … in the middle, and …
other biomorphs around it were the offspring … The genes could mutate by
either having a small amount added to their value or a small amount
subtracted … you could choose with a mouse which one to breed from, it
glided to the center of the screen, produced fourteen offspring and so on"
[läst i fulltext; i den kopia Edge visar nu står en hakparentes som rättar
intervjuns "eight" till fjorton]. Det bär rad 79–81 och figurtexten rad
94–95 ("one gene changed in each" är förenligt med "a small amount added …
or subtracted", men att just *en* gen ändras per avkomling står inte i
citatet). Senare utvidgning: "The original biomorph program had nine
genes. I then later enlarged it to 16 genes" (segmentering, symmetri), och
det var detta han talade om hos Langton [läst i fulltext]. Durant: den
brittiska utgåvan hade bara bilderna, den amerikanska "includes a copy of
the software in the form of a floppy disc" ("I understand") [läst i
fulltext].

**Ray, personen.** Levy (utdraget s. 24): kemi vid Florida State
University, doktor i biologi från Harvard, fältarbete i Costa Ricas
regnskogar; 1989 "an assistant professor at the University of Delaware";
kollegerna "had previously voted him down for tenure"; s. 30: "Ray won
tenure" [läst i fulltext]. University of Delawares egen tidskrift
(`delaware-1992`, vintern 1992): "evolutionary biologist Tom Ray … who
studies the evolution and ecology of rain forest organisms, has never had
any formal computer science training"; "a memory block of 60,000
instructions"; "The smallest creature to arise required only 22
instructions and could reproduce almost six times faster than the
ancestor"; andra pris i IBM:s superdatortävling, 15 000 dollar [läst i
fulltext]. Det belägger underlagets öppna punkt om den minsta
självkopieraren (22) i universitetets återgivning av Ray; Levy s. 29
ger "a 5.75-fold increase in efficiency" [läst i fulltext].

**Den virtuella datorn var Los Alamos förslag.** Levy s. 24: "Langton and
Farmer suggested a modification, based on Turing's perception that any
digital computer could emulate any other digital computer. They suggested,
in effect, that Ray should create an imaginary computer and simulate its
operation within a real computer" [läst i fulltext]. Kapitlet (rad
110–115) återger bara varningen, inte att lösningen också kom därifrån.

**Första körningen.** Levy s. 26: maskinen var "the high-powered Toshiba
laptop"; "twelve million instructions per hour"; soppan fylldes "until it
was 80 percent full"; "The first was a strain of creatures seventy-nine
instructions long"; s. 27: "a creature of only forty-five instructions!";
"Tierra had developed identical phenomena within ten minutes" (om
kapprustningen) [läst i fulltext]. Lehman m.fl. 2020, s. 19 (arXiv v4),
med Ray bland författarna: "he expected to spend perhaps years tinkering
before anything interesting would happen; surprisingly, Tierra produced
complex ecologies the very first time it ran without crashing" [läst i
fulltext].

**Vad Tierra inte gav (rad 192–195).** Taylor m.fl. 2016, s. 418: "Tierra
is perhaps the most well-known example of an early ALife system in which
digital organisms—self-replicating computer programs—were free to evolve
in an open-ended manner without the guidance of an explicit fitness
function. However, each particular run of the system would eventually
reach a state of stasis where only selectively neutral variations were
seen to emerge" [läst i fulltext; nyckeln finns, läsnivån höjd från
sammanfattning]. `taylor-2015` s. 2: "Many digital evolutionary systems
generate an initial burst of interesting activity, but then seem to reach
a quasi-stable state beyond which no further qualitative changes are
observed" [läst i fulltext]. Om Avida säger Taylor m.fl. 2016 (s. 418)
däremot att dugligheten i standardmiljön "continues to increase without an
asymptote" enligt första resultat [läst i fulltext]. Levy s. 31: "Ray
would cheerfully admit the limitations of his system — he noted that
several magnitudes of increased computer power would be required to
support a system to evolve more complex creatures" [läst i fulltext].

**Tierra kontra Avida.** `ofria-2004` s. 193: i Tierras första försök
"the only selective pressure on the population was for the organisms to
increase their rate of replication"; s. 193: Avida "simulates a parallel
computer, wherein all organisms are executed effectively simultaneously";
s. 205: i de flesta Avida-försök "organisms are not allowed to directly write to
or read from each other's genomes, so that Tierra-style parasites cannot
form" [läst i fulltext]. Det sista är värt en mening i kapitlet: Avidas
parasiter är avstängda i standardförsöken. Mitchell och Taylor 1999
(avsnittet "Evolution of Computational Ecologies"): "Building on Tierra,
C Adami has developed a computational world, 'Avida,' with spatial
structure that Tierra lacks" [läst i fulltext, s. 610].

**Lenski m.fl. 2003, laget.** `msu-2003`: Lenski "MSU Hannah Distinguished
Professor of Microbial Ecology", Ofria "an MSU assistant professor of
computer science and engineering", Pennock "an MSU associate professor of
philosophy", Adami "leads the Digital Life Laboratory at Caltech" och
"principal scientist at Caltech's Jet Propulsion Laboratory" [läst i
fulltext]. Kapitlet anger inga yrken, så inget att rätta.

---

## 3. Nycklar, läsnivå och sparade pdf:er

| nyckel | läsnivå nu | fil |
|---|---|---|
| taylor-2015 | fulltext | `refs/inkommande/taylor-2015.pdf` (ny) |
| barricelli-1962 | post | — (Springer, betalvägg) |
| fraser-1957 | sammanfattning (höjd) | — (404/403) |
| forrest-2016 | fulltext | `refs/inkommande/forrest-2016.pdf` (ny) |
| holland-1962 | post | — (ACM 403) |
| holland-1975 | post | — |
| mitchell-1996 | post | — |
| ray-1991 | fulltext (höjd) | `refs/inkommande/ray-1991.pdf` (ny) |
| dawkins-1986 | post | — |
| durant-1988 | fulltext (höjd) | webbsida, text i `k08/txt/durant-1988.txt` |
| dawkins-1989 | post | — |
| sims-1991 | fulltext (höjd) | `refs/inkommande/sims-1991.pdf` (ny) |
| dewdney-1984 | post | — |
| rasmussen-1990 | post | — (Elsevier 403) |
| levy-1992 | post (boken); utdraget i fulltext som `levy-1992b` | se `levy-1992b` |
| adami-1994 | fulltext (höjd) | `refs/inkommande/adami-1994.pdf` (fanns, samma fil) |
| ofria-2004 | fulltext (höjd) | `refs/inkommande/ofria-2004.pdf` (ny) |
| lenski-2003 | sammanfattning + bilagan i fulltext (huvudtexten ej hämtad) | `refs/inkommande/lenski-2003-supplement.pdf` (ny; bara bilagan) |
| taylor-2016 (citeras ej i kap. 8) | fulltext (höjd) | `refs/inkommande/taylor-2016.pdf` (fanns) |
| **nya** | | |
| mitchell-1999 | fulltext | `refs/inkommande/mitchell-1999.pdf` (författarens sida) |
| lehman-2020 | fulltext (arXiv v4) | `refs/inkommande/lehman-2020.pdf` |
| levy-1992b | fulltext | `refs/inkommande/levy-1992b.pdf` (hela numret, 150 s., 26 MB; utdraget pdf-s. 24–33) |
| dawkins-2015 | fulltext | webbsida, `k08/txt/dawkins-edge.txt` |
| delaware-1992 | fulltext | webbsida, `k08/txt/udel-messenger-1992.html` |
| msu-2003 | fulltext | webbsida, `k08/txt/eurekalert-492718.txt` |
| holland-1973 | post | — |
| fogel-1998 | post | — |

Anmärkningar till befintliga bib-poster:
- `durant-1988`: titeln "Ways of Being Dead" och "Vol. 10 No. 2 ·
  21 January 1988" bekräftade mot sidans rubrik; förbehållet i
  `verifiedat` kan strykas.
- `ray-1991`: sidfoten i skanningen säger "SFI Studies in the Sciences of
  Complexity, vol. X … Addison-Wesley, 1991", första sida 371; bekräftat.
- `levy-1992`: `verifiedat` pekar på en kurssida; utgivarens väg är
  wholeearth.info (se `levy-1992b`). Citatet på rad 127 och uppgifterna
  på rad 109–113 och 128 är lästa i utdraget, inte i boken; hänvisningarna
  bör gå till `levy-1992b` med sida, eller till boken först när den är
  läst.
- `lenski-2003`: `verifiedat` säger "full text read in a course copy"; i
  det här passet är bara sammanfattningen och bilagan lästa.
- `dewdney-1984`: `verifiedat` pekar på en transkription på en kurssida.
- `adami-1994`: preprinten tackar "Charles Ofria for collaboration in the
  design of avida"; sidorna i den tryckta volymen är fortfarande obelagda
  utöver förlagets DOI-post (373–377).
- `barricelli-1962`: undertiteln stavas "Theroetical" i Taylors lista;
  bib-postens "Theoretical" är rimlig rättelse men inte kontrollerad mot
  uppsatsen.

---

## 4. Kapitlets `\note{...}`

| rad | not | läge |
|---|---|---|
| 45–46 | "Mitchell 1996 verified as a record, not read" | **Kan lösas**: byt hänvisningen till `mitchell-1999`, s. 594–595 (läst i fulltext, samma författare), eller lägg den bredvid. Boken själv är fortfarande oläst. Förslag i lista 5 punkt 4. |

Inga andra noter i kapitlet.

---

## 5. Ställen där texten säger mer än källorna, med förslag

1. **Rad 25, "self-repair".** Källan: "self-maintaining symbioorganisms".
   Förslag: "… and among them crossing, parasitism and self-maintenance
   \parencite[pp.~1--2]{taylor-2015}; \parencite{barricelli-1962}."
2. **Rad 32–35, examen "at the University of Michigan".** Står inte i
   Forrest och Mitchell. Förslag: "The central figure is John Holland, who
   in 1959 received what was arguably one of the world's first doctorates
   in computer science, and who served on the faculty of the University of
   Michigan for more than fifty years \parencite[p.~58]{forrest-2016}."
3. **Rad 39–42, "chance in the selection … the decisive operation".**
   Förslag: "Their marks are a stochastic search carried on by a whole
   \emph{population} of candidates, and \emph{crossing} between
   individuals as a critical operation, the one that lets successful
   building blocks be recombined and tested in new contexts
   \parencite[p.~60]{forrest-2016}."
4. **Rad 42–46, den vanliga formen (noten).** Förslag: "In the usual form
   each candidate is a string of bits; a fitness function gives each a
   number, the fitter are more likely to be chosen as parents, and
   offspring are formed by crossing two parents, with an occasional
   mutation \parencite[pp.~594--595]{mitchell-1999}."
5. **Rad 117–121, "which makes the code robust to mutation".** Förslag:
   "… as molecules recognise each other by their surfaces. Ray counted
   these two things, a small instruction set without numeric operands and
   addressing by template, as what made the language evolvable
   \parencite[pp.~376--377]{ray-1991}."
6. **Rad 121–122, liemannen.** Förslag: "A ``reaper'' begins to kill when
   the memory is filled to a set level, 80 per cent in Ray's runs. It
   takes whoever is at the top of a queue: generally the oldest, though a
   creature whose instructions fail moves up faster
   \parencite[pp.~379, 382]{ray-1991}."
7. **Rad 128–131, datum och ordningsföljd bärs av Levy, inte av Ray.**
   Förslag: "He started the first run on the night of 3 January 1990
   \parencite[p.~26]{levy-1992b}. The soup filled with copies of the
   ancestor. Then came mutants, first a strain of 79 instructions, then
   shorter ones, and then a creature of 45
   \parencite[pp.~26--27]{levy-1992b}; such creatures typically appear
   within the first few million instructions of a run
   \parencite[p.~384]{ray-1991}."
8. **Rad 131–133 och figurtexten rad 141–143, "copying loop".** Förslag:
   "It lacks the copy procedure and cannot reproduce alone, but near a
   host its template finds the host's copy procedure and runs it
   \parencite[p.~384]{ray-1991}." Figurtexten: "… the parasite of 45,
   which runs the copy procedure of its host".
9. **Rad 134–136, "seize the processor of a parasite".** Inom det lästa:
   "\emph{hyperparasites} that seize control from a parasite borrowing
   their code, so that the parasite thereafter copies the host's genome
   instead \parencite[p.~385]{ray-1991}".
10. **Rad 145–147, ingen hänvisning, "naked".** Förslag: "Ray's stated aim
    was to synthesise life rather than simulate it, and his hope was
    something parallel to the Cambrian explosion. What he had made, by his
    own account, was closer to the RNA world of self-replicating
    molecules, `still falling far short of the Cambrian explosion'
    \parencite[pp.~372--373]{ray-1991}."
11. **Rad 106–107, "A group at Los Alamos let chance loose".** Uppsatsen
    är oläst; det lästa ger: "Steen Rasmussen and his colleagues instead
    built such a memory in which the copying instruction sometimes wrote
    a random instruction in place of the intended one, and studied what
    arose \parencite{rasmussen-1990}; \parencite[p.~192]{ofria-2004}."
    (Orten kan stå kvar först när adressraden är läst; två av fyra
    författare har enligt OpenAlex bara dansk adress.)
12. **Rad 149–155, Avida.** Förslag: "Avida, begun in the summer of 1993
    by Chris Adami, Charles Ofria and Titus Brown at the California
    Institute of Technology \parencite[p.~193]{ofria-2004} and first
    described the following year \parencite{adami-1994}, is a system
    inspired by Tierra in which the creatures lie in a grid and interact
    only with their nearest neighbours. Its important difference is that a
    creature can earn more processor time by \emph{computing}: in the
    first paper by adding two numbers from its surroundings, in later
    versions by performing logical functions on them
    \parencite{adami-1994, ofria-2004}." ("Rewarded with energy" är
    Lenskis språkbruk och oprövat här; källorna jag läst säger "bonus
    time-slices" och "merit".)
13. **Rad 157–171, Lenski m.fl.** Stycket har en enda hänvisning utan
    sida. Det som är belagt i bilagan kan få "\parencite[Supplementary
    Information, sections I, II and IV]{lenski-2003}" (26 instruktioner,
    nand, fem, steg 111). Talen 3 600, 23 av 50, 0 av 50 och 45/48/18 bör
    kontrolleras för hand mot artikelns s. 140–143 innan de får stå med
    sidhänvisning (lista 8). Ingen ordalydelse behöver ändras på det jag
    kunnat läsa.
14. **Rad 192–195, slutstycket, ingen hänvisning.** Förslag: "It did not
    show the unbounded growth of novelty that Ray had hoped for: each run
    of Tierra eventually reached a stasis in which only selectively
    neutral variants appeared \parencite[p.~418]{taylor-2016}, and that
    open question has a chapter of its own …"
15. **Rad 73–75, "a simple recursive rule".** "Recursive" är obelagt.
    Förslag: "… a branching tree-like figure grown by a simple rule, which
    Dawkins called its embryology, and the rule is governed by nine genes,
    each a number \parencite{durant-1988, dawkins-2015}."
16. **Rad 79–81, skärmen och klicket.** Lägg hänvisningen
    \parencite{dawkins-2015} på meningen; Durant bär den inte.
17. **Rad 88–90.** Lägg till \parencite{dawkins-2015} bredvid
    `dawkins-1989` så länge uppsatsen är oläst; möjligt tillägg inom det
    lästa: "a phrase he believes he was the first to use".
18. **Rad 90–92, Sims.** Inget fel, men Sims själv nämner Latham och Todd
    före sig. Möjlig ordalydelse: "Karl Sims, among others, soon carried
    the same device … into computer graphics \parencite[p.~319]{sims-1991}."
19. **Rad 110–115.** Möjligt tillägg inom det lästa: den virtuella datorn
    var Langtons och Farmers förslag (\parencite[p.~24]{levy-1992b}).
20. **Rad 109–113, 127.** Hänvisningarna till `levy-1992` bör bära sida
    och gå till det som är läst: `levy-1992b` s. 24, 26.

---

## 6. Obelagda eller bara delvis belagda person- och sakuppgifter i löptexten

- Rad 21–22, "Institute for Advanced Study": källan skriver "Institute of
  Advanced Studies (IAS)". Namnet är rätt i sak men inte ur källan.
- Rad 32–34, "at the University of Michigan" (var examen togs): obelagt i
  läst källa.
- Rad 36–37, att 1962 års uppsats är där algoritmen "uppfanns": obelagt
  (uppsatsen oläst).
- Rad 99–105, hela beskrivningen av Core War (två program, ring, turordning,
  förlustvillkor, Imp som en enda rad): oprövad i det här passet.
- Rad 106, "A group at Los Alamos": delvis; se 5.11.
- Rad 109, "tropical ecologist": Levy ger "doctorate in biology",
  "fieldwork in the rain forests of Costa Rica", "tropical ecologies";
  Delaware ger "evolutionary biologist". Belagt i sak.
- Rad 149–150, "Titus Brown": källan skriver "C. Titus Brown".
- Rad 157, "Darwin's question about the eye": belagt bara genom
  pressmeddelandet.
- Rad 69, "appeared in 1986": belagt genom Durant (Longman, september
  1986), inte genom boken.
- Rad 89, "in 1987": belagt i andra hand (Taylor 2015, Sims
  litteraturlista), inte genom `dawkins-1989`.
- Förnamn belagda: Nils Aall (Taylor), John H. (Forrest), Thomas S. (Ray),
  Richard (Durant), Karl (Sims), A. K. (Crossref), Chris/C. Titus (Adami
  och Brown), Richard E., Charles, Robert T., Christoph (Crossref,
  pressmeddelandet).

---

## 7. Arbeten belagda utan post

- R. L. London, "Who Earned First Computer Science Ph.D.?", blog@cacm,
  15 januari 2013 (Forrest och Mitchell not 23) — källan till "arguably
  one of the first"; 403.
- N. A. Barricelli, "Esempi numerici di processi di evoluzione",
  *Methodos* 1954, s. 45–68; "Numerical testing of evolution theories.
  Part II", *Acta Biotheoretica* XVI(3/4): 99–126, 1963 (Taylor 2015).
- D. B. Fogel (red.), *Evolutionary Computation: The Fossil Record*, IEEE
  Press 1998 (Taylor 2015; Crossref DOI 10.1109/9780470544600).
- A. R. Galloway, "Creative evolution", *Cabinet Magazine* 42: 45–50, 2011
  (Taylor 2015, om Barricellis motiv ur IAS arkiv).
- M. Mitchell, "Genetic algorithms: An overview", *Complexity* 1(1):
  31–39, 1995 (författarens publikationslista; Wiley 403).
- T. S. Ray, "Evolution, ecology and optimization of digital organisms",
  SFI Technical Report 92-08-942, 1992 (Taylor m.fl. 2016, not 40, som
  belägg för stasis).
- Rechenberg 1973, Fogel, Owens och Walsh 1966 (Mitchell och Taylor 1999,
  not 61 och 23).
- Todd och Latham, "Mutator" (Sims litteraturlista [28]).
- Farmer och Belin, "Artificial life: the coming evolution" (Ray 1991,
  not 23, citatet om sprödhet).

---

## 8. Fria för människa, hämtas för hand

- `lenski-2003`: författarens sida
  https://lenski.mmg.msu.edu/papers/nature2003/index.html ("Full PDF
  Article"; botskydd mot automatiska klienter). Behövs för 3 600, 23/50,
  0/50, 45/48/18 och tabell 1.
- `fraser-1957`: https://doi.org/10.1071/BI9570484 (leder till
  connectsci.au, 403; OpenAlex anger fri pdf).
- `holland-1962`: https://dl.acm.org/doi/pdf/10.1145/321127.321128
  ("Free Access" enligt ACM, 403 för automatiska klienter).
- London 2013: https://cacm.acm.org/blogs/blog-cacm/159591-who-earned-first-computer-science-phd/fulltext (403).
- University of Michigans minnesord över Holland:
  https://record.umich.edu/?p=37703 och
  https://cse.engin.umich.edu/stories/john-holland-1929-2015-in-memoriam
  (båda 403) — för lärosätet, Burks som handledare och Santa Fe.
- Mitchell 1995: https://onlinelibrary.wiley.com/doi/pdf/10.1002/cplx.6130010108 (403).
- Inte fria (betalvägg, ingen fri utgivar- eller författarkopia funnen):
  `barricelli-1962` (Springer), `rasmussen-1990` (Elsevier),
  `dewdney-1984` (Scientific American), `dawkins-1989`, `dawkins-1986`,
  `holland-1975`, `mitchell-1996`, boken `levy-1992`.
