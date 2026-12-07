# Fröbankens sammanslagning: varför fröna krympte, och vad en plats får vara

7 december 2026. Kod: arbetsträdet med F2+G1 ovanpå 0500, okommittat.
Körningar och skript i `runs/p13-f2/`: `kprov.py` och `analys.py` (40 år),
`fröregn.py` (fröregnets sammansättning), `sammanslagning.py` (reglerna
prövade syntetiskt). Källorna ligger i `refs/inkommande/` och är inte
registrerade i `refs/README.md`.

## Sammanfattning

Med F2+G1 krympte frömassans median från 55 g till 17 g över 40 år. Det
var ett fel i hur banken slår ihop paket, inte biologi. En full plats tog
genotyp efter fröantal och satte frömassan till platsens medel. Små frön
fick då förråd som de stora fröna i samma plats hade betalat för.

I den syntetiska prövningen gav regeln de minst fröiga genotyperna 2,2–2,5
gånger så många etablerade som utan sammanslagning, och den mest fröiga 0,21
gånger.

En regel där vinnaren väljs efter massa och antalet avrundas stokastiskt ur
massan (regel D nedan) är väntevärdesriktig inom ±1 % och bevarar massan
exakt.

Fröregnet är smalare än antaget: median 5–10 mödrar per cell och månad, och
2–4 effektiva. Med S = 5 är 40–86 % av cellerna fulla en given månad.
Väntevärdet beror inte på S, bara driften.

## Bakgrund

Fröbanken (floran 10.13, F2) har tät form: [cell, kull, S], med S = 5 platser
per cell och kull. En plats bär ett antal frön och en moders rad med
genotypen. När paketen är fler än platserna slås ett nytt paket ihop med en
slumpvis vald plats, och platsen tar paketets genotyp med sannolikheten
n_ny/(n_gammal + n_ny).

Rökprovets näringsdrift (−3,9e-5 relativt) kom av att frömassan lästes ur
raden. Den ändrades därför med genotypen, och massa skapades eller försvann.
Rättelsen lät platsen bära sin massa, och ett frö vägde platsens medel. Den
regeln gav rökprovet en drift på 2,6e-10 men styrde om urvalet, se nedan.

## Metod

1. **Utfallet över 40 år.** `oppen6-256-utan-fauna`, tre frön, jämfört med
   F1 (0498, `runs/p13-f1/k4-f*`).
2. **Fröregnet.** En sond lindar `Frobank.lagg_in` och spelar in varje paket
   före sammanslagningen, i januari och juli under tio år, frö 1. Banan
   ändras inte. Per cell och månad räknas:
   - antalet mödrar;
   - effektivt antal mödrar, 1/Σp², med p som andel av fröna respektive
     massan;
   - andelen av variansen i ln frömassa, vingandel och Ψb50 som ligger inom
     celler (fröviktad);
   - andelen fulla celler och andelen mödrar som ryms, för S = 5, 16 och 32.
3. **Reglerna.** En cell, S = 5, tolv mödrar med lognormal frömassa och lika
   investering (antal ∝ 1/massa), i slumpad ordning, 40 000 försök. Mått:
   - väntat antal frön och etablerade per genotyp mot okomprimerat, med
     Hill-etablering och h = 0,05;
   - massans fel.
4. **Litteraturen.** Superindivider, kohortsammanslagning, viktad omsampling
   och fröbanker i vegetationsmodeller. 24 öppna pdf:er.

## Resultat

### Utfallet över 40 år

Medel över tre frön, år 25–40:

| | F1 (0498) | F2+G1 med platsens medelmassa |
|---|---|---|
| plantor | 662 000 | 584 000 |
| etableringar per pass | 1 720 | 1 103 |
| frömassans median | 55 g | 17 g |
| frön i banken | – | 37 miljoner (37 t) |
| Ψb50:s median | – | −1,26 MPa (start −1,23) |

Skillnaden i frömassa fanns redan år 0–10: 11 g mot 27 g.

I fröbanken efter två år hade 54 % av fröna en platsmedelmassa inom ±25 % av
den egna genotypens frömassa. 39 % låg över 1,25 gånger, och hälften av dem
över dubbla.

### Fröregnet per cell och månad

Värdena är spännvidden över de 20 inspelade månaderna:

| mått | värde |
|---|---|
| celler med fröfall | 62 700–64 500 |
| paket per månad | 0,40–0,82 miljoner |
| frön per cell, median | 30–164 |
| mödrar per cell, p10/p50/p90 | 2–5 / 5–10 / 8–15 |
| effektivt antal mödrar efter frön, median | 2,2–3,4 |
| effektivt antal mödrar efter massa, median | 2,4–4,4 |
| varians inom celler: ln frömassa | 59–78 % |
| varians inom celler: vingandel | 45–67 % |
| varians inom celler: Ψb50 | 46–68 % |
| S = 5: celler fulla / mödrar som ryms | 40–86 % / 48–79 % |
| S = 16: celler fulla / mödrar som ryms | 0–5 % / 99–100 % |
| S = 32: celler fulla / mödrar som ryms | 0 % / 100 % |

Det gäller en månads kull. Årsklasserna slår ihop tolv månader, och där är
mödrarna fler, men det är inte mätt.

Min uppskattning före mätningen, 25–70 paket per cell och månad, var för
hög. Den räknade fröfallet per vecka fyra gånger för högt.

### Reglerna

| regel | fröandel, största fel | etablerade per genotyp mot okomprimerat | massa |
|---|---|---|---|
| A vinnare efter antal, frömassan = platsens medel (byggd) | 4 % | 0,21–2,45; totalt 0,85 | exakt |
| B vinnare efter antal, frömassan = vinnarens | 1,5 % | 0,99–1,01 | i väntevärde (−1e-4 i försöket) |
| C vinnare efter massa, antal = golv(M/m) | 7 % | 0,90–0,99; stora frön förlorar mest | exakt, resten blir förna |
| D vinnare efter massa, antal = M/m stokastiskt avrundat, frömassan = M/n | 0,9 % | 0,99–1,01; totalt 1,002 | exakt |

Under regel A gav paketet med 38 mg-frön 0,21 av sina etablerade, och
paketen med 4 mg-frön 2,2–2,5.

### Litteraturen

- **Ingen vegetationsmodell slår ihop fröpaket med ärftliga, kontinuerliga
  egenskaper.**
  - FORMIND, TROLL, FATE-HD och IBC-grass räknar frön per art eller
    funktionell typ och cell. TROLL:s variation inom arten är inte ärftlig
    (Maréchaux m.fl. 2025, s. 7).
  - aDGVM2 sparar enskilda frön med förälderns egenskaper, i en bank med 720 000
    platser och högst 200 frön per planta (Langan m.fl. 2025, SI s. 44).
- **Slumpvis vinnare med vikten som sannolikhet** är "kombinationen" i
  weighted ensemble (Zhang m.fl. 2010, s. 7) och samma princip som
  superdroppsmetodens koalescens (Shima m.fl. 2009, ekv. 20). Den är
  väntevärdesriktig om E[Nⁱ] = n·ωⁱ (Douc m.fl. 2005, ekv. 3).
- **Driften** är en koalescent med takten Σwᵢ² per händelse (Koskela m.fl.
  2020, Remark 3). Banken får alltså en effektiv storlek i
  storleksordningen antalet platser, inte antalet frön.
- **Medelvärdesbildning är säker bara mellan paket som redan är lika.** Det
  gäller EBT:s tolerans (de Roos 2006, s. 14) och Unterstrassers närmaste
  grannar (Unterstrasser & Sölch 2014, s. 8). Den stryker variansen som
  urvalet verkar på (Sasaki & Dieckmann 2011, ekv. 25).
- **Två storheter kan inte bevaras exakt med en enda utgående partikel**
  (Vranic m.fl. 2015, s. 5). Antingen bevaras antalet exakt och massan i
  väntevärde (regel B), eller tvärtom (regel D).
- **Vilken plats som slås ihop** får inte bero på egenskaperna. Annars blir
  valet en urvalskraft (Castellani m.fl. 2013, s. 2).
- **Stratifierad eller residual omsampling** ger samma väntevärde med mindre
  drift än multinomial (Douc m.fl. 2005, s. 4–5).

## Diskussion

**Orsaken.** Regel A ger väntevärdesriktigt antal per genotyp men fel
fenotyp per frö. Fröets förråd vid etableringen kommer ur platsens medel, så
en småfröig genotyp som vinner platsen ärver de stora frönas massa.
Kostnaden ligger kvar hos modern. Etableringen är brant i förrådet (Hill 2),
så vinsten blir stor. Det förklarar att frömassan sjönk redan under de
första åren och att etableringarna blev färre: genotyperna byggde frön som
ensamma är för små.

**Valet av regel.**
- **Regel B** är weighted ensemble rakt av och väntevärdesriktig. Massan
  bevaras bara i väntevärde, och varje sammanslagning ändrar bankens kväve.
  Invariantsviten kräver exakt bevarande, och skillnaden måste i så fall
  regleras mot cellens fria näring, som etableringen redan gör. Det kan gå
  under noll.
- **Regel D** är massans motsvarighet: E[n′] = Σnᵢ eftersom P(i)·M/mᵢ = nᵢ.
  Massan är exakt. Frömassan M/n avviker från genotypens med högst 1/n,
  åt båda hållen. Den härledningen är min egen ur villkoret om viktning; den
  står inte i någon källa.
- **Regel C** har ett systematiskt fel mot stora frön.

**Antalet platser.** Väntevärdet beror inte på S. S avgör driften, och den
tillförda driften spelar roll bara om den är jämförbar med etableringens.
Omkring 1 100 etableringar per veckopass över 65 000 celler är ungefär en
planta per cell och år, ur en bank på omkring 500 frön per cell. Varje
etablering är redan en dragning ur banken. Under en opartisk regel ger även
få platser rätt marginalfördelning för den enda rekryten. Det som går
förlorat är korrelationerna mellan flera rekryter ur samma cell och kull,
och de är sällsynta. S = 16 skulle rymma nästan alla månadens mödrar.
Årsklasserna är inte mätta.

**Det som återstår ungefärligt.** Andelen grodda `f` vägs över genotyper när
platser slås ihop och läses sedan med vinnarens Ψb50. Felet är av samma slag
som medelmassan, men mindre, eftersom `f` bara räknar redan grodda. Det är
inte mätt.

## Slutsatser

1. Felet låg i regeln, inte i formen. Medelmassan i platsen ska bort.
2. Regel D är väntevärdesriktig och massbevarande. Regel B är
   väntevärdesriktig men bevarar massan bara i väntevärde.
3. S = 5 ger rätt väntevärde. S är en fråga om drift och kan prövas mot
   blomningen (B1), som samlar fröfallet.

**Förslag:** regel D i `_lagg_plats` och `sla_ihop_kull`, med S kvar på 5.
Därefter en ny 40-årskörning mot F1. Källorna registreras i `refs/README.md`
i samma commit som bygget.
