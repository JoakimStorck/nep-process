# Data till figurerna

Tabeller som figurskripten i `figure-scripts/` läser och som inte finns i
modellens kod. Varje fil har sin härkomst här.

| fil | innehåll | härkomst |
|---|---|---|
| `msleep.csv` | 83 däggdjur: sömn per dygn, kroppsmassa, kost (`vore`) | ggplot2-paketets datamängd `msleep`, sammanställd ur Allison & Cicchetti 1976 och Savage & West 2007. Det är den fil projektets sömnregel är anpassad till: de 32 växtätarna ger 9,47 · M^−0,159 h, r = −0,88, exakt som `phenotype.SOMN_H_REF` och `SOMN_EXP` (docs/synens-axlar.md, sömnen). Härkomsten bortom ggplot2 är inte kontrollerad (kapitel 23, not om Zepelins tabeller). |
| `pontzer-2007.csv` | Höftens höjd (effektiv benlängd, trochanter till mark i stående) och massa för nio däggdjur | Pontzer 2007 (`refs/pontzer-2007.pdf`), tabell 1 s. 1754 och tabell 2 s. 1755. Massan är kolumnen för benlängden där den finns (råtta 0,20, katt 4,0, häst 448, elefant 1 632), annars transportkostnadens. Renens höjd är skattad ur mankhöjden (s. 1755). De sju med `ja` är förlagans regression (`djurets_forlaga.HOFT_A_M`, `HOFT_EXP`, 0380); häst och elefant ligger utanför modellens massor. Fåglar, utter, mink, näbbdjur, människa, ödlor och leddjur i tabellerna är inte med. |
| `p0392-forflyttning.csv` | Djurens förflyttning med timtick: per frö medianmassan och medianen av varje djurs nettoförflyttning och bana per dygn | Sammanfattningsraderna i `runs/p0392/t92_s1.txt`–`s8.txt` (ignoreras av git), skrivna av `runs/p0392/tim2.py`: `oppen6`, timtick, frö 1–8, 150 dygn, mått från dygn 30, på koden vid 0392 (KRONIKA 0392). Utskriften avrundar till hela meter; 0 betyder under en halv meter. |
