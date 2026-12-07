# Data till figurerna

Tabeller som figurskripten i `figure-scripts/` läser och som inte finns i
modellens kod. Varje fil har sin härkomst här.

| fil | innehåll | härkomst |
|---|---|---|
| `msleep.csv` | 83 däggdjur: sömn per dygn, kroppsmassa, kost (`vore`) | ggplot2-paketets datamängd `msleep`, sammanställd ur Allison & Cicchetti 1976 och Savage & West 2007. Det är den fil projektets sömnregel är anpassad till: de 32 växtätarna ger 9,47 · M^−0,159 h, r = −0,88, exakt som `phenotype.SOMN_H_REF` och `SOMN_EXP` (docs/synens-axlar.md, sömnen). Härkomsten bortom ggplot2 är inte kontrollerad (kapitel 23, not om Zepelins tabeller). |
