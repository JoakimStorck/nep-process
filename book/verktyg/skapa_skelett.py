"""Skapar bokens skelett: en kapitelfil per kapitel, innehållsfilen och DISPOSITION.md.

Kör från book/:  python3 verktyg/skapa_skelett.py
Befintliga kapitelfiler skrivs aldrig över; innehållsfilen och dispositionen
skrivs om. Ändra strukturen här och kör om, eller redigera filerna för hand
och låt skriptet vara.
"""
import os

DELAR = [
    ("Att simulera en värld", [
        ("01-varfor-simulera", "Varför simulera en värld", [
            "Modell och verklighet", "Mekanism och mönster",
            "Vad en simulering kan visa, och vad den inte kan",
            "Den här världen i korthet"]),
        ("02-simulering-och-spel", "Simulering är inte ett spel", [
            "Spelets värld är till för spelaren", "Bevarande i stället för budget",
            "Ingenting uppstår ur tomma intet", "Fast tid och bildrutans tid",
            "Bilden som mätinstrument", "Där simulering och spel möts"]),
        ("03-rum-och-tid", "Rum och tid", [
            "Cellen och skalan", "Ticken och takterna", "Tidsstegsinvarians",
            "Randen: ett fönster mot en större värld"]),
        ("04-organismer-som-data", "Organismer som data", [
            "En ontologi för växt och djur", "Kolumner i stället för objekt",
            "Identitet och plats", "Grannskap och lokal perception",
            "Att räkna snabbt: referensväg och kärna", "Var tiden går"]),
        ("05-att-veta", "Att veta att det stämmer", [
            "Bokföringen: det som inte får försvinna", "Invarianter",
            "Determinism och frön", "Den bitidentiska banan",
            "Brus, transienter och statistik"]),
        ("06-mekanism-och-kalla", "Mekanism, källa och frihet", [
            "Mekanism före heuristik", "Talen ur litteraturen",
            "Härlett, kalibrerat och valt",
            "Byggt, mätt, beslutat, förslag, falsifierat", "Modellens friheter"]),
    ]),
    ("Konstgjort liv", [
        ("07-automater", "Maskiner som gör sig själva", [
            "Von Neumanns automat", "Cellautomater och Conways liv",
            "Langton och livet vid kaoskanten"]),
        ("08-evolution-i-datorn", "Evolution i datorn", [
            "Genetiska algoritmer", "Biomorfer", "Tierra och Avida"]),
        ("09-kroppar-och-flockar", "Kroppar, hjärnor och flockar", [
            "Braitenbergs fordon", "Boids", "Evolverade varelser", "Neuroevolution"]),
        ("10-ekologi-i-datorn", "Ekologin i datorn", [
            "Från ekvationer till individer", "Daisyworld",
            "Sugarscape och agentbaserade samhällen",
            "Skogens luckmodeller och vegetationsmodellerna",
            "ODD: att beskriva en modell"]),
        ("11-spelen", "Spelen", [
            "Simulerade planeter", "Varelser att vårda", "Evolution som spelmekanik"]),
        ("12-oppna-fragor", "Öppna frågor", [
            "Öppen evolution", "Kontinuerliga världar", "Vad fältet söker i dag"]),
    ]),
    ("Världen som den är", [
        ("13-planeten-och-landskapet", "Planeten och landskapet", [
            "Ett utsnitt ur en planet", "Jordskorpan och havet",
            "Landskapets ojämnhet", "Vattnet ristar landskapet"]),
        ("14-klimatet", "Klimatet", [
            "Solen och årstiden", "Temperaturen", "Regnet", "Luftens törst"]),
        ("15-vattnet", "Vattnet", [
            "Markvattnet", "Avdunstning och transpiration", "Grundvattnet",
            "Bäckar, sjöar och hav", "Varför vattnet löses till jämvikt"]),
        ("16-naringen", "Näringen", [
            "Berget vittrar", "Kvävet ur luften", "Förnan och nedbrytarna",
            "Växtens och djurets kemi", "Vägen till havet"]),
        ("17-plantan-och-ljuset", "Plantan och ljuset", [
            "Vad en planta är i modellen", "Ljuset i ett bestånd",
            "Fotosyntes och andning", "Vatten mot kol", "Kolförrådet"]),
        ("18-plantans-form", "Plantans form", [
            "Rot eller skott", "Höjden som kapprustning", "Stjälken som pelare",
            "Plantan som sina skott"]),
        ("19-plantans-liv", "Plantans liv och död", [
            "Tillväxten och minimilagen", "Fröet: storlek mot antal",
            "Spridning och etablering", "Svält och röta", "Strategier som uppstår"]),
        ("20-djurets-kropp", "Djurets kropp", [
            "Energi och kväve", "Kroppens sammansättning", "Födan och tarmen",
            "Vad det kostar att leva", "Reserv, svält och tillväxt",
            "Dräktighet och diande", "Åldrandet utan klocka"]),
        ("21-djurets-form", "Djurets form", [
            "Måtten ur massan", "Munnen och räckvidden", "Benen och farten",
            "Förlagan"]),
        ("22-sinnen-och-beslut", "Sinnen och beslut", [
            "Vad djuret ser", "Sikten skyms", "Ropet", "Minnet",
            "Nätet och behovstrappan", "Rörelsen"]),
        ("23-dygnet-och-flocken", "Dygnet och flocken", [
            "Sömnen", "Flocken", "Sällskapet som behov"]),
        ("24-populationen", "Populationen", [
            "Arvet", "Två kön", "Fortplantningen som kapital",
            "Strid, rang och den som viker", "Rovdjur och byte", "Boom och krasch",
            "Invandringen över randen"]),
        ("25-bilden", "Bilden", [
            "Att se en modell", "Nära, mellan och fjärran", "Ljus och luft",
            "Konventionerna"]),
        ("26-det-som-saknas", "Det som ännu saknas", [
            "Marken som äger något", "Faunans reglering",
            "Det modellen medvetet utelämnar", "En idé: maiarna"]),
    ]),
    ("Att bygga en värld", [
        ("27-iterationen", "Iterationen", [
            "Planer och vad som hände", "Mekanismen som saknades",
            "Dokumenten som minne", "Att mäta före bygge"]),
        ("28-med-ai", "Med AI som medarbetare", []),
    ]),
]
BILAGOR = [("A-tidslinje", "Tidslinje"), ("B-storheter", "Storheter, enheter och ord")]


def kapiteltext(fil, titel, avsnitt):
    rader = [f"% {titel}. Text: författaren. Underlag: underlag/{fil}.md",
             f"\\chapter{{{titel}}}\\label{{kap:{fil[3:]}}}", ""]
    for a in avsnitt:
        rader += [f"\\section{{{a}}}", "% (text)", ""]
    return "\n".join(rader) + "\n"


def main():
    inc, md = [], ["# Disposition", "",
                   "Genereras av `verktyg/skapa_skelett.py`. Varje kapitel har en",
                   "textfil i `kapitel/` och en underlagsfil i `underlag/`.", ""]
    for del_titel, kapitel in DELAR:
        inc.append(f"\\part{{{del_titel}}}")
        md += [f"## {del_titel}", ""]
        for fil, titel, avsnitt in kapitel:
            p = os.path.join("kapitel", fil + ".tex")
            if not os.path.exists(p):
                with open(p, "w") as f:
                    f.write(kapiteltext(fil, titel, avsnitt))
            inc.append(f"\\include{{kapitel/{fil}}}")
            md.append(f"- **{fil[:2]} {titel}**")
            md += [f"  - {a}" for a in avsnitt]
        md.append("")
    inc.append("\\appendix")
    md += ["## Bilagor", ""]
    for fil, titel in BILAGOR:
        p = os.path.join("kapitel", fil + ".tex")
        if not os.path.exists(p):
            with open(p, "w") as f:
                f.write(f"% {titel}\n\\chapter{{{titel}}}\\label{{bil:{fil[2:]}}}\n% (text)\n")
        inc.append(f"\\include{{kapitel/{fil}}}")
        md.append(f"- **{fil[0]} {titel}**")
    with open(os.path.join("kapitel", "innehall.tex"), "w") as f:
        f.write("% Genereras av verktyg/skapa_skelett.py\n" + "\n".join(inc) + "\n")
    with open("DISPOSITION.md", "w") as f:
        f.write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
