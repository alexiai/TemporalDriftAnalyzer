# Seminar 7 · Ghid de susținere

## Repetiție de 15 minute

| Minute | Cine | Ce arătăm |
| --- | --- | --- |
| 0–1 | Membrul 1 | Teaser și întrebarea echipei de monitorizare. Mai seamănă profilurile curente cu cele de referință? |
| 1–4 | Membrul 1 | Cele trei ferestre Synthea, 63 de variabile, șase domenii. Un pacient comun rămâne într-un singur lot. Arătați diferența dintre efectivele EDA și cele din analiză. |
| 4–7 | Membrul 2 | Teste pe valori și lipsuri, corecția Holm, apoi clasificatori care încearcă să distingă loturile. AUC măsoară separabilitatea. Comparați controlul și pandemia. |
| 7–9 | Membrul 2 | E1, 1.280 de rulări. Folosiți figura Dependency din raportul academic. La nivelul 4, Holm detectează în 3% din rulări, gradient boosting în 100%. Permutarea păstrează distribuția individuală. |
| 9–12 | Membrul 3 | Demo live, apoi raportul V2 arhivat. Agentul a propus cinci factori în primul draft pandemic. Validatorul a cerut zece. Arătați runda de revizie și aprobarea umană. |
| 12–14 | Membrul 3 | SWOT și limite. Evidențiați efectul regulii de alarmare și limitele evaluatorului LLM. |
| 14–15 | Toți | Concluzia, ce am valida în continuare și marjă pentru întrebări. |

## Traseu demonstrativ

1. Din selector alegeți **Synthetic · Seasonal control**. W1 → W2, 3.342 și 3.337 de profiluri, zero semnale Holm, AUC HGB 0,504. Absența semnalului nu demonstrează identitatea distribuțiilor.
2. Selectați **Synthetic · Pandemic onset**. W2 → W3, 2.506 și 6.974 de profiluri. Sunt 45 de semnale Holm și 50 BH. Deschideți COVID-19, de la 0% la 90,3%. Selectați Diagnoses pentru 21 din 27.
3. **Validation → Run experiment**, Mixed, nivel 3, 1.000 per lot, seed 7. La repetiția locală, 3 din 3 detectate și zero fals pozitive. Este un exemplu individual. Pentru performanța generală arătați tabelul E1. Dacă aveți timp, rulați și **New analysis → Seasonal control → Run live**.
4. **Real data → Report** pornește Gemini. Introduceți numele, selectați **Reject & re-analyze → Verify significance → Bonferroni → Confirm decision**. În **What changed** comparați 1/9 la 0,05 cu 0/9 la 0,0125. Arătați istoricul și exportați JSON. Pentru o investigație cu același prag folosiți separat **Seasonal control → Inspect a feature → Age**. Pregătiți din timp exporturile pentru cazul unei întreruperi de internet.

## SWOT

| | Favorabil | Limitări și riscuri |
| --- | --- | --- |
| Intern | Testele localizează variabilele schimbate. Clasificatorii pot detecta și modificări ale relațiilor. Seed-ul și exporturile ajută reproducerea. | Regula „oricare detector” a dat 15% alarme false în E1. Validatorul poate interpreta greșit notația științifică. Reviewerul a avut șase obiecții nejustificate și patru justificate. |
| Extern | Echipele pot verifica o nouă versiune a generatorului. Următorul experiment poate compara pragul actual cu împărțirea Bonferroni, care a dat 3% alarme false în E1. | Datele reale pot avea codificări și lipsuri diferite. Schimbarea versiunii Gemini poate modifica textul. Înainte de utilizare clinică ar fi necesare validare externă și controlul accesului. |

## Teaser propus · 30 de secunde

- 0–8 s. Cadru cu lotul de control. „În 2019, două ferestre consecutive arată aproape la fel.”
- 8–17 s. Treceți la pandemie și deschideți Diagnoses. „Câteva luni mai târziu, 45 din 63 de variabile se schimbă. Unde se concentrează schimbarea?”
- 17–24 s. Deschideți detaliul COVID-19 și comparați proporțiile. „Vedem diferența, testul și distribuțiile.”
- 24–30 s. Raport și revizie. „Echipa poate verifica dovezile înainte să decidă ce investighează.”

## Înainte de predare

Verificați accesul la instanța folosită pentru demo, proiectorul, PDF-ul imprimat din browser și exporturile. Păstrați și rapoartele Markdown din app/results/agent_runs. Pregătiți fișierul video și suportul vizual final. Verificați în repository contribuțiile fiecăruia, PR-urile cerute pe etapă, sursele LaTeX, PDF-ul și termenul de predare. Includeți SWOT în materialul final.

## Extensie după S6 · demonstrația pe date reale

Înlocuiți aproximativ 60 de secunde din demo cu **Real data → Run live**. Selectați Admission type, apoi deschideți prima variabilă din Drift map. Datele provin din [MIMIC-IV Clinical Database Demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/), Johnson et al., PhysioNet, 2023, ODbL 1.0.

„Am folosit prima internare disponibilă pentru fiecare dintre 100 de pacienți deidentificați. Comparăm 43 și 57 de pacienți grupați după anul de referință. Datele internărilor sunt decalate individual, deci nu putem atribui schimbarea unui eveniment calendaristic precis. Din nouă variabile, tipul internării este singura semnalată după Holm, p ajustat aproximativ 0,0154. Niciun clasificator nu a separat semnificativ loturile. Eșantionul mic și categoriile rare limitează interpretarea testului chi-pătrat.”

Pe Synthea folosiți Synthetic → Compare distributions → Active conditions. Axa orizontală reprezintă percentilele. Din Drift map selectați Evidence scatter pentru a distinge mărimea schimbării de evidența statistică. E1 rămâne experimentul controlat pentru precision și recall. Nu comparați direct proporțiile 1/9 și 45/63 ca măsură a fidelității datelor sintetice. Populațiile, perioadele și variabilele diferă.

