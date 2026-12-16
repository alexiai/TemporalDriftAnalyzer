# Temporal Drift Analyzer — ghid de utilizare și de prezentare

**Challenge 5 · Detecting Drift in Synthetic EHR Data · Advanced Machine Learning · Grupa 18**

Aplicația răspunde la trei întrebări. S-au schimbat datele pacienților între două perioade? În ce domenii se concentrează schimbarea? Ce valori au crescut, au scăzut sau lipsesc mai des?

Imaginează-ți că o echipă dintr-un spital a construit un model folosind date din 2019. În 2020 apar diagnostice și tipare de utilizare diferite. Înainte de a decide dacă trebuie reevaluat modelul, echipa vrea să vadă **ce s-a schimbat în datele de intrare**. Acesta este rolul aplicației. Nu avem aici predicțiile și rezultatele clinice necesare pentru a demonstra că modelul spitalului a devenit mai puțin precis.

**Dacă ai doar un minut**, pornește [Start.cmd](Start.cmd), intră în [aplicația locală](http://127.0.0.1:8051/), apasă **Synthea**, apoi **Diagnoses** în harta de drift și **COVID-19** în tabel. Vei trece de la verdictul general la o schimbare concretă de prevalență, de la 0% la 90,3%. Închide detaliul cu **×** și intră în **Report** pentru concluzii și export.

> Ghidul păstrează denumirile în engleză de pe ecran. În explicații folosim virgula zecimală. Interfața folosește notația americană. De exemplu, `2,506` înseamnă 2.506 persoane, iar `0.971` înseamnă 0,971.

<a id="tur"></a>
## Ce face aplicația în plus față de cerință și de raport?

**Da, există funcții în plus.** Cel mai bun exemplu este butonul **Real data**. Raportul S6 descrie experimente pe date sintetice Synthea. În aplicație poți rula aceleași metode și pe un eșantion real deidentificat din MIMIC-IV Demo. Când prezinți, numește această analiză „extensie după S6”.

| Cum o prezinți | Ce intră aici | Ce arăți în aplicație |
|---|---|---|
| **Cerința minimă din Challenge 5** | Două loturi, indicatori de drift, vizualizare pe domenii, clasamentul factorilor, export și validare cu schimbări injectate. | **Overview → Features → Validation → Report**. |
| **Alegerile voastre din raportul S6** | Cele 63 de variabile Synthea, loturile fără pacienți comuni, testele Holm și BH, PSI, cele trei modele, experimentele E1 și evaluarea V0–V2. Challenge 5 nu impunea această combinație precisă. | Comparațiile Synthea, rezultatele pe coloane. E1 și evaluarea agenților se consultă separat în raport. |
| **Cerință a cursului, peste MVP-ul Challenge 5** | Orchestrarea agenților era punctată separat la Seminarul 6. Face parte deja din raport. | Evaluarea istorică rămâne în raportul academic. În Report, Gemini rulează agenții pe comparația activă. |
| **Extensie de analiză după S6** | 100 de pacienți reali deidentificați, nouă variabile, două grupe de ani de referință. MIMIC-IV era indicat ca sursă posibilă în cerință. Experimentul concret este nou. | **Real data → Run live**. |
| **Extensii de utilizare și prezentare** | Elicea 3D, navigarea directă între surse, istoricul temporar, harta interactivă, filtrarea combinată, exportul selecției, formularul de revizie și experimentul configurabil în browser. | Arată cum ajungi de la un semnal la dovezi și la o decizie. Aceste facilități folosesc motorul analitic existent. |

**Ce să nu promiți la susținere.** Aplicația nu monitorizează automat un spital în timp real. **Run live** recalculează o comparație la cerere. Butonul nu pornește Gemini. **Synthetic** și **Real data** deschid două analize separate. Nu există un test direct de fidelitate între Synthea și MIMIC-IV.

<a id="pagini"></a>
## Tur vizual — deschide aplicația lângă acest ghid

Pornește [Start.cmd](Start.cmd), apoi deschide [Temporal Drift Analyzer](http://127.0.0.1:8051/). Urmează numerele din cercurile verzi în fiecare imagine. Sunt repere adăugate în ghid. Imaginile sunt **scheme simplificate ale paginilor**, cu valori din proiect. În aplicație vei vedea și celelalte rânduri, animațiile și controalele. Pe un ecran îngust, unele carduri apar unul sub altul.

[1. Intrare](#tur-start) · [2. Overview](#tur-overview) · [3. Features](#tur-features) · [4. Validation](#tur-validation) · [5. Report](#tur-report) · [6. New analysis](#tur-new) · [7. Real data](#tur-real) · [Manual și formule](#manual)

<a id="tur-start"></a>
### 1. Pagina de intrare — de unde încep?

![Pagina de intrare cu ajutorul sus, butoanele de acces în stânga, exemplele jos și elicea în dreapta](documentation/tur/start.svg)

1. **How it works**, în dreapta sus, deschide explicația scurtă a aplicației. Apasă **×** pentru a reveni.
2. **Open dashboard** te duce la comparația activă. La prima deschidere vezi pandemia. **Upload CSV** te duce la cele două câmpuri de import.
3. **Synthea** și **MIMIC-IV** sunt scurtături către exemplele pregătite. Pentru acest tur apasă **Synthea**.
4. **Drag to rotate** îți permite să rotești ADN-ul cu mouse-ul sau cu degetul. **Ⅱ / ▶** controlează animația. Elicea este element de design. Aplicația analizează dosare medicale, fără date genetice.

**Ce este în plus?** Pagina animată și scurtăturile. Partea cerută de proiect începe odată cu selectarea celor două loturi. [Toate comenzile de navigare](#pornire).

<a id="tur-overview"></a>
### 2. Overview — există o schimbare și unde o văd?

#### Partea de sus · citește de la stânga la dreapta

![Overview cu loturile W2 și W3, cele patru carduri, distribuția afecțiunilor active și cercul domeniilor](documentation/tur/overview.svg)

1. **Identifică loturile.** În bara de sus verifică **Synthetic · Pandemic onset**. Sub titlu citești W2, cu 2.506 profiluri, și W3, cu 6.974. Săgeata merge de la referință la perioada curentă. Dacă alegi **Seasonal control**, toate cifrele se schimbă pentru că acum compari W1 cu W2.
2. **Cele patru carduri.** Verdictul descrie loturile. Din 63 de variabile testate, 45 sunt semnalate. Acoperirea este 63/63, adică 100%. Ultimul card arată durata calculului. Deschide **Technical details · classifier tests** pentru AUC.
3. **Compare distributions.** Alege **Active conditions** și urmărește verticala de la 50%. Linia mov indică mediana de **3** afecțiuni active în lotul de referință, iar cea verde mediana de **9** în lotul curent. Axa orizontală ordonează valorile de la mici la mari. Nu arată lunile anului. Dacă selectezi un cod precum **COVID-19**, liniile sunt înlocuite cu bare pentru absență și prezență.
4. **Domain mix.** În modul **Tested**, centrul arată 63 de variabile analizate. Alege **Flagged** și vei vedea 45 de semnale. Treci cu mouse-ul peste o felie pentru valoare. Apasă felia pentru lista variabilelor din acel domeniu.

**De reținut despre culori.** Fundalurile celor patru carduri sunt decorative. În graficul de comparație, mov și verde disting loturile. În cerc, culorile disting domeniile. Citește legenda fiecărui grafic separat.

#### Mai jos pe aceeași pagină · derulează până la Drift map

![Harta variabilelor, proporția din Diagnoses, primul factor și un rând din tabelul clasificatorilor](documentation/tur/map.svg)

1. **Drift map → Feature tiles.** Fiecare pătrat este o coloană. Cifra este rangul ei global. În Diagnoses, pătratul **1** deschide COVID-19. Rozul combină semnal Holm și PSI peste 0,25. Movul indică restul semnalelor Holm. Gri-verzui înseamnă fără semnal Holm. Comută pe **Evidence scatter** pentru a vedea efectul spre dreapta și forța dovezii statistice în sus. Fiecare punct rămâne o variabilă.
2. **Drift by domain.** În Diagnoses sunt **21 din 27** semnalate. Aici numitorul este numărul de diagnostice și indicatori din domeniu. În cercul Flagged, același domeniu reprezintă **21 din 45** de semnale totale.
3. **Top drift drivers.** Lista scurtă arată primele cinci schimbări semnificative. COVID-19 trece de la 0% la 90,3%. PSI 10,33 indică o redistribuire mare. Direcția creșterii se citește din procente. **All features →** deschide tabelul complet.
4. **Classifier two-sample tests.** Pe ecran sunt trei clasificatori. Schema ilustrează un singur rând. Citește AUC împreună cu p și **Detected / Clear**. AUC măsoară separarea loturilor. Nu reprezintă precizia unui diagnostic. **Review report** duce la raport.

**Ce vine din proiect?** Verdictul, domeniile și clasamentul sunt cerute. Modelele și regulile sunt documentate în S6. Comutarea între reprezentări și navigarea prin clic sunt facilități ale interfeței. [Detaliile tuturor graficelor](#overview).

<a id="tur-features"></a>
### 3. Features — ce anume s-a schimbat?

![Exemplu de filtrare pentru COVID, domeniul Diagnoses și semnale Holm, cu două rezultate](documentation/tur/features.svg)

1. Intră în **Features** din stânga. Scrie **COVID**, alege **Diagnoses**, apoi **Holm flagged** și **By rank**. În exemplul pandemic rămân două rezultate. Filtrele restrâng lista afișată, fără să refacă testele statistice.
2. **Export view ↓** salvează cele două rânduri din exemplu. Dacă vrei toate cele 63, folosește **Report → Features CSV**.
3. Urmărește primul rând. **#1** este rangul. **COVID-19** este numele coloanei. **0% → 90,3%** arată ce s-a modificat. **PSI** cuantifică diferența. **Holm p** arată semnificația după corecție. **AUC drop** arată cât pierde modelul când amesteci acea coloană. **Detected** confirmă semnalul Holm.

#### Apasă COVID-19 · se deschide o fereastră peste tabel

![Detaliul COVID-19 cu valorile 0 și 1, proporțiile lipsă, testele și mărimea efectului](documentation/tur/detail.svg)

1. **Identitate.** Codul intern este `dx_840539006`. Tipul **binary** înseamnă că indicatorul poate fi 0 sau 1.
2. **Distribution.** La rândul **1** citești prezența codului. În W2 îl au 0 din 2.506 profiluri. În W3 îl au 6.298 din 6.974, adică 90,3%. La rândul **0** sunt cele 676 de profiluri W3 fără cod. **Missing = 0%** confirmă că absența codului și lipsa datelor sunt lucruri distincte.
3. **Test.** În acest caz, p brut și ambele valori ajustate sunt sub 0,001. Diferența rămâne semnificativă după corecțiile pentru testarea mai multor coloane.
4. **Efect și importanță.** SMD pozitiv indică o creștere. Scăderea AUC de aproximativ 0,025 la permutare arată că modelul folosește informația coloanei. Apasă **×** sau **Esc** pentru a reveni la tabelul filtrat.

**Ce este în plus?** Investigarea prin filtre combinate, fereastra de detaliu și exportul selecției. [Toate filtrele și coloanele](#features) · [Cum explici formulele](#statistica).

<a id="tur-validation"></a>
### 4. Validation — cum știu dacă aplicația detectează corect?

**Shift → Strength → Run experiment → Overview**. În **Advanced settings** poți schimba numărul de profiluri și seed-ul.

1. **Run a controlled shift.** Lasă Mixed, nivelul 3, 1.000 de profiluri în fiecare lot și seed 7. Apasă **Run experiment**. Vei ajunge în Overview. Derulează până la **Injected features · Holm** și compară țintele cu rezultatul. Cu trei ținte detectate din trei și fără alarme suplimentare, Precision și Recall sunt ambele 100%. Acest exemplu e o singură rulare. Experimentul folosește W1 sintetic chiar dacă înainte te uitai la MIMIC-IV.
2. Verifică și țintele ratate (FN). Repetă cu **None** pentru a verifica alarmele false când nu injectezi schimbări. Rezultatele istorice E1 se discută separat în raport.

<a id="tur-report"></a>
### 5. Report — cum justific și păstrez rezultatul?

1. Deschide **Report**. Pentru datele incluse în proiect, Gemini începe automat. Consultă verdictul statistic, rezumatul, factorii și observațiile reviewerului.
2. În **Human review** introdu numele, alege acțiunea și apasă **Confirm decision**. Vezi [secțiunea 9](#report) pentru cele cinci investigații.
3. **Evidence JSON** păstrează deciziile. **Save approved PDF** devine disponibil după aprobare.

<a id="tur-new"></a>
### 6. New analysis — cum lansez o comparație proprie?


1. **Explore real data** deschide exemplul MIMIC-IV deja calculat. Dacă vrei o rulare nouă, folosește apoi **Run live** în caseta sursei.
2. **Synthea comparisons.** Primul **Run live** reface controlul W1 → W2. Al doilea reface pandemia W2 → W3. Vei găsi rezultatul sub un nume **Run …** în selectorul de sus.
3. **Compare two CSV files.** Pentru exercițiu, descarcă W2 și W3 din **Sample profiles**. Încarcă W2 la Reference și W3 la Current. Apasă **Analyze files**. Verifică dacă ai obținut aceleași efective ca în arhivă. Pentru date proprii ai nevoie de două fișiere cu aceleași variabile, câte un rând pe pacient și coloana `patient_id`.

**Ce este în plus?** Comparația a două loturi este cerută și apare în raport. Descărcarea exemplelor, validările formularului și istoricul temporar facilitează repetarea ei fără comenzi în terminal. [Formatul CSV, limite și exemplu](#import).

<a id="tur-real"></a>
### 7. Real data — cum arată extensia pe date reale?

**Real data** este o altă sursă în aceleași pagini Overview, Features și Report. Nu este o a șasea opțiune din meniul lateral.

![MIMIC-IV cu cele două grupe de referință, verdictul pe nouă variabile și categoria URGENT din tipul internării](documentation/tur/real.svg)

1. **Citește întâi caseta sursei.** Sunt 43 și 57 de pacienți diferiți. Grupele 2011–2013 și 2014–2016 se referă la anii de referință ai pacienților. Din cauza decalării datelor, etichetele nu identifică exact anii internărilor.
2. **Compară cardurile.** O variabilă din nouă este semnalată după Holm. Gradient boosting are AUC aproximativ 0,498. Verdictul Marginal drift este posibil deoarece testul individual poate declanșa alarma chiar dacă modelele nu separă convingător loturile.
3. **Alege Admission type și deschide detaliul.** Caută rândul URGENT. Sunt 2 din 43 de profiluri în prima grupă și 21 din 57 în a doua. Schema izolează această categorie. Testul statistic este pentru distribuția tipurilor de internare în ansamblu, nu un test separat doar pentru URGENT. Eșantionul este mic și unele categorii sunt rare.

**Ce poți spune la prezentare.** „După raportul S6, am verificat dacă motorul funcționează și pe profiluri clinice reale deidentificate. Am păstrat metodele, dar am reconstruit variabilele pentru schema MIMIC-IV. Rezultatul este exploratoriu. Nu putem deduce din aceste două eșantioane că practica întregului spital s-a schimbat.”

[Cum au fost construite profilurile](#date) · [Metoda și licența MIMIC-IV Demo](app/data/processed/mimic/README.md) · [Scenariul demonstrației](#demo) · [Înapoi la tur](#tur)

---

<a id="manual"></a>
## Manual de referință — cuprins

1. [Cerința, MVP-ul și indicatorii de evaluare](#cerinta)
2. [Pornire, pagina de intrare și navigare](#pornire)
3. [Sursele și dicționarul datelor](#date)
4. [Overview — verdictul, graficele și clasificatorii](#overview)
5. [Features — filtre, coloane și detaliul unei variabile](#features)
6. [Statistica explicată prin exemple](#statistica)
7. [New analysis — rulări live și fișiere proprii](#import)
8. [Validation — schimbări injectate](#validation)
9. [Report — revizie umană și export](#report)
10. [Dicționarul CSV și JSON](#export)
11. [Demonstrație, întrebări și limite](#demo)
12. [Depanare, cod și reproducere](#cod)

<a id="cerinta"></a>
## 1. Ce cere Challenge 5 și cum arătăm că am implementat

**EHR** înseamnă dosar electronic de sănătate. **Drift temporal** înseamnă că distribuția unor date sau relațiile dintre variabile se schimbă în timp. **Cohortă**, **lot** și **batch** desemnează aici grupul de profiluri analizat împreună. O **feature** este o coloană, de exemplu vârsta. Un **driver** este o variabilă care ajută la descrierea sau separarea loturilor. Termenul nu stabilește o cauză.

- **Reference / baseline / R** este lotul de referință, de obicei perioada mai veche.
- **Current / future / C** este lotul comparat cu referința. „Future” înseamnă ulterior față de referință. Aplicația nu prezice pacienți viitori.
- **R → C** indică ordinea comparației. De regulă sunt persoane diferite. O medie care crește nu înseamnă că fiecare pacient a înregistrat o creștere.

### Cele șase funcții minime cerute

| Cerință din Challenge 5 | Unde o demonstrezi | Ce dovadă oferi |
|---|---|---|
| Two datasets | **New analysis → Compare two CSV files** sau selectorul de comparații | Două loturi cu aceleași variabile, numele și efectivele lor după eliminarea suprapunerii. |
| Drift metrics dashboard | **Overview** | Verdict, număr de variabile semnalate, AUC, durată și comparații de distribuții. |
| Domain-level drift views | **Domain mix**, **Drift map**, **Drift by domain** | Vezi unde se concentrează semnalele și poți deschide doar variabilele unui domeniu. |
| Top drift drivers list | **Top drift drivers → All features** | Clasament, direcția schimbării, efect, teste și contribuția la separarea loturilor. |
| Export report | **Report** | CSV și JSON pentru dovezi, PDF pentru raportul aprobat. |
| Validate with injected shifts | **Validation → Run experiment** | Știi ce coloane au fost modificate și verifici câte a recuperat detectorul. |

### Cei patru KPI din cerință

| KPI | Cum îl măsurăm | Cum îl explicăm corect |
|---|---|---|
| Drift detection precision / recall | **Injected features · Holm** și evaluarea experimentală | Necesită o listă cunoscută de modificări. Pentru comparațiile naturale nu știm toate schimbările adevărate. |
| % feature coverage | Numărul de variabile testate împărțit la numărul de variabile eligibile din schema declarată | În exemplul Synthea, 63/63 = 100% acoperire a profilului construit. **45/63 = 71,4%** este proporția semnalată. Vezi **Feature coverage**. |
| Time to identify drift drivers | **Analysis time** pentru motorul statistic | Cronometrăm etape diferite. Timpul unei persoane care investighează rezultatul nu este măsurat automat. |
| Interpretability — human review | Comparații R → C, distribuții, raport, observații și decizie umană | Arată cum poate un evaluator să verifice și să conteste o concluzie. Nu există un scor numeric de satisfacție al utilizatorului. |

**Legătura cu grila de notare.** Seminarul 4 acordă 10 puncte pentru EDA și modele ML, iar Seminarul 6 acordă 20 pentru orchestrarea agenților. La Seminarul 7, aplicația instalată și accesibilă valorează 10 puncte, iar SWOT și prezentarea valorează 20. Restul punctelor sunt pentru etapele raportului. Funcționarea pe localhost dovedește rularea locală. Confirmați separat forma de deployment acceptată de cadrul didactic. Pregătiți teaserul, suportul vizual, apărarea orală de aproximativ 15 minute și demonstrația cu participarea întregii echipe. Vezi [planul pentru Seminarul 7](documentation/Seminar7.md).

<a id="pornire"></a>
## 2. Cum pornești aplicația și ce face fiecare control de navigare

### Pornire pe Windows

1. Deschide folderul proiectului care conține `app`, `documentation` și [Start.cmd](Start.cmd).
2. Dă dublu clic pe **Start.cmd**. La prima rulare ai nevoie de Python compatibil, de exemplu 3.11, și de internet pentru instalarea pachetelor web. Pentru Report configurează Gemini conform secțiunii 9.
3. Lasă consola deschisă. Când apare adresa, deschide [http://127.0.0.1:8051/](http://127.0.0.1:8051/). Dacă serverul este deja pornit, intră direct la adresă.
4. Înainte să reîncarci fila, exportă rezultatele și deciziile pe care vrei să le păstrezi. Oprește serverul cu **Ctrl+C** în consolă după demonstrație.

### Pagina de intrare

| Element | Ce face |
|---|---|
| **TDA**, titlul și **Clinical data monitoring** | Identifică aplicația și scopul ei. Animația ADN este vizuală. Analiza se bazează pe profiluri EHR tabulare, fără secvențe genetice. |
| **How it works ↗** | Deschide o explicație scurtă despre alegerea loturilor, investigare și raportare. **×** sau **Esc** închide fereastra. |
| **Open dashboard ↗** | Deschide **Overview** pentru comparația activă. La prima pornire este exemplul pandemic. Dacă ai revenit la pagina de intrare, păstrează lotul selectat în acea filă. |
| **Upload CSV** | Deschide direct formularul pentru două fișiere. Alegerea fișierelor și lansarea analizei sunt pași separați. |
| **Explore samples → Synthea** | Deschide comparația pandemică sintetică salvată. Pentru controlul sezonier folosește selectorul de sus. |
| **Explore samples → MIMIC-IV** | Deschide exemplul real deidentificat. |
| **Drag to rotate** | Trage orizontal elicea pentru a-i schimba orientarea. **Ⅱ** oprește rotația, **▶** o reia. Cu preferința de sistem pentru mișcare redusă, rotația pornește oprită. |

### Bara de sus și meniul lateral

| Control | Efect și situație de utilizare |
|---|---|
| **Temporal Drift Analyzer** cu sigla ADN | Revii la pagina de intrare fără a reîncărca fila. |
| **Synthetic** | Selectează din nou exemplul pandemic Synthea. |
| **Real data** | Selectează exemplul MIMIC-IV Demo calculat de server. |
| **My CSV** / **＋ Upload CSV** | Te duc la import. Pentru a redeschide o analiză CSV deja efectuată, caută rularea în selector. |
| **Comparison** — meniul cu numele comparației | Alegi **Synthetic · Pandemic onset**, **Synthetic · Seasonal control**, **Real data · MIMIC-IV Demo** sau **Run 1**, **Run 2** etc. O schimbare te readuce în Overview. Nu recalculează rezultatul. |
| **Overview** | Vezi verdictul și unde merită investigat. |
| **Features** | Cauți variabile individuale, verifici dovezi și exporți o selecție. |
| **Validation** | Testezi o modificare cunoscută sau consulți performanța istorică a metodelor. |
| **Report** | Revizuiești și exporți comparația activă. |
| **New analysis** | Alegi o recalculare Synthea, deschizi datele reale, încarci CSV-uri sau mergi la experiment. |
| **Research use only** | Aplicație de cercetare și demonstrație. Nu formulează diagnostice sau recomandări de tratament. |

**Ce se păstrează când navighezi?** Rezultatele rulate și deciziile înregistrate sunt legate de fila deschisă. Filtrele și câmpurile încă neconfirmate se pot reseta la schimbarea paginii. Refresh-ul reconstruiește lista inițială și elimină istoricul local. Două rezultate cu același titlu pot avea proveniență diferită. Verifică numărul rulării, eticheta sursei și seed-ul.

<a id="date"></a>
## 3. Ce date intră în analiză

### 3.1 Synthea — exemplul principal din cerință

Pornim de la exportul sintetic Synthea COVID-19 10K. Într-o fereastră de 90 de zile includem pacienții cu cel puțin o întâlnire medicală. Agregăm evenimentele fiecărei persoane într-un rând. Ferestrele includ ziua de început și exclud capătul din dreapta.

| Fereastră | Început inclus | Sfârșit exclus | Profiluri înainte de separare |
|---|---|---|---:|
| W1 · Summer 2019 | 1 iunie 2019 | 30 august 2019 | 4.368 |
| W2 · Autumn 2019 | 30 august 2019 | 28 noiembrie 2019 | 4.390 |
| W3 · Spring 2020 | 28 februarie 2020 | 28 mai 2020 | 8.862 |

**De ce se schimbă numărul pacienților din W2?** Dacă o persoană apare în ambele ferestre comparate, algoritmul o păstrează aleatoriu într-una singură, cu seed 7. W2 are alte suprapuneri cu W1 decât cu W3. Separarea reduce dependența dintre loturi, cu prețul pierderii unor observații.

| Comparație | Reference → Current după separare | Semnale Holm | AUC gradient boosting | Întrebarea |
|---|---|---:|---:|---|
| Seasonal control | W1 (3.342) → W2 (3.337) | 0/63 | 0,504 | Există un semnal între două perioade apropiate din 2019? |
| Pandemic onset | W2 (2.506) → W3 (6.974) | 45/63 | 0,971 | Ce se schimbă când în scenariul sintetic apar evenimentele pandemice? |

Valorile sunt cele din [rezultatele arhivate](app/results/first_results/summary.csv). „Control” exprimă așteptarea unei schimbări mici. Doar experimentul controlat **None** garantează că programul nu introduce deliberat o schimbare.

### 3.2 Cele 63 de variabile Synthea

| Domeniu | Număr | Ce reprezintă |
|---|---:|---|
| **Demographics** | 4 | Vârsta în ani, genul, rasa și etnia din profilurile sintetice. Descriu componența lotului. |
| **Utilization** | 9 | Numărul total de întâlniri, vizitele ambulatorii, preventive, outpatient, de urgență, urgent care, internările, procedurile și imunizările. Categoriile sunt cele din export. |
| **Length of stay** | 3 | `inpatient_days` — zile de spitalizare, `max_stay_hours` — cea mai lungă ședere în ore, `mean_visit_minutes` — durata medie a vizitelor în minute. |
| **Cost** | 3 | `total_claim_cost` — costul total declarat, `payer_coverage_ratio` — fracția acoperită de plătitor, `insurance` — categoria de asigurare. O fracție 0,8 înseamnă 80%. |
| **Diagnoses** | 27 | Număr de afecțiuni active, număr de diagnostice noi și 25 de indicatori `dx_…`. |
| **Medications** | 17 | Număr de medicamente active, număr de prescripții noi și 15 indicatori `rx_…`. Prezența unui cod nu măsoară doza sau aderența. |

În total avem 19 coloane numerice, 40 binare și 4 categoriale. „Activ” înseamnă că intervalul înregistrării se suprapune cu fereastra. „Nou” înseamnă că începe în acea fereastră. Pentru comparațiile naturale, lista de coduri este construită folosind toate cele trei ferestre. Aceasta este o analiză retrospectivă. Pentru injecții se folosește un vocabular separat, construit numai din W1.

### 3.3 Real data — MIMIC-IV Demo

[PhysioNet, MIMIC-IV Clinical Database Demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/) furnizează eșantionul public de 100 de pacienți reali deidentificați. Proiectul folosește prima internare disponibilă pentru fiecare persoană și elimină identificatorii și datele exacte din profilurile rezultate. Vezi [sursa, licența ODbL și transformările](app/data/processed/mimic/README.md).

- **Anchor 2011–13** cu 43 de persoane și **Anchor 2014–16** cu 57 sunt grupe după `anchor_year_group`. Datele au fost decalate individual pentru confidențialitate. Nu știm anul calendaristic exact al internării din eticheta grupei.
- **Run live** din caseta explicativă recalculează analiza pe aceste două loturi. **Johnson et al. · PhysioNet 2.2** și **ODbL** deschid sursa și licența.
- Cele nouă variabile sunt vârsta de referință, genul, asigurarea, tipul internării, prezența înregistrării la urgență (0/1), durata internării în zile, numărul de proceduri codificate, numărul de rânduri de prescripții și numărul de denumiri distincte de medicamente.
- În exemplul testat, **Admission type** este singurul semnal Holm, cu p ajustat ≈ 0,0154. AUC pentru gradient boosting este ≈ 0,498. Toate cele trei teste de clasificare au p ≥ 0,05. O categorie se poate schimba detectabil fără ca modelele să separe convingător loturile pe datele de test.
- Eșantionul este mic, iar unele categorii sunt rare. Rezultatul este exploratoriu. Nu folosi diferența dintre 1/9 și 45/63 pentru a evalua fidelitatea Synthea. Se schimbă simultan populația, perioada, schema și mărimea eșantionului.


<a id="overview"></a>
## 4. Overview — cum citești ecranul principal

Începe cu subtitlul de sub **Drift overview**. Verifică numele comparației, ordinea loturilor și numerele dintre paranteze. Pentru un experiment vei vedea și tipul schimbării și nivelul, de exemplu **Mixed · L3**. Pentru fișiere încărcate apar numele alese de tine.

### 4.1 Cele patru carduri

| Card | Ce înseamnă | Exemplu de formulare pentru prezentare |
|---|---|---|
| **Batch verdict** | Concluzia pentru perechea de loturi, stabilită după regula de mai jos. | „Avem drift marginal. Putem identifica variabile care s-au schimbat individual.” |
| **Flagged features** | Număr de variabile cu p Holm sub 0,05 împărțit la totalul analizat. O coloană se numără o singură dată chiar dacă se schimbă și valorile și lipsurile. | „45 din 63, adică 71,4% dintre variabile. Procentul nu se referă la pacienți.” |
| **Feature coverage** | Procentul coloanelor eligibile testate. Acoperirea completă nu înseamnă că toate variabilele s-au schimbat. |
| **Analysis time** | Secunde pentru analiza de bază, inclusiv testele, antrenarea clasificatorilor, importanțele și ordonarea. | „6,74 s este durata rulării arhivate. Timpul de încărcare a paginii și durata agenților se măsoară separat.” |

**Etichetele duratei.** **Archive** citește rezultatul Synthea salvat anterior. **Computed sample** folosește exemplul MIMIC calculat și păstrat temporar de server. **Live** arată o rulare pornită de utilizator. **Seed** fixează alegerile pseudoaleatorii pentru reproducere. Nu este numărul pacienților sau numărul repetărilor. Implementarea bibliotecilor și calculatorul pot influența rezultatele numerice și durata.

### 4.2 Cum se decide verdictul

Sunt patru surse de alarmă la nivel de lot. Prima întreabă dacă există cel puțin o variabilă semnificativă după Holm. Celelalte trei sunt testele bazate pe clasificatori. Ordinea regulilor contează.

| Există semnal Holm? | Cel puțin un clasificator cu p < 0,05? | Ce apare |
|---|---|---|
| Da | Da sau nu | **Marginal drift · Holm signal**. Cel puțin o distribuție individuală sau rata de lipsuri s-a schimbat semnificativ. Pot exista și schimbări între variabile. |
| Nu | Da | **Dependency signal · Classifier only**. Loturile pot fi separate în ansamblu. Investigăm relațiile dintre variabile sau mai multe efecte slabe. Tipul exact al schimbării rămâne de verificat. |
| Nu | Nu | **No drift detected · All four tests clear**. Cu acest eșantion și metodele alese, nu avem un semnal suficient. Nu am demonstrat că loturile sunt identice. |

BH, PSI și AUC drop ajută investigația. Ele nu declanșează independent verdictul principal. La pragul exact 0,05, condiția strictă „mai mic decât” nu este îndeplinită. Un p afișat rotunjit ca 0,05 poate proveni dintr-un număr ușor mai mic. Verifică exportul pentru precizie.

### 4.3 Compare distributions

**Chart feature**, lista din dreapta titlului, schimbă variabila fără a rula din nou modelele. Movul reprezintă **Reference**, verdele mentă reprezintă **Current**. Treci cu mouse-ul peste grafic pentru valori. Apasă pe numele unei serii în legendă pentru a o ascunde sau readuce. Apasă pe o serie sau pe numele variabilei de sub grafic pentru detalii.

**Pentru o variabilă numerică**, de exemplu **Active conditions**, liniile compară percentilele calculate separat în fiecare lot pe valorile observate, din 5 în 5 puncte procentuale.

- Axa X arată poziția în distribuție. 0% este minimul, 50% mediana, 100% maximul. **Axa X nu este o axă a timpului.**
- Axa Y arată valoarea în unitatea variabilei. Compară cele două înălțimi la aceeași percentilă. Dacă linia verde este mai sus la 50%, mediana lotului curent este mai mare.
- O distanță mare doar în dreapta sugerează diferențe între valorile ridicate. Uită-te și la 90% sau 95% înainte să generalizezi pornind de la un maxim.
- Treptele apar firesc la numărători întregi și valori repetate. Zona colorată nu este un interval de încredere.

**Pentru o variabilă binară sau categorială**, de exemplu **COVID-19** sau **Admission type**, fiecare grup de bare reprezintă o valoare ori categorie. Înălțimea este procentul din întregul lot. La un cod binar, 1 înseamnă prezent, 0 absent. Dacă există multe categorii, folosește glisorul inferior pentru a deplasa sau modifica intervalul vizibil. Valorile lipsă sunt prezentate separat în detaliu.

### 4.4 Domain mix și Drift by domain — de ce procentele diferă

| Control | Întrebarea la care răspunde |
|---|---|
| **Domain mix → Tested** | Din toate variabilele analizate, câte aparțin fiecărui domeniu? Numărul din centru este totalul testat. |
| **Domain mix → Flagged** | Din toate variabilele semnalate Holm, câte aparțin fiecărui domeniu? Când totalul este zero, nu există semnale de împărțit. |
| **Segmentul cercului** | La trecerea cu mouse-ul apar domeniul, numărul și ponderea. Un clic deschide Features filtrat pe domeniu. Selectează suplimentar **Holm flagged** pentru a păstra doar semnalele. |
| **Drift by domain → bara unui domeniu** | Câte dintre variabilele acelui domeniu au fost semnalate? Clic pe rând deschide domeniul în Features. |

**Exemplu cu Diagnoses în Pandemic onset.** În Tested sunt 27 din 63, adică 42,9% din schemă. În Flagged sunt 21 din 45, adică 46,7% din totalul semnalelor. În bara domeniului sunt 21 din 27, adică 77,8% din variabilele de diagnostic. Toate cele trei cifre sunt corecte. Diferă numitorul.

În aceeași comparație, Cost are 3/3, Demographics 1/4, Diagnoses 21/27, Length of stay 3/3, Medications 9/17 și Utilization 8/9. O bară de 100% pentru Cost indică trei semnale. Diagnoses contribuie cu mai multe semnale în cifre absolute.

### 4.5 Drift map

**Feature tiles** grupează variabilele după domeniu. Numărul din fiecare pătrat este poziția în clasamentul întregii analize. Treci peste el pentru nume și PSI. Apasă numărul pentru detalii sau titlul domeniului pentru tabelul filtrat.

| Culoare | Regulă |
|---|---|
| Roz | Semnal Holm și PSI > 0,25. |
| Mov | Semnal Holm și PSI ≤ 0,25. |
| Gri-verzui | Fără semnal Holm. Poate exista totuși un PSI mare sau un semnal BH. |

**Evidence scatter** arată câte un punct pentru fiecare variabilă.

- Spre **dreapta** crește PSI, deci distribuțiile diferă mai mult conform acestei măsuri.
- Spre **sus** crește `−log10(p Holm)`, deci p ajustat este mai mic. De exemplu, p = 0,01 apare la 2. Linia pentru 0,05 este la aproximativ 1,30.
- Punctele semnificative sunt roz. Restul sunt turcoaz. Axa verticală este plafonată la 12 pentru lizibilitate. Două puncte lipite de plafon pot avea p diferite.
- Treci peste un punct pentru valori și apasă pentru detalii. Dacă punctele se suprapun, folosește **Feature tiles** sau **Features**.
- Un punct sus, aproape de stânga poate reprezenta o diferență mică detectată într-un lot mare. Un punct spre dreapta, sub prag, merită examinat pentru categorii rare și eșantioane mici.

### 4.6 Top drift drivers și Feature evidence

**Top drift drivers** afișează primele cinci variabile semnalate după Holm sau mai puține dacă nu sunt cinci. Fiecare rând conține rangul, numele, schimbarea și PSI. Apasă numele pentru distribuție. **All features →** deschide lista completă, inclusiv variabilele fără alarmă.

| Exemplu din arhiva pandemică | Reference → Current | Interpretare |
|---|---|---|
| COVID-19 | 0% → 90,3% | Creștere de 90,3 puncte procentuale. O creștere relativă față de zero este nedefinită. |
| Suspected COVID-19 | 0% → 86,7% | Codul apare mult mai des în profilurile curente. |
| Fever (finding) | 0% → 82,6% | Este frecvența unui cod în datele sintetice. |
| Cough (finding) | 0% → 63,7% | Același pacient poate avea și febră și tuse. Procentele nu se adună. |
| New diagnoses | 0,28 → 6,27 | Aici comparăm medii de numărători pe profil, fără semnul %. |

Când nu există semnale Holm, **Feature evidence** explică dacă există doar un semnal de clasificare sau dacă toate testele au rămas sub criteriul de alarmare. O variabilă cu rang 1 în controlul sezonier poate fi doar prima dintr-o listă fără nicio detecție.

### 4.7 Classifier two-sample tests — ce învață AI-ul

Punem profilurile împreună și etichetăm originea lor cu 0 pentru Reference și 1 pentru Current. Fiecare model învață pe jumătate din exemple și este evaluat pe cealaltă jumătate. Împărțirea este stratificată pentru a păstra proporția celor două loturi. Această metodă se numește **C2ST**, classifier two-sample test.

| Classifier | Intuiție |
|---|---|
| **Logistic regression** | Combină variabilele într-un scor liniar. Oferă o bază simplă de comparație. |
| **Decision tree** | Învață reguli succesive cu praguri. Poate surprinde combinații de condiții. |
| **Gradient boosting / HGB** | Combină succesiv mai mulți arbori. Poate surprinde relații neliniare. Acest model este folosit și pentru importanța prin permutare. |

**Held-out AUC** măsoară cât de des un profil curent ales aleator primește un scor mai mare decât un profil de referință, acordând jumătate de punct egalităților. 0,5 indică ordonare la nivelul hazardului, 1 separare perfectă. O valoare puțin sub 0,5 poate apărea prin fluctuație. 0,971 nu înseamnă că 97,1% dintre pacienți sunt bolnavi sau clasificați corect.

**p-value** provine din testul unilateral Mann–Whitney pe scorurile de test. Întrebarea este dacă scorurile lotului curent tind să fie mai mari. **Signal → Detected** înseamnă p < 0,05, iar **Clear** înseamnă că pragul nu a fost trecut. Verdictul nu se decide printr-un prag arbitrar de AUC. **Review report** deschide raportul activ.

<a id="features"></a>
## 5. Features — investigarea unei variabile

### 5.1 Controalele din Feature explorer

| Control | Ce schimbă |
|---|---|
| **Search name or code** | Caută o porțiune din denumire sau cod, fără diferență între majuscule și minuscule. Încearcă `COVID`, `dx_840539006` sau `rx_`. |
| **All domains** | Toate domeniile sau un singur domeniu. Dacă ai venit dintr-un grafic, acesta poate fi deja selectat. |
| **All features** | Nu restrânge după tipul dovezii. |
| **Holm flagged** | Păstrează numai variabilele care contribuie la numărătoarea principală. |
| **BH flagged** | Arată variabilele semnificative după Benjamini–Hochberg. Pot fi mai multe decât după Holm. |
| **Missingness drift** | Arată variabilele pentru care s-a schimbat semnificativ proporția de valori lipsă după Holm. |
| **HGB flagged** | Arată variabilele cu importanță suficient de mare și stabilă pentru HGB, doar dacă testul HGB este semnificativ. |
| **By rank** | Ordinea originală. Mai întâi semnalele Holm, apoi PSI descrescător și, la egalitate, p brut minim mai mic. |
| **Highest PSI** | Ordonează descrescător după diferența dintre distribuții, indiferent de verdict. |
| **Highest AUC drop** | Ordonează după scăderea medie a AUC la permutarea variabilei. |
| **Export view ↓** | Salvează în CSV numai rândurile vizibile în ordinea curentă. |
| **How to read this table** | Extinde sau restrânge explicația criteriilor. |

Căutarea, domeniul și filtrul de dovezi se aplică simultan. **X of Y features** arată câte variabile corespund filtrelor din total. Nu se refac testele pe subset. Dacă apare **No matches**, șterge căutarea și selectează **All domains** și **All features**.

### 5.2 Coloanele din tabel

| Coloană | Cum o citești |
|---|---|
| **#** | Rangul global. Rămâne același după filtrare și sortare. |
| **Feature** | Numele și domeniul. Un clic pe nume deschide fereastra de detalii. |
| **Reference → Current** | **Mean** pentru media numerică, **Prevalence** pentru proporția de 1, **Share of …** pentru categoria cu cea mai mare diferență absolută de pondere. **Missing** are prioritate dacă testul lipsurilor este semnificativ după Holm. |
| **PSI** | Măsura diferenței de distribuție. Nu indică direcția creșterii. |
| **Holm p** | Cea mai mică valoare p ajustată Holm dintre testele acelei coloane. |
| **AUC drop** | Pierderea medie de AUC după amestecarea valorilor acelei coloane în setul de test. |
| **Holm** | **Detected** sau **Clear** conform regulii principale. Dacă ai filtrat după BH sau HGB, aici poți vedea în continuare Clear. |

### 5.3 Fereastra de detalii

Sus vezi domeniul, codul intern, tipul `numeric`, `binary` sau `categorical`, numele lizibil și rezumatul. Cele două bare din fiecare rând compară proporțiile din loturi.

- **Distribution** listează valorile binare, categoriile sau intervalele numerice. `[2, 5)` include 2 și exclude 5. Ultimul interval include și marginea dreaptă. Pentru puține valori distincte, intervalele urmează valorile observate. Pentru alte variabile se folosesc cuantilele loturilor combinate.
- **Reference / Current** împart numărul de cazuri din fiecare interval la toate profilurile lotului. **Missing** arată ce fracție nu are valoare. Rotunjirea poate face totalul puțin diferit de 100%. Media și prevalența binară din rezumat se calculează pe observațiile disponibile.
- **Test / Raw p / Holm p / BH p** separă testul distribuției valorilor de testul prezenței datelor. Rândul **missingness** apare doar când există valori lipsă în cel puțin un lot.
- Sub tabel apar **PSI**, **SMD** sau **JS distance**, apoi **Permutation AUC drop ±** deviația standard a permutărilor. **×** sau **Esc** revine la listă fără pierderea filtrelor.

**Exemplu util pentru întrebările profesorului.** În Pandemic onset caută `mean_visit_minutes`. Media coboară de la aproximativ 187,94 la 92,65 minute. Proporția lipsă scade de la aproximativ 0,60% la 0,22%. Pentru lipsuri, p brut ≈ 0,00337, Holm ≈ 0,0641 și BH ≈ 0,00469. Prin urmare, BH semnalează lipsurile, Holm nu. Testul KS pentru valori rămâne semnificativ după Holm. Variabila apare în **Holm flagged**, dar nu în **Missingness drift**.


<a id="statistica"></a>
## 6. Statistica pe înțelesul tuturor

### 6.1 Ce se testează și de ce apar mai multe valori p

Pornim de la ipoteza că loturile nu diferă în privința testată. **Valoarea p** ne spune cât de neobișnuit ar fi, sub acea ipoteză și presupunerile testului, un rezultat cel puțin la fel de extrem ca cel observat. p = 0,01 nu înseamnă „există 99% șanse să fie drift”. Pragul ales în proiect este **α = 0,05**. Interfața prezintă valorile foarte mici drept **<0.001**. Un 0 în export poate proveni din limitele preciziei numerice.

| Test | Când se folosește | Ce diferență caută |
|---|---|---|
| **KS** — Kolmogorov–Smirnov | Coloane numerice, inclusiv numărători | Distanța maximă dintre distribuțiile cumulative. Poate găsi schimbări de formă chiar și cu medii apropiate. D = 0,2 înseamnă că la un anumit prag proporțiile cumulative diferă cu 20 de puncte procentuale. |
| **chi2/Fisher** | Indicatori binari, de exemplu un cod de diagnostic | Compară proporțiile de 1. Pentru o frecvență așteptată sub 5 într-o celulă a tabelului 2×2 se folosește testul exact Fisher. |
| **chi2** | Variabile categoriale, de exemplu asigurarea | Compară distribuția categoriilor. Categoriile cu mai puțin de 10 apariții cumulate sunt grupate pentru test. Cu două categorii rămase se utilizează rutina de comparare a proporțiilor. |
| **missingness** | Există cel puțin o valoare lipsă într-unul dintre loturi | Compară proporția de date absente. O schimbare de raportare poate fi relevantă chiar dacă valorile observate sunt similare. |
| **Mann–Whitney** | Scorurile fiecăruia dintre cei trei clasificatori | Testează dacă scorurile atribuite lotului curent sunt sistematic mai ridicate. Apare prin coloana p-value din tabelul modelelor. |

Dacă testăm multe coloane, unele pot părea diferite din întâmplare. Corecțiile se aplică împreună tuturor testelor de valori și de lipsuri din comparație, înainte de gruparea rezultatelor pe variabilă.

- **Raw p** este p brut pentru un singur test.
- **Holm p** este p ajustat prin procedura Holm. Aceasta controlează probabilitatea cel puțin unei alarme false în familia testelor univariate, în condițiile testelor. Este criteriul principal al aplicației.
- **BH p** este p ajustat Benjamini–Hochberg. Procedura urmărește controlul proporției așteptate de rezultate fals pozitive între descoperiri, sub ipotezele metodei. Este utilă pentru explorare. În arhiva pandemică sunt 50 de variabile BH și 45 Holm. Diferența de cinci nu demonstrează că acele cinci sunt false.
- Dacă o coloană are două teste, pentru fiecare tip de p se ia minimul corespunzător. În arhiva pandemică ai 63 de variabile și 64 de rânduri de teste, deoarece există și testul lipsurilor pentru durata medie a vizitei.

**De ce raportul vorbește de 15% alarme false la α = 5%?** Corecția Holm acoperă testele univariate. Regula finală dă alarma dacă oricare dintre cele patru detectoare semnalează. În controalele E1 măsurate, această regulă a dat 15% alarme false. Este un rezultat experimental, nu o rată garantată pentru orice date. O variantă discutată în raport împarte 0,05 la patru, obținând 0,0125 per detector. Aceasta nu este setarea activă a interfeței.

### 6.2 Cât de mare este schimbarea?

| Indicator | Interpretare practică |
|---|---|
| **PSI — Population Stability Index** | Compară ponderile din intervale sau categorii. Zero indică ponderi egale în împărțirea folosită. Un PSI mare arată o redistribuire puternică. Nu este procent, probabilitate sau scor limitat la 1. |
| **SMD — Standardized Mean Difference** | Diferența „media curentă minus media de referință” împărțită la rădăcina mediei celor două varianțe de eșantion. Semnul pozitiv indică o medie mai mare în C. La coduri 0/1 compară prevalențele standardizate. Implementarea returnează 0 și când dispersia este nulă sau sunt prea puține observații. Verifică și valorile brute. |
| **JS distance — distanța Jensen–Shannon** | Compară distribuții categoriale, cu baza 2. Aproape de 0 înseamnă ponderi similare, aproape de 1 înseamnă suprapunere redusă. Nu arată singură ce categorie a crescut. |
| **Wasserstein standardizat** | În CSV pentru numerice. Măsoară cât ar trebui deplasate valorile pentru a alinia distribuțiile, raportat la dispersia valorilor reunite. |

**PSI în cod.** Pentru fiecare grup luăm ponderea r în referință și c în lotul curent. Adunăm `(c − r) × ln(c/r)`. Proporțiile foarte mici sunt limitate inferior la 0,0001 pentru a evita logaritmul lui zero. La numerice, limitele se bazează pe decilele referinței, iar lipsurile au grup separat. Intervalele afișate în fereastra de detalii sunt construite pentru vizualizare din ambele loturi. Din acest motiv, recalcularea PSI din barele afișate poate da alt rezultat.

Benzile orientative din export sunt **stable** pentru PSI ≤ 0,10, **moderate** pentru 0,10 < PSI ≤ 0,25 și **major** pentru PSI > 0,25. Sunt praguri descriptive. Semnificația se verifică prin teste. În exemplul COVID-19, PSI ≈ 10,33 este posibil deoarece ponderea de referință este zero și cea curentă este mare.

### 6.3 Două sensuri ale expresiei AUC drop

**În Features** se păstrează modelul HGB antrenat, se amestecă pe rând valorile unei singure coloane în setul de test și se măsoară scăderea AUC. Se repetă de trei ori. O scădere de 0,025 înseamnă 0,025 unități AUC. Un rezultat aproape de zero poate apărea când informația există și în alte coloane. Un rezultat ușor negativ poate apărea prin variație aleatorie. Semnul ± indică deviația standard a repetărilor, fără a reprezenta un interval de încredere.

Filtrul **HGB flagged** impune simultan p HGB < 0,05, scădere medie ≥ 0,005 și `medie − 2 × deviație standard > 0`.

**În fluxul agenților**, instrumentul `c2st_without_feature` reantrenează modelul fără coloană pe aceeași împărțire și scade AUC rezultat din AUC complet. Regulile agenților folosesc aici pragul 0,02. În exemplul pandemic, permutarea codului COVID-19 scade AUC cu aproximativ 0,0251, iar reantrenarea fără cod scade AUC cu aproximativ 0,0005. Modelul reantrenat poate folosi simptome și alte informații corelate. Aceste măsurători răspund unor întrebări diferite.

<a id="import"></a>
## 7. New analysis — analiză live sau date proprii

| Secțiune / buton | Ce se întâmplă |
|---|---|
| **PhysioNet · MIMIC-IV Demo → Explore real data** | Deschide exemplul calculat. Apasă ulterior **Run live** în caseta sursei pentru recalculare. |
| **Synthea comparisons → Seasonal control → Run live** | Reface W1 → W2 cu seed 7. Folosește această opțiune pentru a demonstra cum arată un control. |
| **Synthea comparisons → Pandemic onset → Run live** | Reface W2 → W3 cu seed 7. Rezultatul devine o rulare nouă, separată de arhiva cu agenți. |
| **Compare two CSV files → Reference** | Alegi fișierul de referință. |
| **Current** | Alegi fișierul celei de-a doua perioade. |
| **Analyze files** | Trimite cele două fișiere serverului aplicației, validează structura, separă ID-urile comune și rulează analiza. |
| **Sample profiles → W1 / W2 / W3** | Descarcă profilurile Synthea pentru a vedea formatul sau a testa importul. |

### Exercițiu de import fără a pregăti date noi

1. Apasă **My CSV**. La **Sample profiles**, descarcă W2 și W3.
2. Selectează W2 în **Reference** și W3 în **Current**. Verifică ordinea după numele fișierelor.
3. Apasă **Analyze files** o singură dată. În timpul calculului apare **Running statistical tests and three classifiers…**.
4. După calcul verifică **Overview → Uploaded profiles**, 2.506 → 6.974 profiluri și rezultatele față de arhiva pandemică. În lista de sus vei vedea o intrare **Run …**.
5. Pentru fișiere încărcate, **Report → Authorize & generate with Gemini** trimite dovezile agregate către Gemini. Verifică mai întâi dacă ai permisiunea necesară.

### Formatul fișierelor

Aplicația primește **două CSV-uri de profiluri**, câte unul pentru fiecare perioadă. Dacă ai o bază relațională sau un tabel cu fiecare vizită pe alt rând, agregă mai întâi evenimentele la nivel de pacient și perioadă. Nu se importă direct fișiere SQL, Excel, FHIR sau baza brută MIMIC.

```csv
patient_id,age_years,gender,n_encounters,inpatient_days,dx_840539006
S001,45,F,2,0,0
S002,62,M,4,3.5,1
```

Fragmentul arată structura. Două rânduri sunt insuficiente pentru rulare.

- CSV UTF-8, separator virgulă, punct zecimal, prima linie cu nume unice de coloane. Păstrează aceleași denumiri, definiții, unități și codificări în ambele perioade.
- `patient_id` este obligatoriu, unic și complet în fiecare fișier. Este folosit ca index și exclus din modele. Aceeași persoană trebuie să aibă același pseudonim în ambele perioade. Evită ID-uri reciclate pentru persoane diferite.
- Între 1 și 100 de variabile pe lângă ID. Maximum 15.000 de rânduri în fiecare fișier, cel puțin 30 de pacienți în fiecare lot după separare. Cererea completă este limitată la 16 MiB, inclusiv ambalajul formularului.
- Nu lăsa coloane complet goale în cele două loturi reunite sau valori numerice infinite. Pentru lipsuri folosește celule goale. Zero înseamnă o valoare observată. Nu înlocui automat lipsurile cu zero.
- Serverul verifică compatibilitatea numeric/text. Tipurile se deduc din referință. Coloanele numerice `dx_` și `rx_` cu valori 0/1 sunt tratate ca binare. Alte coloane numerice 0/1 pot fi tratate ca numerice. Coloanele text și booleene sunt categoriale.
- Suma numerelor de categorii distincte pentru toate coloanele categoriale din loturile reunite trebuie să fie cel mult 250. Elimină textul liber, identificatorii suplimentari și coloanele care dezvăluie direct perioada.
- Numele cunoscute au domenii predefinite. Prefixele `dx_` și `rx_` indică diagnostice și medicamente. Alte nume `n_` intră de regulă în utilizare, iar câmpurile necunoscute în **Other**. Dacă folosești coduri diferite de Synthea, verifică denumirile asociate înainte de interpretare.
- Folosește doar profiluri sintetice sau deidentificate pe care ai dreptul să le procesezi. Nu include nume, date de contact, identificatori oficiali sau note clinice. Interfața nu anonimizează automat. Datele ajung la serverul aplicației. Fluxul web nu trimite fișierele la Gemini. Verifică și numele fișierelor, categoriile rare și comentariile înainte de a distribui exporturi.

<a id="validation"></a>
## 8. Validation — cum verificăm dacă detectorul găsește schimbările

Experimentul curent folosește două eșantioane W1. Deschide **Advanced settings** pentru Per batch și Seed.

### 8.1 Run a controlled shift

Aplicația extrage fără înlocuire două loturi distincte din rezerva sintetică W1. Modifică numai Current și păstrează lista coloanelor țintite. Aceasta este **ground truth**, răspunsul cunoscut folosit pentru evaluare.

| Câmp | Ce alegi |
|---|---|
| **Shift** | Mecanismul schimbării. Implicit Mixed. Vezi tabelul de mai jos. |
| **Strength** | Intensitatea de la 1 la 4. Implicit 3. Nivelul este un indice, nu un procent universal. |
| **Per batch** | 250, 500, 1.000 sau 2.000 de profiluri în fiecare lot. Cu 1.000 se folosesc în total 2.000. |
| **Seed** | Număr întreg între 0 și 999.999. Implicit 7. Controlează eșantionarea, injecția și împărțirea pentru modele. Schimbă-l dacă vrei o altă realizare a scenariului. |
| **Run experiment** | Rulează și deschide rezultatul în Overview. Caută **Injected features · Holm** sau întoarce-te în Validation cu experimentul activ. |

### 8.2 Ce modifică fiecare tip de experiment

| Shift | L1 | L2 | L3 | L4 | Mecanism |
|---|---:|---:|---:|---:|---|
| **Prevalence** | +1 pp | +2 pp | +5 pp | +10 pp | Transformă valori 0 în 1 pentru două coduri. „pp” înseamnă puncte procentuale. De la 10% la 15% sunt +5 pp. |
| **Count increase** | +10% | +25% | +50% | +100% | Adaugă evenimente aleatorii Poisson pentru două numărători. Procentul vizează creșterea mediei în așteptare. |
| **Scale** | +5% | +10% | +20% | +40% | Înmulțește două variabile de durată sau cost cu 1 plus intensitatea. La L3, 10 devine 12. Zero rămâne zero. |
| **Category mix** | 2% | 5% | 10% | 20% | Pentru două variabile categoriale, atribuie rândurilor alese o categorie țintă. Unele pot avea deja acea valoare. |
| **Missingness** | 1% | 2% | 5% | 10% | Marchează ca lipsă valori din două coloane. Verifică rândul missingness din detalii. |
| **Dependency** | 10% | 25% | 50% | 100% | Permută vârsta în subsetul ales. Lista vârstelor rămâne aceeași, dar se schimbă asocierea cu alte caracteristici. |
| **Mixed** | L1 | L2 | L3 | L4 | Alege trei mecanisme distincte dintre primele cinci, pe trei coloane diferite. Fiecare folosește nivelul propriu din tabel. |
| **None** | — | — | — | — | Control fără injecție. Nivelul este ignorat și apare L0. Loturile sunt eșantioane diferite și pot apărea alarme false. |

**Magnitude** este intervenția programată în Current, nu diferența finală obligatorie dintre loturi. De exemplu, la Prevalence se poate porni de la prevalențe ușor diferite prin eșantionare. Diferența observată R → C poate depăși sau poate fi mai mică decât valoarea injectată.

### 8.3 Injected features · Holm

**Feature** este coloana țintită, **Injection** indică mecanismul, **Magnitude** indică intensitatea, iar **Detected** arată dacă Holm a semnalat-o. Apasă numele pentru a vedea distribuția. Tabelul listează țintele injecției. Pentru a identifica alarmele false, compară-l cu **Features → Holm flagged**.

| Termen | Calcul |
|---|---|
| **True positives / TP** | Coloane atât injectate, cât și detectate. |
| **False positives / FP** | Coloane detectate care nu figurează în lista injecției. |
| **False negatives / FN** | Coloane injectate pe care Holm nu le-a detectat. Se deduc din țintele marcate Clear. |
| **Precision** | TP / (TP + FP). Din ce am semnalat, cât este corect? |
| **Recall** | TP / (TP + FN). Din ce am modificat, cât am găsit? |
| **—** | Raport nedefinit. Fără detecții, precizia nu are numitor. Fără injecții, recall-ul nu are numitor. |

**Exemplu de calcul.** Am modificat A, B și C. Detectorul a semnalat A, B, D și E. Avem TP = 2, FP = 2, FN = 1. Precizia este 2/4 = 50%, iar recall-ul 2/3 ≈ 66,7%. Detectorul a găsit o parte din schimbări și a generat două investigații inutile.

**Exemplu de rulat la seminar.** Mixed, Strength 3, Per batch 1000, Seed 7. În repetiția locală au fost detectate toate cele trei ținte, cu zero fals pozitive. Precizia și recall-ul au fost 100% în această rulare. Apoi încearcă Dependency la nivelul 4. Un clasificator poate semnala schimbarea în ansamblu chiar dacă Holm nu identifică vârsta. Compară cu graficul arhivat înainte de a generaliza.


<a id="report"></a>
## 9. Report — cum verifici și păstrezi concluzia

### 9.1 Pornirea raportului

**Report folosește obligatoriu Gemini.** Rulează aplicația pe localhost cu `Start.cmd` sau instalează `app/requirements.txt`. Dacă lipsește `app/.env`, creează-l după modelul `app/.env.example` și completează `GOOGLE_API_KEY` doar în `.env`. Repornește serverul. Nu include `.env` în Git, ZIP sau capturi de ecran. Fiecare coleg își configurează propria cheie.

Pentru Synthea, MIMIC-IV Demo și experimentele Validation, prima deschidere a paginii pornește analiza. Poți explora alte pagini în timpul calculelor. Revino la aceeași comparație pentru a vedea raportul. Apelurile externe pot consuma cotă și genera costuri. Fără Gemini, Overview și Features rămân accesibile. Report afișează o eroare și opțiunea de reîncercare.

Pentru CSV propriu, **Authorize & generate with Gemini** confirmă că ai voie să transmiți furnizorului rezumate, etichete, nume de coloane, categorii și rezultate ale instrumentelor. Verifică să nu conțină date identificabile. Fișierele sunt retrimise serverului local pentru calcul. Sesiunea agenților păstrează loturile în memorie până la 30 de minute după ultima etapă terminată. Reîncărcarea paginii pierde accesul la sesiune.

### 9.2 Cum citești raportul

- **Gemini** afișează concluzia agentului de analiză. **Detector verdict** este verdictul calculat de Python. Verifică dacă sunt în acord.
- **Reviewer** arată rezultatul verificării automate. Acest statut este separat de decizia umană. Problemele deschise sunt listate sub rezumat.
- **Agent findings** explică variabilele care susțin concluzia. **Flagged features by domain** arată cum se distribuie semnalele Holm.
- În **Human review** introdu numele, selectează unul dintre butoane și apasă **Confirm decision**. Numele este declarat de utilizator. Formularul transformă alegerea în instrucțiuni precise, fără comentariu liber.

| Decizie | Efect |
|---|---|
| **Approve** | Disponibil după verificarea automată fără obiecții. Închide versiunea ca aprobată și activează **Save approved PDF**. |
| **Reject & re-analyze** | Disponibil o singură dată în v1. Alege investigația și parametrul. Citește planul afișat înainte de confirmare. |
| **Reject & close** | Închide definitiv raportul ca respins, fără alte apeluri de analiză sau PDF aprobat. |

### 9.3 Ce execută Revision Router

Routerul este o etapă deterministă în LangGraph. Validează opțiunea pe server, execută exact investigația cerută și transmite rezultatele împreună cu raportul anterior agentului de analiză. Python calculează cifrele. Gemini reformulează concluzia. Validatorul verifică regulile și schimbarea rezumatului. Agentul reviewer primește dovezile și verifică dacă solicitarea a fost tratată. Un rezumat schimbat nu garantează că interpretarea este corectă. Verifică dovezile înainte să aprobi.

| Buton | Alegerea ta | Ce verifici în v2 |
|---|---|---|
| **Verify significance** | Bonferroni 0,0125 sau Strict 0,01 | Aceleași loturi și același seed, dar alt prag per detector. Compară semnalele Holm și cele trei valori p ale clasificatorilor. |
| **Inspect a feature** | O variabilă existentă | Testul, lipsurile și distribuțiile. Routerul folosește `get_feature_detail` și `compare_distribution`. |
| **Test a dependency** | O variabilă dintre minimum două | `c2st_without_feature` reantrenează gradient boosting fără acea coloană. AUC drop este AUC inițial minus AUC fără coloană. O scădere sugerează contribuție predictivă, fără a stabili cauzalitate. |
| **Compare subgroups** | Vârstă, gen sau asigurare, dacă există | `subgroup_drift` aplică Holm în fiecare subgrup eligibil. Sub 200 de pacienți în oricare lot al subgrupului apare **Insufficient data**. Interpretare exploratorie. |
| **Revise interpretation** | Limitele concluziei, dovezi sau limbaj simplu | Se păstrează statisticile de bază. Compară explicația nouă cu **Previous Gemini summary**. |

Doar prima rută schimbă α. Acesta este pragul sub care considerăm o valoare p semnificativă. Varianta Bonferroni împarte 0,05 între familia de teste Holm și trei clasificatori. Pragul mai mic reduce riscul de alarme false, dar poate rata semnale reale. Este o analiză de sensibilitate pe aceleași date. Prezintă ambele rezultate.

### 9.4 Exemplu și export

În **Real data → Report**, selectează **Reject & re-analyze → Verify significance → Bonferroni → Confirm decision**. În exemplul MIMIC, Admission type are p Holm aproximativ 0,0154. Trece pragul 0,05, dar depășește 0,0125. Rezultatul trece de la 1/9 la 0/9. Pentru Pandemic onset rămân 45/63. Pentru o demonstrație fără schimbarea pragului, încearcă **Seasonal control → Inspect a feature → Age**.

**What changed** arată instrucțiunea, instrumentele executate, acoperirea și rezultatele. **Addressed** indică verificarea fără obiecții deschise. **Partially addressed** indică subgrupuri insuficiente. **Unable to investigate** înseamnă că niciun grup nu a putut fi testat. **Review issues remain** cere examinarea problemelor semnalate. În tabelul de revizie compară versiunile, ora UTC, numele și decizia. Din selector revii la v1. În v2 rămân aprobarea, dacă verificările permit, sau închiderea definitivă.

**Features CSV** exportă variabilele versiunii curente. **Evidence JSON** păstrează statisticile, concluziile și istoricul disponibil. **Agent report ↓** descarcă raportul Markdown după decizia finală. **Save approved PDF** deschide dialogul de imprimare după aprobare. Exportă înainte de refresh. Dacă sesiunea expiră sau furnizorul refuză cererea, verifică accesul și cota înainte de a porni o analiză nouă.

Versiunile umane v1/v2 sunt separate de variantele experimentale V0/V1/V2 din raport. Scriptul CLI păstrează interfața istorică cu comentariu și Bonferroni implicit la prima respingere. Formularul cu cinci rute aparține aplicației web.

<a id="export"></a>
## 10. Dicționarul fișierelor exportate

### 10.1 Coloane din Features CSV

| Câmp | Sens |
|---|---|
| `feature`, `name` | Codul sau numele intern și eticheta lizibilă. Fără o descriere disponibilă, eticheta poate repeta numele intern. |
| `domain`, `kind` | Domeniul și tipul de date dedus din referință. |
| `rank` | Poziția globală în clasament, începând de la 1. |
| `test`, `statistic` | Metoda aplicată valorilor și statistica ei. La KS este D, la binare este diferența de prevalență C minus R. La categoriale poate fi χ² sau 0 în ramura simplificată cu două categorii. Citește și p. |
| `p_value` | p brut al testului pe valori. Rândul separat al lipsurilor se află în JSON. |
| `p_min`, `neglog10_p` | Cel mai mic p brut al variabilei și transformarea −log10 folosită la departajare, cu plafon numeric 300. Harta de dispersie folosește p Holm și plafon 12. |
| `p_holm`, `p_bh` | Minimele ajustate pe variabilă conform celor două corecții. |
| `drift_holm`, `drift_bh` | Valori logice care indică trecerea pragului corespunzător. |
| `summary_kind`, `ref_summary`, `cur_summary` | Tipul rezumatului și valorile sale în cele două loturi. Pentru proporții, 0,903 înseamnă 90,3%. |
| `missing_ref`, `missing_cur`, `missingness_drift` | Fracțiile de lipsuri și indicatorul de semnificație Holm al diferenței dintre ele. |
| `psi`, `psi_band` | Indicele PSI și banda sa descriptivă. |
| `smd`, `js_distance`, `wasserstein_std` | Măsurile explicate în secțiunea 6. Unele câmpuri sunt goale când măsura nu se aplică tipului de variabilă. |
| `importance_mean`, `importance_std` | Media și deviația standard a pierderii de AUC prin permutare. |
| `flag_importance` | Rezultatul regulii HGB flagged. |
| `quantiles` | Pentru variabile numerice, două serii de percentile. Dacă apar într-o singură celulă CSV, folosește JSON pentru a păstra clar structura pe loturi. |

### 10.2 Cheile principale din Evidence JSON

- `key` identifică tipul comparației. `sizes` conține efectivele în ordinea R, C. `seed` și `seconds` descriu rularea. `files` conține nume de fișiere sau etichete de grupe când sunt disponibile.
- `features` conține variabilele și rezumatele. `bins` sunt efectivele pe loturi, `edges` limitele intervalelor numerice, `labels` categoriile, iar `quantiles` percentilele. Aceste informații explică graficele.
- `tests` păstrează testele separat, inclusiv missingness, când se aplică. Pentru a le lega de o variabilă caută același `feature`.
- `models` asociază fiecăruia dintre `logreg`, `tree` și `hgb` perechea **[AUC, p]**.
- `saved` marchează exemplele Synthea salvate. `eligible` este numărul coloanelor eligibile. `review`, `version` și `summary` arată starea, versiunea și interpretarea curentă.
- `shift`, `level` și `log` apar pentru injecții. Jurnalul arată ținta, mecanismul și magnitudinea. `decisions` apare după înregistrarea unei decizii în sesiune.
- Rezultatul exportat este agregat. Pentru a reproduce analiza, păstrează separat sursa autorizată, configurația și versiunile bibliotecilor. Exportul nu înlocuiește datele originale.

<a id="demo"></a>
## 11. Traseu de demonstrație și întrebări posibile

### Demonstrație de aproximativ patru minute

| Timp | Ce apeși | Ce poți spune |
|---|---|---|
| 0:00–0:35 | **Open dashboard → Comparison → Synthetic · Seasonal control** | „Înainte să căutăm o schimbare mare, verificăm două ferestre apropiate. Avem zero semnale Holm și AUC aproape de 0,5.” |
| 0:35–1:15 | **Synthetic → Drift map → Diagnoses → COVID-19** | „În a doua comparație, 45 din 63 de variabile sunt semnalate. Acest cod trece de la 0% la 90,3%. Putem verifica distribuția și testul.” |
| 1:15–1:50 | **× → Real data → Run live** | „Aplicăm aceeași metodă pe 100 de profiluri reale deidentificate. Tipul internării se schimbă în eșantion, dar clasificatorii nu separă semnificativ loturile.” |
| 1:50–2:40 | **Validation → Mixed → 3 → 1000 → 7 → Run experiment** | „Acum știm ce am schimbat. Verificăm câte dintre cele trei ținte au fost găsite și câte alarme suplimentare avem.” Citește rezultatul afișat. |
| 2:40–3:10 | **Real data → Report → Reject & re-analyze** | Selectează Verify significance și Bonferroni. Pornește din timp pentru a permite apelurile Gemini. |
| 3:10–4:00 | **What changed → Approve → Evidence JSON** | Compară 1/9 cu 0/9. Dacă au rămas probleme deschise, explică-le și închide raportul ca respins. |

### Întrebări la care merită să fii pregătit

**De ce nu ajunge să comparăm mediile?** Două loturi pot avea aceeași medie, dar dispersii diferite. De exemplu, valorile 2 și 8 au media 5, la fel ca 4 și 6. De aceea inspectăm distribuțiile.

**De ce avem nevoie de ML dacă există teste statistice?** Testele pe coloane localizează ușor schimbări individuale. Clasificatorii pot folosi combinații. În experimentul Dependency se păstrează lista de vârste, dar se schimbă persoanele cărora le sunt asociate.

**Ce model medical ați antrenat?** Obiectivul clasificatorilor este originea profilului, R sau C. Nu am antrenat aici un model de diagnostic. Pentru a evalua degradarea unui model clinic am avea nevoie de predicții, rezultate reale și performanță măsurată în ambele perioade.

**De ce nu comparați direct Synthea cu MIMIC-IV?** O comparație directă ar amesteca diferențele de populație, măsurare, codificare și timp. Cele două analize separate arată că motorul poate fi aplicat și unei alte scheme. Pentru o comparație directă ar trebui armonizate definițiile, unitățile și criteriile de selecție.

**Ce aduce sistemul de agenți?** Alege investigații suplimentare, explică dovezile și poate revizui textul. Calculele rămân verificabile în Python. Reviewerul poate greși și validatorul poate produce fals pozitive. Decizia umană și datele de suport rămân importante.

**Ce faceți după o alarmă?** Verificăm definiția coloanelor, unitățile, lipsurile, schimbările de codificare și selecția pacienților. Apoi investigăm domeniile și, dacă există datele necesare, reevaluăm separat performanța modelului folosit. O alarmă nu este o instrucțiune automată de reantrenare.

<a id="cod"></a>
## 12. Depanare și legătura cu implementarea

| Ce observi | Ce verifici |
|---|---|
| Pagina locală nu se deschide | Verifică dacă serverul rulează și dacă adresa din consolă este cea folosită în browser. Evită pornirea unei a doua instanțe pe același port. |
| **Loading cohort comparisons…** | Așteaptă încărcarea exemplelor. Dacă apare o eroare, verifică în consolă accesul la profilurile și arhivele incluse în proiect. |
| **Analysis in progress** | Serverul acceptă o analiză live la un moment dat. Așteaptă încheierea celeilalte rulări și încearcă din nou. |
| **Only in reference / Only in current** | Compară antetele, inclusiv spațiile, majusculele și separatorul. Numele enumerate lipsesc din celălalt fișier. |
| **Type mismatch** | Verifică dacă aceeași coloană conține numere într-un fișier și text în celălalt, de exemplu `12` față de `12 zile`. |
| Eroare legată de `patient_id` sau efectiv | Verifică ID-urile goale ori duplicate și câte persoane rămân după separarea ID-urilor comune. |
| **Too many categories** | Elimină identificatorii suplimentari și textul liber. Verifică limita totală pe coloane categoriale. |
| Fișier prea mare sau CSV invalid | Verifică dimensiunea combinată, codificarea UTF-8, separatorul, antetul și valorile infinite. |
| Nu găsești rularea după reîncărcare | Istoricul este temporar. Consultă exportul sau refă rularea cu aceleași fișiere și seed. |
| Un grafic pare gol | Verifică selectorul Flagged, filtrele, seriile ascunse în legendă și existența valorilor. În controlul sezonier zero semnale este rezultatul așteptat. |

### Unde găsești codul dacă profesorul cere să îl arătați

| Subiect | Fișiere |
|---|---|
| Pornire, API, validări, agregări pentru grafice | [Start.cmd](Start.cmd), [dashboard.py](app/dashboard.py) |
| Pagina de intrare și animația | [index.html](app/static/index.html), [helix.js](app/static/helix.js), [night.css](app/static/night.css) |
| Butoane, verdict, navigare și exporturi | [dashboard.js](app/static/dashboard.js), [charts.js](app/static/charts.js) |
| Construirea profilurilor | [synthea.py](app/drift_analyzer/synthea.py), [build_profiles.py](app/scripts/build_profiles.py), [build_mimic.py](app/scripts/build_mimic.py) |
| Tipuri de coloane, teste și clasament | [schema.py](app/drift_analyzer/schema.py), [univariate.py](app/drift_analyzer/univariate.py), [analyzer.py](app/drift_analyzer/analyzer.py) |
| Modele, AUC și importanță | [c2st.py](app/drift_analyzer/c2st.py) |
| Injecții și experimente | [inject.py](app/drift_analyzer/inject.py), [experiments.py](app/drift_analyzer/experiments.py), [run_controlled.py](app/scripts/run_controlled.py) |
| Orchestrare, instrumente și verificări | [graph.py](app/drift_analyzer/agents/graph.py), [tools.py](app/drift_analyzer/agents/tools.py), [validator.py](app/drift_analyzer/agents/validator.py) |
| Evaluarea agenților | [eval_agents.py](app/scripts/eval_agents.py), [summarize_agents.py](app/scripts/summarize_agents.py) |
| Teste ale interfeței serverului și exporturilor | [test_dashboard.py](app/tests/test_dashboard.py), [exports.cjs](app/tests/exports.cjs) |
| Instalare manuală, Docker, EDA, rulări complete și Gemini | [README tehnic](README.md), [raportul S6](documentation/temporal_drift_report.pdf) |

Pentru verificarea codului, din folderul `app` cu mediul virtual activ și dependențele complete din `requirements.txt` instalate, rulează `python -m pytest -q tests`. Pentru verificarea serializării CSV, JSON și Markdown rulează `node tests/exports.cjs` dacă ai Node.js. Configurația minimă `requirements-web.txt` este destinată rulării dashboardului. Păstrează cheia API în `app/.env` și nu o include în fișierele distribuite.

