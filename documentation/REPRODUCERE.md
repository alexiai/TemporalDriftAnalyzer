# Temporal Drift Analyzer — raportul final

Pentru a recompila PDF-ul, păstrează împreună cele trei fișiere TeX, references.bib și directorul figures. Din documentation rulează `tectonic temporal_drift_report.tex`. În Overleaf selectează temporal_drift_report.tex ca document principal și XeLaTeX cu BibTeX.

## Verificarea rezultatelor

Arhiva raportului conține sursele documentului, figurile, rezultatele și cele două scripturi noi. Pentru executarea scripturilor ai nevoie de proiectul complet cu app/dashboard.py, pachetul drift_analyzer, datele procesate și dependențele instalate.

Din directorul app al proiectului complet, `python scripts/final_evaluation.py` reface cazurile H1–H6 fără apeluri externe. Timpii variază între mașini. Memoria procesului este măsurată pe Windows. Comanda `python scripts/revision_trace.py` repetă H7 pe date sintetice cu Gemini și consumă cotă API. Rezultatele se scriu peste fișierele JSON cu același nume. Păstrează o copie a măsurătorilor originale înainte de repetare.

Fișa reader_evaluation.csv este goală intenționat. Completează un rând pentru fiecare participant voluntar, cu un cod anonim. Pentru sarcini folosește 1 pentru succes și 0 pentru eșec. Timpul este în secunde. Pentru cele șase evaluări folosește scala 1–5. Lasă necompletate valorile lipsă. Protocolul din capitolul 6 descrie sarcinile și analiza.

Nu distribui fișierul privat app/.env. Arhiva documentației nu conține cheia.
