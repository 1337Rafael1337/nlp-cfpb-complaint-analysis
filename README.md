# NLP-Analyse kommunaler Bürgerbeschwerden

Kurs: Projekt: Data Analysis (DLBDSEDA02_D) — IU Internationale Hochschule

## Voraussetzungen

Python 3.10+ empfohlen.

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Datensatz herunterladen

1. Kaggle-Account anlegen (kostenlos): https://www.kaggle.com
2. Datensatz: https://www.kaggle.com/datasets/kaggle/us-consumer-finance-complaints
3. CSV herunterladen und als `data/consumer_complaints.csv` im `code/`-Ordner ablegen

Der `data/`-Ordner ist in `.gitignore` — die CSV-Datei wird nicht ins Repo hochgeladen.

## Verwendung

```bash
cd code
python nlp_pipeline.py
```

Ergebnisse werden in `code/results/` gespeichert:
- `lda_topics.txt` — Top-Wörter je LDA-Topic
- `bertopic_topics.csv` — BERTopic Topic-Übersicht mit Dokumentenzahlen

## Konfiguration

In `nlp_pipeline.py` oben anpassbar:

| Variable | Standard | Bedeutung |
|---|---|---|
| `SAMPLE_SIZE` | None | Stichprobengröße (None = alle, Zahl = Stichprobe) |
| `N_TOPICS_LDA` | 8 | Anzahl LDA-Topics |
| `TOP_WORDS` | 10 | Top-Wörter je Topic |

**Laufzeit** (hardware-abhängig, voller Datensatz 66.687 Texte):
- Mit NVIDIA GPU (CUDA): ~10 Minuten
- Ohne GPU (CPU): ~25 Minuten

Für einen schnellen Test empfiehlt sich `SAMPLE_SIZE = 10_000` (~3 Minuten auf CPU). Die dokumentierten Ergebnisse wurden mit `SAMPLE_SIZE = None` erzeugt.

## Struktur

```
code/
├── nlp_pipeline.py      # Haupt-Analyse-Script
├── requirements.txt     # Python-Abhängigkeiten
├── README.md
├── data/                # Datensatz (nicht im Repo — lokal ablegen)
└── results/             # Ausgabe der Analyse (wird bei Ausführung erstellt)
```
