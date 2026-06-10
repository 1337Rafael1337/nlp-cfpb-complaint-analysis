"""
NLP-Pipeline: Themenextraktion aus kommunalen Bürgerbeschwerden
Kurs:  Projekt: Data Analysis (DLBDSEDA02_D) — IU Internationale Hochschule

Datensatz: CFPB US Consumer Finance Complaints (Kaggle)
  https://www.kaggle.com/datasets/kaggle/us-consumer-finance-complaints
  CSV herunterladen und als data/consumer_complaints.csv ablegen.
"""

import os
import re
import warnings

import nltk
import pandas as pd
import spacy
from bertopic import BERTopic
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")

# ── Konfiguration ─────────────────────────────────────────────
DATA_PATH    = os.path.join("data", "consumer_complaints.csv")
SAMPLE_SIZE  = None     # Stichprobengröße (None = gesamter Datensatz)
N_TOPICS_LDA = 8        # Anzahl LDA-Topics
TOP_WORDS    = 10       # Top-Wörter je Topic zur Ausgabe
RANDOM_STATE = 42


# ── NLTK-Ressourcen ───────────────────────────────────────────
def _download_nltk():
    for res in ["punkt", "punkt_tab", "stopwords"]:
        nltk.download(res, quiet=True)


# ── Daten laden ───────────────────────────────────────────────
def load_data(path: str, sample_size: int | None) -> pd.Series:
    print(f"[1/5] Lade Datensatz: {path}")
    df = pd.read_csv(path, usecols=["consumer_complaint_narrative"], low_memory=False)
    df.columns = ["text"]
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    print(f"      {len(df):,} Beschwerden mit Freitext gefunden")
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=RANDOM_STATE)
        print(f"      Stichprobe gezogen: {sample_size:,} Einträge")
    else:
        print(f"      Gesamter Datensatz wird verwendet")
    return df["text"].reset_index(drop=True)


# ── Preprocessing ─────────────────────────────────────────────
def preprocess(texts: pd.Series) -> list[str]:
    print("[2/5] Preprocessing (spaCy Lemmatisierung) …")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    stop_words = set(stopwords.words("english"))

    def _clean(text: str) -> str:
        text = text.lower()
        text = re.sub(r"http\S+|www\S+", " ", text)          # URLs
        text = re.sub(r"\bx{2,}\b", " ", text)               # CFPB-Schwärzungen (xx, xxx, xxxx …)
        text = re.sub(r"\bx{1,}-?\d+\b", " ", text)          # Schwärzungen mit Ziffern (xx-1234)
        text = re.sub(r"[^a-z\s]", " ", text)                # Sonderzeichen und Zahlen
        return re.sub(r"\s+", " ", text).strip()

    cleaned = [_clean(t) for t in texts]
    result = []
    for doc in nlp.pipe(cleaned, batch_size=512):
        tokens = [
            token.lemma_ for token in doc
            if token.is_alpha
            and token.lemma_ not in stop_words
            and len(token.lemma_) > 2
        ]
        if len(tokens) >= 3:
            result.append(" ".join(tokens))

    print(f"      {len(result):,} Texte nach Preprocessing")
    return result


# ── Vektorisierung 1: TF-IDF ──────────────────────────────────
def vectorize_tfidf(texts: list[str]):
    print("[3a] Vektorisierung: TF-IDF …")
    vec = TfidfVectorizer(max_features=5_000, min_df=5, max_df=0.95)
    matrix = vec.fit_transform(texts)
    print(f"      Matrix: {matrix.shape[0]:,} Dokumente × {matrix.shape[1]:,} Features")
    return vec, matrix


# ── Vektorisierung 2: Sentence Embeddings ────────────────────
def vectorize_embeddings(texts: list[str]):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[3b] Vektorisierung: Sentence Embeddings (all-MiniLM-L6-v2) [{device.upper()}] …")
    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=512)
    print(f"      Embedding-Matrix: {embeddings.shape}")
    return embeddings


# ── Topic Extraction 1: LDA ───────────────────────────────────
def run_lda(tfidf_matrix, vectorizer, n_topics: int) -> dict:
    print(f"\n[4a] Topic Extraction: LDA ({n_topics} Topics) …")
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=RANDOM_STATE,
        max_iter=20,
        learning_method="online",
    )
    lda.fit(tfidf_matrix)
    feature_names = vectorizer.get_feature_names_out()
    topics = {}
    print("      LDA Topics:")
    for i, comp in enumerate(lda.components_):
        top = [feature_names[j] for j in comp.argsort()[: -TOP_WORDS - 1 : -1]]
        topics[f"Topic {i + 1}"] = top
        print(f"        T{i + 1}: {', '.join(top)}")
    return topics


# ── Topic Extraction 2: BERTopic ─────────────────────────────
def run_bertopic(texts: list[str], embeddings):
    print("\n[4b] Topic Extraction: BERTopic …")
    topic_model = BERTopic(
        embedding_model=None,   # vorberechnete Embeddings übergeben
        nr_topics="auto",
        min_topic_size=30,
        verbose=False,
    )
    _, _ = topic_model.fit_transform(texts, embeddings)
    info = topic_model.get_topic_info()
    valid = info[info["Topic"] != -1]
    print(f"      {len(valid)} Topics gefunden (ohne Outlier-Cluster -1)")
    print("      Top-10 BERTopic Topics:")
    for _, row in valid.head(10).iterrows():
        words = [w for w, _ in topic_model.get_topic(row["Topic"])][:5]
        print(f"        T{row['Topic']} ({row['Count']} Docs): {', '.join(words)}")
    return topic_model, info


# ── Ergebnisse speichern ──────────────────────────────────────
def save_results(lda_topics: dict, bertopic_info: pd.DataFrame) -> None:
    os.makedirs("results", exist_ok=True)
    lda_path = os.path.join("results", "lda_topics.txt")
    with open(lda_path, "w", encoding="utf-8") as f:
        for name, words in lda_topics.items():
            f.write(f"{name}: {', '.join(words)}\n")
    bt_path = os.path.join("results", "bertopic_topics.csv")
    bertopic_info.to_csv(bt_path, index=False)
    print(f"\n[5/5] Ergebnisse gespeichert:")
    print(f"      {lda_path}")
    print(f"      {bt_path}")


# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    _download_nltk()

    texts_raw  = load_data(DATA_PATH, SAMPLE_SIZE)
    texts_proc = preprocess(texts_raw)

    vectorizer, tfidf_matrix = vectorize_tfidf(texts_proc)
    embeddings               = vectorize_embeddings(texts_proc)

    lda_topics               = run_lda(tfidf_matrix, vectorizer, N_TOPICS_LDA)
    _topic_model, bertopic_info = run_bertopic(texts_proc, embeddings)

    save_results(lda_topics, bertopic_info)
    print("\nPipeline abgeschlossen.")
