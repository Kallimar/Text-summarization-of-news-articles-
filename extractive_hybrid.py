"""
EXTRACTIVE HYBRID SUMMARIZER — with Flask support
"""

import pandas as pd
import nltk
from lexrank import LexRank
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu
import string
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import spacy

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nlp = spacy.load("en_core_web_sm")
stemmer = PorterStemmer()


def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = word_tokenize(text)
    words = [stemmer.stem(w) for w in words]
    return " ".join(words)


def extract_entities(text: str):
    doc = nlp(str(text))
    return {ent.text.lower() for ent in doc.ents}


def hybrid_summarization(text: str, lexrank_model: LexRank, top_n: int = 5) -> str:
    sentences = nltk.sent_tokenize(str(text))
    if len(sentences) <= top_n:
        return text

    vectorizer = CountVectorizer().fit_transform(sentences)
    vectors = vectorizer.toarray()
    cosine_matrix = cosine_similarity(vectors)

    nx_graph = nx.from_numpy_array(cosine_matrix)
    textrank_scores = nx.pagerank(nx_graph)

    lexrank_scores = lexrank_model.rank_sentences(sentences, threshold=0.1)

    entities = extract_entities(text)
    entity_scores = {
        i: sum(1 for w in word_tokenize(sentences[i].lower()) if w in entities)
        for i in range(len(sentences))
    }

    def normalize_dict(d):
        vals = list(d.values())
        mn, mx = min(vals), max(vals)
        if mx == mn:
            return {k: 0.0 for k in d}
        return {k: (v - mn) / (mx - mn) for k, v in d.items()}

    def normalize_list(lst):
        mn, mx = min(lst), max(lst)
        if mx == mn:
            return [0.0] * len(lst)
        return [(v - mn) / (mx - mn) for v in lst]

    textrank_norm = normalize_dict(textrank_scores)
    lexrank_norm_list = normalize_list(lexrank_scores)
    lexrank_norm = {i: lexrank_norm_list[i] for i in range(len(sentences))}
    entity_norm = normalize_dict(entity_scores)

    combined_scores = {
        i: 0.5 * lexrank_norm.get(i, 0.0)
           + 0.3 * textrank_norm.get(i, 0.0)
           + 0.2 * entity_norm.get(i, 0.0)
        for i in range(len(sentences))
    }

    ranked = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
    top_indices = sorted([i for i, _ in ranked[:top_n]])
    return " ".join(sentences[i] for i in top_indices)


# ---------------- FLASK SUPPORT FUNCTIONS ---------------- #

def build_lexrank_model_from_csv(csv_file: str):
    df = pd.read_csv(csv_file)
    df.columns = df.columns.str.strip()
    articles = df["Article"].astype(str).tolist()
    all_sentences = [nltk.sent_tokenize(a) for a in articles]
    return LexRank(all_sentences)


def extractive_summarize(article: str, lexrank_model, top_n: int = 5) -> str:
    return hybrid_summarization(article, lexrank_model, top_n=top_n)


# The CSV evaluation part is removed to prevent running during Flask execution
if __name__ == "__main__":
    print("This module is meant to be imported into Flask, not run directly.")
