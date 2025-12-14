"""
ABSTRACTIVE HYBRID SUMMARIZER — with Flask support
"""

import re
import torch
import nltk
from transformers import T5Tokenizer, T5ForConditionalGeneration, BartTokenizer, BartForConditionalGeneration
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download("punkt", quiet=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

T5_MODEL = "t5-small"
BART_MODEL = "facebook/bart-large-cnn"
SENT_EMB_MODEL = "paraphrase-MiniLM-L6-v2"

print("Loading abstractive models (only first time)...")
t5_tokenizer = T5Tokenizer.from_pretrained(T5_MODEL)
t5_model = T5ForConditionalGeneration.from_pretrained(T5_MODEL).to(device)

bart_tokenizer = BartTokenizer.from_pretrained(BART_MODEL)
bart_model = BartForConditionalGeneration.from_pretrained(BART_MODEL).to(device)

sentence_model = SentenceTransformer(SENT_EMB_MODEL)
print("Models ready.\n")


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def summary_t5(text: str) -> str:
    inp = t5_tokenizer.encode("summarize: " + text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    ids = t5_model.generate(inp, max_length=500, min_length=100, num_beams=4, length_penalty=2.0, early_stopping=True)
    return clean(t5_tokenizer.decode(ids[0], skip_special_tokens=True))


def summary_bart(text: str) -> str:
    inp = bart_tokenizer.encode("summarize: " + text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    ids = bart_model.generate(inp, max_length=500, min_length=50, num_beams=4, length_penalty=2.0, early_stopping=True)
    return clean(bart_tokenizer.decode(ids[0], skip_special_tokens=True))


def embeddings(sentences):
    return sentence_model.encode(sentences)


def similar(a, b, threshold=0.75):
    em = embeddings([a, b])
    return cosine_similarity([em[0]], [em[1]])[0][0] > threshold


def abstractive_hybrid(text: str) -> str:
    s1 = summary_t5(text)
    s2 = summary_bart(text)

    s1_sent = [x.strip() for x in s1.split(". ") if x.strip()]
    s2_sent = [x.strip() for x in s2.split(". ") if x.strip()]
    result = s1_sent.copy()

    for sent in s2_sent:
        if not any(similar(sent, x) for x in result):
            result.append(sent)

    return ". ".join(result)


# ---------------- FLASK SUPPORT FUNCTION ---------------- #

def abstractive_summarize(article: str) -> str:
    return abstractive_hybrid(article)


if __name__ == "__main__":
    print("This module is meant to be imported into Flask, not run directly.")
