from flask import Flask, render_template, request
from extractive_hybrid import build_lexrank_model_from_csv, extractive_summarize
from abstractive_hybrid import abstractive_summarize

import traceback

app = Flask(__name__)

# Load LexRank model once (extractive hybrid)
print("Loading LexRank model from CSV...")
LEXRANK_MODEL = build_lexrank_model_from_csv("news2.csv")   # you can change CSV later
print("LexRank Model Ready")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/summarize", methods=["POST"])
def summarize():
    try:
        article = request.form["article"]
        mode = request.form["mode"]

        if not article.strip():
            return render_template("index.html", error="Please enter an article.")

        if mode == "extractive":
            output = extractive_summarize(article, LEXRANK_MODEL)
        else:
            output = abstractive_summarize(article)

        return render_template("index.html", article=article, summary=output, mode=mode)

    except Exception as e:
        print("ERROR:", traceback.format_exc())
        return render_template("index.html", error=f"An error occurred: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)
