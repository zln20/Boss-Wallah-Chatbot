# rag.py
import pandas as pd
import os
import requests
import difflib
import textwrap

LANGUAGE_MAP = {
    6: "Hindi", 7: "Kannada", 11: "Malayalam",
    20: "Tamil", 21: "Telugu", 24: "English"
}

# You can also just hardcode your key here for testing if env var not set
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "sk-or-yourkey")

class SimpleRAG:
    def __init__(self, csv_path="bw_courses - Sheet1.csv"):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file '{csv_path}' not found.")
        self.df = pd.read_csv(csv_path).fillna("")
        self.df["Languages"] = self.df["Released Languages"].apply(self._decode_languages)
        self.df["text"] = self.df.apply(self._row_to_text, axis=1)

    def _decode_languages(self, codes):
        """Turn numeric language codes into human-readable names."""
        langs = []
        for code in str(codes).split(","):
            code = code.strip()
            if code.isdigit() and int(code) in LANGUAGE_MAP:
                langs.append(LANGUAGE_MAP[int(code)])
        return ", ".join(langs)

    def _row_to_text(self, row):
        """Create a single text block for each course row."""
        return (
            f"Title: {row['Course Title']}\n"
            f"Description: {row['Course Description']}\n"
            f"Languages: {row['Languages']}\n"
            f"Who this course is for: {row['Who This Course is For']}"
        )

    def _retrieve(self, query, top_k=3):
        query_lower = query.lower()
        scores = []
        for idx, row in self.df.iterrows():
            title = row["Course Title"].lower()
            desc = row["Course Description"].lower()
            title_ratio = difflib.SequenceMatcher(None, query_lower, title).ratio() * 2
            desc_ratio = difflib.SequenceMatcher(None, query_lower, desc).ratio()
            total_score = title_ratio + desc_ratio
            scores.append((total_score, idx))
        scores.sort(reverse=True)
        top_idxs = [idx for _, idx in scores[:top_k]]
        return [self.df.loc[i, "text"] for i in top_idxs]

    def _call_deepseek(self, query, context):
        """Send the question + retrieved context to DeepSeek via OpenRouter."""
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "deepseek/deepseek-r1:free",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant. Only use the given context to answer."},
                {"role": "user", "content": f"Question: {query}\n\nContext:\n{context}\n\nAnswer concisely."}
            ]
        }
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return f"Error calling DeepSeek API: {e}"

    def run(self, query):
        """Main entrypoint: retrieve context, then get DeepSeek answer."""
        if not query.strip():
            return "Please enter a question."

        retrieved = self._retrieve(query)
        if not retrieved:
            return "No relevant courses found."

        # Keep each chunk under 500 chars to avoid sending huge payloads
        context = "\n\n---\n\n".join(textwrap.shorten(r, width=500, placeholder="...") for r in retrieved)
        return self._call_deepseek(query, context)


def load_rag_pipeline(csv_path="bw_courses - Sheet1.csv"):
    return SimpleRAG(csv_path=csv_path)
