from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, f1_score

HERE = Path(__file__).parent

# ============ 1. DATA: ~5,500 real SMS messages labeled "ham" (normal) or "spam" ============
URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(URL, sep="\t", header=None, names=["label", "message"])  # sep="\t" = tab-separated file
df["spam"] = (df["label"] == "spam").astype(int)
print(df.head(), "\n")
print(f"{len(df)} messages | spam: {df['spam'].mean():.1%}\n")

X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["spam"], test_size=0.25, random_state=42, stratify=df["spam"]
)


# ============ 2. SEE WHAT A VECTORIZER DOES (on 2 tiny messages) ============
demo = ["WIN a FREE iPhone now", "Hi mom, dinner at 8?"]
cv = CountVectorizer()
counts = cv.fit_transform(demo)                       # text -> word counts
print("Vocabulary:", list(cv.get_feature_names_out()))
print(pd.DataFrame(counts.toarray(), columns=cv.get_feature_names_out(), index=demo), "\n")
# .toarray() = show the full table (it's stored "sparse" = only the non-zero numbers)


# ============ 3. COMPARE 3 TEXT PIPELINES (vectorizer + model in one object) ============
pipelines = {
    "Counts + Naive Bayes": make_pipeline(CountVectorizer(), MultinomialNB()),
    "TF-IDF + Naive Bayes": make_pipeline(TfidfVectorizer(), MultinomialNB()),
    "TF-IDF + Logistic Regression": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),  # (1,2) = single words AND pairs of words
        LogisticRegression(max_iter=1000, class_weight="balanced")),
}
scores = {}
for name, pipe in pipelines.items():
    pipe.fit(X_train, y_train)                        # the pipeline learns the vocabulary + the model
    scores[name] = f1_score(y_test, pipe.predict(X_test))
    print(f"{name:<30} spam F1 = {scores[name]:.3f}")

best_name = max(scores, key=scores.get)
best = pipelines[best_name]
print(f"\n🏆 Best: {best_name}\n")
print(classification_report(y_test, best.predict(X_test), target_names=["ham", "spam"]))


# ============ 4. WHICH WORDS SCREAM "SPAM"? (logistic regression weights) ============
lr_pipe = pipelines["TF-IDF + Logistic Regression"]
words = lr_pipe[0].get_feature_names_out()            # [0] = the vectorizer step
weights = lr_pipe[-1].coef_[0]                        # [-1] = the model step
top_spam = pd.Series(weights, index=words).sort_values().tail(15)
top_ham = pd.Series(weights, index=words).sort_values().head(15)


# ============ 5. TRY YOUR OWN MESSAGES ✍️ ============
mine = [
    "Congratulations! You won a 1000 dinar prize, call now to claim",
    "Hey, are we still meeting at the cafe tomorrow?",
    "URGENT: your account is blocked, click this link to verify",
    "Can you send me the notes from today's class?",
]
print("Your messages:")
for msg, p in zip(mine, best.predict_proba(mine)[:, 1]):
    print(f"   {'🚨 SPAM' if p >= 0.5 else '✅ ham '}  ({p:.0%})  {msg}")


# ============ 6. CHARTS ============
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
ax[0].barh(top_spam.index, top_spam.values, color="#C44E52")
ax[0].set_title("Words that push toward SPAM")
ax[1].barh(top_ham.index[::-1], top_ham.values[::-1], color="#55A868")
ax[1].set_title("Words that push toward HAM (normal)")
fig.tight_layout()
fig.savefig(HERE / "spam_words.png", dpi=110)
print("\nChart saved!")