from pathlib import Path
import io, zipfile, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).parent

# ============ 1. DATA: MovieLens — 100,000 real movie ratings (1 to 5 stars) ============
URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
raw = urllib.request.urlopen(URL).read()                       # download the zip file (~1 MB) into memory
with zipfile.ZipFile(io.BytesIO(raw)) as z:                    # open the zip without saving it
    ratings = pd.read_csv(z.open("ml-latest-small/ratings.csv"))
    movies = pd.read_csv(z.open("ml-latest-small/movies.csv"))
print(f"{len(ratings):,} ratings | {ratings['userId'].nunique()} users | {ratings['movieId'].nunique():,} movies\n")

df = ratings.merge(movies[["movieId", "title"]], on="movieId")  # add the movie titles (Day 20)


# ============ 2. BASELINE: the most popular movies (same list for everyone) ============
stats = df.groupby("title")["rating"].agg(["mean", "count"])
popular = stats[stats["count"] >= 100].sort_values("mean", ascending=False).head(5)
print("Top 5 popular movies (100+ ratings):")
print(popular.round(2), "\n")


# ============ 3. THE USER x MOVIE TABLE ============
keep = stats[stats["count"] >= 50].index                       # only movies with enough ratings
table = df[df["title"].isin(keep)].pivot_table(index="userId", columns="title", values="rating")
print(f"Table: {table.shape[0]} users x {table.shape[1]} movies — "
      f"{table.notna().mean().mean():.0%} of the cells are filled (most people saw few movies)\n")

# Center each user: a 4 from a "harsh" user means more than a 4 from someone who gives 5 to everything
centered = table.sub(table.mean(axis=1), axis=0).fillna(0)     # fillna(0) = "not seen" = neutral


# ============ 4. MOVIE x MOVIE SIMILARITY (cosine, Day 7!) ============
# Two movies are similar if the SAME people liked (or disliked) them
sim = pd.DataFrame(cosine_similarity(centered.T), index=table.columns, columns=table.columns)
# .T = transpose: each MOVIE becomes a vector of ratings from all users


def find(name: str) -> str:
    """Find the full title from a short name, e.g. 'Toy Story' -> 'Toy Story (1995)'."""
    return next(t for t in table.columns if t.lower().startswith(name.lower()))


def similar_movies(name: str, n: int = 5) -> pd.Series:
    title = find(name)
    return sim[title].drop(title).sort_values(ascending=False).head(n)


for name in ["Toy Story", "Matrix, The", "Silence of the Lambs"]:
    print(f"🎬 Because you liked {find(name)}:")
    for t, s in similar_movies(name).items():
        print(f"     {s:.2f}  {t}")
    print()


# ============ 5. RECOMMEND FOR ONE USER (based on everything they rated) ============
def recommend_for(user_id: int, n: int = 5) -> pd.Series:
    """Score each unseen movie = similarity to the user's movies, weighted by how much they liked them."""
    seen = centered.loc[user_id]                               # this user's centered ratings
    scores = sim.dot(seen) / (np.abs(sim).dot(seen != 0) + 1e-9)   # weighted average
    unseen = table.loc[user_id].isna()                         # only movies they haven't rated
    return scores[unseen].sort_values(ascending=False).head(n)


user = 1
favs = table.loc[user].dropna().sort_values(ascending=False).head(5)
print(f"👤 User {user} loved: " + ", ".join(favs.index[:3]))
print("   We recommend:")
for t, s in recommend_for(user).items():
    print(f"     {t}")


# ============ 6. CHART: similarity between some famous movies ============
names = ["Toy Story", "Lion King", "Matrix, The", "Terminator 2", "Pulp Fiction",
         "Silence of the Lambs", "Forrest Gump", "Titanic"]
picked = [find(n) for n in names if any(t.lower().startswith(n.lower()) for t in table.columns)]
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(sim.loc[picked, picked], cmap="RdYlGn", vmin=-0.3, vmax=0.6)
ax.set_xticks(range(len(picked)), [p[:22] for p in picked], rotation=45, ha="right")
ax.set_yticks(range(len(picked)), [p[:22] for p in picked])
fig.colorbar(im, label="similarity (green = liked by the same people)")
ax.set_title("Which movies do the same people like?")
fig.tight_layout()
fig.savefig(HERE / "movie_similarity.png", dpi=110)
print("\nChart saved!")