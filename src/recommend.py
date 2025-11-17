# BLOCK 10 — RECOMMENDATION ENGINE SETUP
# Load Kaggle PCA data + Load Trained Model

import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

# 1️⃣ Load the cleaned Kaggle dataset with PCA features
kaggle_df = pd.read_csv("kaggle_cleaned.csv")

# Fix NaN values that break .contains()
kaggle_df["track_name"] = kaggle_df["track_name"].fillna("")
kaggle_df["artists"] = kaggle_df["artists"].fillna("")
print("Kaggle data with PCA features loaded. Shape:", kaggle_df.shape)

# 2️⃣ Load the trained Random Forest model
model_path = "rf_spotify_model.joblib"
rf_model = joblib.load(model_path)
print("Loaded the trained model 🧠:", model_path)

# 3️⃣ Extract PCA features (used for similarity + ML prediction)
pca_features = [f"pca_{i+1}" for i in range(5)]
print("PCA features loaded:", pca_features)
print("Ready to make recommendations! 🎵✨🚀")


# -----------------------------------------------------------
# BLOCK 11 — CONTENT-BASED SIMILARITY RECOMMENDER
# Find most similar songs using PCA + cosine similarity
# -----------------------------------------------------------

def recommend_similar_songs(song_name, top_n=10):
    """
    Returns top N songs most similar to the input song using PCA vectors.
    """

    # 🧹 1️⃣ Clean input
    song_name = song_name.strip().lower()

    # 🔍 2️⃣ Flexible matching (partial match + case-insensitive)
    mask = kaggle_df["track_name"].fillna("").str.lower().str.contains(song_name)
    match = kaggle_df[mask]

    if match.empty:
        print(f"❌ Song '{song_name}' not found in Kaggle dataset.")
        return None

    # pick the FIRST matching song
    match = match.iloc[0:1]

    print(f"🎵 Found: {match.iloc[0]['track_name']} by {match.iloc[0]['artists']}")

    # 3️⃣ Extract PCA vector (shape 1×5)
    song_vector = match[[f"pca_{i+1}" for i in range(5)]].values  # (1, 5)

    # 4️⃣ Compute cosine similarity with ALL songs
    all_vectors = kaggle_df[[f"pca_{i+1}" for i in range(5)]].values  # (N, 5)
    similarities = cosine_similarity(song_vector, all_vectors)[0]     # (N,)

    # 5️⃣ Use a temporary df (never modify global kaggle_df)
    temp_df = kaggle_df.copy()
    temp_df["similarity_score"] = similarities

    # 6️⃣ Remove the chosen song from results
    filtered_df = temp_df[
        temp_df["track_name"].str.lower() != match.iloc[0]["track_name"].lower()
    ]

    # 7️⃣ Sort by similarity
    results = filtered_df.sort_values("similarity_score", ascending=False).head(top_n)

    # 8️⃣ Return clean output
    return results[[
        "track_name",
        "artists",
        "album_name",
        "track_genre",
        "popularity",
        "similarity_score"
    ]]

# Example usage:
if __name__ == "__main__":
    user_song = input("Enter a song you like <3: ").strip()

    # 🛑 FIX: prevent empty input from breaking similarity
    if not user_song:
        print("⚠️ Please enter a valid song name!")
        exit()

    recs = recommend_similar_songs(user_song, top_n=10)

    if recs is None:
        print("\n⚠️ No recommendations available.\n")
    else:
        print("\n🎶 Top similar songs:\n")
        print(recs)
