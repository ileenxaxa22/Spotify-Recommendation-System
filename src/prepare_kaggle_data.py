import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. LOAD DATASET
df = pd.read_csv("dataset.csv\kaggle_dataset.csv")

print("Original rows:", len(df)) 

# 2. COMBINE GENRES PER TRACK

#group all the genres for each track into a list 
genre_map = df.groupby("track_id")["track_genre"].apply(lambda x: list(set(x))).reset_index()

#Remove duplicate rows of the same track_id (since each track appears multiple times)
df_unique = df.drop_duplicates(subset=['track_id']).drop(columns=['track_genre'])

#Merge back the full genre list into a the unique dataframe
df_final = df_unique.merge(genre_map, on='track_id')
print("Unique tracks:", len(df_final))

# 3. SELECT AUDIO FEATURES
#these are the most important audio features for music analysis
#these are the most important numerical columns for PCA and ML
feature_cols = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness",
    "valence", "tempo", "duration_ms"
]
X = df_final[feature_cols]

print("Selected features shape:", X.shape[1])
print("Feature columns:", list(X.columns))

# 4. NORMALIZE FEATURES
#standardize the features data so all features are on the same scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Features normalized. <3 ")
print("Scaled data shape:", X_scaled.shape)

# 5. PCA EMBEDDINGS--PCA (Principal Component Analysis)
#reduce the dimensions from 10 features to 5 principal components
pca = PCA(n_components=5)
pca_embeddings = pca.fit_transform(X_scaled)

#add the PCA embeddings back to the dataframe
for i in range(5):
    df_final[f'pca_{i+1}'] = pca_embeddings[:, i]

print("PCA embeddings added.!!!! <3 ")
print("Explained variance ratio:", pca.explained_variance_ratio_)

# 6. SAVE CLEANED DATASET
#save only necessary columns to a new CSV file
save_cols = [
    "track_id", "artists", "album_name", "track_name", "popularity",
    "duration_ms", "explicit", "track_genre"] + [f'pca_{i+1}' for i in range(5)
]
#save cleaned data 
df_final[save_cols].to_csv("kaggle_cleaned.csv", index=False)
print("✅ Cleaned dataset saved to kaggle_cleaned.csv :) ")
print("Data preparation complete! <3 ")