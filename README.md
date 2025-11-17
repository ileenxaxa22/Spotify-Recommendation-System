# 🎵 Spotify Hybrid Music Recommendation System  
*A Machine Learning-powered personalized music recommendation engine built using Spotify user data + Kaggle dataset.*

---

## 🧩 Problem Statement  
Music platforms provide recommendations using closed “black box” algorithms.  
Spotify removed access to **audio features API in 2025**, making traditional feature-based recommendation projects outdated.

This project explores:

- ❓ How do we build a recommender system **without audio features**?  
- ❓ Can metadata + PCA embeddings act as an alternative?  
- ❓ Can we predict whether a user will like a song using Machine Learning?  
- ❓ How do we combine similarity + ML into a hybrid recommender?

---

## 🚀 Solution Overview  
This system builds a **hybrid recommendation engine** using:

### ✔ Spotify user data  
Liked songs, playlists, top tracks/artists.

### ✔ Kaggle dataset (~90k tracks)  
Used for metadata features + PCA-based embeddings.

### ✔ Machine Learning (Random Forest)  
Predicts whether a user is likely to enjoy a song.

### ✔ PCA + Cosine Similarity  
For content-based recommendations.

### ✔ Hybrid Ranking  
Combines similarity + ML probability for better recommendations.

---

## 🏗 Architecture  

```
                    +-----------------------+
                    |     Spotify API       |
                    |  (Liked, Top Songs)   |
                    +-----------+-----------+
                                |
                                v
                     +----------------------+
                     |    User Dataset      |
                     +----------------------+
                                |
                                v
  +-------------+     +-----------------------+
  |  Kaggle     | --> |  Feature Engineering  | --> PCA Embeddings
  |  Dataset    |     |  Cleaning + Encoding  |
  +-------------+     +-----------------------+
                                |
                                v
                     +-----------------------+
                     |  Random Forest Model  |
                     |   (Likability ML)     |
                     +----------+------------+
                                |
                                v
                     +-----------------------+
                     | Hybrid Recommender    |
                     |  Similarity + ML      |
                     +-----------------------+
                                |
                                v
                     🎵 Final Recommendations
```

---

## ⭐ Features  
### 🎧 **1. Content-Based Similarity**  
Finds most similar songs using PCA and cosine similarity.

### 🤖 **2. ML Likability Prediction**  
Random Forest predicts if a user is likely to like a track.

### 🔀 **3. Hybrid Recommendation Engine**  
Combines ML score + similarity for improved ranking.

### 🎼 **4. Spotify Integration (OAuth 2.0)**  
Fetches:
- Liked songs  
- Playlists  
- Top artists  
- Top tracks  

---

## 🧪 Machine Learning Details  
- **Model**: Random Forest Classifier  
- ✔ Accuracy: **~62%**  
- ✔ Balanced dataset (popularity threshold)  
- ✔ PCA used to reduce high-dimensional metadata into 5 components  
- ✔ Model saved with `joblib`

---

## 🛠️ How to Run the Project

### 1️⃣ Install dependencies  
```
pip install -r requirements.txt
```

### 2️⃣ Prepare the Kaggle dataset  
```
python src/prepare_kaggle_data.py
```

### 3️⃣ Train the ML model  
```
python src/train_model.py
```

### 4️⃣ Run the PCA-based similarity recommender  
```
python src/recommend.py
```

### 5️⃣ Fetch your Spotify user data (optional)  
```
python src/main_spotify_api.py
```

---

## 📂 Project Structure  

```
SpotifyRecommenderSystem/
│
├── data/
│   ├── kaggle_dataset.csv
│   ├── kaggle_cleaned.csv
│   ├── spotify_liked_songs.csv
│   └── spotify_top_tracks.csv
│
├── models/
│   └── rf_spotify_model.joblib
│
├── src/
│   ├── prepare_kaggle_data.py
│   ├── train_model.py
│   ├── recommend.py
│   └── main_spotify_api.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 🧰 Tech Stack  
- Python  
- Pandas / NumPy  
- Scikit-learn  
- Spotify Web API (OAuth)  
- PCA  
- Cosine similarity  
- Joblib  
- Streamlit (optional UI)

---

## 🌱 Future Improvements  
- Add Streamlit dashboard UI  
- Integrate deep learning embeddings (e.g., word2vec for artist/genre)  
- Collaborative filtering using user behavior  
- Deploy on HuggingFace Space or Heroku  

---

## 👩‍💻 Author  
**Ileen Xaxa**  
*Data Science & Machine Learning Enthusiast*  
🔗 [LinkedIn](https://www.linkedin.com/in/ileen-xaxa-713625bt9/)  
💻 [GitHub](https://github.com/ileenxaxa22)  
