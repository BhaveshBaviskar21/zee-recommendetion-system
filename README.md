# Zee Movie Recommender System — Collaborative Filtering & Matrix Factorization

A personalised movie recommendation engine built on **1 million ratings**, comparing memory-based and model-based collaborative filtering.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Recommender Systems](https://img.shields.io/badge/Recommender-Systems-blue)

---

## Business problem

Zee wants to increase user engagement, satisfaction and retention by showing each viewer movies they are likely to enjoy. The goal is to build and evaluate recommendation algorithms on users' rating history, demographics and movie metadata.

## Dataset

| Table | Rows | Key fields |
|---|---|---|
| Ratings | 1,000,209 | UserID, MovieID, Rating (1–5), Timestamp |
| Users | 6,040 | Gender, Age group (7), Occupation (21), Zip |
| Movies | 3,883 (3,706 rated) | Title, Release year, Genres |

## Approach

1. **Data cleaning & feature engineering** – parsed `::`-delimited files, decoded occupations, extracted release year from titles, one-hot encoded genres.
2. **Exploratory analysis** – engagement by age, gender, occupation, genre, release decade and month.
3. **Item-based collaborative filtering** – **Pearson correlation** on the user–movie matrix to find similar movies and recommend from a user's rating history.
4. **User- & item-based similarity** – **cosine similarity** matrices plus a **k-Nearest Neighbours** model (cosine metric) for "movies like this one".
5. **Matrix factorization**
   - **CMFrec** (ALS) to learn latent user and movie embeddings, with 2-D embedding visualisations
   - **Surprise SVD** evaluated with 5-fold cross-validation
6. **Regression baseline** – Gradient Boosting Regressor predicting ratings from user and movie features.

## Results

| Model | Evaluation | RMSE | MAE |
|---|---|---|---|
| Surprise SVD (4 latent factors) | 5-fold cross-validation | **0.883** | **0.697** |

A RMSE of 0.88 on a 1–5 scale means predictions are typically within one star of the true rating.

Example item-based output: movies most similar to *Liar Liar* are *Mrs. Doubtfire*, *Ace Ventura: Pet Detective*, *Dumb & Dumber* and *Home Alone*.

## Key insights

- Users aged ~25 are the most engaged segment; college/grad students rate the most movies.
- Most ratings come from male users, and most catalogue titles are from the 1990s.
- Drama is the most common genre, followed by Comedy and Action. Under-35s lean to Comedy, over-35s to Drama.
- Rating activity dips around March (exam season for the student-heavy audience).
- Ratings skew positive (mostly 3–5 stars).

## Business recommendations

- Target the ~25 age group with personalised Comedy/Action collections.
- Student offers and lighter, shorter content during exam months.
- Surface content that appeals to under-represented female users.
- Use high-engagement titles (*American Beauty*, *Star Wars*) as "If you liked…" entry points.
- Move to a **hybrid recommender** combining collaborative filtering with content features (genre, year, cast).

## Tech stack

Python · pandas · NumPy · scikit-learn (cosine similarity, NearestNeighbors, GradientBoostingRegressor) · Surprise (SVD) · CMFrec · SciPy sparse matrices · Matplotlib · Seaborn · Google Colab

## Repository contents

```
zee-recommendetion-system/
├── zee recomendetion.pdf   # Full notebook export: code, outputs, charts and conclusions
└── README.md
```

## Skills demonstrated

`Recommender systems` · `Collaborative filtering` · `Matrix factorization` · `Similarity metrics (Pearson, cosine)` · `k-NN` · `Cross-validation` · `EDA` · `Business insight & recommendations`

## Next steps

- Tune the number of latent factors and regularisation; add ranking metrics (Precision@K, NDCG).
- Build a hybrid content + collaborative model and handle cold-start users.
- Serve recommendations through a lightweight API.

## Author

**Bhavesh Baviskar** · [GitHub](https://github.com/BhaveshBaviskar21)
