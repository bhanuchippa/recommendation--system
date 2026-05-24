# 🎬 Recommendation System
### CodTech Internship — Task 4

A complete recommendation system built with collaborative filtering and matrix factorization techniques.

---

## 🛠 Algorithms Implemented

| Algorithm | Type | Library |
|-----------|------|---------|
| User-Based CF | Collaborative Filtering | scipy, sklearn |
| Item-Based CF | Collaborative Filtering | scipy, sklearn |
| SVD | Matrix Factorization | scikit-surprise |
| NMF | Matrix Factorization | scikit-learn |

---

## 📁 Project Structure

```
recommendation-system/
├── data/
│   ├── generate_data.py       # Synthetic dataset generator
│   └── movies.csv             # Generated ratings dataset
├── src/
│   ├── collaborative_filtering.py   # User-CF & Item-CF
│   ├── matrix_factorization.py      # SVD & NMF
│   └── evaluator.py                 # RMSE, MAE, P@K, R@K, NDCG@K
├── app/
│   ├── app.py                 # Flask web application
│   └── templates/index.html   # Web UI
├── notebooks/
│   └── recommendation_analysis.ipynb
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Run

```bash
# 1. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the dataset
python data/generate_data.py

# 4. Run the Flask app
cd app
python app.py
# Open: http://localhost:5000

# 5. OR run the Jupyter Notebook
jupyter notebook notebooks/recommendation_analysis.ipynb
```

---

## 📊 Evaluation Metrics

- **RMSE** — Root Mean Squared Error (lower is better)
- **MAE** — Mean Absolute Error (lower is better)
- **Precision@K** — Fraction of top-K recommendations that are relevant
- **Recall@K** — Fraction of relevant items found in top-K
- **NDCG@K** — Normalized Discounted Cumulative Gain

---

## 💻 Tech Stack

- Python 3.10+
- pandas, numpy, scipy, scikit-learn
- scikit-surprise (SVD)
- Flask
- matplotlib, seaborn
- Jupyter Notebook

---

## 📸 Deliverable

- ✅ Working Flask web app at `localhost:5000`
- ✅ Jupyter Notebook with full analysis and charts
- ✅ Model comparison table with all metrics
- ✅ Clean code with docstrings and type hints
