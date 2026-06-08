
# Veloria Tech — ML Intern Assignment

**Candidate:** Shreyash Aryaa  
**GitHub:** github.com/Shronly  
**Assignment:** AI / ML Engineering Internship  

---

## 📌 Project Overview

This project demonstrates an end-to-end machine learning pipeline built on cricket match data. It includes:

1. **Data Collection (Web Scraping)** — Extracts cricket match data from HowStat.
2. **Machine Learning Model** — Predicts match winners using engineered features.
3. **Semantic Search (RAG-style system)** — Enables natural language search over match records using embeddings.

The goal is to demonstrate practical skills in data engineering, machine learning, and semantic retrieval systems.

---

## 🧩 Project Components

---

### 1. Task 1 — Web Scraper (`scraper.py`)

- Scrapes last 10 completed India vs Australia ODI matches
- Extracts match details from scorecards:
  - Match date
  - Teams
  - Venue
  - Result
  - Winner
  - Top scorer and score
- Saves structured output to `match_data.csv`

✔ Output: Clean structured dataset for ML pipeline

---

### 2. Task 2 — Machine Learning Model (`model.py`)

- Loads and preprocesses match dataset
- Performs feature engineering:
  - Team form indicators
  - Head-to-head performance
  - Home advantage signals
  - Match year trends
- Trains a **Logistic Regression model**
- Evaluates using:
  - Accuracy
  - F1 Score
  - Confusion Matrix
- Prints feature importance via model coefficients

✔ Key Idea: Focus on feature engineering and interpretability rather than complex modeling.

---

### 3. Task 3 — Semantic Search (Bonus) (`rag_search.py`)

- Converts match records into natural language sentences
- Generates embeddings using:
  - `sentence-transformers (all-MiniLM-L6-v2)`
- Performs semantic search using cosine similarity
- Returns top 3 most relevant matches based on user query

✔ Example queries:
- "matches where Australia won"
- "games played in Mumbai"
- "highest scoring match"

---

## ⚙️ Installation

Install required dependencies:

```bash
pip install requests beautifulsoup4 pandas scikit-learn sentence-transformers numpy
````

---

## ▶️ How to Run

Run scripts in the following order:

### 1. Web Scraper

```bash
python scraper.py
```

Generates:

```
match_data.csv
```

---

### 2. Machine Learning Model

```bash
python model.py
```

Outputs:

* Accuracy score
* F1 score
* Confusion matrix
* Feature coefficients

---

### 3. Semantic Search (Bonus)

```bash
python rag_search.py
```

* Runs demo queries
* Enters interactive search mode

---

## 📊 Model Results

| Metric       | Value               |
| ------------ | ------------------- |
| Model        | Logistic Regression |
| Dataset Size | 67 matches          |
| Accuracy     | 44.78%              |
| F1 Score     | 0.4440              |

> Note: Performance is limited due to dataset size and inherent unpredictability in sports outcomes. The focus of this project is feature engineering and end-to-end pipeline design.

---

## 🧠 Key Design Decisions

* **Logistic Regression:** Chosen for simplicity and interpretability on structured tabular data.
* **Feature Engineering:** Emphasis on match form, head-to-head history, and contextual signals.
* **HowStat dataset:** Selected for reliable HTML structure and ease of scraping.
* **Sentence Transformers:** Used for semantic understanding of match descriptions.
* **Cosine similarity:** Lightweight alternative to vector databases for retrieval.

---

## ⚠️ Challenges Faced

* Website structure required careful HTML parsing for scorecard extraction.
* Small dataset size impacted ML performance and stability.
* Feature engineering was critical to extract meaningful signals from limited data.
* Ensuring consistency between scraped data and ML pipeline schema.

---

## 📁 Project Structure

```
veloria-tech-ml-intern-assignment/
├── scraper.py        # Task 1 — Web scraping
├── model.py          # Task 2 — ML model
├── rag_search.py     # Task 3 — semantic search (bonus)
├── match_data.csv    # Output dataset
└── README.md         # Documentation
```

---

## 🚀 Summary

This project demonstrates a complete machine learning workflow:

* Data extraction from real-world sources
* Feature engineering for predictive modeling
* Training and evaluation of a classification model
* Semantic search using embeddings (RAG-style system)

It reflects practical understanding of ML pipelines, data processing, and modern AI retrieval techniques.


