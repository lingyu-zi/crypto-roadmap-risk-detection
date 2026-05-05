# Risk Signal Detection in Crypto Crowdfunding Roadmaps

An NLP and machine learning pipeline that analyses public crypto project roadmap and whitepaper text to detect linguistic risk signals.

> **Scope note:** Labels reflect observed project activity (`1` = active/lower-risk, `0` = inactive/higher-risk). This is not a fraud detection system.

---

## Research Question

> Can linguistic features in crypto crowdfunding roadmaps help identify projects with higher risk signals?

---

## Dataset

`data/raw/crypto_roadmap_dataset.csv` — 20 synthetic example projects.

| Column | Description |
|---|---|
| `project_name` | Project name |
| `roadmap_text` | Public roadmap text |
| `whitepaper_text` | Whitepaper summary |
| `website_url` | Project website |
| `github_url` | GitHub repository |
| `twitter_url` | Twitter/X account |
| `status_label` | `1` = active/lower-risk, `0` = inactive/higher-risk |

Data sources for real-world extension: project websites, published whitepapers, public GitHub repositories, CoinGecko/CoinMarketCap public data.

---

## Pipeline

```
raw CSV
  └─ data_preprocessing.py   clean + combine roadmap & whitepaper text
       │
       ├─ TF-IDF (150 features, bigrams)
       │     └─ Logistic Regression
       │
       └─ Engineered features (7 linguistic features)
             ├─ Random Forest
             └─ Gradient Boosting
```

### Linguistic Features

| Feature | Description |
|---|---|
| `word_count` | Total word count |
| `sentence_count` | Approximate sentence count |
| `average_word_length` | Mean characters per word |
| `hype_word_count` | Hype-language lexicon matches |
| `risk_promise_count` | Unrealistic-promise phrase matches |
| `technical_keyword_count` | Technical development lexicon matches |
| `concreteness_score` | Milestone / date indicator matches |

---

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_crypto_risk_detection.ipynb
```

Run all cells in order. Outputs (figures, model comparison CSV) are written to `outputs/`.

---

## Project Structure

```
├── data/raw/                  sample dataset
├── notebooks/                 main analysis notebook
├── outputs/figures/           saved plots
├── outputs/results/           model_comparison.csv
└── src/
    ├── data_preprocessing.py
    ├── feature_engineering.py
    ├── modeling.py
    └── visualization.py
```

---

## Limitations

- Synthetic dataset — results should not be generalised without real-world validation.
- Keyword matching is context-free and does not capture negation.
- Text features alone cannot substitute for on-chain activity or financial due diligence.

## Future Work

- Collect 100+ real public project descriptions
- Add GitHub activity metrics
- Replace TF-IDF with sentence embeddings (BERT/SBERT)
- Add SHAP explainability
- Apply k-fold cross-validation
