# Week 3 — Train & Compare Baseline Models

Head-to-head comparison of `LogisticRegression` and `RandomForestClassifier` on the stratified 80/20 Titanic split.

- **Google Colab:** `[YOUR_COLAB_LINK]`
- **GitHub Repo:** `https://github.com/sathishvignesh279/titanic-ml-week3-train-models`

## Files
- `week3_train_models.ipynb` — Standalone Colab/Jupyter notebook
- `week3_train_models.py` — Standalone Python script
- `assets/week3_confusion_matrices.png` — Side-by-side confusion matrices
- `Week_3_Train_Models.docx` — Submission report (`.docx`)
- `requirements.txt` — Minimal dependencies (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`)

## Run Locally
```bash
pip install -r requirements.txt
python week3_train_models.py
```

## Results (Unseen Test Set, n = 179)
| Model | Accuracy | Precision | Recall | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|-------|----------|-----------|--------|----------------------------------------|
| Logistic Regression | 80.45% | 79.31% | 66.67% | `[[98, 12], [23, 46]]` |
| Random Forest (Baseline) | 80.45% | 77.42% | 69.57% | `[[96, 14], [21, 48]]` |
