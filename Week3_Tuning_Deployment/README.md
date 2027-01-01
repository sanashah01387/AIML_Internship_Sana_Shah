# AI & Machine Learning Internship: Week 3

**Student:** Sana Shah
**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, Plotly, SciPy, Scikit-learn, Joblib, Streamlit, pytest

**Live app:** https://mbayqtpgxsuupprq4j2xxz.streamlit.app/

## Completed tasks

- **Task 09: Clustering.** Compared K-Means, hierarchical and DBSCAN on Mall Customers. K = 5 was chosen from the elbow, silhouette and Davies-Bouldin results. K-Means was stable across 10 seeds (mean ARI 1.000) and gave five named segments with marketing recommendations.
- **Task 10: Model comparison.** Compared five classifiers on Breast Cancer with repeated 5-fold CV (5 x 3), paired tests, PCA (10 components kept) and learning curves. Logistic regression was chosen with a stated rule (recall >= 0.95 first).
- **Task 11: Hyperparameter tuning.** Compared grid search, random search and nested CV on Wine. The tuned SVM (RBF, C = 100, gamma = 0.01) had the best nested CV macro-F1 (0.986). Saved the pipeline and model_info.json.
- **Task 12: Streamlit app.** Built a tested app with single prediction, batch prediction (CSV upload and download) and a model information tab, using `predict.py` for all prediction logic.

## Results summary

| Task | Dataset | Result |
|---|---|---|
| 09: Clustering | Mall Customers | K-Means, K = 5, mean ARI across seeds 1.000 |
| 10: Model comparison | Breast Cancer | Logistic regression chosen, CV recall 0.957, test F1 0.951 |
| 11: Tuning | Wine | SVM (RBF), nested CV macro-F1 0.986 ± 0.017, test macro-F1 0.971 |
| 12: Deployment | Wine (saved pipeline) | Streamlit app with input validation and CSV batch prediction |

## Main lessons

- **Unsupervised results need checks:** a high silhouette score is not enough. Stability (ARI across seeds) and business meaning matter too.
- **Compare models fairly:** use the same folds for every model, and use paired tests with the caveat that CV folds share data.
- **Nested CV gives honest scores:** in Task 11 the optimism of best_score_ was 0.000 for the Random Forest, but the tuned SVM's test score (0.971) was lower than its nested CV score, so small test sets can mislead.
- **Deployment needs validation:** out-of-range values and missing columns are checked before any prediction, and predict.py is tested without the interface.

## Project structure

- `app.py`: Streamlit interface only
- `predict.py`: prediction logic, input validation
- `model/`: saved pipeline (`wine_pipeline.joblib`) and `model_info.json`
- `tests/test_predict.py`: 5 pytest tests
- `requirements.txt`: pinned versions (scikit-learn 1.10.0, the version used for training)

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
pytest -v