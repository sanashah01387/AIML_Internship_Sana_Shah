# AI & Machine Learning Internship: Week 2

**Student:** Sana Shah
**Tools:** Python, NumPy, Pandas, Matplotlib, Seaborn, Plotly, SciPy, Scikit-learn, imbalanced-learn

## Completed tasks

- **Task 05: Regression, regularization and diagnostics.** Compared Linear, Ridge, Lasso, ElasticNet and Polynomial regression on California Housing, with feature engineering, alpha sweeps, coefficient comparison and residual diagnostics.
- **Task 06: Imbalanced classification.** Built an imbalanced Breast Cancer dataset (30 malignant samples), compared Dummy, class weights, SMOTE and a tuned threshold, and plotted ROC and PR curves.
- **Task 07: KNN and SVM.** Tested the effect of scaling, tuned KNN over K, metric and weights, compared SVM kernels, ran a C and gamma heatmap, drew decision boundaries in 2-D, and compared timing on Wine.
- **Task 08: Tree-based ensembles.** Compared Decision tree, Random forest and Gradient boosting on the student data, with validation curves, OOB score, two kinds of feature importance and a Set A versus Set B analysis.

## Results summary

| Task | Dataset | Best model | Key score |
|---|---|---|---|
| 05: Regression | California Housing | Poly2 + Ridge (alpha 31.62) | Test RMSE 0.6305, test R² 0.6966 |
| 06: Imbalanced classification | Breast Cancer (30 malignant) | Logistic regression, tuned threshold 0.050 | Out-of-fold recall 0.958, precision 0.697 |
| 07: KNN and SVM | Wine | RBF SVM (C = 10, gamma = 0.1) | Repeated CV 0.991 ± 0.020, test accuracy 0.972 |
| 08: Tree ensembles | Student data (Set B, without G1 and G2) | Random forest (200 trees) | CV accuracy 0.709 ± 0.021, test accuracy 0.658 |

## Main lessons

- **Regularization:** Ridge, Lasso and ElasticNet change little for linear models on this data (test RMSE about 0.67). Polynomial features gave the best test RMSE (0.6305), with almost no train-test gap.
- **Accuracy can mislead:** On imbalanced data, a Dummy classifier reaches 0.923 accuracy but finds no malignant case. Precision, recall and the PR curve show the real performance.
- **Threshold tuning:** Choosing the threshold on out-of-fold training data (not the test set) gave recall 0.958 on the training folds. The test set has only 6 malignant cases, so its scores are noisy.
- **Scaling matters for distance models:** KNN accuracy rose from 0.806 to 0.972 after StandardScaler. For SVM, C and gamma must be tuned together, and very large gamma collapses accuracy to about 0.40.
- **Early grades inflate performance:** With G1 and G2, the CV accuracy is 0.930. Without them it is 0.709, which is the realistic setting for predicting failure at the start of the term.
- **Use models carefully:** The random forest finds only 15% of students who fail on the test set, so it should support students, never label them.

## Difficulties faced

- Relative file paths broke in Week 2 notebooks when the kernel pointed to the Week 1 `.venv`, so the data path had to be written from the repository root.
- The Week 2 task sheet deadline (26 December 2026) had passed before the work was completed.

## Note on Task 05

The interpretation chooses Poly2 + Ridge (best test RMSE), while the residual diagnostics use Lasso (best CV RMSE in the alpha sweep). Both are reported in the notebook.