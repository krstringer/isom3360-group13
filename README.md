# ISOM3360 Group 13 Project

Predicting company bankruptcy from financial ratios, with a focus on class imbalance (about 3% of firms are bankrupt) and the cost of missed bankruptcies.
 
Note: Commit history does not reflect real-time work. This repository serves as a version-controlled archive; updates are developed collaboratively in Google Colab.
 
## Repository layout
 
```
.
├── ISOM3360_Project_Group13_Final_Train.ipynb     # model development, evaluation and export
├── ISOM3360_Project_Group13_Final_Predict.ipynb   # scores new companies with an exported model
├── exported_models/                               # bundles from the final training run
│   ├── model_index.csv
│   ├── 01_majority_classifier.joblib
│   ├── ...
│   ├── 10_l1_lr_hybrid_ann_undersampling.joblib
│   └── 10_l1_lr_hybrid_ann_undersampling.keras
├── requirements.txt
└── progress/                                      # progress-report notebooks and their exported models
```
 
`progress/` is kept as it was for the progress report. Its notebooks use paths relative to the folder they run from and are not meant to be rerun from here.
 
## Data
 
Both notebooks read `Bankruptcy.csv` from the working directory: 6,819 firms, 95 financial ratios and the target `Bankrupt?` (1 = bankrupt). It is the Taiwanese Bankruptcy Prediction dataset from the UCI Machine Learning Repository.
 
## Modelling procedure (training notebook)
 
0. Setup: imports and random seeds (42 throughout)
1. Data loading and missing-value check (no missing values)
2. Preprocessing: stratified 80/20 train-test split; data quality checks
3. Model building, all evaluated with the same 5-fold stratified cross-validation on the training split
   1. Baselines: majority classifier, logistic regression
   2. Undersampling ratio search (logistic regression)
   3. Tuned logistic regression with undersampling
   4. Tuned decision tree with undersampling
   5. Cost-sensitive decision tree (class weights or undersampling, tuned on a lender cost of FN:FP = 20:1)
   6. AdaBoost with undersampling
   7. Gradient boosting with undersampling
   8. Neural networks: a simple ANN, and a hybrid that feeds L1 logistic regression's selected features into the ANN
4. Cross-validation comparison across all models
5. Precision-recall and ROC curves (out-of-fold, training data)
6. Threshold selection on out-of-fold predictions: lender cost (20:1) with sensitivity from 5:1 to 50:1, and a short-seller perspective for the cost-sensitive tree
7. Final test-set evaluation: AdaBoost and the cost-sensitive decision tree
8. Export models
The test set is used only in Section 7. Models and thresholds were chosen before it was scored.
 
## Results at a glance
 
AdaBoost with undersampling had the highest mean cross-validated average precision and is the main model. At the lender threshold of 0.48 (chosen on training data), on the test set:
 
| Recall | Precision | Average precision | ROC AUC | Flagged |
|---|---|---|---|---|
| 0.84 (37 of 44 bankrupt firms) | 0.25 | 0.437 | 0.939 | 150 of 1,364 firms |
 
The full comparison, cost analysis and limitations are in the training notebook and the report.
 
## Exported models
 
`exported_models/` holds 10 configurations, every model in the report regardless of performance. Each grid search contributes only its selected estimator. All models were fitted on the training split only.
 
| File | Model | Decision rule |
|---|---|---|
| `01_majority_classifier.joblib` | Majority Classifier | model default |
| `02_logistic_regression.joblib` | Logistic Regression | model default |
| `03_tuned_logistic_regression.joblib` | Tuned Logistic Regression | model default |
| `04_tuned_decision_tree.joblib` | Tuned Decision Tree | model default |
| `05_adaboost_undersampling.joblib` | AdaBoost - Undersampling | score ≥ 0.48 |
| `06_gradient_boosting_undersampling.joblib` | Gradient Boosting - Undersampling | model default |
| `07_cost_sensitive_decision_tree_lender.joblib` | Cost-Sensitive Decision Tree - Lender | score ≥ 0.52 |
| `08_l1_logistic_regression_undersampling.joblib` | L1 Logistic Regression - Undersampling | model default |
| `09_ann_undersampling.joblib` | ANN - Undersampling | score ≥ 0.33 |
| `10_l1_lr_hybrid_ann_undersampling.joblib` | L1-LR Hybrid ANN - Undersampling | score ≥ 0.36 |
 
Each neural network has two files: the `.joblib` bundle (choose this one) and a `.keras` file with the network. Keep both in the same folder.
 
To regenerate the exports, run the training notebook from top to bottom. Section 8 writes `exported_models/` and, in Colab, downloads `exported_models.zip`.
 
## Run predictions
 
### Setup
 
Locally, from the project root:
 
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```
 
In Colab, upload the prediction notebook, then upload `exported_models.zip` and run `!unzip -o exported_models.zip`. If the prediction notebook runs in the same Colab session as training, `exported_models/` is already in place.
 
### Prepare and predict
 
1. Provide the companies to score as `unseen_companies.csv` in the working directory, with the same 95 feature columns, definitions, units and normalization as `Bankruptcy.csv`. No `Bankrupt?` column is needed. None of the exported models include an imputer, so every feature value must be present.
   Without a file of your own, put `Bankruptcy.csv` in the working directory instead: the demo cell builds `unseen_companies.csv` from the same 20% test split as training. This only demonstrates the steps; it is not new evidence beyond the test evaluation.
2. Run the imports, Settings and "Available exported models" cells.
3. Set `MODEL_PATH` to a filename from the list, check `INPUT_PATH`, and optionally set `ID_COLUMNS` to keep company identifiers. Example:
```python
MODEL_PATH = EXPORT_DIR / "07_cost_sensitive_decision_tree_lender.joblib"
```
 
4. Rerun Settings and all following cells. Results are saved to `predictions/<model_filename>_predictions.csv`, with no retraining.
### Settings and compatibility
 
- Paths are relative to the working directory printed by Settings. Change `EXPORT_DIR` if the bundles are elsewhere.
- After switching models, rerun Settings and all following cells.
- Leave `THRESHOLD_OVERRIDE = None` to use the saved rule. Any override should come from training or validation data, not from the data being scored.
- Existing results are not overwritten: rerunning the same model stops at the save step. Set `OVERWRITE_OUTPUT = True`, or choose a new `OUTPUT_PATH`.
- The prediction notebook refuses to load a bundle unless the installed package versions exactly match the versions recorded at export. `requirements.txt` does not pin every version, so check the recorded ones:
```bash
python -c "import joblib; print(joblib.load('exported_models/10_l1_lr_hybrid_ann_undersampling.joblib')['package_versions'])"
```
 
  This neural network bundle also lists TensorFlow and Keras, which are needed only for files 09 and 10.
- Only load bundles you trust: loading a joblib file can run code.
### Reading the output
 
Each row gets a bankruptcy risk score, a predicted label (0 = not bankrupt, 1 = bankrupt) and a review flag. Models trained on undersampled or class-weighted data give scores above the real chance of bankruptcy, so use the score to rank firms rather than as a probability. A flag means "review this firm", for example by a credit officer. It is meant to support judgment, not replace it.
