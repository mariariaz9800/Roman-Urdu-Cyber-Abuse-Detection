# Roman Urdu Cyber-Abuse Detection Using Machine Learning and Explainable AI

**Author:** Maria Riaz | **Reg. No.:** FA-26 RCS-001
**Course:** DSC306 – Research Methodology and Experimental Plan (Assignment 3)
**Instructor:** Dr. Sadaf Yasmin

## Overview
This project classifies Roman Urdu comments as **Ordinary** or **Abusive** using
TF-IDF features (unigrams + bigrams) with Multinomial Naive Bayes, Logistic
Regression and Linear SVM, compared against a majority-class baseline. It also
includes group-based cross-validation, hyperparameter tuning, feature ablation,
spelling-variation analysis, Wilcoxon significance tests, similarity analysis,
and LIME/SHAP explanations.

## Files
- `FA-26RCS-001_Maria_Riaz_A3_code.ipynb` – complete notebook with all experiments
- `dataset.csv` – Roman Urdu Cyber Abuse Dataset (columns: id, comment, label)

## Dataset
Roman Urdu Cyber Abuse Dataset (Kaggle, H. Hassan):
https://www.kaggle.com/datasets/hassan7838/roman-urdu-cyber-abuse-dataset
5,004 comments originally; 4,509 after normalization and duplicate removal.
Labels: H (Hate/Abusive), O (Ordinary).

## Requirements
Python 3.9+ and the following libraries:
pip install pandas numpy scikit-learn matplotlib scipy lime shap

## How to run
**Option A – Google Colab (recommended)**
1. Open https://colab.research.google.com and choose File > Upload notebook.
2. Upload the `.ipynb` file from this repository.
3. Upload `dataset.csv` using the Files panel on the left.
4. Run all cells in order: Runtime > Run all.

**Option B – Locally**
1. Download this repository and install the requirements above.
2. Put `dataset.csv` in the same folder as the notebook.
3. Run: `jupyter notebook` and open the notebook, then Run All.

## Experiments (in order of the notebook)
1. Data cleaning, normalization and duplicate removal
2. 80:20 stratified train/holdout split
3. TF-IDF feature extraction (max 5,000 features, n-grams (1,2))
4. Random and group-based 5-fold cross-validation
5. Hyperparameter tuning
6. Feature ablation and spelling-variation experiments
7. Final holdout evaluation and Wilcoxon significance tests
8. Similarity analysis
9. LIME and SHAP explanations

## Results (summary)
- Naive Bayes: Macro F1 ≈ 0.9989 (random CV)
- Naive Bayes and Linear SVM: Macro F1 ≈ 0.9986 (group CV)
- Majority-class baseline: Macro F1 ≈ 0.3379
- Holdout: accuracy and Macro F1 = 1.00, but similarity analysis found highly
  similar comments across train and holdout, so results should be interpreted
  cautiously.

## Notes
LIME and SHAP explain the trained model's behaviour; they do not define the
true meaning of Roman Urdu words.
