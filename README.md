# Roman Urdu Cyber-Abuse Detection Using Machine Learning and Explainable AI


**Author:** Maria Riaz  
**Reg. No.:** FA-26 RCS-001  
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
- `archive.zip` – Roman Urdu Cyber Abuse Dataset (Kaggle zip file containing the CSV)

## Dataset
Roman Urdu Cyber Abuse Dataset (Kaggle, H. Hassan):
https://www.kaggle.com/datasets/hassan7838/roman-urdu-cyber-abuse-dataset

5,004 comments originally; 4,509 after normalization and duplicate removal.
Labels: H (Hate/Abusive), O (Ordinary).

## Requirements
This notebook is designed to run in **Google Colab** (Python 3). It uses:

```
pandas numpy scikit-learn matplotlib scipy lime shap
```

Most are pre-installed in Colab. The notebook installs LIME and SHAP if needed.

## How to run (Google Colab)
1. Download `archive.zip` from this repository (click the file, then the download icon).
2. Click the **Open in Colab** button at the top of this page, or open
   https://colab.research.google.com and choose File > Upload notebook.
3. Run the first cell, click **Choose files**, and select `archive.zip` when asked.
4. Run all remaining cells in order: Runtime > Run all.
5. Results, tables and figures appear in the notebook outputs.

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
