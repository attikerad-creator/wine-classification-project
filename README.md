# Wine Classification

A simple machine learning classification project using the Wine dataset from scikit-learn.

## Project goal

The goal of this project was to compare a few classification models on a multiclass dataset and evaluate their performance using both a single train/test split and 5-fold cross-validation.

## Dataset

The project uses the **Wine dataset** available in `sklearn.datasets.load_wine()`.

- 178 samples
- 13 numerical features
- 3 target classes

## Models used

The following models were tested:

- Logistic Regression
- Random Forest Classifier
- Support Vector Classifier (SVC)

## Workflow

1. Load the dataset
2. Split the data into training and test sets
3. Scale data for models that require standardization
4. Train the models
5. Evaluate them using:
   - accuracy
   - confusion matrix
   - classification report
6. Compare models using 5-fold cross-validation

## Results

### Single train/test split

- **SVC**: accuracy = 0.9722
- **Logistic Regression**: accuracy = 0.9722
- **Random Forest**: accuracy = 1.0000

### 5-fold cross-validation

- **SVC**
  - mean accuracy = 0.9833
  - std = 0.0222

- **Logistic Regression**
  - mean accuracy = 0.9832
  - std = 0.0137

- **Random Forest**
  - mean accuracy = 0.9721
  - std = 0.0176

## Conclusion

On the single test split, Random Forest achieved the highest accuracy.
However, 5-fold cross-validation showed that SVC and Logistic Regression performed slightly better on average.

This suggests that Random Forest benefited from a favorable single split, while SVC and Logistic Regression generalized more consistently across different folds.

## Tools and libraries

- Python
- scikit-learn
- NumPy

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
