# Ensemble Learning: Voting Classifier Experiments

## Project Overview
This project explores the practical application of **Voting Classifiers** (Ensemble Learning) using Scikit-Learn. The goal was to test whether combining multiple machine learning models (Logistic Regression, Random Forest, KNN) yields better performance than individual models across different datasets.

I implemented this on two datasets:
1.  **Pima Indians Diabetes Dataset** (Binary Classification)
2.  **Breast Cancer Wisconsin Dataset** (Binary Classification)

## Key Concepts & Learnings

### 1. Hard vs. Soft Voting
Through experimentation, I implemented both voting strategies:
* **Hard Voting:** The ensemble predicts the class that gets the most votes from the individual classifiers (Majority Rule).
* **Soft Voting:** The ensemble averages the probability estimates of all classifiers and predicts the class with the highest average probability. *Note: This often works better but requires models that predict probabilities well.*

### 2. The "Weakest Link" Phenomenon
A key takeaway from this project is that **Ensembles are not magic.** * In the Breast Cancer dataset, my Logistic Regression model achieved ~97.4% accuracy on its own.
* Combining it with weaker models (like KNN at ~94%) did not improve accuracy; it simply matched the best model.
* **Conclusion:** If a single model is already highly performant, an ensemble might add complexity without adding value.

### 3. The Importance of Feature Scaling
I encountered `ConvergenceWarnings` during the development of the Logistic Regression model. This highlighted a critical data preprocessing step:
* Models like Logistic Regression and KNN are sensitive to the scale of data.
* I fixed this by implementing a `StandardScaler` within a `Pipeline` to ensure all models converged correctly and calculated distances accurately.

## Tech Stack
* **Python**
* **Scikit-Learn** (VotingClassifier, Pipeline, StandardScaler)
* **Pandas & NumPy** (Data Manipulation)

##  Results Summary

| Dataset | Best Single Model | Voting Classifier (Soft) | Observation |
| :--- | :--- | :--- | :--- |
| **Diabetes** | ~77% (Logistic Regression) | ~76% | Ensemble slightly underperformed due to noise from weaker models. |
| **Breast Cancer** | ~97.4% (Logistic Regression) | ~97.4% | Ensemble matched the best model but provided no lift. |

##  How to Run
1. Clone the repository.
2. Ensure you have the datasets (`diabetes.csv`, `breast-cancer.csv`) in the root directory.
3. Run the Jupyter Notebook to see the training and evaluation steps.
