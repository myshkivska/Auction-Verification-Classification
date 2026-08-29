# Auction Verification Classification

Machine learning project for training and comparing ensemble classifiers on the **Auction Verification Dataset**.

## Dataset

The project uses the **Auction Verification Dataset** from the UCI Machine Learning Repository.

Dataset: https://archive.ics.uci.edu/dataset/713/auction+verification

The dataset contains **7 numerical input features** describing auction properties and participant capacities.

The task is treated as a **binary classification problem**, where the target represents the auction verification result.

## Data Preparation

The following preprocessing steps are performed:

* Dataset loading using `ucimlrepo`
* Initial data exploration
* Missing value analysis
* Duplicate detection and removal
* Binary target encoding using `LabelEncoder`
* Median imputation
* Feature scaling using `StandardScaler`
* Stratified Train / Validation / Test split

The data is divided into:

* 60% Training
* 20% Validation
* 20% Test

## Exploratory Data Analysis

The project includes graphical analysis of the dataset:

* Target class distribution
* Histograms of numerical features
* Boxplots for outlier analysis
* Correlation matrix

## Feature Engineering

Several additional features are generated from the original attributes:

* `total_capacity`
* `mean_capacity`
* `capacity_spread`
* `capacity_std`
* `price_per_capacity`
* `winner_specified`
* `price_product_interaction`

These features describe relationships between participant capacities, auction price, product and winner information.

## Classification Models

Three ensemble classification approaches are trained and compared.

### BaggingClassifier

Bagging trains multiple models on different samples of the training data and combines their predictions.

### GradientBoostingClassifier

Gradient Boosting sequentially builds models where each new estimator attempts to correct errors made by previous estimators.

### StackingClassifier

The Stacking model combines three different base classifiers:

* Logistic Regression
* Decision Tree Classifier
* K-Nearest Neighbors Classifier

`LogisticRegression` is used as the final estimator.

## Hyperparameter Optimization

Each ensemble model is first trained using default parameters.

After that, hyperparameters are optimized using `GridSearchCV` with **3-fold Stratified Cross-Validation**.

The primary optimization metric is:

`F1-score`

Compact parameter grids are used to reduce training time while still comparing multiple configurations.

## Model Evaluation

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Classification Report
* Confusion Matrix
* ROC Curve
* Precision-Recall Curve

Default and tuned models are compared on the validation set.

After model selection, the tuned models are retrained using the combined **Train + Validation** data and evaluated on the independent **Test set**.

## Feature Importance

Feature importance is analyzed for the tuned `GradientBoostingClassifier` to determine which attributes contribute most to the classification result.

## Technologies

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* ucimlrepo
