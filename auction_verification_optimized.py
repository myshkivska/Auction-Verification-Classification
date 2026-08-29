import warnings
warnings.filterwarnings("ignore")

import sys
import subprocess
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (
    BaggingClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
    RandomForestClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)


# ============================================================
# 1. НАЛАШТУВАННЯ
# ============================================================

RANDOM_STATE = 42
VALID_SIZE = 0.20
TEST_SIZE = 0.20

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)


# ============================================================
# 2. ПЕРЕВІРКА ТА ВСТАНОВЛЕННЯ UCIMLREPO
# ============================================================

def ensure_package(package_name):
    """
    Перевіряє наявність пакета.
    Якщо пакет відсутній, намагається встановити його через pip.
    """

    if importlib.util.find_spec(package_name) is None:
        print(f"Пакет '{package_name}' не знайдено.")
        print("Виконується автоматичне встановлення...")

        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                package_name
            ]
        )


ensure_package("ucimlrepo")

from ucimlrepo import fetch_ucirepo


# ============================================================
# 3. ЗАВАНТАЖЕННЯ ДАТАСЕТУ
# ============================================================

print("Оптимізований режим: зменшені сітки параметрів і без паралельних процесів.")

print("=" * 90)
print("ЗАВАНТАЖЕННЯ AUCTION VERIFICATION")
print("=" * 90)

auction_verification = fetch_ucirepo(id=713)

X_original = auction_verification.data.features.copy()
y_original = auction_verification.data.targets.copy()

print("\nОзнаки:")
print(X_original.head())

print("\nТаргети:")
print(y_original.head())

print("\nРозмір таблиці ознак:", X_original.shape)
print("Розмір таблиці таргетів:", y_original.shape)

print("\nМетадані датасету:")
print(auction_verification.metadata)

print("\nІнформація про змінні:")
print(auction_verification.variables)


# ============================================================
# 4. ВИБІР ЦІЛЬОВОЇ ЗМІННОЇ
# ============================================================

print("\n" + "=" * 90)
print("ВИБІР ТАРГЕТУ")
print("=" * 90)

print("Доступні таргети:", list(y_original.columns))

target_candidates = [
    "verification.result",
    "verification_result",
    "result"
]

target_column = None

for candidate in target_candidates:
    if candidate in y_original.columns:
        target_column = candidate
        break

if target_column is None:
    # Якщо назва змінилася, шукаємо категоріальний або бінарний таргет.
    for column in y_original.columns:
        unique_count = y_original[column].nunique(dropna=True)

        if unique_count <= 10:
            target_column = column
            break

if target_column is None:
    raise ValueError(
        "Не вдалося автоматично визначити таргет класифікації."
    )

y = y_original[target_column].copy()

print("Обраний таргет:", target_column)
print("\nУнікальні значення таргету:")
print(y.value_counts(dropna=False))


# ============================================================
# 5. ПЕРВИННИЙ АНАЛІЗ ДАНИХ
# ============================================================

print("\n" + "=" * 90)
print("ПЕРВИННИЙ АНАЛІЗ")
print("=" * 90)

print("\nПерші 5 рядків:")
print(X_original.head())

print("\nРозмір датасету:")
print(X_original.shape)

print("\nТипи даних:")
print(X_original.dtypes)

print("\nКількість пропусків в ознаках:")
print(X_original.isna().sum())

print("\nКількість пропусків у таргеті:")
print(y.isna().sum())

print("\nКількість повних дублікатів:")
combined_for_duplicates = X_original.copy()
combined_for_duplicates["Target"] = y
print(combined_for_duplicates.duplicated().sum())

categorical_columns = list(
    X_original.select_dtypes(
        include=["object", "category", "bool"]
    ).columns
)

numeric_columns = list(
    X_original.select_dtypes(
        include=[np.number]
    ).columns
)

print("\nКатегоріальні ознаки:")
print(categorical_columns)

print("\nЧислові ознаки:")
print(numeric_columns)

if not categorical_columns:
    print(
        "\nУ датасеті немає категоріальних вхідних ознак. "
        "Усі 7 ознак є числовими."
    )

print("\nОпис числових ознак:")
print(X_original.describe().T)

print("\nРозподіл класів:")
print(y.value_counts())

print("\nЧастки класів:")
print(y.value_counts(normalize=True).round(4))


# ============================================================
# 6. ОЧИЩЕННЯ ДАНИХ
# ============================================================

data = X_original.copy()
data["Target"] = y

# Видаляємо рядки без таргету.
data = data.dropna(subset=["Target"]).reset_index(drop=True)

# Видаляємо повні дублікати.
data = data.drop_duplicates().reset_index(drop=True)

X = data.drop(columns=["Target"])
y = data["Target"]

print("\nРозмір після очищення:", X.shape)


# ============================================================
# 7. КОДУВАННЯ ТАРГЕТУ
# ============================================================

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y.astype(str))

print("\nВідповідність класів:")
class_mapping = dict(
    zip(
        label_encoder.classes_,
        label_encoder.transform(label_encoder.classes_)
    )
)
print(class_mapping)

if len(label_encoder.classes_) != 2:
    raise ValueError(
        "Цей код розрахований на бінарну класифікацію, "
        f"але знайдено {len(label_encoder.classes_)} класів."
    )


# ============================================================
# 8. ГРАФІЧНИЙ АНАЛІЗ
# ============================================================

# ------------------------------------------------------------
# 8.1 Розподіл класів
# ------------------------------------------------------------

class_counts = pd.Series(y_encoded).value_counts().sort_index()

plt.figure(figsize=(7, 5))
plt.bar(
    [str(label_encoder.classes_[0]), str(label_encoder.classes_[1])],
    [
        class_counts.get(0, 0),
        class_counts.get(1, 0)
    ]
)
plt.title("Розподіл цільових класів")
plt.xlabel("Клас")
plt.ylabel("Кількість об'єктів")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

print(
    "\nПояснення графіка класів:\n"
    "Графік показує кількість прикладів кожного класу. "
    "Він дає змогу оцінити, чи є дисбаланс цільової змінної."
)


# ------------------------------------------------------------
# 8.2 Гістограми числових ознак
# ------------------------------------------------------------

for column in X.columns:

    plt.figure(figsize=(8, 5))

    plt.hist(
        pd.to_numeric(
            X[column],
            errors="coerce"
        ).dropna(),
        bins=25,
        edgecolor="black"
    )

    plt.title(f"Розподіл ознаки {column}")
    plt.xlabel(column)
    plt.ylabel("Кількість об'єктів")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

print(
    "\nПояснення гістограм:\n"
    "Гістограми показують форму розподілу ознак, можливу "
    "асиметрію, рідкісні значення та потенційні викиди."
)


# ------------------------------------------------------------
# 8.3 Boxplot ознак
# ------------------------------------------------------------

plt.figure(figsize=(13, 6))
X.apply(pd.to_numeric, errors="coerce").boxplot()
plt.title("Boxplot початкових числових ознак")
plt.xlabel("Ознаки")
plt.ylabel("Значення")
plt.xticks(rotation=30)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

print(
    "\nПояснення boxplot:\n"
    "Boxplot показує медіану, міжквартильний діапазон та потенційні "
    "викиди. Через різні масштаби ознак перед моделюванням "
    "застосовується StandardScaler."
)


# ------------------------------------------------------------
# 8.4 Кореляційна матриця
# ------------------------------------------------------------

correlation_data = X.apply(
    pd.to_numeric,
    errors="coerce"
).copy()

correlation_data["Target"] = y_encoded

correlation_matrix = correlation_data.corr()

plt.figure(figsize=(10, 8))
plt.imshow(
    correlation_matrix,
    aspect="auto"
)
plt.colorbar(label="Коефіцієнт кореляції")
plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=45,
    ha="right"
)
plt.yticks(
    range(len(correlation_matrix.index)),
    correlation_matrix.index
)
plt.title("Кореляційна матриця")
plt.tight_layout()
plt.show()

print(
    "\nПояснення кореляційної матриці:\n"
    "Матриця показує силу лінійного зв'язку між числовими "
    "ознаками та таргетом. Ансамблеві моделі також можуть "
    "виявляти нелінійні взаємозв'язки."
)


# ============================================================
# 9. FEATURE ENGINEERING
# ============================================================

def add_new_features(dataframe):
    """
    Створює нові ознаки на основі змісту датасету.

    1. total_capacity — загальна місткість чотирьох учасників.
    2. capacity_spread — різниця між максимальною та мінімальною
       місткістю учасників.
    3. price_per_capacity — відношення ціни до загальної місткості.
    4. winner_specified — чи перевіряється конкретний переможець.
    """

    result = dataframe.copy()

    capacity_columns = [
        "process.b1.capacity",
        "process.b2.capacity",
        "process.b3.capacity",
        "process.b4.capacity"
    ]

    # Перевіряємо, чи присутні очікувані колонки.
    existing_capacity_columns = [
        column
        for column in capacity_columns
        if column in result.columns
    ]

    if len(existing_capacity_columns) == 4:

        result["total_capacity"] = result[
            existing_capacity_columns
        ].sum(axis=1)

        result["mean_capacity"] = result[
            existing_capacity_columns
        ].mean(axis=1)

        result["capacity_spread"] = (
            result[existing_capacity_columns].max(axis=1)
            - result[existing_capacity_columns].min(axis=1)
        )

        result["capacity_std"] = result[
            existing_capacity_columns
        ].std(axis=1)

        if "property.price" in result.columns:
            result["price_per_capacity"] = (
                result["property.price"]
                / (result["total_capacity"] + 1)
            )

    # У документації winner = 0 означає, що перевіряється лише ціна.
    if "property.winner" in result.columns:
        result["winner_specified"] = (
            result["property.winner"] != 0
        ).astype(int)

    if (
        "property.price" in result.columns
        and "property.product" in result.columns
    ):
        result["price_product_interaction"] = (
            result["property.price"]
            * result["property.product"]
        )

    return result


X_featured = add_new_features(X)

new_features = [
    column
    for column in X_featured.columns
    if column not in X.columns
]

print("\n" + "=" * 90)
print("НОВІ ОЗНАКИ")
print("=" * 90)

print(new_features)

if new_features:
    print("\nПерші рядки нових ознак:")
    print(X_featured[new_features].head())


# ============================================================
# 10. ВИЗНАЧЕННЯ ФІЧ ПІСЛЯ FEATURE ENGINEERING
# ============================================================

categorical_features = list(
    X_featured.select_dtypes(
        include=["object", "category", "bool"]
    ).columns
)

numeric_features = [
    column
    for column in X_featured.columns
    if column not in categorical_features
]

print("\nЧислові ознаки після feature engineering:")
print(numeric_features)

print("\nКатегоріальні ознаки після feature engineering:")
print(categorical_features)


# ============================================================
# 11. ПОДІЛ НА TRAIN, VALIDATION І TEST
# ============================================================

# Спочатку відділяємо тестову частину — 20%.
X_train_valid, X_test, y_train_valid, y_test = train_test_split(
    X_featured,
    y_encoded,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_encoded
)

# Від решти даних відділяємо validation так,
# щоб вона становила приблизно 20% від усього датасету.
validation_fraction_of_remaining = (
    VALID_SIZE / (1 - TEST_SIZE)
)

X_train, X_valid, y_train, y_valid = train_test_split(
    X_train_valid,
    y_train_valid,
    test_size=validation_fraction_of_remaining,
    random_state=RANDOM_STATE,
    stratify=y_train_valid
)

print("\n" + "=" * 90)
print("РОЗМІРИ ВИБІРОК")
print("=" * 90)

print("Train:", X_train.shape, y_train.shape)
print("Validation:", X_valid.shape, y_valid.shape)
print("Test:", X_test.shape, y_test.shape)

print("\nЧастки класів у train:")
print(pd.Series(y_train).value_counts(normalize=True).round(4))

print("\nЧастки класів у validation:")
print(pd.Series(y_valid).value_counts(normalize=True).round(4))

print("\nЧастки класів у test:")
print(pd.Series(y_test).value_counts(normalize=True).round(4))


# ============================================================
# 12. МАСШТАБУВАННЯ ТА ОБРОБКА ПРОПУСКІВ
# ============================================================

# Всі ознаки цього датасету числові.
# Імпутація включена для надійності, навіть якщо пропусків немає.
preprocessor = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


# ============================================================
# 13. ДОПОМІЖНІ ФУНКЦІЇ
# ============================================================

def calculate_metrics(
    model_name,
    model,
    X_data,
    y_data,
    split_name
):
    """
    Обчислює метрики класифікації.
    """

    predictions = model.predict(X_data)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_data)[:, 1]
    elif hasattr(model, "decision_function"):
        probabilities = model.decision_function(X_data)
    else:
        probabilities = None

    metrics = {
        "Модель": model_name,
        "Вибірка": split_name,
        "Accuracy": accuracy_score(
            y_data,
            predictions
        ),
        "Precision": precision_score(
            y_data,
            predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_data,
            predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_data,
            predictions,
            zero_division=0
        ),
        "ROC_AUC": (
            roc_auc_score(
                y_data,
                probabilities
            )
            if probabilities is not None
            else np.nan
        )
    }

    return metrics, predictions, probabilities


def print_model_report(
    model_name,
    y_true,
    predictions
):
    """
    Виводить classification report.
    """

    print("\n" + "-" * 90)
    print(f"CLASSIFICATION REPORT: {model_name}")
    print("-" * 90)

    print(
        classification_report(
            y_true,
            predictions,
            target_names=[
                str(label_encoder.classes_[0]),
                str(label_encoder.classes_[1])
            ],
            zero_division=0
        )
    )


# ============================================================
# 14. БАЗОВІ МОДЕЛІ З ДЕФОЛТНИМИ ГІПЕРПАРАМЕТРАМИ
# ============================================================

print("\n" + "=" * 90)
print("БАЗОВІ МОДЕЛІ")
print("=" * 90)

# ------------------------------------------------------------
# 14.1 Bagging
# ------------------------------------------------------------

default_bagging = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            BaggingClassifier(
                random_state=RANDOM_STATE
            )
        )
    ]
)


# ------------------------------------------------------------
# 14.2 Boosting
# ------------------------------------------------------------

default_boosting = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            GradientBoostingClassifier(
                random_state=RANDOM_STATE
            )
        )
    ]
)


# ------------------------------------------------------------
# 14.3 Stacking
# ------------------------------------------------------------

default_stacking_estimators = [
    (
        "logistic",
        LogisticRegression(
            max_iter=3000,
            random_state=RANDOM_STATE
        )
    ),
    (
        "tree",
        DecisionTreeClassifier(
            random_state=RANDOM_STATE
        )
    ),
    (
        "knn",
        KNeighborsClassifier()
    )
]

default_stacking = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            StackingClassifier(
                estimators=default_stacking_estimators,
                final_estimator=LogisticRegression(
                    max_iter=3000,
                    random_state=RANDOM_STATE
                ),
                cv=3,
                n_jobs=1
            )
        )
    ]
)

default_models = {
    "Bagging default": default_bagging,
    "Boosting default": default_boosting,
    "Stacking default": default_stacking
}

default_results = []

for model_name, model in default_models.items():

    print(f"\nНавчання: {model_name}")

    model.fit(
        X_train,
        y_train
    )

    validation_metrics, _, _ = calculate_metrics(
        model_name,
        model,
        X_valid,
        y_valid,
        "Validation"
    )

    default_results.append(validation_metrics)

default_results_df = pd.DataFrame(
    default_results
).sort_values(
    by="F1",
    ascending=False
).reset_index(drop=True)

print("\nРезультати базових моделей на validation:")
print(default_results_df.round(4))


# ============================================================
# 15. ПІДБІР ГІПЕРПАРАМЕТРІВ BAGGING
# ============================================================

print("\n" + "=" * 90)
print("ПІДБІР ГІПЕРПАРАМЕТРІВ BAGGING")
print("=" * 90)

bagging_pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            BaggingClassifier(
                random_state=RANDOM_STATE
            )
        )
    ]
)

bagging_param_grid = {
    "model__n_estimators": [30, 60, 100],
    "model__max_samples": [0.8, 1.0],
    "model__max_features": [0.8, 1.0],
    "model__bootstrap": [True]
}

cv_strategy = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE
)

bagging_grid = GridSearchCV(
    estimator=bagging_pipeline,
    param_grid=bagging_param_grid,
    scoring="f1",
    cv=cv_strategy,
    n_jobs=1,
    verbose=0
)

bagging_grid.fit(
    X_train,
    y_train
)

best_bagging = bagging_grid.best_estimator_

print("Найкращі параметри Bagging:")
print(bagging_grid.best_params_)

print(
    "Найкращий F1 на крос-валідації:",
    round(bagging_grid.best_score_, 4)
)


# ============================================================
# 16. ПІДБІР ГІПЕРПАРАМЕТРІВ BOOSTING
# ============================================================

print("\n" + "=" * 90)
print("ПІДБІР ГІПЕРПАРАМЕТРІВ BOOSTING")
print("=" * 90)

boosting_pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            GradientBoostingClassifier(
                random_state=RANDOM_STATE
            )
        )
    ]
)

boosting_param_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__learning_rate": [0.05, 0.1],
    "model__max_depth": [1, 2, 3],
    "model__min_samples_split": [2, 5],
    "model__subsample": [0.8, 1.0]
}

boosting_grid = GridSearchCV(
    estimator=boosting_pipeline,
    param_grid=boosting_param_grid,
    scoring="f1",
    cv=cv_strategy,
    n_jobs=1,
    verbose=0
)

boosting_grid.fit(
    X_train,
    y_train
)

best_boosting = boosting_grid.best_estimator_

print("Найкращі параметри Boosting:")
print(boosting_grid.best_params_)

print(
    "Найкращий F1 на крос-валідації:",
    round(boosting_grid.best_score_, 4)
)


# ============================================================
# 17. ПІДБІР ГІПЕРПАРАМЕТРІВ STACKING
# ============================================================

print("\n" + "=" * 90)
print("ПІДБІР ГІПЕРПАРАМЕТРІВ STACKING")
print("=" * 90)

stacking_estimators = [
    (
        "logistic",
        LogisticRegression(
            max_iter=3000,
            random_state=RANDOM_STATE
        )
    ),
    (
        "tree",
        DecisionTreeClassifier(
            random_state=RANDOM_STATE
        )
    ),
    (
        "knn",
        KNeighborsClassifier()
    )
]

stacking_pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            StackingClassifier(
                estimators=stacking_estimators,
                final_estimator=LogisticRegression(
                    max_iter=3000,
                    random_state=RANDOM_STATE
                ),
                cv=3,
                n_jobs=1
            )
        )
    ]
)

# Для stacking робимо компактну сітку, тому що кожна комбінація
# навчає одразу кілька базових моделей.
stacking_param_grid = {
    "model__tree__max_depth": [3, 5],
    "model__tree__min_samples_leaf": [1, 3],
    "model__knn__n_neighbors": [5, 9],
    "model__knn__weights": ["uniform"],
    "model__logistic__C": [1.0],
    "model__final_estimator__C": [1.0],
    "model__passthrough": [False]
}

stacking_grid = GridSearchCV(
    estimator=stacking_pipeline,
    param_grid=stacking_param_grid,
    scoring="f1",
    cv=cv_strategy,
    n_jobs=1,
    verbose=0
)

stacking_grid.fit(
    X_train,
    y_train
)

best_stacking = stacking_grid.best_estimator_

print("Найкращі параметри Stacking:")
print(stacking_grid.best_params_)

print(
    "Найкращий F1 на крос-валідації:",
    round(stacking_grid.best_score_, 4)
)


# ============================================================
# 18. ОЦІНКА НАЛАШТОВАНИХ МОДЕЛЕЙ НА VALIDATION
# ============================================================

tuned_models = {
    "Bagging tuned": best_bagging,
    "Boosting tuned": best_boosting,
    "Stacking tuned": best_stacking
}

validation_results = []
validation_predictions = {}
validation_probabilities = {}

for model_name, model in tuned_models.items():

    metrics, predictions, probabilities = calculate_metrics(
        model_name,
        model,
        X_valid,
        y_valid,
        "Validation"
    )

    validation_results.append(metrics)
    validation_predictions[model_name] = predictions
    validation_probabilities[model_name] = probabilities

validation_results_df = pd.DataFrame(
    validation_results
).sort_values(
    by="F1",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 90)
print("НАЛАШТОВАНІ МОДЕЛІ НА VALIDATION")
print("=" * 90)
print(validation_results_df.round(4))


# ============================================================
# 19. ПОРІВНЯННЯ DEFAULT І TUNED
# ============================================================

all_validation_results_df = pd.concat(
    [
        default_results_df,
        validation_results_df
    ],
    ignore_index=True
).sort_values(
    by="F1",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 90)
print("ПОРІВНЯННЯ ВСІХ МОДЕЛЕЙ НА VALIDATION")
print("=" * 90)
print(all_validation_results_df.round(4))

all_validation_results_df.set_index(
    "Модель"
)[
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC"
    ]
].plot(
    kind="bar",
    figsize=(14, 7)
)

plt.title("Порівняння базових і налаштованих моделей")
plt.xlabel("Модель")
plt.ylabel("Значення метрики")
plt.ylim(0, 1.05)
plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

print(
    "\nПояснення графіка:\n"
    "На графіку порівнюються базові моделі з дефолтними "
    "гіперпараметрами та моделі після GridSearchCV. "
    "Основною метрикою вибору є F1-score."
)


# ============================================================
# 20. ВИБІР МОДЕЛІ ЗА VALIDATION
# ============================================================

best_validation_model_name = validation_results_df.loc[
    0,
    "Модель"
]

best_validation_model = tuned_models[
    best_validation_model_name
]

print("\nНайкраща налаштована модель на validation:")
print(best_validation_model_name)


# ============================================================
# 21. ФІНАЛЬНЕ НАВЧАННЯ НА TRAIN + VALIDATION
# ============================================================

X_final_train = pd.concat(
    [
        X_train,
        X_valid
    ],
    axis=0
).reset_index(drop=True)

y_final_train = np.concatenate(
    [
        y_train,
        y_valid
    ]
)

final_models = {}

for model_name, model in tuned_models.items():

    final_model = clone(model)

    final_model.fit(
        X_final_train,
        y_final_train
    )

    final_models[model_name] = final_model


# ============================================================
# 22. ФІНАЛЬНА ОЦІНКА НА TEST
# ============================================================

test_results = []
test_predictions = {}
test_probabilities = {}

for model_name, model in final_models.items():

    metrics, predictions, probabilities = calculate_metrics(
        model_name,
        model,
        X_test,
        y_test,
        "Test"
    )

    test_results.append(metrics)
    test_predictions[model_name] = predictions
    test_probabilities[model_name] = probabilities

test_results_df = pd.DataFrame(
    test_results
).sort_values(
    by="F1",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 90)
print("ФІНАЛЬНІ РЕЗУЛЬТАТИ НА TEST")
print("=" * 90)
print(test_results_df.round(4))

best_test_model_name = test_results_df.loc[
    0,
    "Модель"
]

print("\nНайкраща модель на test:")
print(best_test_model_name)


# ============================================================
# 23. ГРАФІК ФІНАЛЬНИХ МЕТРИК
# ============================================================

test_results_df.set_index(
    "Модель"
)[
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC"
    ]
].plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("Фінальне порівняння ансамблевих класифікаторів")
plt.xlabel("Модель")
plt.ylabel("Значення метрики")
plt.ylim(0, 1.05)
plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# 24. CLASSIFICATION REPORT
# ============================================================

for model_name in final_models:

    print_model_report(
        model_name,
        y_test,
        test_predictions[model_name]
    )


# ============================================================
# 25. МАТРИЦІ ПОМИЛОК
# ============================================================

for model_name in final_models:

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        test_predictions[model_name],
        display_labels=[
            str(label_encoder.classes_[0]),
            str(label_encoder.classes_[1])
        ],
        values_format="d"
    )

    plt.title(
        f"Матриця помилок: {model_name}"
    )
    plt.tight_layout()
    plt.show()

print(
    "\nПояснення матриці помилок:\n"
    "Значення на головній діагоналі є правильними прогнозами. "
    "Інші клітинки показують помилки між двома класами."
)


# ============================================================
# 26. ROC-КРИВІ
# ============================================================

plt.figure(figsize=(9, 7))
axis = plt.gca()

for model_name, model in final_models.items():

    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test,
        name=model_name,
        ax=axis
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Випадковий класифікатор"
)

plt.title("ROC-криві ансамблевих моделей")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print(
    "\nПояснення ROC-кривих:\n"
    "Краща модель має криву ближче до лівого верхнього кута "
    "та більше значення ROC-AUC."
)


# ============================================================
# 27. PRECISION-RECALL КРИВІ
# ============================================================

plt.figure(figsize=(9, 7))
axis = plt.gca()

for model_name, model in final_models.items():

    PrecisionRecallDisplay.from_estimator(
        model,
        X_test,
        y_test,
        name=model_name,
        ax=axis
    )

plt.title("Precision-Recall криві")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print(
    "\nПояснення Precision-Recall кривих:\n"
    "Криві показують баланс між точністю позитивних прогнозів "
    "та повнотою знаходження позитивного класу."
)


# ============================================================
# 28. FEATURE IMPORTANCE ДЛЯ BOOSTING
# ============================================================

boosting_final_model = final_models[
    "Boosting tuned"
]

boosting_classifier = boosting_final_model.named_steps[
    "model"
]

if hasattr(
    boosting_classifier,
    "feature_importances_"
):

    feature_importance_df = pd.DataFrame(
        {
            "Ознака": X_featured.columns,
            "Важливість": (
                boosting_classifier.feature_importances_
            )
        }
    ).sort_values(
        by="Важливість",
        ascending=False
    )

    print("\nВажливість ознак Gradient Boosting:")
    print(feature_importance_df)

    plt.figure(figsize=(10, 7))

    plt.barh(
        feature_importance_df["Ознака"][::-1],
        feature_importance_df["Важливість"][::-1]
    )

    plt.title("Важливість ознак у Gradient Boosting")
    plt.xlabel("Важливість")
    plt.ylabel("Ознака")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================
# 29. ЗБЕРЕЖЕННЯ РЕЗУЛЬТАТІВ
# ============================================================

SCRIPT_FOLDER = Path(__file__).resolve().parent

default_results_file = (
    SCRIPT_FOLDER
    / "auction_default_validation_results.csv"
)

validation_results_file = (
    SCRIPT_FOLDER
    / "auction_tuned_validation_results.csv"
)

test_results_file = (
    SCRIPT_FOLDER
    / "auction_final_test_results.csv"
)

default_results_df.to_csv(
    default_results_file,
    index=False,
    encoding="utf-8-sig"
)

validation_results_df.to_csv(
    validation_results_file,
    index=False,
    encoding="utf-8-sig"
)

test_results_df.to_csv(
    test_results_file,
    index=False,
    encoding="utf-8-sig"
)

print("\nРезультати збережено:")
print(default_results_file)
print(validation_results_file)
print(test_results_file)


# ============================================================
# 30. ПІДСУМКОВИЙ ВИСНОВОК
# ============================================================

best_validation_row = validation_results_df.iloc[0]
best_test_row = test_results_df.iloc[0]

print("\n" + "=" * 90)
print("ПІДСУМКОВИЙ ВИСНОВОК")
print("=" * 90)

print(
    f"\nНайкраща модель на validation: "
    f"{best_validation_row['Модель']}."
)

print(
    f"Validation F1 = "
    f"{best_validation_row['F1']:.4f}, "
    f"ROC-AUC = "
    f"{best_validation_row['ROC_AUC']:.4f}."
)

print(
    f"\nНайкраща модель на test: "
    f"{best_test_row['Модель']}."
)

print(
    f"Test Accuracy = "
    f"{best_test_row['Accuracy']:.4f}"
)

print(
    f"Test Precision = "
    f"{best_test_row['Precision']:.4f}"
)

print(
    f"Test Recall = "
    f"{best_test_row['Recall']:.4f}"
)

print(
    f"Test F1 = "
    f"{best_test_row['F1']:.4f}"
)

print(
    f"Test ROC-AUC = "
    f"{best_test_row['ROC_AUC']:.4f}"
)

print(
    "\nУ роботі виконано первинний аналіз даних, перевірку "
    "пропусків і типів ознак, feature engineering, масштабування, "
    "стратифікований поділ на train, validation і test."
)

print(
    "\nБуло побудовано три ансамблеві класифікатори: "
    "BaggingClassifier, GradientBoostingClassifier та "
    "StackingClassifier."
)

print(
    "\nСпочатку моделі навчалися з дефолтними гіперпараметрами. "
    "Після цього параметри кожної моделі було підібрано через "
    "GridSearchCV тільки на тренувальній вибірці."
)

print(
    "\nValidation використовувалася для порівняння налаштованих "
    "моделей, а test — лише для фінальної незалежної оцінки."
)
