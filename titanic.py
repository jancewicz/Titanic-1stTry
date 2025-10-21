from pathlib import Path
from matplotlib import pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.calibration import cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder


TRAIN_SET_CSV = "dataset/train.csv"
TEST_SET_CSV = "dataset/test.csv"

SUBMISSIONS_FILE_PATH = "dataset/submissions.csv"


def load_titanic_train_set() -> pd.DataFrame:
    return pd.read_csv(TRAIN_SET_CSV)


def load_titanic_test_set() -> pd.DataFrame:
    return pd.read_csv(Path(TEST_SET_CSV))


# Step 1: load data frame
titanic_train = load_titanic_train_set()
titanic_test = load_titanic_test_set()

# # Check if values are missing from dataset
missing_vals = titanic_train.isnull().sum()


def compute_mean_age_by_pclss_and_gender(df: pd.DataFrame):
    return df.groupby(["Pclass", "Sex"])["Age"].median()


def impute_missing_age(df: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    df["AgeMeanByPclass&Gender"] = df.apply(
        lambda row: medians.loc[row["Pclass"], row["Sex"]], axis=1
    )
    # Impute missing values from "Age" column
    df.loc[df["Age"].isnull(), "Age"] = df["AgeMeanByPclass&Gender"]

    return df


age_medians = compute_mean_age_by_pclss_and_gender(titanic_train)

titanic_train = impute_missing_age(titanic_train, age_medians)
titanic_test = impute_missing_age(titanic_test, age_medians)


# Impute all missing values from "Embarked" column
titanic_train.loc[titanic_train["Embarked"].isnull(), "Embarked"] = "S"
titanic_test.loc[titanic_test["Embarked"].isnull(), "Embarked"] = "S"

# Step 2: Exploratory Data Analysis (EDA)
pclass_survived_mean = titanic_train.groupby("Pclass")["Survived"].mean()
# Pclass
# 1    0.629630 # Highest survival rate among passanger in 1st class
# 2    0.472826
# 3    0.242363 # Lowest survival rate in 3rd class


def create_age_bins(df: pd.DataFrame) -> pd.Series:
    age_bins = [0, 12, 18, 35, 50, 80]
    age_labels = ["Child", "Teen", "Young Adult", "Adult", "Senior"]

    return pd.cut(df["Age"], bins=age_bins, labels=age_labels)


titanic_train["AgeGroup"] = create_age_bins(titanic_train)
titanic_test["AgeGroup"] = create_age_bins(titanic_test)

age_survival_mean = titanic_train.groupby("AgeGroup", observed=True)["Survived"].mean()
# AgeGroup
# Child          0.579710
# Teen           0.428571
# Young Adult    0.357977
# Adult          0.379310
# Senior         0.343750

gender_survival_mean = titanic_train.groupby("Sex")["Survived"].mean()
# gender survival rate:  Sex
# female    0.742038
# male      0.188908


# Create FamilyMembersOnBoard column
def add_family_members_col(df: pd.DataFrame):
    return df["SibSp"] + df["Parch"]


titanic_train["FamilyMembers"] = add_family_members_col(titanic_train)
titanic_test["FamilyMembers"] = add_family_members_col(titanic_test)


ohe_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def one_hot_enc_cat_features(
    df: pd.DataFrame, cat_features: list[str], fit: bool
) -> pd.DataFrame:
    titanic_ohe_cat = df[cat_features]

    if fit:
        titanic_1hot = ohe_encoder.fit_transform(titanic_ohe_cat)
    else:
        titanic_1hot = ohe_encoder.transform(titanic_ohe_cat)

    ohe_df = pd.DataFrame(
        titanic_1hot,
        columns=ohe_encoder.get_feature_names_out(titanic_ohe_cat.columns),
    )
    return pd.concat([df.drop(columns=titanic_ohe_cat.columns), ohe_df], axis=1)


cat_features = ["Sex", "Embarked", "AgeGroup"]

titanic_train = one_hot_enc_cat_features(titanic_train, cat_features, fit=True)
titanic_test = one_hot_enc_cat_features(titanic_test, cat_features, fit=False)

# Prepare data to fit it to model
cols_to_drop = [
    # Labels
    "Survived",
    # Data
    "Name",
    "Ticket",
    "Cabin",
]
X_train = titanic_train.drop(columns=cols_to_drop)
X_test = titanic_test.drop(columns=["Name", "Ticket", "Cabin"])

y_train = titanic_train["Survived"]

y_train_survived = y_train == 1

rnd_forest_clf = RandomForestClassifier(random_state=42)
param_grid = {
    "n_estimators": [200, 500],
    "max_features": ["auto", "sqrt", "log2"],
    "max_depth": [4, 5, 6, 7, 8],
    "criterion": ["gini", "entropy"],
}

cv_rdn_forest_clf = GridSearchCV(
    estimator=rnd_forest_clf, param_grid=param_grid, cv=3, scoring="accuracy", verbose=1
)

cv_rdn_forest_clf.fit(X_train, y_train)
best_params = cv_rdn_forest_clf.best_params_
# {
# 'criterion': 'gini',
# 'max_depth': 8,
# 'max_features': 'sqrt',
# 'n_estimators': 500
# }

best_rnd_forest_clf = RandomForestClassifier(**best_params)

# Validate model with cross validation
rnd_forest_clf_cross_val_score = cross_val_score(
    best_rnd_forest_clf, X_train, y_train, cv=3, scoring="accuracy"
)
print(rnd_forest_clf_cross_val_score)
# [0.7979798  0.84511785 0.81818182

# Add confusion matrix to validation process
y_train_pred = cross_val_predict(rnd_forest_clf, X_train, y_train_survived, cv=3)
cm = confusion_matrix(y_train_survived, y_train_pred)
# [
#   [466  83]
#   [ 97 245]
# ]
# 466(true negative) correctly classified as non survived passangers,
# 83(false positive) passangers were incorrectly classified as survived
# 97(false negative) incorrectly classified as nonsurvivors
# 245(true positive) correctly classified as survivors

# Measure precision and recall
precision = precision_score(y_train_survived, y_train_pred)
recall = recall_score(y_train_survived, y_train_pred)
# Precision: 0.7469512195121951 0.716374269005848 -> only 72% of survivors are correctly classified

f1 = f1_score(y_train_survived, y_train_pred)
# 0.7313432835820896 so 73% in F1 Score

y_probas_forest = cross_val_predict(
    rnd_forest_clf, X_train, y_train_survived, cv=3, method="predict_proba"
)
# Two first records for y_train give us [0, 1] not survived, survived
# [
#   [0.64 0.36] first record - model is 64% sure that this person not survived
#   [0.01 0.99] second record - model is 99% sure this person survived
# ]

y_scores_forest = y_probas_forest[:, 1]
precisions_forest, recalls_forest, thresholds_forest = precision_recall_curve(
    y_train_survived, y_scores_forest
)

rnd_forest_clf.fit(X_train, y_train)
rnd_forest_importances = rnd_forest_clf.feature_importances_


def show_feature_importance(X, y, classifier):
    feature_names = [feature for feature in X.columns]

    classifier.fit(X, y)

    importances = classifier.feature_importances_
    classifier_importances = pd.Series(importances, index=feature_names)

    std = np.std([tree.feature_importances_ for tree in classifier.estimators_], axis=0)

    fig, ax = plt.subplots()
    classifier_importances.plot.bar(yerr=std, ax=ax)
    ax.set_title("Feature importances using MDI")
    ax.set_ylabel("Mean decrease in impurity")
    fig.tight_layout()


show_feature_importance(X=X_train, y=y_train, classifier=best_rnd_forest_clf)

# Predict labels for test set
y_test_predictions = best_rnd_forest_clf.predict(X_test)


def write_labels_to_csv(df: pd.DataFrame, labels: npt.NDArray) -> None:
    submissions = pd.DataFrame({"PassengerId": df["PassengerId"], "Survived": labels})

    submissions.to_csv(SUBMISSIONS_FILE_PATH, index=False)


write_labels_to_csv(X_test, y_test_predictions)

# Use second model to compare values
log_regression = LogisticRegression(random_state=42, max_iter=500)

# Scale numeric features for log_regression
scaler = StandardScaler()
X_train[["Age", "Fare", "FamilyMembers"]] = scaler.fit_transform(
    X_train[["Age", "Fare", "FamilyMembers"]].astype("float64")
)

log_regression_cross_val_score = cross_val_score(
    log_regression, X_train, y_train, cv=3, scoring="accuracy"
)
# Worse than random forest
# [0.7979798  0.80808081 0.81481481]
y_train_pred_log_reg = cross_val_predict(
    log_regression, X_train, y_train_survived, cv=3
)

f1_log_reg = f1_score(y_train_survived, y_train_pred_log_reg)
# 0.7409638554216867
y_probas_log_reg = cross_val_predict(
    log_regression, X_train, y_train_survived, cv=3, method="predict_proba"
)
y_scores_log_reg = y_probas_log_reg[:, 1]
precisions_log_reg, recalls_log_reg, thresholds_forest = precision_recall_curve(
    y_train_survived, y_scores_log_reg
)


# plt.plot(recalls_forest, precisions_forest, "b--", linewidth=2, label="Random forest")
# plt.plot(
#     recalls_log_reg, precisions_log_reg, "g-", linewidth=2, label="Logistic regression"
# )

# plt.show()
