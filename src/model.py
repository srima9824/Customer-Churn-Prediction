import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

### LOAD DATA ###

df = pd.read_csv("data/telco_churn.csv")

### DETERMINISTIC DATA CLEANING ###
# TotalCharges contains numeric values stored as strings,
# along with a few blank strings.
# This conversion itself does not learn anything from the data,
# so it is safe to do before the train/test split.

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

### DEFINE FEATURES AND TARGET ###
# customerID is an identifier, not a useful predictive feature.
# Churn is the target, so it becomes y rather than a feature.

X = df.drop(columns=["Churn", "customerID"]) # Not required for features
y = df["Churn"] # Target

print("\nX shape:", X.shape)
print("y shape:", y.shape)

print("\nX columns:")
print(X.columns.tolist())

print("\ny distribution:")
print(y.value_counts())

# TRAIN / TEST DATA SPLIT.
# We split before any preprocessing that learns information
# from the data.
# Training data:
#   Used to learn preprocessing parameters and train the model.
# Test data:
#   Kept completely unseen until final evaluation.
# Prevention of Data Leakage: 
# wW split the data before preprocessing.
# Because from this point onward, the test set should behave like genuinely unseen future data. 
# We don't want anything we learn from the training data—means, category information, scaling parameters, etc.—to accidentally use information from the test set.
# Note we don't need to split for validation data separately because GridSearchCV will take care

X_train, X_test, y_train, y_test = train_test_split(
    X, # X = df.drop(columns=["Churn", "customerID"])
    y, # y = df["Churn"]
    test_size=0.2, # add 20% data into test
    random_state=42, # to get the same set of customers during reruns
    stratify=y # When making the split, preserve approximately the same distribution of the target in both sets
)

print("\nTraining set:", X_train.shape, y_train.shape)
print("Test set:", X_test.shape, y_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True))

print("\nTest target distribution:")
print(y_test.value_counts(normalize=True))

# So we have three different preprocessing problems:
# 1. Convert numerical values to numbers (ensure no strings). 
# Fill in NaN values for Numerical Values (Total Charges)
# 2. Scale numerical values → StandardScaler 
# 3. Convert categorical values into numbers → OneHotEncoder

### IDENTIFY FEATURE GROUPS ###

# TotalCharges is numerical but may contain NaN values after our numeric conversion.
# Handle Numeric Features

numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges"
]
total_charges_feature = ["TotalCharges"]

categorical_features = [
    column
    for column in X_train.columns
    if column not in numerical_features
    and column not in total_charges_feature
]

### NUMERICAL PREPROCESSING ###
# TotalCharges needs:
# 1. Missing values → 0
# 2. Scaling
# An imputer is simply a tool that replaces missing values according to a specified strategy.
# For TotalCharges, because we have a domain-specific reason that these blanks represent zero accumulated charges, a constant 0 makes sense.
# We don't want to hard-code this transformation separately in X_train and X_test
'''
NaN
 ↓
mean / median / most frequent / constant
 ↓
actual value
'''
numerical_imputer = SimpleImputer(
    strategy="constant",
    fill_value=0
)

# Standard Scaling
'''
Scaling the numerical features. 
SeniorCitizen, tenure, MonthlyCharges, and TotalCharges are on very different scales, 
and Logistic Regression can benefit from scaling.
'''
total_charges_scaler = StandardScaler() # Any feature sent through different preprocessing branch needs a separate scaler
numerical_scaler = StandardScaler()

# Add total_charges preprocessing to Pipeline
# NaN values for total charges need to be filled with 0 and then scaled, 
# In our case Imputer is only needed for TotalCharges
# Other numerical features only need scaling(will be handled during transformation)

total_charges_preprocessor = Pipeline(
    steps=[
        ("imputer", numerical_imputer),
        ("scaler", total_charges_scaler)
    ]
)


### CATEGORICAL PREPROCESSING ###
# Catagorical Encoder: Logical Regression can't deal with strings.
# We need to represent categories numerically.
'''
We don't want the model pipeline to crash simply because it encounters a previously unseen category.
handle_unknown="ignore" tells the encoder to handle that situation safely.
'''
categorical_encoder = OneHotEncoder(
    handle_unknown="ignore"
)

### COMBINE PREPROCESSING ###
# Column Transformation answers Which transformation should be applied to which columns?
# Same preprocessing operation on the same branch → one transformer can handle multiple columns.
# Different preprocessing workflows → separate transformer instances.
preprocessor = ColumnTransformer(
    transformers=[
        (
            "total_charges",
            total_charges_preprocessor,
            total_charges_feature
        ),
        (
            "num",
            numerical_scaler,
            numerical_features
        ),
        (
            "cat",
            categorical_encoder,
            categorical_features
        )
    ]
)

# ---------------------------------------------------------------------------------------------
### LEARNING: FIT vs TRANSFORM ###

# This is a learning demonstration, not part of the final model pipeline.
#"Fit" = learn the transformation parameters (scaling params etc) from training data.
# "Transform" = apply those already-learned parameters to data.
# IMPORTANT:
# We do NOT use these processed datasets for model training below.
# The model_pipeline performs the same preprocessing internally.
'''
TotalCharges
    ↓
SimpleImputer
    → learns/sets the imputation rule
    → NaN becomes 0
    ↓
StandardScaler
    → learns scaling statistics from X_train
    → scales values


Other numerical features
    ↓
StandardScaler
    → learns scaling statistics from X_train
    → scales values


Categorical features
    ↓
OneHotEncoder
    → learns categories from X_train
    → converts them into 0/1 columns
'''
X_train_processed = preprocessor.fit_transform(X_train)

# Notice: transform(), not fit_transform(). 
# That's the leakage protection we've been building toward.
X_test_processed = preprocessor.transform(X_test)

print("\nProcessed training shape:", X_train_processed.shape)
print("Processed test shape:", X_test_processed.shape)

# ---------------------------------------------------------------------------------------------

### ESTABLISH BASELINE ACCURACY ###
# The purpose of a baseline: give us a reference point against which we judge the ML model.
baseline_accuracy = (y_test == "No").mean()
print("\nBaseline accuracy:", baseline_accuracy)

### INITIALISE OUR MODEL and MODEL PIPELINE ###
model = LogisticRegression(
    max_iter=1000
)

# Pipeline combines:
#   raw X
#     ↓
#   preprocessing
#     ↓
#   Logistic Regression
#
# This is the actual workflow we will use for training and prediction.

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ]
)

### MODEL LEARNING ###
'''
Notice that we're giving the pipeline the original X_train, not X_train_processed.
That's the whole point of putting preprocessing inside the pipeline.
And because we're calling .fit() on the training data, 
all the preprocessing learning happens from training data only.'''
# We give the pipeline the ORIGINAL X_train.
#
# The pipeline will:
#   1. FIT the preprocessing using X_train
#   2. TRANSFORM X_train
#   3. FIT Logistic Regression on the transformed data
#
# Preprocessing is learned only from training data,
# preventing data leakage.

# Troubleshooting
# print("\nProcessed data diagnostics:")
# pipeline_preprocessor = model_pipeline.named_steps["preprocessor"]
# X_train_pipeline_processed = pipeline_preprocessor.fit_transform(X_train)
# print("\nPipeline processed data diagnostics:")
# print("NaN values:", np.isnan(X_train_pipeline_processed).sum())
# print("Infinite values:", np.isinf(X_train_pipeline_processed).sum())
# print(
#     "Maximum absolute value:",
#     np.max(np.abs(X_train_pipeline_processed))
# )

model_pipeline.fit(X_train, y_train)

### MODEL EVALUATION ###

y_pred = model_pipeline.predict(X_test)

print("\nFirst 20 predictions:")
print(y_pred[:20])

accuracy = accuracy_score(y_test, y_pred)
print("\nLogistic Regression accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))