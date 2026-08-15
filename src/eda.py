# Exploratory Data Analysis: Before asking a machine to learn from the data, we look at the data ourselves to understand what is going on.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/telco_churn.csv")

# Inspect Data
print("Shape:", df.shape) # Print Number of Rows and Columns

print("\nFirst 5 rows:")
print(df.head())

print("\nData info:")
df.info() # whats the data type of columns, how many non null entries, what are the columns

print("\nDescriptive statistics:")
print(df.describe())

print("\nChurn distribution:")
print(df["Churn"].value_counts()) # How many rows for each unique value

'''
Churn distribution:
Churn
No     5174
Yes    1869
Name: count, dtype: int64
'''

print("\nChurn proportion:")
print(df["Churn"].value_counts(normalize=True))

'''
Churn proportion:
Churn
No     0.73463
Yes    0.26537
Name: proportion, dtype: float64
'''

# Inspect `TotalCharges` why Object Instead of Float
print("\nTotalCharges unique examples:")
print(df["TotalCharges"].head(20))

print("\nNon-numeric TotalCharges:")
# Convert values to numbers; values that cannot be converted become NaN.
# isna() identifies those NaN values, and sum() counts them.
print(pd.to_numeric(df["TotalCharges"],errors="coerce").isna().sum())

print("\nBlank TotalCharges:")
print((df["TotalCharges"].str.strip() == "").sum())

print("\nRows with blank TotalCharges:")
print(df[df["TotalCharges"].str.strip() == ""])

blank_total = df["TotalCharges"].str.strip() == ""

print("\nBlank TotalCharges rows — relevant columns:")
print(
    df.loc[
        blank_total,
        ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    ]
)
'''All 11 rows have:
tenure = 0
TotalCharges = ""
Churn = No
So this is very likely not random missing data. 
These appear to be customers who have just joined and therefore have no accumulated total charges yet.
For this particular feature, we investigated the meaning of the missing value and 
found that it corresponds to zero tenure, so zero is a meaningful representation.'''

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Inspect Catagorical Columns now

categorical_columns = df.select_dtypes(
    include="object"
).columns

print("\nCategorical columns:")
print(categorical_columns)

'''
Categorical columns:
Index(['customerID', 'gender', 'Partner', 'Dependents', 'PhoneService',
       'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
       'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
       'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn'],
      dtype='object')
'''

print("\nNumber of unique values:")
print(df[categorical_columns].nunique().sort_values())

'''
Number of unique values:
Churn                  2
gender                 2
Partner                2
Dependents             2
PhoneService           2
PaperlessBilling       2
Contract               3
StreamingMovies        3
StreamingTV            3
TechSupport            3
OnlineBackup           3
OnlineSecurity         3
InternetService        3
MultipleLines          3
DeviceProtection       3
PaymentMethod          4
customerID          7043
dtype: int64
'''

for column in categorical_columns:
    print(f"\n{column}:")
    print(df[column].unique())

'''
customerID:
['7590-VHVEG' '5575-GNVDE' '3668-QPYBK' ... '4801-JZAZL' '8361-LTMKD'
 '3186-AJIEK']

gender:
['Female' 'Male']

Partner:
['Yes' 'No']

Dependents:
['No' 'Yes']

PhoneService:
['No' 'Yes']

MultipleLines:
['No phone service' 'No' 'Yes']

InternetService:
['DSL' 'Fiber optic' 'No']

OnlineSecurity:
['No' 'Yes' 'No internet service']

OnlineBackup:
['Yes' 'No' 'No internet service']

DeviceProtection:
['No' 'Yes' 'No internet service']

TechSupport:
['No' 'Yes' 'No internet service']

StreamingTV:
['No' 'Yes' 'No internet service']

StreamingMovies:
['No' 'Yes' 'No internet service']

Contract:
['Month-to-month' 'One year' 'Two year']

PaperlessBilling:
['Yes' 'No']

PaymentMethod:
['Electronic check' 'Mailed check' 'Bank transfer (automatic)'
 'Credit card (automatic)']

Churn:
['No' 'Yes']
'''

# Within each contract type, what percentage of customers churn?
print("\nChurn by Contract:")
print(
    pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    )
)

''' For every categorical feature, we're essentially asking:
"Does the probability of churn change meaningfully between the categories?" '''

for column in categorical_columns:
    if column != "Churn" and column != "customerID":
        print(f"\n--- {column} ---")
        print(
            pd.crosstab(
                df[column],
                df["Churn"],
                normalize="index"
            )
        )

'''
But there's something interesting happening here.
Several columns contain:
"No internet service"
That means these features are not independent concepts.
For example, if someone has:
InternetService = No then naturally:
OnlineSecurity = No internet service
OnlineBackup   = No internet service
TechSupport    = No internet service
So we've discovered a potential feature relationship/redundancy in the dataset.
That's the kind of thing EDA is supposed to reveal.
'''

# Inspect Numerical Features 

print("\nAverage numerical values by Churn:")
print(
    df.groupby("Churn")[[
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]].mean()
)

'''
Our numerical columns are:
SeniorCitizen
tenure
MonthlyCharges
TotalCharges
SeniorCitizen is technically stored as an integer, but conceptually it's a binary categorical variable (0/1), so we don't need to treat it like a continuous measurement.
'''

# sns.histplot(
#     data=df,
#     x="tenure",
#     hue="Churn",
#     bins=30,
#     kde=True
# )

# plt.title("Tenure Distribution by Churn")
# plt.xlabel("Tenure (months)")
# plt.ylabel("Number of Customers")
# plt.show()

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[-1, 6, 12, 24, 36, 48, 60, 72],
    labels=[
        "0-6",
        "7-12",
        "13-24",
        "25-36",
        "37-48",
        "49-60",
        "61-72"
    ]
)
print("\nChurn rate by tenure group:")
print(
    pd.crosstab(
        df["tenure_group"],
        df["Churn"],
        normalize="index"
    )
)