# Customer-Churn-Prediction
Predict whether a telecom customer will churn based on their account, service, and usage information.

So Pandas is Basically Used to get insights on data, how many rows, do we have clean data?, any data cell which is empty, pandas considers missing strings as values 

Always invetigate data-quality problems, investigate why it exists before deciding how to fix it. Example Total Charges, Monthly Charges, Churn could have easily been catagorised as float, float and string but instead got categorised as object . why ? Pandas sees mostly numbers, but then encounters " " So it can't safely say, "This is a numerical column.", and therefore gives the whole column Object.

Mental Model for Data Exploration

TotalCharges → object Why? 
Why is it object?
       ↓
Find non-numeric values
       ↓
Find 11 blanks
       ↓
Find which customers have them
       ↓
Look for a pattern
       ↓
Understand why they're missing
       ↓
Decide how to handle them

1. Detected a Class Imbalance During Exploration with Pandas, target : Churn, Data : No- 5174, Yes - 1869, This already tells us something important about evaluation. If we created the dumbest possible model, we'd get, 5174 / 7043 ≈ 73.5% accuracy without learning anything.

2. Interesting Feature Types
Numerical
├── SeniorCitizen(int64)
├── tenure(int64)
└── MonthlyCharges(float64)

Categorical
├── gender(Object)
├── Partner(Object)
├── Dependents(Object)
├── InternetService(Object)
├── Contract(Object)
└── ...
We'll have to deal with categorical encoding + numerical preprocessing.

3. CustomerId: Do we need it as a feature?