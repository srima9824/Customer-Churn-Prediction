# Core Purpose Of EDA

Your tenure result is also a perfect example.

### First, what did we learn?

Your result says:

| Tenure     | Churn rate |
| ---------- | ---------: |
| 0–6 months |  **52.9%** |
| 7–12       |  **35.9%** |
| 13–24      |  **28.7%** |
| 25–36      |  **21.6%** |
| 37–48      |  **19.0%** |
| 49–60      |  **14.4%** |
| 61–72      |   **6.6%** |

That's much stronger evidence for our earlier hypothesis.

The histogram gave us a **visual clue**:

> "It looks like churn is concentrated among newer customers."

The churn-rate calculation lets us say:

> **"Yes, within this dataset, churn rate decreases substantially as tenure increases."**

That's exactly what EDA is supposed to do.

---

# So what actually IS EDA?

I think the easiest way for you to understand it is:

> **EDA is the process of learning enough about your data to make sensible ML decisions.**

It's not:

> "Make lots of graphs because that's what data scientists do."

And it's not:

> "Find every interesting fact about the dataset."

Think of our ML workflow as:

```text
              RAW DATA
                  ↓
          "What is this data?"
                  ↓
                 EDA
                  ↓
       "What have we learned?"
                  ↓
        Make ML decisions
                  ↓
        Prepare the dataset
                  ↓
             Train model
```

EDA is basically the **reconnaissance phase** before we build the model.

---

# But then what do we DO with our EDA findings?

This is the part that I hadn't made explicit enough earlier.

There are actually **three different purposes** for what we've discovered.

### 1. EDA helps us catch data problems

For example, we discovered:

```text
TotalCharges → object
```

instead of numerical.

Then we investigated and found the 11 blank values.

That directly affected what we needed to do to the data.

So:

```text
EDA
 ↓
Discover TotalCharges problem
 ↓
Investigate
 ↓
Understand what blanks mean
 ↓
Clean it
```

That's an immediate practical use.

---

### 2. EDA helps us understand what the model might learn

We've discovered things like:

```text
Contract = Month-to-month
        → much higher churn

Contract = Two year
        → much lower churn
```

and:

```text
tenure ↓
    ↓
churn rate ↑
```

and:

```text
MonthlyCharges
    churned customers → higher average
```

These aren't instructions saying:

> "Therefore delete this column"
> "Therefore definitely use this feature."

They're telling us:

> **There appears to be predictive signal in these variables.**

And that's useful because we're about to build a model whose job is precisely to discover patterns like these **systematically and simultaneously**.

---

### 3. EDA gives us expectations that we can later test against the model

This is perhaps the most important part.

Suppose we finish EDA and say:

> "I expect tenure, contract type and monthly charges to be useful predictors of churn."

Then we build Logistic Regression.

After training, we can inspect the model.

If the model gives strong weight to variables related to those patterns, that makes sense.

If it doesn't, that's interesting.

If the model performs poorly despite the apparent relationships, we investigate why.

So there's a loop:

```text
EDA
 ↓
Form expectations / hypotheses
 ↓
Build model
 ↓
Evaluate model
 ↓
Interpret model
 ↓
Does the model behave as expected?
```

EDA therefore isn't a completely separate phase that we throw away once we're done.

It gives us **context for the modeling phase**.

---

# And here's another subtle point

Notice something interesting about your tenure analysis.

We created:

```python
tenure_group
```

But we **probably will NOT use `tenure_group` in our final model**.

Instead, our model can use:

```text
tenure = 1
tenure = 2
tenure = 17
tenure = 43
...
```

as the original numerical feature.

Why?

Because the grouping was useful for **humans to understand the data**.

It doesn't automatically mean it's the best representation for the algorithm.

This distinction is extremely important:

> **EDA transformations are not necessarily ML feature transformations.**

That's why I don't want us to start creating dozens of engineered columns just because we found interesting patterns.

---

# So how much EDA do YOU actually need?

This is where I want to change our approach slightly.

We have already done enough EDA to understand the major structure of this dataset.

We've established:

### Dataset structure

```text
7043 customers
21 columns
1 target
```

### Data types

We know:

```text
numerical features
categorical features
identifier
target
```

### Data quality

We found and handled:

```text
TotalCharges
→ blank values
→ numerical conversion
```

### Target distribution

```text
73.5% No
26.5% Yes
```

This taught us why:

> Accuracy alone can be misleading.

### Categorical relationships

We've seen that some variables appear to have much stronger associations with churn than others.

### Numerical relationships

We've seen:

```text
Churned:
tenure           ↓
MonthlyCharges   ↑
TotalCharges     ↓
```

and we've now confirmed:

```text
short tenure → much higher churn rate
long tenure  → much lower churn rate
```

That's enough.

We **do not need another 15 plots**.

---

# So what is the final output of our EDA?

Not a folder full of graphs.

Not a giant Pandas notebook.

The real output is a **mental model of the dataset**.

At this point, our mental model is approximately:

```text
Customer Churn
│
├── Target
│     └── Churn
│
├── Customer information
│     ├── gender
│     ├── SeniorCitizen
│     ├── Partner
│     └── Dependents
│
├── Service information
│     ├── InternetService
│     ├── OnlineSecurity
│     ├── TechSupport
│     └── ...
│
├── Account information
│     ├── Contract
│     ├── PaymentMethod
│     ├── tenure
│     ├── MonthlyCharges
│     └── TotalCharges
│
└── Observed patterns
      ├── short tenure → higher churn
      ├── month-to-month → higher churn
      ├── higher monthly charges → associated with churn
      ├── some service/payment categories → different churn rates
      └── target is imbalanced
```

**Now we're ready to actually build ML.**

---

# And this is where EDA connects to the next phase

We're about to make our first genuinely important ML decision:

> **What exactly are we going to give the model?**

That's:

```text
DataFrame
    ↓
Choose features X
    ↓
Choose target y
    ↓
Split into training/test data
    ↓
Preprocess
    ↓
Train Logistic Regression
```

And now you'll see why everything we've done wasn't random.

For example:

### We discovered categorical columns

Therefore:

> Logistic Regression can't directly consume strings like `"Month-to-month"`.

So we need:

**OneHotEncoder**

---

### We discovered numerical columns

Therefore:

> Some numerical features may benefit from scaling.

So we'll introduce:

**StandardScaler**

---

### We have different preprocessing requirements for different columns

Therefore:

> We need a mechanism to apply the correct transformation to each column type.

So:

**ColumnTransformer**

---

### We need all preprocessing + model training to happen consistently

Therefore:

> We don't want a pile of manually executed transformations.

So:

**Pipeline**

---

### We have a test set

Therefore:

> We have to be extremely careful not to let information from the test set leak into preprocessing/training.

So we'll learn:

**data leakage**

And **this is exactly the kind of reasoning I want you to develop.**

Not:

> "Today we're learning `ColumnTransformer`."

But:

> "We have a problem → therefore we need a concept/tool → here's the tool."

---

## One final distinction I want you to remember

EDA is **not about proving which features the model should use**.

The model will ultimately decide which patterns are useful for prediction.

EDA is about helping **us understand the problem and make informed modeling decisions**.

So our flow is:

```text
                    EDA
                     │
          ┌──────────┼──────────┐
          ↓          ↓          ↓
     Data quality  Patterns   Expectations
          │          │          │
          └──────────┼──────────┘
                     ↓
             MODELING DECISIONS
                     ↓
              Preprocessing
                     ↓
              Model training
                     ↓
                Evaluation
                     ↓
             Model interpretation
```

And **we're now at the bottom of EDA**.

I would stop here rather than squeezing more learning out of EDA.

**Next: X and y.** That's the natural bridge from "understanding our dataset" to "actually building an ML model."
