# AI Job Market: Predicting High-Paying Job Offers

**Do AI skills really pay more?** Using 1,696 job offers from the United States, the United Kingdom and India, this project predicts whether an offer pays **above the median salary of its country**, and finds what drives high pay.

Machine Learning course project (Master's in Business Analytics, Mediterranean School of Business, Tunis, October 2026).

![Median salary, AI vs non-AI jobs](figures/median_salary_ai_vs_not.png)

## The data

1,696 job offers with 19 columns: search keyword (artificial intelligence, machine learning, automation, data entry, customer service), country, job category, job title, contract type, minimum and maximum salary, and whether the salary was estimated by the job site.

**Target:** `High_Salary` = 1 if the average salary is above the median of its country's currency (USD 78,710, GBP 44,631, INR 750,000), otherwise 0.

## Method

1. **Cleaning:** removed duplicates and offers without a salary (1,513 offers left). Dropped the contract columns (more than 35% missing). Grouped rare job categories into "Other".
2. **New features:** `Senior_Title` (lead, principal, manager…) and `Junior_Title` from the job title.
3. **Feature selection:**
   - Redundancy check with **Cramér's V**: `is_ai_related` and `search_keyword` were 0.92 related, so `is_ai_related` was dropped.
   - **Mutual information** (SelectKBest, K = 4) kept: search keyword, category, senior title and junior title.
4. **Salary columns are not used as inputs**, because the target is built from them. Using them would give the model the answer.
5. **80/20 split** (1,210 training, 303 validation). The classes are balanced (50/50).
6. **Five models**, each tuned with 5-fold GridSearchCV and compared on ROC AUC.

## Results (validation set)

| Model | CV AUC | Validation AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.945 | 0.939 | 86.8% | 82.1% | 94.0% | 0.877 |
| SVM | 0.905 | 0.911 | 86.5% | 82.0% | 93.4% | 0.873 |
| Decision Tree | 0.939 | 0.925 | 86.8% | 81.0% | 96.0% | 0.879 |
| **Random Forest** | 0.944 | **0.941** | **87.1%** | 82.2% | 94.7% | **0.880** |
| Gradient Boosting | 0.948 | 0.940 | 87.1% | 82.2% | 94.7% | 0.880 |

**Random Forest was selected:** it has the best validation AUC (0.941) and finds **94.7%** of the high-paying offers.

![Feature importance](figures/feature_importance.png)

## What drives high pay

- **Job category:** IT jobs matter most.
- **Search keyword:** 97% of *machine learning* offers pay above the median, against 5% for *data entry* and 2% for *customer service*.
- **Seniority:** "Senior", "Lead" or "Manager" in the title increases the chance of a high salary.
- **AI premium:** the median AI-related offer pays **3.1× more in the US** (USD 124,966 vs 40,625) and **2.1× more in the UK** (GBP 57,500 vs 27,091).

## Recommendations

- **Job seekers:** build AI and machine learning skills. Data-entry and customer-service roles are rarely well paid and are the most exposed to automation.
- **Employers:** pay IT and senior roles above the median to stay competitive.
- **Training providers:** launch machine learning and automation courses.
- **Recruiters:** use the Random Forest to check whether a new offer is above the market.

**Limitation:** 68% of the salaries are estimated by the job site, and India has very few salaries.

## Files

| File | Content |
|---|---|
| `ai_job_market_classification.ipynb` | The full analysis, with all outputs |
| `ai_job_market_dataset.csv` | The dataset |
| `figures/` | Key charts |

## How to run it

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
jupyter notebook ai_job_market_classification.ipynb
```

## Tools

Python · pandas · scikit-learn · Matplotlib · Seaborn · SciPy
