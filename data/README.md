# Dataset

Place the project dataset in this folder as `saas_churn_data.csv`.

The README describes these expected columns:

| Column | Type | Description |
|---|---|---|
| `logins_per_week` | Numeric | Number of weekly logins |
| `time_spent_hours` | Numeric | Time spent using the service |
| `support_tickets` | Numeric | Number of support tickets |
| `subscription_plan` | Categorical | Customer subscription plan |
| `payment_history` | Categorical | Customer payment history |
| `churn` | Target | 0 = active, 1 = churned |

Do not commit private customer information. Use an appropriately licensed, anonymized dataset.
