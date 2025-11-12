Excellent — you’re now combining spike detection with groupby and count, which is a very practical way to detect anomalies in categorical or grouped event data (like transactions, logins, errors, etc.).

Let’s break it down clearly 👇


---

🎯 Goal

Detect when the count of records per group (like per day, per user, etc.) suddenly jumps or drops — i.e., a spike in frequency.


---

🧩 Example Data

Let’s simulate a dataset of daily transactions:

import pandas as pd
import numpy as np

# Sample data: dates and events
data = {
    'date': pd.date_range('2025-11-01', periods=10, freq='D').tolist() * 3,
    'user_id': np.repeat(['A', 'B', 'C'], 10),
    'transactions': np.random.randint(1, 5, 30)
}

df = pd.DataFrame(data)
print(df.head())


---

✅ Step 1: Group and Count

Let’s count total transactions per day.

# Count per day
daily_count = df.groupby('date').size().reset_index(name='count')
print(daily_count)

Example output

date  count
0  2025-11-01     3
1  2025-11-02     4
2  2025-11-03     3
3  2025-11-04    15   ← spike
4  2025-11-05     4
...


---

✅ Step 2: Detect Spike Based on Statistics

You can detect spikes where the count deviates sharply from average.

mean = daily_count['count'].mean()
std = daily_count['count'].std()

threshold = 2  # e.g., 2 standard deviations
spikes = daily_count[np.abs(daily_count['count'] - mean) > threshold * std]

print("Spike days:")
print(spikes)

Output

date  count
3  2025-11-04     15

