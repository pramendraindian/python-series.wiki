# Show % Distribution of Category 
1. Read data from a CSV file

2. Group it by a category column

3. Plot a pie chart showing percentage distribution

---
🧾 Example: Pie Chart from CSV File (Grouped Data)

import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Read data from CSV file
# (Assume the CSV has columns: Category, Value)
# Example: data.csv
# Category,Value
# A,10
# A,20
# B,5
# B,15
# C,30
# D,10

df = pd.read_csv('data.csv')

# Step 2: Group data by 'Category' and sum 'Value'
grouped = df.groupby('Category')['Value'].sum().reset_index()

# Step 3: Create the pie chart
plt.figure(figsize=(7,7))
plt.pie(
    grouped['Value'],
    labels=grouped['Category'],
    autopct=lambda p: f'{p:.1f}% ({int(p * grouped["Value"].sum() / 100)})',
    startangle=90,
    shadow=True
)

plt.axis('equal')  # Ensures a perfect circle
plt.title("Percentage Distribution by Category (from CSV)")
plt.show()


---

🧠 What this does:

Reads your CSV file into a DataFrame (pd.read_csv('data.csv'))

Groups by Category to get total Value per group

Plots a pie chart showing percentages + actual values

Works for any number of categories
