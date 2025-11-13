
import pandas as pd

import seaborn as sns

import matplotlib.pyplot as plt


Sample data
df = pd.DataFrame({
    'fruit': ['apple', 'banana', 'apple', 'orange', 'banana', 'apple', 'grape', 'banana']
})

# Get value counts as a DataFrame

counts = df['fruit'].value_counts().reset_index()

counts.columns = ['fruit', 'count']

print(counts)

# Bar chart

sns.barplot(data=counts, x='fruit', y='count', palette='pastel')


plt.title('Fruit Count Distribution')

plt.xlabel('Fruit Type')

plt.ylabel('Count')

plt.show()

# Pie Chart
plt.pie(counts['count'], labels=counts['fruit'], autopct='%1.1f%%', colors=sns.color_palette('pastel'))

plt.title('Fruit Distribution (%)')

plt.show()