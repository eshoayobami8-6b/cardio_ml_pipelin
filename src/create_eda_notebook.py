import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
import os

nb = nbf.v4.new_notebook()

text = """\
# Exploratory Data Analysis (EDA)
**Cardiovascular Disease Prediction Dataset**

This notebook performs the requisite exploratory analysis according to the MVP scope:
1. Handling missing values and assessing class balancing.
2. Generating correlation matrices to identify multicollinearity.
3. Plotting feature distributions to understand distributions between classes.
"""

code1 = """\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Cleaned Data
df = pd.read_csv('../data/cardio_train_clean.csv')
print(f"Dataset shape: {df.shape}")
display(df.head())
"""

code2 = """\
# 1. Missing Values Overview
print("Missing Values per Feature:")
print(df.isnull().sum())
print("-" * 30)

# Check if data contains any missing elements
if df.isnull().values.any():
    print("Dropping rows with missing values...")
    df = df.dropna()
    print(f"Dataset shape after handling NA: {df.shape}")
else:
    print("No missing values detected. Data is complete.")
"""

code3 = """\
# 2. Class Balancing Assessment
target_col = 'cardio'
print("Class Distribution for Target:")
print(df[target_col].value_counts(normalize=True))

plt.figure(figsize=(6, 4))
sns.countplot(x=target_col, data=df, palette='Set2')
plt.title('Distribution of Cardiovascular Disease (Target)')
plt.show()

# Conclusion on class balance
counts = df[target_col].value_counts(normalize=True)
if abs(counts.iloc[0] - counts.iloc[1]) < 0.10:
    print("Conclusion: Classes are quite balanced. No massive SMOTE sampling needed.")
else:
    print("Conclusion: Classes are imbalanced. Weighing/resampling may be needed.")
"""

code4 = """\
# 3. Correlation Matrix
plt.figure(figsize=(12, 10))
corr = df.corr()

# Generate a mask for the upper triangle for better visibility
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap='coolwarm',
            vmin=-1, vmax=1, center=0, square=True, linewidths=.5)
plt.title('Feature Correlation Matrix')
plt.show()
"""

code5 = """\
# 4. Feature Distributions (Continuous Variables)
numerical_features = ['age', 'height', 'weight', 'ap_hi', 'ap_lo']

fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(15, 15))
axes = axes.flatten()

for i, col in enumerate(numerical_features):
    sns.histplot(data=df, x=col, hue='cardio', kde=True, ax=axes[i], bins=30, palette='Set1')
    axes[i].set_title(f'Distribution of {col} grouped by Cardio status')

# Remove last empty subplot if there's an odd number of features
if len(numerical_features) % 2 != 0:
    fig.delaxes(axes[-1])

plt.tight_layout()
plt.show()
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(text),
    nbf.v4.new_code_cell(code1),
    nbf.v4.new_code_cell(code2),
    nbf.v4.new_code_cell(code3),
    nbf.v4.new_code_cell(code4),
    nbf.v4.new_code_cell(code5),
]

notebook_path = os.path.join(os.path.dirname(__file__), '..', 'notebooks', '01_EDA.ipynb')
notebook_path = os.path.abspath(notebook_path)

with open(notebook_path, 'w') as f:
    nbf.write(nb, f)
    
print(f"Notebook created at {notebook_path}. Executing now...")

# Execute the notebook
ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
try:
    with open(notebook_path) as f:
        nb = nbf.read(f, as_version=4)

    # Note: path is set to notebooks folder so relative path '../data/' works
    ep.preprocess(nb, {'metadata': {'path': os.path.dirname(notebook_path)}})

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print("Notebook executed successfully and outputs saved.")
except Exception as e:
    print(f"Failed to execute notebook programmatically: {e}")
