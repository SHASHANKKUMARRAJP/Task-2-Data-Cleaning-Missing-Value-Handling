import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load dataset
df = pd.read_csv("dataset.csv")

# Backup original for comparison
original_df = df.copy()

# Identify missing values
missing_counts = df.isnull().sum()
print("Missing Values per Column:\n", missing_counts)

# 2. Visualize missing data (bar chart)
missing_counts[missing_counts > 0].plot(
    kind='bar', figsize=(10, 5), title="Missing Values per Column"
)
plt.ylabel("Count")
plt.show()

# 3. Mean/Median imputation for numerical columns
num_cols = df.select_dtypes(include=[np.number]).columns
for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)

# 4. Mode imputation for categorical columns
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)

# 5. Remove columns with extremely high missing values (>40%)
threshold = 0.4
df = df.loc[:, df.isnull().mean() < threshold]

# 6. Validate dataset after cleaning
print("\nAfter Cleaning - Missing Values:\n", df.isnull().sum())

# 7. Compare before vs after
print("\nBefore Cleaning Shape:", original_df.shape)
print("After Cleaning Shape:", df.shape)

# Optional: Save cleaned dataset
df.to_csv("cleaned_dataset.csv", index=False)
