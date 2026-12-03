
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

# Load dataset
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df["Price"] = housing.target

# 1. Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 2. Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# 3. Check data types
print("\nDATA TYPES")
print(df.dtypes)

# 4. Check statistical information
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# 5. Generate histograms
df.hist(figsize=(15, 12), bins=30)
plt.suptitle("California Housing Dataset Distribution")
plt.tight_layout()
plt.savefig("graphs/histograms.png")
plt.close()

# 6. Generate correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("graphs/correlation_heatmap.png")
plt.close()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Graphs saved in graphs folder.")
