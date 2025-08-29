import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/ad_click_dataset.csv")

# Display basic info
print(df.info())
print(df.describe())

# Countplot for Clicked on Ad
plt.figure(figsize=(6, 4))
sns.countplot(x='Clicked_on_Ad', data=df, palette='Set2')
plt.title("Ad Click Distribution")
plt.show()

# Pairplot for feature relationships
sns.pairplot(df, hue="Clicked_on_Ad", diag_kind="kde")
plt.show()

# Heatmap to visualize correlations
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()
