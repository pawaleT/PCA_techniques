# PCA for Wine Dataset 🍷

Problem Statement:
The goal of this project is to apply Principal Component Analysis (PCA) for dimensionality reduction on a wine dataset.
The dataset includes various chemical measurements of wine such as alcohol, ash, magnesium, and more.
Using PCA, we aim to:
- Reduce the dataset to a few principal components capturing most of the variance.
- Make it easier to distinguish between red and white wine.
- Visualize patterns in the dataset effectively.

Dataset:
- File: wine.csv
- Description: Contains chemical measurements of wines with a target column 'WineType' indicating red or white wine.
- Example Features: Alcohol, Ash, Magnesium, Total phenols, Flavanoids, etc.

Objective:
- Preprocess the dataset and standardize features for PCA.
- Apply PCA to reduce dimensionality while retaining maximum variance.
- Visualize the wine data in 2D or 3D principal component space.
- Analyze whether red and white wines can be distinguished using the principal components.

Requirements:
- Python 3.x
- Libraries: pandas, numpy, matplotlib, seaborn, scikit-learn

Implementation (Python code example):
--------------------------------------------------
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv('wine.csv')

# Separate features and target
X = data.drop('WineType', axis=1)
y = data['WineType']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X_scaled)

# Create a DataFrame with principal components
pca_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2'])
pca_df['WineType'] = y

# Visualization
plt.figure(figsize=(8,6))
sns.scatterplot(x='PC1', y='PC2', hue='WineType', data=pca_df, palette='Set1', s=100)
plt.title('PCA of Wine Dataset')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.show()
--------------------------------------------------

Results:
- PCA reduces the dataset to 2 principal components, retaining most of the variance.
- Scatter plots of principal components make it easier to distinguish red and white wines.

How to Run:
1. Clone the repository:
   git clone https://github.com/yourusername/PCA-Wine-Project.git
   cd PCA-Wine-Project

2. Install dependencies:
   pip install pandas numpy matplotlib seaborn scikit-learn

3. Run the script:
   python pca_wine.py

License:
This project is licensed under the MIT License.

References:
- UCI Wine Dataset: https://archive.ics.uci.edu/ml/datasets/wine
- Scikit-learn PCA Documentation: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
