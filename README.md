# Car Evaluation Clustering with PCA and K-Means

## Overview

This project applies **Principal Component Analysis (PCA)** and **K-Means Clustering** to the UCI Car Evaluation Dataset. The goal is to transform categorical vehicle evaluation data into a numerical format, reduce dimensionality, and identify natural groupings within the dataset using unsupervised machine learning techniques.

The project demonstrates a complete machine learning workflow including:

- Data acquisition
- Data preprocessing
- Feature encoding
- Standardization
- Dimensionality reduction (PCA)
- Clustering with K-Means
- Cluster evaluation using the Elbow Method
- Data visualization

---

## Dataset

The project uses the UCI Car Evaluation Dataset from the UCI Machine Learning Repository.

### Features | Description 

buying  | Buying price<br>
maint   | Maintenance cost <br>
doors   | Number of doors <br>
persons | Passenger capacity<br>
lug_boot | Luggage boot size <br>
safety | Safety rating 

### Target Variable

Although the dataset includes a classification label (`class`), the target variable is removed before PCA and clustering to ensure a completely **unsupervised learning process**.

---

## Project Workflow

### 1. Data Exploration

The dataset is loaded directly from the UCI repository and analyzed to:

- Display sample records
- Identify feature values
- Detect missing values
- Generate a basic dataset summary

### 2. Ordinal Encoding

Because all features are categorical with meaningful ordering, manual ordinal encoding is applied.

Example:

```text
low   → 0
med   → 1
high  → 2
vhigh → 3
```

### 3. Data Standardization

Before PCA, all encoded features are standardized using Scikit-Learn's `StandardScaler`.

### 4. Principal Component Analysis (PCA)

PCA reduces the original six-dimensional feature space into three principal components.

Benefits:

- Reduces dimensionality
- Removes redundancy
- Simplifies visualization
- Retains approximately 50% of dataset variance

### 5. K-Means Clustering

K-Means clustering is applied to the PCA-transformed dataset.

The algorithm is evaluated for:

```text
k = 2 through k = 10
```

using the **Elbow Method**.

### 6. Cluster Selection

The Elbow Curve identifies:

```text
Optimal k = 4
```

### 7. Visualization

The project generates two visual outputs:

#### Elbow Method Plot

`elbow_method.png`

#### Cluster Visualization

`car_clusters.png`

---

## Technologies Used

- Python 3
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- UCI ML Repository API

---

## Installation

`bash
git clone https://github.com/yourusername/car-evaluation-clustering.git `


`cd car-evaluation-clustering`


`pip install pandas numpy matplotlib scikit-learn ucimlrepo`


---

## Running the Project

```bash
python CarEvaluation.py
```

---

## Skills Demonstrated

- Python
- Pandas
- NumPy
- Scikit-Learn
- PCA
- K-Means Clustering
- Data Preprocessing
- Data Visualization
- Machine Learning

---

## Future Improvements

- Compare K-Means with Hierarchical Clustering
- Use t-SNE or UMAP for visualization
- Evaluate cluster quality using Silhouette Scores
- Explore alternative encoding methods
- Build an interactive dashboard for cluster analysis

---

## Author

**Chloé Brady**

Computer Science Student | Data Science Enthusiast

This project was completed as part of a Data Science coursework assignment focused on unsupervised machine learning, dimensionality reduction, and clustering analysis.
