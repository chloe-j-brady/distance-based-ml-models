#!/usr/bin/env python3

import pandas as pd 
from ucimlrepo import fetch_ucirepo 
import ssl
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

ssl._create_default_https_context = ssl._create_unverified_context

def main():
	
	# fetch dataset 
	car_evaluation = fetch_ucirepo(id=19) 

	# data (as pandas dataframes) 
	X = car_evaluation.data.features 
	y = car_evaluation.data.targets 
	
	#Part 1:
	#reads the car evaluation dataset into a Pandas DF
	df = pd.concat([X,y],axis=1)
	
	#Displays the first few rows of the dataset
	print("First few rows:\n")
	print(df.head())
	
	#identifies the attributes and their possible values
	print("\nAttributes & their unique values")
	for column in df.columns:
		# columns represent the variables of the data
		print(f"{column}: {df[column].unique()}")
		
	#missing values
	missing_counts = df.isnull().sum()
	
	#Mininium report:
	print("\nReport:\n")
	print(f"Number of rows: {df.shape[0]}")
	print(f"Number of columns: {df.shape[1]}")
	print(f"Attribute names: {list(df.columns)}")
	print(f"Whether missing values are present: \n{missing_counts}")
	
	#part 2:
	
	# manual rank for each category to prevent the alphabetical sort
	# want 'vhigh' to be a 3 and 'low' to be a 0 
	buying_maint_rank = ['low', 'med', 'high', 'vhigh']
	doors_rank        = ['2', '3', '4', '5more']
	persons_rank      = ['2', '4', 'more']
	lug_rank          = ['small', 'med', 'big']
	safety_rank       = ['low', 'med', 'high']
	
	# Initializing OrdinalEncoder using the Gemini-suggested category mapping
	# order in list must match the column order of the df
	encoder = OrdinalEncoder(categories=[
		buying_maint_rank, # buying
		buying_maint_rank, # maint
		doors_rank,        # doors
		persons_rank,      # persons
		lug_rank,          # lug_boot
		safety_rank        # safety
	])
	
	# PCA only cares about features, drop the class labels
	X = df.drop(columns=['class'])

	# Transform and wrap it in a DataFrame to keep the column names and row IDs
	X_encoded = pd.DataFrame(encoder.fit_transform(X), columns=X.columns, index=X.index)
	
	#part 2 deliverables:
	print("\nPart 2:")
	print("Transformed Feature Matrix (First 5 rows):")
	print(X_encoded.head())


	#Part 3:
	#PCA is sensitive to the 'magnitude' of numbers
	#Scaling ensures that a feature like 'safety' doesn't outweigh 'persons' just because of its range
	scaler = StandardScaler()
	X_scaled = scaler.fit_transform(X_encoded)
	
	# Apply PCA to the scaled data
	pca = PCA(n_components=3)
	X_pca = pca.fit_transform(X_scaled)
	
	#Wrap in a DataFrame for the report
	pca_columns = ['PC1', 'PC2', 'PC3']
	df_pca = pd.DataFrame(X_pca, columns=pca_columns, index=X_encoded.index)
	
	# 4. Report Variance 
	#tell exactly how much of the original info each principal component managed to capture
	ratios = pca.explained_variance_ratio_
	print("\npart 3:")
	print("PCA Variance Report: ")
	for i, ratio in enumerate(ratios):
		print(f"PC{i+1}: {ratio:.2%}")
		
	total_variance = np.sum(ratios)
	print(f"\nTotal Information Retained: {total_variance:.2%}")
	
	# Deliverables
	print(f"\nPCA Matrix Shape: {df_pca.shape}")
	print("\nPreview of PCA Data (First 5 rows):")
	print(df_pca.head())
	
	#part 4: k-Means
	#store values
	#iterate through multiple k-values 
	#how to use the '.inertia_' attribute to evaluate cluster tightness.
	inertia_values = []
	k_range = range(2, 11)
	# Iterate through each value of k
	for k in k_range:
		# random_state ensures you get the same result every time you run it
		kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
		
		# Fit the model to the PCA-transformed data (3 columns)
		kmeans.fit(df_pca)
		
		# Collect the 'Inertia' - This is the mathematical measure of how well the data was grouped
		inertia_values.append(kmeans.inertia_)
		print(f"Calculated Inertia for k={k}: {kmeans.inertia_:.2f}")
		#done with for loop. 

	#Visualize the Elbow Curve to find the sweet spot, where the k bends
	plt.figure(figsize=(10, 6))
	plt.plot(k_range, inertia_values, marker='o', linestyle='-', color='purple')
	plt.title('The Elbow Method: Inertia vs. Number of Clusters')
	plt.xlabel('Number of Clusters (k)')
	plt.ylabel('Inertia - Total Error')
	plt.xticks(k_range) # Ensures every k value is labeled on the x-axis
	plt.grid(True)
	plt.savefig('elbow_method.png')
	plt.show() 
	
#part 5: Final clustering
	
	final_kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
	
	# Group cars into 4 clusters and predict which group each car belongs to
	# Store list of assignments in a variable called cluster labels
	cluster_labels = final_kmeans.fit_predict(df_pca)
	
	# Add the results back to the dataframe for the report
	df_pca['Cluster'] = cluster_labels
	
	# Report the cluster sizes 
	print("\nPart 5 Results")
	print("Number of cars assigned to each cluster:")
	print(df_pca['Cluster'].value_counts().sort_index())
	
	# Final Visualization
	plt.figure(figsize=(10, 7))
	
	# Create the scatter plot
	# Error Fix: Changed 'pca_df' to 'df_pca' and 'cluster' to 'Cluster'
	scatter = plt.scatter(
		df_pca['PC1'], 
		df_pca['PC2'], 
		c=df_pca['Cluster'], # Color by cluster
		cmap='viridis',      # A professional color palette
		alpha=0.6,           # Makes overlapping points easier to see
		edgecolors='w'       # Adds a white border to dots for clarity
	)
	
	# This creates the automatic legend for 4 clusters
	plt.legend(*scatter.legend_elements(), title="Clusters", loc="upper right")
	
	# Plot the Centroids
	# These are the mathematical 'middle' of each cluster
	centroids = final_kmeans.cluster_centers_
	plt.scatter(centroids[:, 0], centroids[:, 1], 
		c='red', marker='X', s=250, label='Centroids')
	
	# Labeling the axes 
	plt.xlabel('Principal Component 1')
	plt.ylabel('Principal Component 2')
	plt.title('Car Data Clusters (PCA Projection)')
	plt.grid(True, linestyle='--', alpha=0.5)
	
	# One final legend call to include the 'Centroids' label
	plt.legend() 
	plt.savefig('car_clusters.png')
	plt.show()
	
if __name__ == "__main__":
		main()