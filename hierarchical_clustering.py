# -*- coding: utf-8 -*-

import os
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering


script_dir = os.path.dirname(os.path.abspath(__file__))

# build the path to the data folder relative to the script
# looks for a folder named "data" inside the same folder as the script
data_path = os.path.join(script_dir, "data")


# this creates: .../AICW2/data/sign_features_train.csv
train_df = pd.read_csv(os.path.join(data_path, "sign_features_train.csv"))
test_df = pd.read_csv(os.path.join(data_path, "sign_features_test.csv"))

#create x varible - drop the label
#create y - keep the label

X_train = train_df.drop(columns=['label']) 
y_train = train_df['label']

X_test = test_df.drop(columns=['label'])
y_test = test_df['label']  



#linkage matrix
linked = linkage(X_train, method='ward')


#dendrogram
plt.figure(figsize=(12, 6))
dendrogram(linked)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Hand Samples (Index)")
plt.ylabel("Distance (Ward)")
plt.show()


#agglomerative clustering
agglo = AgglomerativeClustering(n_clusters=10)

#fit and predict
cluster_labels = agglo.fit_predict(X_train)


# confusion matrix / crosstab
# Rows = True Classes (y_train), Columns = Predicted Clusters (cluster_labels)
tab = pd.crosstab(y_train, cluster_labels, rownames=['True Sign'], colnames=['Cluster'])

print(tab)