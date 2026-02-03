# -*- coding: utf-8 -*-


import pandas as pd
import os
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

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

kmeans = KMeans(n_clusters=10, random_state=42,n_init='auto')

#fit
kmeans.fit(X_train)

#predict
test_clusters = kmeans.predict(X_test)

test_clusters_str = test_clusters.astype(str)

#VISUALS
print("Plotting Cluster vs. Label comparison...")

fig, ax = plt.subplots(figsize=(10, 8))


# Y-axis (True Labels): The letters A-J
labels_y = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
# X-axis (Predictions): The cluster numbers 0-9
labels_x = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

# plot only using these labels
all_labels = labels_x + labels_y 

ConfusionMatrixDisplay.from_predictions(
    y_test,
    test_clusters_str,
    normalize='true',
    cmap=plt.cm.Greens,
    labels=all_labels, 
    include_values=True,
    ax=ax
)

# zoom into the "Bottom-Left" corner
# X-axis: 0-9 (The first 10 items)
ax.set_xlim(-0.5, 9.5) 

ax.set_ylim(19.5, 9.5)
plt.title("Unsupervised K-means Clustering: How signs map to Clusters")
plt.xlabel("Cluster ID (0-9)")
plt.ylabel("True Sign (A-J)")
plt.show()
