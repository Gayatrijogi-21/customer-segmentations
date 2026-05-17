import pandas as pd
from sklearn.cluster import KMeans

data = {
    "Age": [19,21,20,23,31,22,35,23,64,30],
    "Income": [15,15,16,16,17,17,18,18,19,19],
    "Score": [39,81,6,77,40,76,6,94,3,72]
}

df = pd.DataFrame(data)

kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(df)

print(df)
