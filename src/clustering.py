import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

CLEANED_PATH = os.path.join("data", "heart_disease_cleaned.csv")
FIGS_DIR = os.path.join("results", "figs")
os.makedirs(FIGS_DIR, exist_ok=True)

def main():
    df = pd.read_csv(CLEANED_PATH); X = df.drop(columns=["num"]).values; y = df["num"].values
    sse=[];
    for k in range(1,7): sse.append(KMeans(n_clusters=k,random_state=42,n_init=10).fit(X).inertia_)
    plt.figure(); plt.plot(range(1,7),sse,marker='o'); plt.savefig(os.path.join(FIGS_DIR,"k_elbow.png")); plt.close()
    km2=KMeans(n_clusters=2,random_state=42,n_init=20).fit(X)
    print("KMeans ARI",adjusted_rand_score(y,km2.labels_),"NMI",normalized_mutual_info_score(y,km2.labels_))
    Z=linkage(X,method='ward'); plt.figure(figsize=(10,6)); dendrogram(Z,truncate_mode='level',p=5); plt.savefig(os.path.join(FIGS_DIR,"dendrogram.png")); plt.close()
    agg=AgglomerativeClustering(n_clusters=2).fit(X)
    print("Agg ARI",adjusted_rand_score(y,agg.labels_),"NMI",normalized_mutual_info_score(y,agg.labels_))

if __name__=="__main__": main()
