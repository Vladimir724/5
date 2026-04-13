import kagglehub
import pandas as pd
import os

path = kagglehub.dataset_download(
    "gyanashish/healthcare-diabetes"
)

filename = os.listdir(path)[0]
ds = pd.read_csv(os.path.join(path, filename))
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 8))
sns.heatmap(ds.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f')
plt.show()
