"""Creates a small demo classification CSV for automl.py to run against."""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=500, n_features=6, n_informative=4, random_state=1)
df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
df["y"] = y
df.to_csv("demo.csv", index=False)
print("Wrote demo.csv")
