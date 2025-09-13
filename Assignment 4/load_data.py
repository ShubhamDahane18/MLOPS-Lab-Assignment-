from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris(as_frame=True)
df = iris.frame
df.rename(columns={"target": "label"}, inplace=True)

# Save CSV in the current working directory
df.to_csv("iris.csv", index=False)
print("Iris dataset saved to iris.csv")
