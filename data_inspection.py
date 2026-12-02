import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv("student_dropout_dataset_v3.csv")

# Display first 5 rows
print(df.head())

# Number of rows and columns
print("Dataset shape:", df.shape)

# Column names and data types
print(df.info())

# Missing values in each column
print(df.isnull().sum())

# Duplicate rows
print("Duplicate rows:", df.duplicated().sum())

# Target distribution
print(df["Dropout"].value_counts())


# Remove the identifier
df = df.drop(columns=["Student_ID"])

# Separate features and target
X = df.drop(columns=["Dropout"])
y = df["Dropout"]

print("Input features:", X.shape)
print("Target:", y.shape)
