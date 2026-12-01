
import pandas as pd
import numpy as np

# Read the CSV dataset
data = pd.read_csv("P2Data.csv")
print(data)

# Separate attributes and target column
X = np.array(data.iloc[:, :-1])
Y = np.array(data.iloc[:, -1])

print("The attributes are:\n", X)
print("The target is:", Y)

# FIND-S algorithm
def find_s(X, Y):

    # Find the first positive example
    for i in range(len(Y)):
        if Y[i] == "Yes":
            hypothesis = X[i].copy()
            break

    # Compare remaining positive examples
    for i in range(len(X)):
        if Y[i] == "Yes":

            for j in range(len(hypothesis)):

                # Replace different attributes with ?
                if hypothesis[j] != X[i][j]:
                    hypothesis[j] = "?"

    return hypothesis

# Print final hypothesis
print("The final hypothesis is:", find_s(X, Y))
