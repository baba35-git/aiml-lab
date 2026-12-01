
import pandas as pd
import numpy as np

# Read CSV dataset
data = pd.read_csv("P3Data.csv")
print(data)

# Separate input attributes and target
X = np.array(data.iloc[:, :-1])
Y = np.array(data.iloc[:, -1])

print(X)
print(Y)

# Candidate Elimination algorithm
def learn(X, Y):

    # Initialize specific hypothesis
    specific_h = X[0].copy()

    # Initialize general hypothesis
    general_h = [["?" for j in range(len(specific_h))]
                 for i in range(len(specific_h))]

    print("\nSpecific hypothesis:", specific_h)
    print("General hypothesis:", general_h)

    # Check every training example
    for i, example in enumerate(X):

        if Y[i] == "Yes":

            # Positive example
            print("\nInstance is Positive")

            for j in range(len(specific_h)):

                if example[j] != specific_h[j]:
                    specific_h[j] = "?"
                    general_h[j][j] = "?"

        else:

            # Negative example
            print("\nInstance is Negative")

            for j in range(len(specific_h)):

                if example[j] != specific_h[j]:
                    general_h[j][j] = specific_h[j]
                else:
                    general_h[j][j] = "?"

        print("Specific hypothesis:", specific_h)
        print("General hypothesis:", general_h)

    # Remove completely general rows
    for row in general_h.copy():
        if row == ["?"] * len(specific_h):
            general_h.remove(row)

    return specific_h, general_h


# Execute algorithm
s_final, g_final = learn(X, Y)

print("\nFinal Specific_h:")
print(s_final)

print("\nFinal General_h:")
print(g_final)
