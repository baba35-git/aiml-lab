
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics

# Read Iris dataset
data = pd.read_csv("P5Data.csv")

# Separate input and output columns
X = data.iloc[:, :-1]
Y = data.iloc[:, -1]

# Display first five records
print(X.head())

# Split dataset into training and testing data
Xtrain, Xtest, Ytrain, Ytest = train_test_split(
    X, Y, test_size=0.10
)

# Create and train KNN model with 5 neighbours
model = KNeighborsClassifier(n_neighbors=5)
model.fit(Xtrain, Ytrain)

# Predict test data
predicted = model.predict(Xtest)

# Display original and predicted labels
print("\nOriginal Label       Predicted Label       Result")

for actual, pred in zip(Ytest, predicted):

    if actual == pred:
        print(actual, "              ", pred, "             Correct")
    else:
        print(actual, "              ", pred, "             Wrong")

# Display confusion matrix
print("\nConfusion Matrix:\n")
print(metrics.confusion_matrix(Ytest, predicted))

# Display classification report
print("\nClassification Report:\n")
print(metrics.classification_report(Ytest, predicted))

# Display accuracy
accuracy = metrics.accuracy_score(Ytest, predicted)
print("Accuracy of the classifier is %.2f" % accuracy)
