
import matplotlib.pyplot as plt
import numpy as np
from math import sqrt

# Calculate mean (average)
def mean(values):
    return sum(values) / len(values)

# Calculate variance
def variance(values, avg):
    return sum((x - avg) ** 2 for x in values) / len(values)

# Calculate covariance between X and Y
def covariance(x, mean_x, y, mean_y):
    total = 0
    for i in range(len(x)):
        total += (x[i] - mean_x) * (y[i] - mean_y)
    return total / len(x)

# Calculate regression coefficients
def coefficients(data):
    x = [row[0] for row in data]
    y = [row[1] for row in data]

    mean_x = mean(x)
    mean_y = mean(y)

    b1 = covariance(x, mean_x, y, mean_y) / variance(x, mean_x)
    b0 = mean_y - b1 * mean_x

    return b0, b1

# Predict Y using the regression equation
def simple_linear_regression(train, test):
    b0, b1 = coefficients(train)
    predictions = []

    for row in test:
        y = b0 + b1 * row[0]
        predictions.append(y)

    return predictions

# Calculate Root Mean Square Error
def rmse(actual, predicted):
    error = 0
    for i in range(len(actual)):
        error += (actual[i] - predicted[i]) ** 2

    return sqrt(error / len(actual))

# Training dataset
data = [[1, 1], [2, 3], [4, 3], [3, 2], [5, 5]]

# Separate X and Y values
x = [row[0] for row in data]
y = [row[1] for row in data]

# Calculate statistical values
mean_x = mean(x)
mean_y = mean(y)

var_x = variance(x, mean_x)
var_y = variance(y, mean_y)

covar = covariance(x, mean_x, y, mean_y)

print('x stats: Mean = %.3f Variance = %.3f' % (mean_x, var_x))
print('y stats: Mean = %.3f Variance = %.3f' % (mean_y, var_y))
print('Covariance : %.3f' % covar)

# Predict values using the same training data
predicted = simple_linear_regression(data, data)

print(predicted)

# Calculate RMSE
print('RMSE: %.3f' % rmse(y, predicted))

# Display regression coefficients
b0, b1 = coefficients(data)
print('Coefficients: B0 = %.3f, B1 = %.3f' % (b0, b1))

# Draw regression graph
plt.scatter(x, y, color='blue', label='Actual Data')

# Draw regression line
plt.plot(x, predicted, color='red', label='Regression Line')

# Mark intercept
plt.scatter(0, b0, color='green', label='Intercept')

# Show slope
plt.plot([2, 3], [b0 + b1*2, b0 + b1*2],
         'g--')
plt.plot([3, 3], [b0 + b1*2, b0 + b1*3],
         'g--', label='Slope')

# Graph details
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Simple Linear Regression')
plt.legend()
plt.grid(True)
plt.show()
