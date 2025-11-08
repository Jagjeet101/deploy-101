import numpy as np # numerical analysis
import pandas as pd # to deal up with data
from sklearn.model_selection import train_test_split # divides data for training and testing purpose
from sklearn.linear_model import LogisticRegression # logistic regression
from sklearn.metrics import accuracy_score # accuracy scores
import joblib # saving oour model
import warnings # to ignore any warning
warnings.filterwarnings('ignore')

data = pd.read_csv('Telco-Customer-Churn.csv')

### data prepration - to remove any missing, duplicates and from outliers
data.dropna(inplace = True)
data.drop_duplicates(inplace = True)

data['Churn'] = data['Churn'].replace({'No': 0, 'Yes': 1})

data = pd.get_dummies(data[['tenure','MonthlyCharges','Contract','Churn']],drop_first=True)

X = data.drop('Churn', axis=1)
y = data['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(random_state=42, solver='liblinear')
model.fit(X_train, y_train)
print("Logistic Regression model trained successfully.")

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")

# Save the model using joblib
joblib.dump(model, 'telco_churn_model.joblib')
print("Model saved successfully as 'telco_churn_model.joblib'")

