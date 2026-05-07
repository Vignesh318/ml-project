# ml-project
this is reguarding customer dataset


import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

data=pd.read_csv('data.csv')
print(data.isnull().sum())

median=data['Income'].median()
data['Income']=data['Income'].fillna(median)

mean=data['Credit_Score'].mean()
data['Credit_Score']=data['Credit_Score'].fillna(mean)

median1=data['Loan_Balance'].median()
data['Loan_Balance']=data['Loan_Balance'].fillna(median1)

print(data.isnull().sum())


data = pd.get_dummies(data, drop_first=True)
X = data.drop('Delinquent_Account', axis=1)
y = data['Delinquent_Account']


X_train, X_test, y_train, y_test = train_test_split( X, y,test_size=0.2, random_state=42)
model =RandomForestClassifier( class_weight='balanced',random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy Score:", accuracy)
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()

