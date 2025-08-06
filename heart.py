import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
data=pd.read_csv("heart.csv")
data.isnull().sum()#calculate the number of null values in the dataset
#data.describe()
X = data.drop(columns='target', axis=1)
Y = data['target']
print(X)
print(Y)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2,random_state=2)
sc=StandardScaler()
X_train=sc.fit_transform(X_train)#normalize the x-columns values
X_test=sc.transform(X_test)#removes the mean and scales each feature/variable to unit variance
model = LogisticRegression()
model.fit(X_train, Y_train)
predict = model.predict(X_test)
print("accuracy of linear_model is:")
print("{:.0%}".format(accuracy_score(predict,Y_test)))
from sklearn.svm import SVC
model=SVC()
model.fit(X_train,Y_train)
predict=model.predict(X_test)
print("accuracy of SVm is:")
print("{:.0%}".format(accuracy_score(predict,Y_test)))
from sklearn.naive_bayes import GaussianNB
model=GaussianNB()
model.fit(X_train,Y_train)
predict=model.predict(X_test)
print("accuracy of naive_bayes is:")
print("{:.0%}".format(accuracy_score(predict,Y_test)))
from sklearn.ensemble import RandomForestClassifier
model=RandomForestClassifier()
model.fit(X_train,Y_train)
predict=model.predict(X_test)
print("accuracy of rdm is:")
print("{:.0%}".format(accuracy_score(predict,Y_test)))





