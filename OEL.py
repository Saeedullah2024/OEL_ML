from ucimlrepo import fetch_ucirepo 
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression , LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score , mean_squared_error , mean_absolute_error , r2_score
from sklearn.model_selection import train_test_split
# fetch dataset 

student_performance = fetch_ucirepo(id=320) 

# data (as pandas dataframes) 
X = student_performance.data.features 
y = student_performance.data.targets 

X = pd.DataFrame(X)
y = pd.DataFrame(y)

X  = X[["studytime" , "absences" , "health" , "internet" , "romantic" , "freetime"]]
y = y.iloc[:, 2]

#Feature Engineering Converting G3 into 0/1 for Pass or Fail
y1 = y.apply(lambda x: 0 if x <= 10 else 1)
print(y.head(5))

X_train , X_test , y_train , y_test = train_test_split(X , y  , train_size=0.8 , random_state=42)

#----Linear Regression For Predicting Marks-----------------
Linear_reg = LinearRegression()
Linear_reg.fit(X_train , y_train)
y_predict = Linear_reg.predict(X_test)


#---------Logistic Regression--------------
X_train1 , X_test1 , y_train1 , y_test1 = train_test_split(X , y1  , train_size=0.8 , random_state=42)

log_reg = LogisticRegression()
log_reg.fit(X_train1 , y_train1)
y_predict1 = log_reg.predict(X_test1)
acc = accuracy_score(y_test1 , y_predict1)
print(acc)

ScoreLin = r2_score(y_test , y_predict)
print(ScoreLin)

