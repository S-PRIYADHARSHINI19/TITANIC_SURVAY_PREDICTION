import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
#data preprocessing
df=pd.read_csv("titanic.csv")

df["Age"].fillna(df["Age"].mean(),inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0],inplace=True)

df=df[["Survived","Pclass","Sex","Age","Fare"]]
df["Sex"]=df["Sex"].map({"male":0,"female":1})
X=df.drop("Survived",axis=1)
y=df["Survived"]

#train test split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=RandomForestClassifier(random_state=42)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
accuracy=accuracy_score(y_test,y_pred)
print(f"Accuracy: {accuracy*100:.2f}%")

#confusion matrix
cm=confusion_matrix(y_test,y_pred)

#plot confusion matrix
plt.figure(figsize=(6,4))
sns.heatmap(cm,annot=True,fmt="d")
plt.title("Confusion matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
