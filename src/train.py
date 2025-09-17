from sklearn.linear_model import LogisticRegression
import pickle
import pandas as pd

train=pd.read_csv("data/train.csv")
X=train.drop("Species",axis=1)
y=train["Species"]
model=LogisticRegression()
model.fit(X,y)
pickle.dump(model,open("model.pkl","wb"))

