from sklearn.model_selection import train_test_split
import pandas as pd

iris=pd.read_csv("data/iris.csv")
train,test=train_test_split(iris,test_size=0.2,random_state=42)
train.to_csv("data/train.csv",index=False)
test.to_csv("data/test.csv",index=False)