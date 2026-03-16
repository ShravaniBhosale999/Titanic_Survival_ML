import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix


#--------------------------------------------------------
#   Function name : LoadPreservedModel
#--------------------------------------------------------

def LoadPreservedModel(filename):

    loaded_model = joblib.load(filename)

    print("Model successfully loaded")

    return loaded_model


#--------------------------------------------------------
#   Function name : PreserveModel
#--------------------------------------------------------

def PreserveModel(model,filename):

    joblib.dump(model,filename)

    print("Model preserved successfully with name :",filename)


#--------------------------------------------------------
#   Function name : VisualizeTitanicData
#--------------------------------------------------------

def VisualizeTitanicData(df):

    print("\nGenerating visualizations...")

    plt.figure()
    sns.countplot(x="Survived", data=df)
    plt.title("Survival Count")
    plt.show()

    if "Sex" in df.columns:
        plt.figure()
        sns.countplot(x="Sex", hue="Survived", data=df)
        plt.title("Survival based on Gender")
        plt.show()

    if "Pclass" in df.columns:
        plt.figure()
        sns.countplot(x="Pclass", hue="Survived", data=df)
        plt.title("Survival based on Passenger Class")
        plt.show()

    if "Age" in df.columns:
        plt.figure()
        sns.histplot(df["Age"], bins=30, kde=True)
        plt.title("Age Distribution")
        plt.show()

    if "Fare" in df.columns:
        plt.figure()
        sns.histplot(df["Fare"], bins=30, kde=True)
        plt.title("Fare Distribution")
        plt.show()


#--------------------------------------------------------
#   Function name : TrainTitanicModel
#--------------------------------------------------------

def TrainTitanicModel(df):

    X = df.drop("Survived", axis=1)
    Y = df["Survived"]

    print("\nFeatures :")
    print(X.head())

    print("\nLabels :")
    print(Y.head())

    print("Shape of X :",X.shape)
    print("Shape of Y :",Y.shape)

    X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

    print("X_train shape :",X_train.shape)
    print("X_test shape :",X_test.shape)
    print("Y_train shape :",Y_train.shape)
    print("Y_test shape :",Y_test.shape)

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train,Y_train)

    print("Model trained successfully")

    print("\nIntercept of model :")
    print(model.intercept_)

    print("\nCoefficient of model")
    for feature,coef in zip(X.columns, model.coef_[0]):
        print(feature," :",coef)

    PreserveModel(model,"marvelloustitanic.pkl")

    loaded_model = LoadPreservedModel("marvelloustitanic.pkl")

    Y_pred = loaded_model.predict(X_test)

    accuracy = accuracy_score(Y_pred,Y_test)

    print("Accuracy is :",accuracy)

    cm = confusion_matrix(Y_pred,Y_test)

    print("Confusion matrix is :")
    print(cm)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.show()


#--------------------------------------------------------
#   Function name : DisplayInfo
#--------------------------------------------------------

def DisplayInfo(title):

    print("\n" + "="*70)
    print(title)
    print("="*70)


#--------------------------------------------------------
#   Function name : ShowData
#--------------------------------------------------------

def ShowData(df,message):

    DisplayInfo(message)

    print("\nFirst 5 rows of dataset")
    print(df.head())

    print("\nShape of dataset")
    print(df.shape)

    print("\nColumn names :")
    print(df.columns.tolist())

    print("\nMissing values in each column")
    print(df.isnull().sum())


#--------------------------------------------------------
#   Function name : CleanTitanicData
#--------------------------------------------------------

def CleanTitanicData(df):

    DisplayInfo("Step 2 : Original Data")
    print(df.head())

    drop_columns = ["Passengerid","zero","Name","Cabin"]
    existing_columns = [col for col in drop_columns if col in df.columns]

    print("\nColumns to be dropped :")
    print(existing_columns)

    df = df.drop(columns = existing_columns)

    DisplayInfo("Step 2 : Data after columns removal")
    print(df.head())

    if "Age" in df.columns:
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
        df["Age"].fillna(df["Age"].median(), inplace=True)

    if "Fare" in df.columns:
        df["Fare"] = pd.to_numeric(df["Fare"], errors="coerce")
        df["Fare"].fillna(df["Fare"].median(), inplace=True)

    if "Embarked" in df.columns:
        df["Embarked"] = df["Embarked"].astype(str).str.strip()
        df["Embarked"] = df["Embarked"].replace(['nan','None',''],np.nan)
        df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

    if "Sex" in df.columns:
        df["Sex"] = pd.to_numeric(df["Sex"], errors="coerce")

    df = pd.get_dummies(df,columns=["Embarked"],drop_first=True)

    for col in df.columns:
        if df[col].dtype == bool:
            df[col] = df[col].astype(int)

    print("\nData after preprocessing")
    print(df.head())

    return df


#--------------------------------------------------------
#   Function name : MarvellousTitanicLogistic
#--------------------------------------------------------

def MarvellousTitanicLogistic(DataPath):

    DisplayInfo("Step 1 : Loading the dataset")

    df = pd.read_csv(DataPath)

    ShowData(df,"Initial dataset")

    VisualizeTitanicData(df)

    df = CleanTitanicData(df)

    TrainTitanicModel(df)


#--------------------------------------------------------
#   main
#--------------------------------------------------------

def main():

    MarvellousTitanicLogistic("MarvellousTitanicDataset.csv")


if __name__ == "__main__":

    main()