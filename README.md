# Titanic Survival Prediction using Machine Learning

**Author:** Shravani Rajeev Bhosale

## Overview

This project builds a **Machine Learning model** to predict whether a passenger survived the Titanic disaster. The system performs data preprocessing, visualization, model training, and evaluation using the Titanic dataset.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib

## Dataset

The project uses the **Titanic passenger dataset**, which contains features such as:

* Age
* Sex
* Passenger Class
* Fare
* Embarked Location
* Survival Status

Dataset location:

```
MarvellousTitanicDataset.csv
```

## Machine Learning Model

Algorithm used: **Logistic Regression**

Type of problem: **Binary Classification**

Target variable: **Survived**

* 0 → Passenger did not survive
* 1 → Passenger survived

## Workflow

1. Load dataset
2. Perform data cleaning and preprocessing
3. Generate visualizations
4. Train Logistic Regression model
5. Evaluate model using accuracy and confusion matrix
6. Save trained model

The trained model is saved in:

```
marvelloustitanic.pkl
```

## Running the Project

Install dependencies:

```
pip install -r requirements.txt
```
Run the program 
