import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier


## Load dataset
df = pd.read_csv('loan_dataset.csv')
df.head()


# drop unnecessary columns
if 'Loan_ID' in df.columns:
    df.drop(columns=['Loan_ID'], inplace=True)

# Feature and target variables
X = df.drop(columns=['Loan_Status'])
y = df['Loan_Status']


# Identify numerical and categorical columns
num_col = X.select_dtypes(include=[np.int64, np.float64]).columns
cat_col = X.select_dtypes(include=['object']).columns

print("Numerical columns:", num_col)
print("Categorical columns:", cat_col)

# Preprocessing
num_pip = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]
)

cat_pip = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('scaler', OneHotEncoder(handle_unknown='ignore'))
    ]
)

preprocess = ColumnTransformer(
    transformers=[
        ('num', num_pip, num_col),
        ('cat', cat_pip, cat_col)
    ]
)

model = RandomForestClassifier(
    n_estimators=30000,
    max_depth=5,
    min_samples_split=5,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)

final_pipeline = Pipeline(
    steps=[
        ('preprocess', preprocess),
        ('model', model)
    ]
)

# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

final_pipeline.fit(X_train, y_train)

# Evaluate metrics

y_test_pred = final_pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_test_pred)
print("Accuracy: ", accuracy)

print(classification_report(y_test, y_test_pred))

cm = confusion_matrix(y_test, y_test_pred)
print("Confusion matrix: ", cm)

# Save the model
with open('loan_status_prediction.pkl', 'wb') as file:
    pickle.dump(final_pipeline, file)     