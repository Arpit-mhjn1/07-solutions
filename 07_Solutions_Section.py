"""Loan Prediction Problem Dataset — Section 1 & Section 2 Solutions.

Extracted from Google Colab notebook `07 Solutions Section.ipynb`.
"""

try:
    display  # type: ignore[name-defined]
except NameError:
    display = print  # Fallback when running outside IPython/Jupyter/Colab.


# %%
# ==============================================================================
# Section 1 — Task 1
# ==============================================================================

# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]
import kagglehub
from kagglehub import KaggleDatasetAdapter

# Set the path to the file you'd like to load
file_path = "train_u6lujuX_CVtuZ9i.csv"

# Load the latest version using the recommended dataset_load
df = kagglehub.dataset_load(
  KaggleDatasetAdapter.PANDAS,
  "altruistdelhite04/loan-prediction-problem-dataset",
  file_path,
  # Provide any additional arguments like
  # sql_query or pandas_kwargs. See the
  # documenation for more information:
  # https://github.com/Kaggle/kagglehub/blob/main/README.md#kaggledatasetadapterpandas
)

display(df)


# %% Removing Duplicate Rows
# Check the initial number of rows
initial_rows = df.shape[0]

# Drop duplicate rows
df = df.drop_duplicates()

# Check the final number of rows
final_rows = df.shape[0]

print(f"Initial number of rows: {initial_rows}")
print(f"Number of rows after removing duplicates: {final_rows}")
print(f"Removed {initial_rows - final_rows} duplicate rows.")


# %% Handling missing values
# Store the number of rows before dropping NaNs
rows_before = df.shape[0]

# Drop rows with missing values
df_cleaned = df.dropna()

# Get the number of rows after dropping NaNs
rows_after = df_cleaned.shape[0]

print(f"Rows before dropping NaNs: {rows_before}")
print(f"Rows after dropping NaNs: {rows_after}")
print(f"Dropped {rows_before - rows_after} rows containing missing values.")


# %% Display DataFrame before encoding
display(df)


# %% Converting data into numeric quantities
# Map categorical text values to numeric values in df_cleaned
mapping = {'Yes': 1, 'No': 0, 'Y': 1, 'N': 0, 'Graduate': 1, 'Not Graduate': 0, 'Rural': 0, 'Urban': 1}

# Replace values across the entire DataFrame
df_cleaned = df_cleaned.replace(mapping)

# Display the converted dataset to verify changes
display(df_cleaned)


# %% Counting the occurrences of Approved and Not Approved Loan Status
# Count the occurrences of each status in df_cleaned
status_counts = df_cleaned['Loan_Status'].value_counts()

# Display the results clearly
print("Loan Status Counts:")
print(f"Approved (1): {status_counts.get(1, 0)}")
print(f"Not Approved (0): {status_counts.get(0, 0)}")


# %% Average ApplicantIncome and LoanAmount for each Property_Area
# Calculate the average ApplicantIncome and average LoanAmount for each Property_Area
area_averages = df_cleaned.groupby('Property_Area')[['ApplicantIncome', 'LoanAmount']].mean()

# Display the results
print("Average ApplicantIncome and LoanAmount by Property Area:")
print(area_averages)


# %% Top 5 applicants with the highest ApplicantIncome
# Sort the DataFrame by ApplicantIncome in descending order and select the top 5 rows
top_5_applicants = df_cleaned.sort_values(by='ApplicantIncome', ascending=False).head(5)

# Select and display only the requested columns
result = top_5_applicants[['Loan_ID', 'Gender', 'ApplicantIncome', 'Loan_Status']]
print(result)


# %% Average LoanAmount for Credit_History = 1 vs Credit_History = 0
# Calculate the average LoanAmount grouped by Credit_History
credit_averages = df_cleaned.groupby('Credit_History')['LoanAmount'].mean()

# Display the results
print("Average LoanAmount by Credit History:")
print(f"Credit History = 0.0: {credit_averages.get(0.0, 0):.2f}")
print(f"Credit History = 1.0: {credit_averages.get(1.0, 0):.2f}")


# %% TotalIncome and average TotalIncome by Loan_Status
# Create TotalIncome column in df_cleaned
df_cleaned['TotalIncome'] = df_cleaned['ApplicantIncome'] + df_cleaned['CoapplicantIncome']

# Calculate average TotalIncome for approved vs not-approved loans
income_by_status = df_cleaned.groupby('Loan_Status')['TotalIncome'].mean()

# Display results
print("Average TotalIncome by Loan Status:")
print(f"Not Approved (0): {income_by_status.get(0, 0):.2f}")
print(f"Approved (1): {income_by_status.get(1, 0):.2f}")


# %%
# ==============================================================================
# Section 2 — Task 2
# ==============================================================================

# Convert categorical variables into numerical form (One-Hot Encoding)
import pandas as pd

# Identify categorical columns to encode
categorical_cols = ['Gender', 'Dependents', 'Property_Area']

# Filter columns to only those that actually exist in df_cleaned to prevent KeyErrors on re-running
cols_to_encode = [col for col in categorical_cols if col in df_cleaned.columns]

if cols_to_encode:
    # Apply One-Hot Encoding to categorical variables
    df_cleaned = pd.get_dummies(df_cleaned, columns=cols_to_encode, drop_first=True)

    # Convert boolean columns resulting from get_dummies to integers (0 or 1)
    bool_cols = df_cleaned.select_dtypes(include='bool').columns
    df_cleaned[bool_cols] = df_cleaned[bool_cols].astype(int)
else:
    print("Target columns are already encoded or not present in df_cleaned.")

# Display the updated columns and the first few rows of the DataFrame
print("Columns after encoding:", df_cleaned.columns.tolist())
display(df_cleaned)


# %% Drop Loan_ID
# Safely drop Loan_ID column if it is present
if 'Loan_ID' in df_cleaned.columns:
    df_cleaned = df_cleaned.drop(columns=['Loan_ID'])
else:
    print("'Loan_ID' column has already been dropped or does not exist.")

# Display the updated DataFrame to verify
display(df_cleaned)


# %% Scale numerical features using StandardScaler (fit only on training data)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Define features (X) and target (y)
X = df_cleaned.drop(columns=['Loan_Status'])
y = df_cleaned['Loan_Status']

# Split the dataset into train and test sets to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the numerical columns to be scaled
num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'TotalIncome']

# Initialize the StandardScaler
scaler = StandardScaler()

# Fit the scaler ONLY on the training data and transform both train and test sets
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

# Display the first few rows of the scaled training features to verify
display(X_train)


# %% Feature engineering
# 1. Re-calculate or ensure TotalIncome exists (it is already in df_cleaned)
# 2. Create the second feature: Income_to_Loan_Ratio
df_cleaned['Income_to_Loan_Ratio'] = df_cleaned['TotalIncome'] / (df_cleaned['LoanAmount'] + 1)

# Let's also create an additional feature: Loan_Amount_to_Term_Ratio
df_cleaned['Loan_to_Term_Ratio'] = df_cleaned['LoanAmount'] / (df_cleaned['Loan_Amount_Term'] + 1)

# Redefine features (X) and target (y) with the new features included
X = df_cleaned.drop(columns=['Loan_Status'])
y = df_cleaned['Loan_Status']

# Re-split the dataset to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Update the list of numerical columns to scale (including new ones)
num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'TotalIncome', 'Income_to_Loan_Ratio', 'Loan_to_Term_Ratio']

# Initialize and apply StandardScaler
scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

# Display the newly engineered and scaled features
display(X_train[['TotalIncome', 'Income_to_Loan_Ratio', 'Loan_to_Term_Ratio']])


# %% Stratified train-test split
from sklearn.model_selection import train_test_split

# Define features (X) and target (y)
X = df_cleaned.drop(columns=['Loan_Status'])
y = df_cleaned['Loan_Status']

# Perform a stratified train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display the distributions to verify stratification
print("Training target distribution:\n", y_train.value_counts(normalize=True))
print("\nTesting target distribution:\n", y_test.value_counts(normalize=True))


# %% Train model using Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Initialize the Random Forest Classifier
rf_model = RandomForestClassifier(random_state=42, n_estimators=100)

# Train the model
rf_model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = rf_model.predict(X_test)

# Evaluate performance
accuracy = accuracy_score(y_test, y_pred)
print(f"Random Forest Classifier Accuracy: {accuracy:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))


# %% Evaluate model metrics
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, mean_squared_error
import numpy as np

# 1. Basic Metrics: Accuracy and F1-Score
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='binary')

# 2. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# 3. Predicted Probabilities for the positive class (1)
y_prob = rf_model.predict_proba(X_test)[:, 1]

# 4. MSE and RMSE on predicted probabilities
mse = mean_squared_error(y_test, y_prob)
rmse = np.sqrt(mse)

# Displaying the results cleanly
print(f"--- Model Evaluation Metrics ---")
print(f"Accuracy:   {accuracy:.4f}")
print(f"F1-Score:   {f1:.4f}")
print(f"\nConfusion Matrix:\n{cm}")
print(f"\nMSE on predicted probabilities:  {mse:.4f}")
print(f"RMSE on predicted probabilities: {rmse:.4f}")


# %% Plot Confusion Matrix heatmap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Define class labels for visualization
class_names = ['Not Approved (0)', 'Approved (1)']

# Create a heatmap of the confusion matrix
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()
