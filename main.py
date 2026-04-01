import pandas as pd



df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print(df.head())
print(df.info())



# DATA CLEANING
# Convert TotalCharges to numeric

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Drop missing values
df = df.dropna()

# Clean and convert target column
df['Churn'] = df['Churn'].str.strip()
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Drop unnecessary column
df = df.drop('customerID', axis=1)

print(df.head())


df = pd.get_dummies(df, drop_first=True)




X = df.drop('Churn', axis=1)
y = df['Churn']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# FEATURE SCALING

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)


#  PREDICTION

y_pred = model.predict(X_test)

print("Sample Predictions:", y_pred[:10])



# .ACCURACY

from sklearn.metrics import accuracy_score

print("Accuracy:", accuracy_score(y_test, y_pred))



from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()



from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))




# EXTRA VISUALIZATIONS



import matplotlib.pyplot as plt
import seaborn as sns

sns.countplot(x=y)
plt.title("Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()



plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()



sns.boxplot(x=y, y=df['MonthlyCharges'])
plt.title("Monthly Charges vs Churn")
plt.show()

plt.savefig("churn_distribution.png")


plt.savefig("confusion_matrix.png")