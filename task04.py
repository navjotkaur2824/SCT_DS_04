import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# 1️⃣ Load dataset
df = pd.read_excel("US_Accidents_Sample.xlsx")

# 2️⃣ Data Preprocessing
# Encode categorical variables
le = LabelEncoder()
df['Weather_Condition'] = le.fit_transform(df['Weather_Condition'])
df['Sunrise_Sunset'] = le.fit_transform(df['Sunrise_Sunset'])
df['State'] = le.fit_transform(df['State'])

# Drop ID, Start_Time, End_Time (not useful for model)
df_model = df.drop(columns=["ID","Start_Time","End_Time"])

# 3️⃣ Features & Target
X = df_model.drop("Severity", axis=1)
y = df_model["Severity"]

# 4️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5️⃣ Train Decision Tree Classifier
clf = DecisionTreeClassifier(max_depth=6, random_state=42)
clf.fit(X_train, y_train)

# 6️⃣ Predictions
y_pred = clf.predict(X_test)

# 7️⃣ Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 8️⃣ Visualization
plt.figure(figsize=(20,10))
plot_tree(clf, filled=True, feature_names=X.columns, class_names=[str(c) for c in sorted(y.unique())], rounded=True)
plt.show()

# 9️⃣ Correlation Heatmap
plt.figure(figsize=(12,6))
sns.heatmap(df_model.corr(), annot=False, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()
