import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("train.csv")

print("First 5 Rows:\n")
print(df.head())

# -------------------------------
# 2. Data Cleaning
# -------------------------------
df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)

print("\nMissing Values After Cleaning:\n")
print(df.isnull().sum())

# -------------------------------
# 3. Convert Labels (0/1 → Dead/Alive)
# -------------------------------
df['Survived'] = df['Survived'].map({0: 'Dead', 1: 'Alive'})

# -------------------------------
# 4. Visualization
# -------------------------------

# 🔹 Graph 1: Survival Count
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count on Titanic")
plt.xlabel("Survival Status")
plt.ylabel("Number of People")
plt.show()

# 🔹 Graph 2: Gender vs Survival
plt.figure(figsize=(6,4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Gender vs Survival")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()

# 🔹 Graph 3: Class vs Survival
plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Passenger Class vs Survival")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()

# 🔹 Graph 4: Age Distribution
plt.figure(figsize=(6,4))
sns.histplot(data=df, x='Age', hue='Survived', bins=20)
plt.title("Age Distribution by Survival")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# 🔹 Graph 5: Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# 🔹 Graph 6: Pie Chart
plt.figure(figsize=(6,6))
df['Survived'].value_counts().plot.pie(autopct='%1.1f%%')
plt.title("Survival Percentage")
plt.ylabel("")
plt.show()

print("\n✅ EDA Completed Successfully!")