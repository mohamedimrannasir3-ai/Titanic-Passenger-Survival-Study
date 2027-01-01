import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

==========================================

TITANIC PASSENGER SURVIVAL STUDY

==========================================

print("=" * 50)
print("TITANIC PASSENGER SURVIVAL STUDY")
print("=" * 50)

Load Titanic dataset

url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

try:
df = pd.read_csv(url)
print("\nDataset loaded successfully!")
except Exception:
print("\nCould not download dataset.")
print("Please place titanic.csv in the project folder.")
df = pd.read_csv("titanic.csv")

Display first records

print("\nFirst 5 Passenger Records:")
print(df.head())

Dataset information

print("\nDataset Information:")
print(df.info())

Statistical summary

print("\nStatistical Summary:")
print(df.describe())

Check missing values

print("\nMissing Values:")
print(df.isnull().sum())

Clean missing values

df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(
df["embarked"].mode()[0]
)

Survival analysis

print("\nSurvival Count:")
print(df["survived"].value_counts())

survival_rate = df["survived"].mean() * 100

print("\nOverall Survival Rate:")
print(f"{survival_rate:.2f}%")

Survival by gender

print("\nSurvival by Gender:")
print(df.groupby("sex")["survived"].mean() * 100)

Survival by passenger class

print("\nSurvival by Passenger Class:")
print(df.groupby("class")["survived"].mean() * 100)

Average age of passengers

print("\nAverage Passenger Age:")
print(df["age"].mean())

Survival by embarkation location

print("\nSurvival by Embarkation:")
print(df.groupby("embarked")["survived"].mean() * 100)

==========================================

DATA VISUALIZATION

==========================================

1. Survival Count Chart

plt.figure(figsize=(7, 5))
df["survived"].value_counts().sort_index().plot(
kind="bar"
)
plt.title("Titanic Passenger Survival Count")
plt.xlabel("Survival (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig("survival_count.png")
plt.show()

2. Survival by Gender

plt.figure(figsize=(7, 5))
df.groupby("sex")["survived"].mean().plot(
kind="bar"
)
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("survival_gender.png")
plt.show()

3. Survival by Passenger Class

plt.figure(figsize=(7, 5))
df.groupby("pclass")["survived"].mean().plot(
kind="bar"
)
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("survival_class.png")
plt.show()

4. Passenger Age Distribution

plt.figure(figsize=(7, 5))
plt.hist(df["age"], bins=20)
plt.title("Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig("age_distribution.png")
plt.show()

==========================================

FINAL CONCLUSION

==========================================

print("\n" + "=" * 50)
print("PROJECT ANALYSIS COMPLETED")
print("=" * 50)

print("Total Passengers:", len(df))
print("Survival Rate:", round(survival_rate, 2), "%")
print("Average Age:", round(df["age"].mean(), 2))

print("\nKey Findings:")
print("- Passenger survival varied by gender.")
print("- Passenger class was associated with survival.")
print("- Age distribution provides additional insights.")

print("\nTitanic Passenger Survival Study Completed!")
