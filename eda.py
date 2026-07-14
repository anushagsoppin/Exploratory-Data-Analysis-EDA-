import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data.csv")

print("===== First Five Rows =====")
print(df.head())

print("\n===== Dataset Info =====")
print(df.info())

print("\n===== Missing Values =====")
print(df.isnull().sum())

print("\n===== Duplicate Rows =====")
print(df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Save cleaned dataset
df.to_csv("cleaned_data.csv", index=False)

# -----------------------------
# Statistical Summary
# -----------------------------
summary = df.describe()

print("\n===== Statistical Summary =====")
print(summary)

with open("summary_statistics.txt", "w") as f:
    f.write(str(summary))

# -----------------------------
# Histogram
# -----------------------------
plt.figure(figsize=(8,5))
plt.hist(df["Salary"], bins=8)
plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Count")
plt.savefig("histogram.png")
plt.close()

# -----------------------------
# Boxplot
# -----------------------------
plt.figure(figsize=(8,5))
sns.boxplot(y=df["Salary"])
plt.title("Salary Boxplot")
plt.savefig("boxplot.png")
plt.close()

# -----------------------------
# Scatter Plot
# -----------------------------
plt.figure(figsize=(8,5))
plt.scatter(df["Experience"], df["Salary"])
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.title("Experience vs Salary")
plt.savefig("scatter_plot.png")
plt.close()

# -----------------------------
# Pair Plot
# -----------------------------
sns.pairplot(df)
plt.savefig("pairplot.png")
plt.close()

# -----------------------------
# Correlation Heatmap
# -----------------------------
plt.figure(figsize=(7,5))

corr = df.select_dtypes(include="number").corr()

sns.heatmap(corr,
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.close()

print("\nEDA Completed Successfully!")

print("\nGenerated Files:")
print("✔ cleaned_data.csv")
print("✔ summary_statistics.txt")
print("✔ histogram.png")
print("✔ boxplot.png")
print("✔ scatter_plot.png")
print("✔ pairplot.png")
print("✔ correlation_heatmap.png")