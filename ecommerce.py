# E-commerce Sales Analysis Project
# Beginner-friendly Python code

# Step 0: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Optional: make plots look nicer
sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (12,6)

# Step 1: Load the Dataset
# Replace 'online_retail.csv' with your dataset path
df = pd.read_csv('online_retail.csv', encoding='ISO-8859-1')

# Step 2: Inspect the Data
print("First 5 rows:")
print(df.head())
print("\nData Info:")
print(df.info())
print("\nSummary Statistics:")
print(df.describe())

# Step 3: Data Cleaning
# Drop rows with missing CustomerID or Description
df = df.dropna(subset=['CustomerID', 'Description'])

# Remove rows with zero or negative Quantity
df = df[df['Quantity'] > 0]

# Convert InvoiceDate to datetime
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# Step 4: Feature Engineering
# Add a column for TotalPrice
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

# Step 5: Exploratory Data Analysis (EDA)

# 5a. Top 10 Products by Total Sales
top_products = df.groupby('Description')['TotalPrice'].sum().sort_values(ascending=False).head(10)
print("\nTop 10 Products by Sales:")
print(top_products)

# 5b. Monthly Revenue Trend
df['Month'] = df['InvoiceDate'].dt.to_period('M')
monthly_revenue = df.groupby('Month')['TotalPrice'].sum()

# 5c. Sales by Country
country_sales = df.groupby('Country')['TotalPrice'].sum().sort_values(ascending=False).head(10)

# Step 6: Visualizations

# Top 10 Products
plt.figure(figsize=(10,6))
sns.barplot(x=top_products.values, y=top_products.index, palette="viridis")
plt.title("Top 10 Products by Total Sales")
plt.xlabel("Total Sales (£)")
plt.ylabel("Product")
plt.show()

# Monthly Revenue Trend
plt.figure(figsize=(12,6))
monthly_revenue.plot(marker='o')
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue (£)")
plt.xticks(rotation=45)
plt.show()

# Sales by Country
plt.figure(figsize=(10,6))
sns.barplot(x=country_sales.values, y=country_sales.index, palette="magma")
plt.title("Top 10 Countries by Sales")
plt.xlabel("Total Sales (£)")
plt.ylabel("Country")
plt.show()

# Optional: Customer Purchase Frequency
customer_orders = df.groupby('CustomerID')['InvoiceNo'].nunique()
plt.figure(figsize=(10,6))
sns.histplot(customer_orders, bins=30, kde=False)
plt.title("Distribution of Customer Purchase Frequency")
plt.xlabel("Number of Orders")
plt.ylabel("Number of Customers")
plt.show()

# Optional: Scatter plot of Quantity vs UnitPrice
plt.figure(figsize=(10,6))
sns.scatterplot(x='Quantity', y='UnitPrice', data=df)
plt.title("Quantity vs Unit Price")
plt.xlabel("Quantity")
plt.ylabel("Unit Price (£)")
plt.show()
