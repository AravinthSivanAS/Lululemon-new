import pandas as pd
from pathlib import Path

# Define project root
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Define paths
DATA_PATH = PROJECT_DIR / "Data" / "weekly_sales_forecasting.xlsx"

OUTPUT_DIR = PROJECT_DIR / "Data" / "processed"

# Create processed folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original dataset
df = pd.read_excel(DATA_PATH)

print("Original dataset shape:", df.shape)

# Convert week column to datetime
df["week_start_date"] = pd.to_datetime(df["week_start_date"])
# Aggregate sales at subclass level
subclass_sales = (
    df.groupby([
        "week_start_date",
        "store_id",
        "subclass_id",
        "subclass_name"
    ])["units_sold"]
    .sum(min_count=1)
    .reset_index()
)

# Display aggregated data
print("\nSubclass dataset:")
print(subclass_sales.head())

print("\nSubclass dataset shape:", subclass_sales.shape)

# Save subclass dataset
subclass_sales.to_csv(
    OUTPUT_DIR / "subclass_sales.csv",
    index=False
)
# Aggregate sales at class level
class_sales = (
    df.groupby([
        "week_start_date",
        "store_id",
        "class_id",
        "class_name"
    ])["units_sold"]
    .sum(min_count=1)
    .reset_index()
)

print("\nClass dataset:")
print(class_sales.head())
print("Class dataset shape:", class_sales.shape)

# Save class dataset
class_sales.to_csv(
    OUTPUT_DIR / "class_sales.csv",
    index=False
)
# Aggregate sales at department level
department_sales = (
    df.groupby([
        "week_start_date",
        "store_id",
        "department_id",
        "department_name"
    ])["units_sold"]
    .sum(min_count=1)
    .reset_index()
)

print("\nDepartment dataset:")
print(department_sales.head())
print("Department dataset shape:", department_sales.shape)

# Save department dataset
department_sales.to_csv(
    OUTPUT_DIR / "department_sales.csv",
    index=False
)
# Aggregate sales at division level
division_sales = (
    df.groupby([
        "week_start_date",
        "store_id",
        "division_id",
        "division_name"
    ])["units_sold"]
    .sum(min_count=1)
    .reset_index()
)

print("\nDivision dataset:")
print(division_sales.head())
print("Division dataset shape:", division_sales.shape)

# Save division dataset
division_sales.to_csv(
    OUTPUT_DIR / "division_sales.csv",
    index=False
)