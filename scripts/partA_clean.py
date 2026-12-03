"""Run Part A cleaning and write the stage-by-stage audit."""
from pathlib import Path
import pandas as pd

from src.cleaning import clean_orders

ROOT = Path(__file__).resolve().parents[1]
input_file = ROOT / "data" / "orders.csv"
output_file = ROOT / "data" / "cleaned_orders.csv"

raw = pd.read_csv(input_file)
cleaned, audit = clean_orders(raw)
cleaned.to_csv(output_file, index=False)
audit_df = pd.DataFrame(audit)
audit_path = ROOT / "reports" / "partA_cleaning_steps.csv"
audit_df.to_csv(audit_path, index=False)

print(audit_df.to_string(index=False))
print(f"\nSaved cleaned orders: {output_file.relative_to(ROOT)}")
print(f"Saved audit checkpoints: {audit_path.relative_to(ROOT)}")
print("PART A CLEANING: PASS")
