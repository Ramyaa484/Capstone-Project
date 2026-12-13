
import os
import subprocess
import sys
from pathlib import Path

# Locate the project root
ROOT = Path(__file__).resolve().parents[1]

env = os.environ.copy()
env["PYTHONPATH"] = str(ROOT)

# Step 1: Run data cleaning and audit
subprocess.run(
    [sys.executable, "scripts/partA_clean_and_audit.py"],
    cwd=ROOT,
    env=env,
    check=True
)

# Step 2: Run statistical analysis
result = subprocess.run(
    [sys.executable, "scripts/partA_statistical_analysis.py"],
    cwd=ROOT,
    env=env,
    capture_output=True,
    text=True,
    check=True
)

print(result.stdout)

# Step 3: Append statistical results to the report
report_path = ROOT / "reports" / "partA_data_audit.md"

with report_path.open("a", encoding="utf-8") as report:
    report.write("\n\n## Statistical Analysis\n\n")
    report.write("```text\n")
    report.write(result.stdout)
    report.write("\n```\n")

print("\nComplete Part A report generated successfully.")
