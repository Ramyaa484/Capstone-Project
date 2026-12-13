# Order Intelligence Capstone

Synthetic end-to-end ML engineering capstone. See the assignment brief for full requirements.

## Part A: first run

From the repository root, activate the virtual environment and install requirements, then run:

```powershell
python data/generate_data.py
python scripts/partA_clean_and_audit.py
```

The generator is copied unchanged from the assignment. The Part A script creates the clean split, training-only IQR outlier flags, imputed copies and `reports/partA_data_audit.md`.
