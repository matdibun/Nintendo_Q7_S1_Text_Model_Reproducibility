# Nintendo IC-PBL / Big Data Analytics
**Q7 + S1 Supplementary TF-IDF, LSI/SVD, NMF Model Package** (23 Nov 2026)

## Folder Structure
- `src/` — Python script and input CSV datasets
- `output/` — Generated CSV tables and figure (moved here after running the script)

## Research Unit and Screening
- Raw exports: Q7 (`248` document rows) + S1 (`63` document rows) = `311` combined rows
- Deduplicated US applications: `172` unique US application IDs (deduplicated across A1/B2 and Q7/S1 exports)
- Reconciled master decisions: `113` Include, `58` Exclude, `1` Borderline
- Strict analytical corpus: `112` applications (`Strict-map eligibility == "YES"`), with one historical Include (`16/860,616`) placed on hold and one unresolved Borderline (`15/966,095`) excluded
- Scope note: The Q7/S1 dataset is intentionally retained for this supplementary package; claim-reviewed domain labels in the audit remain unchanged

## Quick Start
1. Open the project folder in VS Code or a terminal and install dependencies:
   ```bash
   python -m pip install pandas scikit-learn matplotlib
