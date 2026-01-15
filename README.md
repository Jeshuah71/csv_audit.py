# CSV Audit Report (Python)

Generate an HTML data quality report for any CSV: missingness, inferred types, numeric stats, top categories, and issue flags.

## Run
python csv_audit.py your_file.csv --out report.html

## Options
--top 15        # top values per column
--sample 8000   # median estimate sample size
--max-rows 200000
