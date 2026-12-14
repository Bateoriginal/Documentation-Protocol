# Local Data Directory (Not Tracked in Git)

Place your local macroeconomic and customer target files here. All `*.csv`, `*.xlsx`, and `*.parquet` files are gitignored by default.

Expected layout for the starter profiles under `profiles/`:

```text
data/
├── macro/
│   └── all_macro_indicators.csv      # Monthly (or higher-frequency) macro series with a `date` column
└── targets/
    ├── walmart_quarterly.csv         # SEC EDGAR format (`period_end`, `revenue_usd`)
    ├── target_quarterly.csv          # Two-column CSV (`Date`, revenue)
    ├── costco_quarterly.csv          # Two-column CSV (`Date`, revenue)
    └── example_monthly.csv           # Generic CSV (`date`, `revenue`) for monthly/weekly data
```
