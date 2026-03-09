# Diagnostics Readiness & Early Warning (LMIS-inspired)

Portfolio project demonstrating a synthetic, LMIS-inspired diagnostics monitoring workflow:

- facility-level diagnostics readiness scorecard
- early warning ranking of at-risk facilities
- static dashboard published via GitHub Pages (`docs/index.html`)

## Transparence
This repository is a **demonstrator with synthetic data only**.  
The generated dataset is **not real-world operational data** and is only inspired by LMIS / diagnostics readiness concepts for prototyping and communication.

## Project objectives
1. Compute a diagnostics readiness scorecard at facility level.
2. Generate an early warning list for stockout / near-expiry / low-availability risk.
3. Publish a static dashboard with:
- monthly stockout trends (global and by product)
- facility x product heatmap
- top alerts table
- KPI definitions, scoring rules, assumptions and limitations

## Repository structure
```text
.
|-- README.md
|-- .gitignore
|-- scripts/
|   `-- build_dashboard.py
|-- notebooks/
|   |-- diagnostics_scorecard_early_warning.ipynb
|   `-- diagnostics_scorecard_early_warning.py
|-- docs/
|   |-- index.html
|   `-- assets/
|       |-- alerts.csv
|       |-- facility_scores.csv
|       `-- monthly_kpis.csv
`-- data/
    `-- outputs/
        |-- synthetic_lmis_data.csv
        |-- facility_product_kpis.csv
        |-- facility_scores.csv
        |-- monthly_kpis.csv
        `-- alerts.csv
```

## Tech stack
- Python: `pandas`, `numpy`, `plotly`, `datetime`
- No API keys, no server required
- Static export via Plotly HTML snippets + template in `docs/index.html`

## Responsive & cross-platform
- The dashboard is generated as responsive static HTML for mobile, tablet, and desktop.
- `docs/index.html` is **auto-generated** by `scripts/build_dashboard.py` (do not edit manually).
- Mobile behavior:
  - Plotly figures resize on viewport/orientation changes.
  - Top Alerts table keeps all columns with horizontal touch scroll and sticky header.
- Target browsers: recent Chrome, Edge, Firefox, Safari (desktop and mobile).
- Known limits: very old browsers may degrade sticky table headers or smooth resize behavior.

## Quick start (local or Colab)
### Option A: Python script (recommended)
```bash
python scripts/build_dashboard.py
```

This generates:
- `docs/index.html`
- `docs/assets/alerts.csv`
- `docs/assets/facility_scores.csv`
- `docs/assets/monthly_kpis.csv`
- full working outputs in `data/outputs/`

### Option B: Notebook (Google Colab)
1. Open `notebooks/diagnostics_scorecard_early_warning.ipynb` in Colab.
2. (If needed) install dependencies:
   ```python
   !pip -q install pandas numpy plotly
   ```
3. Run all cells end-to-end.

Execution target: **< 3 minutes** on standard Colab runtime.

## Synthetic data design
- 60 facilities (`facility_id`, `facility_name`)
- 6 diagnostics products
- 12 monthly periods (`YYYY-MM`)
- generated columns per `(facility, product, month)`:
  - `stock_on_hand`
  - `consumption`
  - `deliveries`
  - `stockout_flag`
  - `expiry_risk_days`
  - `near_expiry_flag`
  - `functionality_flag` (simulated operational disruptions)

Generation assumptions:
- `consumption` sampled from Poisson with product base rate + facility-level noise.
- `deliveries` correlated with consumption but affected by variability/disruptions.
- inventory dynamic: `stock_t = max(0, stock_{t-1} + deliveries - consumption)`.
- ~12% fragile facilities with less reliable deliveries and more functionality disruptions.
- near-expiry risk becomes more likely with higher stock levels (oversupply effect).

## KPI definitions
### Facility-product level
- `availability_rate`: `% months with stock_on_hand > 0`
- `stockout_rate`: `% months with stock_on_hand == 0`
- `near_expiry_rate`: `% months with near_expiry_flag == 1`
- `avg_days_of_stock`: `mean(stock_on_hand / max(consumption,1) * 30)`

### Facility overall score
`target_days = 30`

`readiness_score (0-100) = 100 * [`
- `0.50 * availability_rate_overall`
- `+ 0.20 * (1 - stockout_rate_overall)`
- `+ 0.15 * (1 - near_expiry_rate_overall)`
- `+ 0.15 * clip(avg_days_of_stock_overall / target_days, 0, 1)`
`]`

### Early warning rules
- `high_risk = True` if:
  - `stockout_rate_overall > 0.25`, or
  - `near_expiry_rate_overall > 0.25`, or
  - `availability_rate_overall < 0.80`
- `risk_score = 0.5*stockout_rate_overall + 0.3*near_expiry_rate_overall + 0.2*(1-availability_rate_overall)`
- ranked descending by `risk_score`

## What-if scenarios (included)
- Baseline
- Scenario A: `-10%` consumption
- Scenario B: `+10%` deliveries

Dashboard shows baseline vs scenario average readiness score.

## Data dictionary
### `data/outputs/synthetic_lmis_data.csv`
- `month`: month period (`YYYY-MM`)
- `facility_id`: unique facility identifier
- `facility_name`: display name
- `region`: synthetic region label
- `product`: diagnostics product name
- `stock_on_hand`: end-of-month stock quantity
- `consumption`: monthly consumption quantity
- `deliveries`: monthly deliveries quantity
- `stockout_flag`: `1` if `stock_on_hand == 0`, else `0`
- `expiry_risk_days`: simulated days to nearest expiry
- `near_expiry_flag`: `1` if `expiry_risk_days < 90`, else `0`
- `functionality_flag`: `1` if functional, `0` if disrupted
- `fragile_facility_flag`: `1` for fragile facility profile
- `days_of_stock`: `(stock_on_hand / max(consumption,1)) * 30`
- `availability_flag`: `1` if available (`stock_on_hand > 0`)

### `data/outputs/facility_product_kpis.csv`
- `facility_id`, `facility_name`, `region`, `product`
- `availability_rate`, `stockout_rate`, `near_expiry_rate`, `avg_days_of_stock`

### `data/outputs/facility_scores.csv`
- `facility_id`, `facility_name`, `region`
- `availability_rate_overall`, `stockout_rate_overall`, `near_expiry_rate_overall`, `avg_days_of_stock_overall`
- `readiness_score`, `risk_score`, `high_risk`, `alert_reason`, `rank`

### `data/outputs/monthly_kpis.csv`
- `month`, `product`, `scope`
- `stockout_rate`, `near_expiry_rate`, `availability_rate`

### `data/outputs/alerts.csv`
- facility-level early warning ranking with `high_risk` and `alert_reason`

## Dashboard and CSV links
- GitHub Pages dashboard (placeholder): `https://<username>.github.io/<repo>/`
- Local dashboard file: [docs/index.html](docs/index.html)
- Public CSV assets:
  - [docs/assets/alerts.csv](docs/assets/alerts.csv)
  - [docs/assets/facility_scores.csv](docs/assets/facility_scores.csv)
  - [docs/assets/monthly_kpis.csv](docs/assets/monthly_kpis.csv)

## GitHub Pages
1. Push repository to GitHub.
2. Open `Settings` -> `Pages`.
3. Under **Build and deployment**:
- Source: `Deploy from a branch`
- Branch: `main`
- Folder: `/docs`
4. Save and wait for deployment.
5. Dashboard URL pattern: `https://<username>.github.io/<repo>/`

## Limitations
- Synthetic data, simplified assumptions, no patient-level outcomes.
- Scores and thresholds are demonstrative and should be calibrated before any operational use.
- What-if analysis is directional simulation, not causal forecasting.
