# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.4
# ---

# %% [markdown]
# # Diagnostics Readiness & Early Warning (LMIS-inspired)
#
# This notebook runs an end-to-end synthetic pipeline:
# 1. Generate synthetic LMIS-inspired data
# 2. Compute diagnostics readiness KPIs
# 3. Build early warning ranking
# 4. Export static dashboard (`docs/index.html`) and CSV outputs
#
# **Transparency note:** all data are synthetic and only for demonstration.

# %%
from pathlib import Path
import sys
import pandas as pd

try:
    from IPython.display import display
except ImportError:  # pragma: no cover
    def display(frame):
        print(frame.to_string(index=False))


def find_repo_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / "scripts" / "build_dashboard.py").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate repository root. Please run the notebook inside the project directory."
    )


REPO_ROOT = find_repo_root(Path.cwd())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

print(f"Repository root: {REPO_ROOT}")

# %% [markdown]
# ## Run full pipeline

# %%
from scripts.build_dashboard import run_pipeline

outputs = run_pipeline(REPO_ROOT)
for name, path in outputs.items():
    print(f"{name}: {path.relative_to(REPO_ROOT)}")

# %% [markdown]
# ## Preview exported data

# %%
facility_scores = pd.read_csv(REPO_ROOT / "docs" / "assets" / "facility_scores.csv")
monthly_kpis = pd.read_csv(REPO_ROOT / "docs" / "assets" / "monthly_kpis.csv")
alerts = pd.read_csv(REPO_ROOT / "docs" / "assets" / "alerts.csv")

print("Facility scores (top 5 by risk)")
display(facility_scores.sort_values("risk_score", ascending=False).head(5))

print("Monthly KPIs (global scope, latest months)")
display(monthly_kpis[monthly_kpis["scope"] == "global"].tail(6))

print("Top alerts (top 10)")
display(alerts.head(10))

# %% [markdown]
# ## Output locations
#
# - Dashboard: `docs/index.html`
# - Public CSVs:
#   - `docs/assets/alerts.csv`
#   - `docs/assets/facility_scores.csv`
#   - `docs/assets/monthly_kpis.csv`
# - Full pipeline outputs:
#   - `data/outputs/`
