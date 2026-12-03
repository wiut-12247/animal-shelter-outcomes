# Which Shelter Animals Need Extra Help on Arrival?
 
A machine learning project that predicts, when a cat or dog arrives at an animal shelter, whether it is at risk of a **non-live outcome** (euthanasia or death in care), so the shelter can prioritise care for the animals that need it most.
 
**Live app:** https://animal-shelter-outcomes-12247.streamlit.app
 
> The app may be asleep after a period without visitors. If you see a "wake up" button, click it and wait about a minute.
 
Coursework 1 for 6COSC017C Machine Learning and Data Analytics, student ID 12247.
 
---
 
## Project overview
 
- **Data:** OAS – Animal Shelter Pathway, Montgomery County (Maryland), 44,998 records, intakes 2017–2026
- **Task:** binary classification using only information known at intake
- **Models:** Logistic Regression, Random Forest and XGBoost, compared with a time-based split (train 2017–2024, validate 2025, test 2026)
 
## Repository structure
 
```
animal-shelter-outcomes/
├── app/                  Streamlit app (Home.py, pages/, utils.py, model/, requirements.txt)
├── data/raw/             Original CSV from dataMontgomery
├── data/processed/       Cleaned data and feature configuration
├── notebooks/            shelter_outcomes.ipynb (EDA, preparation, training, evaluation)
├── reports/figures/      Charts produced by the notebook
├── pyproject.toml        Project dependencies
├── uv.lock               Locked versions of every dependency
└── LICENSE               MIT licence
```
 
## Setup
 
The project uses **Python 3.11** and [uv](https://docs.astral.sh/uv/).
 
1. Install uv (once per computer).
 
   Windows (PowerShell):
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
   macOS / Linux:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
 
2. Clone the repository and install the dependencies:
```bash
git clone https://github.com/wiut-12247/animal-shelter-outcomes.git
cd animal-shelter-outcomes
uv sync
```
 
## Running the project
 
**Notebook:**
```bash
uv run jupyter notebook
```
Open `notebooks/shelter_outcomes.ipynb` and choose *Run → Run All Cells*.
 
**Streamlit app:**
```bash
uv run streamlit run app/Home.py
```
The app opens at http://localhost:8501.
 
## Data source and licence
 
- **Dataset:** [OAS – Animal Shelter Pathway](https://data.montgomerycountymd.gov/Public-Safety/OAS-Animal-Shelter-Pathway/hsz7-ef2y), Montgomery County Government. Licence: Public Domain.
- **Code:** MIT licence (see `LICENSE`).
 
