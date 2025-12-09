# MRW Replication: "Mobilizing the Masses"

## Overview
This project is a computational replication of the influential study *"Mobilizing the Masses: Measuring the Effect of Radio on Political Behavior"* (Madestam et al., 2013). The goal was to translate the original Stata-based econometric analysis into a transparent, reproducible Python pipeline. It focuses on identifying the causal effect of media exposure on political participation using historical radio signal data.

## Data
- **Source**: Replication dataset provided by the original authors (Stata `.dta` format).
- **Scope**: County-level voting data, demographic covariates, and radio signal strength measurements from the early 20th century.
- **Processing**: Converted legacy `.dta` files to Pandas DataFrames, handling missing values and variable recoding to match the original specifications.

## Methods
- **Data Engineering**: Built a robust ETL pipeline to merge disparate datasets (census, voting, radio) and align them geographically.
- **Econometric Modeling**:
  - **OLS (Ordinary Least Squares)** with high-dimensional fixed effects.
  - **Cluster-Robust Standard Errors**: Implemented clustered variance estimation to account for spatial correlation in error terms.
- **Libraries**: Utilized `pandas` for manipulation, `statsmodels` and `linearmodels` for advanced regression analysis.

## Results
- **Reproduction**: Successfully replicated the key regression coefficients (Table 2 and Table 3 of the original paper) with high precision, verifying the robustness of the original findings in a modern Python environment.
- **Visualization**: Generated distribution plots and regression result visualizations to provide intuitive insights into the causal claims.

## How to run

### 1. Requirements
- Python 3.9+
- Jupyter Notebook

### 2. Installation
```bash
git clone https://github.com/ben10js/personal-knowledge-rag-agent.git
cd personal-knowledge-rag-agent
pip install -r requirements.txt
```

### 3. Execution
Run the Jupyter Notebooks in order:
1.  `01_data_processing.ipynb`: Cleans and prepares the raw data.
2.  `02_replication_analysis.ipynb`: Runs the regression models and outputs the results.

## What I learned
- **Cross-Language Reproduction**: Learned the nuances of translating Stata's `reghdfe` (high-dimensional fixed effects) into Python's `linearmodels` equivalent.
- **Econometric Precision**: Understood the critical importance of handling standard errors (clustering) correctly to avoid spurious significance in causal inference.
- **Clean Code Architecture**: Refactored a complex "spaghetti code" analysis into a modular, step-by-step pipeline suitable for academic review.
