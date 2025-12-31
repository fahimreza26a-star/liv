# Liver Cirrhosis Research — Streamlit App

This Streamlit app converts the analysis from the notebook into an interactive web app.

Quick start:

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Run the app:

```bash
streamlit run app.py
```

3. In the sidebar upload your `liver_cirrhosis.csv` (or enter the local path) and select the target column and models to run.

Notes:
- The app supports optional balancing via SMOTE or random undersampling.
- It trains selected models and shows accuracy, confusion matrices, and classification reports.
