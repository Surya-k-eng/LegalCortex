# LegalCortex

Local legal-assistant app for the IIT Kanpur Applied AI assignment.

## Setup
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

## Run
streamlit run app.py

## Reset demo
Remove-Item -Recurse -Force storage
