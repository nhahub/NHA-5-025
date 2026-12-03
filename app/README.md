# Fault type classifier (Flask + HTML)

Structure
- app.py              Flask backend (API + serves the page)
- predictor.py        pure-Python LightGBM predictor (exported from the notebook)
- public/index.html   frontend
- model/              model.json and samples.json from Databricks
- requirements.txt    only Flask

Run locally
    python -m venv .venv && source .venv/bin/activate   (Windows: .venv\Scripts\activate)
    pip install -r requirements.txt
    python app.py          -> http://127.0.0.1:5000

Deploy to Vercel
    npm i -g vercel
    vercel login
    vercel                 (first run: answer the prompts, creates a preview)
    vercel --prod          (gives the public https://<project>.vercel.app link)
