# BERT Mental Health Classifier — Quarterly Retrain Pipeline
### Localhost / Windows Docker Desktop Version

---

## Project Structure

```
bert_retrain_pipeline/
├── Dockerfile                     ← GPU image
├── docker-compose.yml             ← Airflow + Postgres + GPU 
├── docker-engine-config.json      ← Paste into Docker Desktop → Settings → Engine
├── .env                           ← Fill in AWS keys + AIRFLOW_UID
├── dags/
│   ├── bert_retrain_dag.py        ← Airflow DAG
│   └── src/
│       ├── preprocessing.py       ← cleaning_pipeline
│       └── dataset.py             ← MentalHealthDataset
├── data/                          ← Put your CSV files here
│   ├── mental_heath_unbanlanced.csv
│   └── mental_health_combined_test.csv
└── logs/                          ← Auto-created by Airflow
```


