"""
Runs every 3 months. Linear pipeline:
  1. Load & clean data
  2. Detect data drift
  3. Retrain DistilBERT
  4. Evaluate & promote
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}

with DAG(
    dag_id="distilbert_mental_health_quarterly_retrain",
    description="Quarterly retrain of DistilBERT mental-health classifier",
    schedule_interval="0 0 1 */3 *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["nlp", "distilbert", "mental-health", "mlops"],
) as dag:

    # Model config
    MODEL_NAME = "distilbert-base-uncased" # for change model

    # Helper: get latest model version by stage
    def _get_latest_version_by_stage(client, model_name: str, stage: str):
        versions = client.search_model_versions(
            filter_string=f"name='{model_name}'",
            order_by=["version_number DESC"],
        )
        for v in versions:
            if v.current_stage == stage:
                return v
        return None

    # Load & clean data
    def load_and_clean_data(**ctx):
        import pandas as pd
        import sys, os
        sys.path.insert(0, "/opt/airflow/dags/src")
        from preprocessing import cleaning_pipeline

        train_path = os.environ.get(
            "MENTAL_HEALTH_TRAIN_CSV", "/opt/airflow/data/mental_heath_unbanlanced.csv"
        )
        df = pd.read_csv(train_path)
        cleaned = cleaning_pipeline(df)
        out_path = "/tmp/cleaned_train.parquet"
        cleaned.to_parquet(out_path, index=False)
        ctx["ti"].xcom_push(key="cleaned_path", value=out_path)
        ctx["ti"].xcom_push(key="n_rows", value=len(cleaned))
        print(f"Cleaned dataset saved → {out_path}  ({len(cleaned)} rows)")

    load_task = PythonOperator(
        task_id="load_and_clean_data",
        python_callable=load_and_clean_data,
    )

    # Detect data drift 
    def detect_drift(**ctx):
        import pandas as pd
        import os
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset

        cleaned_path = ctx["ti"].xcom_pull(key="cleaned_path", task_ids="load_and_clean_data")
        current_df = pd.read_parquet(cleaned_path)

        ref_path = os.environ.get(
            "REFERENCE_DATA_PATH", "/opt/airflow/data/reference_train.parquet"
        )

        if not os.path.exists(ref_path):
            print("No reference data — first run, skipping drift check.")
            ctx["ti"].xcom_push(key="drift_detected", value=False)
            ctx["ti"].xcom_push(key="drift_share", value=0.0)
            return

        ref_df = pd.read_parquet(ref_path)
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df[["text"]], current_data=current_df[["text"]])

        report_path = "/tmp/drift_report.html"
        report.save_html(report_path)
        result = report.as_dict()

        drift_detected = result["metrics"][0]["result"]["dataset_drift"]
        share = result["metrics"][0]["result"]["share_of_drifted_columns"]
        print(f"Data drift detected: {drift_detected}  (share={share:.2%})")

        ctx["ti"].xcom_push(key="drift_detected",   value=drift_detected)
        ctx["ti"].xcom_push(key="drift_share",       value=share)
        ctx["ti"].xcom_push(key="drift_report_path", value=report_path)

    drift_task = PythonOperator(
        task_id="detect_data_drift",
        python_callable=detect_drift,
    )

    # Retrain DistilBERT
    def retrain_model(**ctx):
        import os, mlflow, mlflow.pytorch
        import pandas as pd
        import torch
        import torch.optim as optim
        from torch.utils.data import DataLoader
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, f1_score
        import sys
        sys.path.insert(0, "/opt/airflow/dags/src")
        from dataset import MentalHealthDataset

        MLFLOW_URI       = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        REGISTERED_MODEL = os.environ.get("MLFLOW_MODEL_NAME", "distilbert-mental-health")
        N_EPOCHS         = int(os.environ.get("RETRAIN_EPOCHS", "2"))
        BATCH_SIZE       = int(os.environ.get("RETRAIN_BATCH_SIZE", "16"))
        LR               = float(os.environ.get("RETRAIN_LR", "2e-5"))
        MAX_LEN          = int(os.environ.get("RETRAIN_MAX_LEN", "128"))
        SEED             = 42

        # MLflow: restore soft-deleted experiment if needed
        mlflow.set_tracking_uri(MLFLOW_URI)
        _exp_name = "distilbert-mental-health-retrain"
        _client   = mlflow.tracking.MlflowClient()
        _deleted  = _client.search_experiments(
            view_type=mlflow.entities.ViewType.DELETED_ONLY,
            filter_string=f"name = '{_exp_name}'",
        )
        if _deleted:
            _client.restore_experiment(_deleted[0].experiment_id)
            print(f"Restored deleted MLflow experiment '{_exp_name}' ✅")
        mlflow.set_experiment(_exp_name)

        # Verify AWS credentials
        aws_key = os.environ.get("AWS_ACCESS_KEY_ID", "")
        if not aws_key or "your_real" in aws_key or aws_key.startswith("AKIA..."):
            raise ValueError(
                "AWS_ACCESS_KEY_ID not set. Update .env with real credentials."
            )
        print(f"AWS credentials loaded ✅ (key: {aws_key[:8]}...)")

        # Device
        device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        use_pin  = torch.cuda.is_available()
        print(f"Training device : {device}")
        print(f"GPU             : {gpu_name}")
        if torch.cuda.is_available():
            vram = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
            print(f"VRAM            : {vram} GB")
            print(f"Model           : {MODEL_NAME} (~2GB VRAM, batch={BATCH_SIZE})")

        # Data
        cleaned_path = ctx["ti"].xcom_pull(key="cleaned_path", task_ids="load_and_clean_data")
        df = pd.read_parquet(cleaned_path)
        X, y = df["text"], df["status_id"]
        x_train, x_val, y_train, y_val = train_test_split(
            X, y, test_size=0.1, stratify=y, random_state=SEED
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        train_loader = DataLoader(
            MentalHealthDataset(x_train.tolist(), y_train.tolist(), tokenizer, MAX_LEN),
            batch_size=BATCH_SIZE, shuffle=True,
            num_workers=0, pin_memory=use_pin,
        )
        val_loader = DataLoader(
            MentalHealthDataset(x_val.tolist(), y_val.tolist(), tokenizer, MAX_LEN),
            batch_size=BATCH_SIZE,
            num_workers=0, pin_memory=use_pin,
        )
        print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

        # Warm start: load Production model if available
        is_warm = False
        try:
            prod_ver = _get_latest_version_by_stage(_client, REGISTERED_MODEL, "Production")
            if prod_ver:
                model = mlflow.pytorch.load_model(
                    f"models:/{REGISTERED_MODEL}/Production"
                ).to(device)
                is_warm = True
                print(f"Warm start: loaded Production v{prod_ver.version} ✅")
            else:
                raise Exception("No Production version yet")
        except Exception as e:
            print(f"Cold start: loading {MODEL_NAME} ({e})")
            model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME, num_labels=4
            ).to(device)

        if is_warm:
            N_EPOCHS = max(2, N_EPOCHS - 2)
            print(f"Warm start → reduced epochs to {N_EPOCHS}")

        optimizer   = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        drift_share = ctx["ti"].xcom_pull(key="drift_share", task_ids="detect_data_drift") or 0.0
        f1          = 0.0

        with mlflow.start_run(run_name=f"quarterly_retrain_{ctx['ds_nodash']}") as run:
            mlflow.log_params({
                "model_base":    MODEL_NAME,
                "n_epochs":      N_EPOCHS,
                "batch_size":    BATCH_SIZE,
                "learning_rate": LR,
                "max_len":       MAX_LEN,
                "train_rows":    len(x_train),
                "val_rows":      len(x_val),
                "drift_share":   drift_share,
                "warm_start":    is_warm,
                "device":        str(device),
                "gpu_name":      gpu_name,
                "num_workers":   0,
            })

            best_val_loss = float("inf")
            best_state    = None

            for epoch in range(N_EPOCHS):
                print(f"\n── Epoch {epoch+1}/{N_EPOCHS} starting ──")

                # Train
                model.train()
                train_loss = 0.0
                for i, batch in enumerate(train_loader):
                    optimizer.zero_grad()
                    out = model(
                        batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        labels=batch["labels"].to(device),
                    )
                    out.loss.backward()
                    optimizer.step()
                    train_loss += out.loss.item()
                    if (i + 1) % 100 == 0:
                        print(f"  [train] batch {i+1}/{len(train_loader)}  "
                              f"loss={out.loss.item():.4f}")

                # Validate
                model.eval()
                val_loss, all_preds, all_labels = 0.0, [], []
                with torch.no_grad():
                    for batch in val_loader:
                        out = model(
                            batch["input_ids"].to(device),
                            attention_mask=batch["attention_mask"].to(device),
                            labels=batch["labels"].to(device),
                        )
                        val_loss += out.loss.item()
                        all_preds.extend(torch.argmax(out.logits, dim=1).cpu().numpy())
                        all_labels.extend(batch["labels"].numpy())

                avg_train = train_loss / len(train_loader)
                avg_val   = val_loss   / len(val_loader)
                acc = accuracy_score(all_labels, all_preds)
                f1  = f1_score(all_labels, all_preds, average="macro")

                print(f"Epoch {epoch+1}/{N_EPOCHS}  "
                      f"train_loss={avg_train:.4f}  "
                      f"val_loss={avg_val:.4f}  "
                      f"acc={acc:.4f}  "
                      f"macro_f1={f1:.4f}")

                mlflow.log_metrics({
                    "train_loss":   avg_train,
                    "val_loss":     avg_val,
                    "val_accuracy": acc,
                    "val_macro_f1": f1,
                }, step=epoch)

                if avg_val < best_val_loss:
                    best_val_loss = avg_val
                    best_state    = {k: v.cpu() for k, v in model.state_dict().items()}

            model.load_state_dict(best_state)
            mlflow.log_metric("best_val_loss", best_val_loss)

            drift_report = ctx["ti"].xcom_pull(
                key="drift_report_path", task_ids="detect_data_drift"
            )
            if drift_report and os.path.exists(drift_report):
                mlflow.log_artifact(drift_report, artifact_path="drift")

            print("Uploading model to MLflow (S3 artifact store)...")
            mlflow.pytorch.log_model(
                model,
                artifact_path="model",
                registered_model_name=REGISTERED_MODEL,
                await_registration_for=300,
            )
            print("Model uploaded ✅")

            ctx["ti"].xcom_push(key="new_run_id", value=run.info.run_id)
            ctx["ti"].xcom_push(key="new_val_f1", value=f1)
            print(f"Run complete → run_id={run.info.run_id}")

    retrain_task = PythonOperator(
        task_id="retrain_model",
        python_callable=retrain_model,
        execution_timeout=timedelta(hours=4),
    )

    # Evaluate & promote
    def evaluate_and_promote(**ctx):
        import os, mlflow
        import pandas as pd
        import torch
        from torch.utils.data import DataLoader
        from transformers import AutoTokenizer
        from sklearn.metrics import f1_score
        import sys
        sys.path.insert(0, "/opt/airflow/dags/src")
        from preprocessing import cleaning_pipeline
        from dataset import MentalHealthDataset

        MLFLOW_URI       = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        REGISTERED_MODEL = os.environ.get("MLFLOW_MODEL_NAME", "distilbert-mental-health")
        TEST_CSV         = os.environ.get(
            "MENTAL_HEALTH_TEST_CSV", "/opt/airflow/data/mental_health_combined_test.csv"
        )

        mlflow.set_tracking_uri(MLFLOW_URI)
        client  = mlflow.tracking.MlflowClient()
        device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_pin = torch.cuda.is_available()

        new_run_id  = ctx["ti"].xcom_pull(key="new_run_id", task_ids="retrain_model")
        tokenizer   = AutoTokenizer.from_pretrained(MODEL_NAME)
        test_df     = cleaning_pipeline(pd.read_csv(TEST_CSV))
        test_loader = DataLoader(
            MentalHealthDataset(
                test_df["text"].tolist(), test_df["status_id"].tolist(), tokenizer
            ),
            batch_size=32,
            num_workers=0,
            pin_memory=use_pin,
        )

        def score_model(model):
            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for batch in test_loader:
                    out = model(
                        batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                    )
                    all_preds.extend(torch.argmax(out.logits, 1).cpu().numpy())
                    all_labels.extend(batch["labels"].numpy())
            return f1_score(all_labels, all_preds, average="macro")

        new_model = mlflow.pytorch.load_model(f"runs:/{new_run_id}/model").to(device)
        new_f1    = score_model(new_model)
        print(f"New model test macro-F1: {new_f1:.4f}")

        prod_f1 = 0.0
        try:
            prod_ver = _get_latest_version_by_stage(client, REGISTERED_MODEL, "Production")
            if prod_ver:
                prod_model = mlflow.pytorch.load_model(
                    f"models:/{REGISTERED_MODEL}/Production"
                ).to(device)
                prod_f1 = score_model(prod_model)
                print(f"Production model test macro-F1: {prod_f1:.4f}")
        except Exception as e:
            print(f"No production model or load error: {e}")

        with mlflow.start_run(run_id=new_run_id):
            mlflow.log_metrics({
                "test_macro_f1":  new_f1,
                "prod_macro_f1":  prod_f1,
                "f1_improvement": new_f1 - prod_f1,
            })

        if new_f1 >= prod_f1:
            all_versions = client.search_model_versions(
                filter_string=f"name='{REGISTERED_MODEL}'",
                order_by=["version_number DESC"],
            )
            staging_versions = [
                v for v in all_versions if v.current_stage in ("None", "Staging")
            ]
            if staging_versions:
                new_ver = staging_versions[0].version
                client.transition_model_version_stage(
                    name=REGISTERED_MODEL,
                    version=new_ver,
                    stage="Production",
                    archive_existing_versions=True,
                )
                print(f"Promoted v{new_ver} to Production "
                      f"(F1 {prod_f1:.4f} → {new_f1:.4f}) ✅")

            ref_out = os.environ.get(
                "REFERENCE_DATA_PATH", "/opt/airflow/data/reference_train.parquet"
            )
            pd.read_parquet(
                ctx["ti"].xcom_pull(key="cleaned_path", task_ids="load_and_clean_data")
            ).to_parquet(ref_out, index=False)
            print(f"Reference data updated → {ref_out}")
        else:
            print(f"New F1 ({new_f1:.4f}) < production ({prod_f1:.4f}) — no promotion.")

    evaluate_task = PythonOperator(
        task_id="evaluate_and_promote",
        python_callable=evaluate_and_promote,
        execution_timeout=timedelta(hours=2),
    )

    load_task >> drift_task >> retrain_task >> evaluate_task
