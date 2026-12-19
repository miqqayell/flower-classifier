# Flower classifier

A web app that recognises five flowers in a photo: daisy, dandelion, rose, sunflower and tulip.
The model is MobileNetV2 with a small classification head, trained on 3,670 photos.

![Web app](reports/web_app.png)

## Results

| Data | Accuracy | Macro-F1 |
|---|---|---|
| Validation, head only | 0.902 | 0.902 |
| Validation, after fine-tuning | 0.905 | 0.904 |
| **Test (551 photos, used once)** | **0.924** | **0.923** |
| Test, exported TensorFlow Lite model | 0.929 | |

Fine-tuning helped very little. See `reports/` for the confusion matrix, the learning curves and the scores per flower.

## What I changed in the starter code

- **Split before augmentation.** The starter code augments first and splits afterwards. Copies of one photo can then be in both training and validation, which makes the score too high. Here only training photos are augmented.
- **Separate test set:** 70% training, 15% validation and 15% test, with the same share of each flower. Exact duplicate photos are removed.
- **More augmentation:** flip, rotation, zoom, crop, contrast and brightness, 3 copies per photo.
- **Correct input:** pixels are scaled to -1..1, as MobileNetV2 expects. Photos are always RGB; the starter code used BGR for predictions.
- **Tuning:** Optuna tries 30 combinations of layer size, dropout, learning rate, weight decay and batch size, and stops weak trials early.

## Tools

| Tool | Used for |
|---|---|
| Hydra | All paths, data settings and parameters, in `conf/config.yaml` |
| DVC | Versions of the data and the Keras model, and the pipeline in `dvc.yaml` |
| MLflow | Parameters, metrics, plots and models of every run |
| FastAPI | Upload page and `/predict` |
| pytest, Ruff | Tests (at least 75% coverage) and code style |
| Docker | Small image with only the web app and the exported model |
| GitHub Actions | `ci.yml`: check, test, build and push to Docker Hub. `deploy.yml`: deploy to Google Cloud Run |

## Setup

Python 3.13 is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

## Train

The DVC storage is a local folder, so the data is not on GitHub. On a new computer, download it first:

```bash
python -m flowers.data
```

Then run the pipeline and look at the results:

```bash
dvc repro
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Change a parameter in `conf/config.yaml` and run `dvc repro` again. Only the steps that depend on it are repeated.

## Run the web app

```bash
uvicorn flowers.flower_web:app --app-dir src
```

Or with Docker, on <http://localhost:8080>:

```bash
docker build -t flower-classifier .
docker run -p 8080:8080 flower-classifier
```

## Test

```bash
pytest
ruff check .
```

## CI/CD

Add these secrets in GitHub under Settings > Secrets and variables > Actions:

| Secret | Value |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub user name |
| `DOCKERHUB_TOKEN` | Docker Hub access token |
| `GCP_CREDENTIALS` | JSON key of a service account with the roles Cloud Run Admin and Service Account User |

The exported model in `serving/` is stored in Git, because GitHub Actions cannot reach the local DVC storage.

## Data

The [flower photos dataset](https://www.tensorflow.org/datasets/catalog/tf_flowers) from TensorFlow. The photos have Creative Commons licences; the photographers are listed in the `LICENSE.txt` of the dataset.
