# Automated Banknote Authentication Workflow with MLflow and GitHub Actions

A machine learning workflow that automates model training, experiment tracking, Docker image creation, and Docker Hub publishing for the Banknote Authentication classification task. The project uses **MLflow Projects** to define a reproducible training entry point and **GitHub Actions** to execute the workflow when code is pushed to the `main` branch or when the workflow is manually triggered.

## Project Overview

This repository demonstrates how a machine learning training script can be packaged as an MLflow Project and connected to a GitHub Actions workflow.

The pipeline:

1. Uses a preprocessed Banknote Authentication dataset.
2. Trains a Logistic Regression classifier.
3. Logs model parameters, accuracy, and the trained model with MLflow.
4. Identifies the latest MLflow run.
5. Builds a Docker image from the logged MLflow model.
6. Authenticates to Docker Hub using GitHub Actions secrets.
7. Tags and pushes the image to Docker Hub.

The focus of this project is **continuous integration and automated model packaging**, rather than only training a classifier in a notebook.

## Workflow Architecture

```mermaid
flowchart TD
    A[Push to main or Manual Trigger] --> B[GitHub Actions Runner]
    B --> C[Checkout Repository]
    C --> D[Set Up Python 3.12.7]
    D --> E[Install Dependencies]
    E --> F[Run MLflow Project]
    F --> G[Train Logistic Regression]
    G --> H[Log Parameters, Accuracy, and Model]
    H --> I[Get Latest MLflow Run ID]
    I --> J[Build Docker Image from MLflow Model]
    J --> K[Login to Docker Hub]
    K --> L[Tag Image as latest]
    L --> M[Push Image to Docker Hub]
```

## Dataset

The workflow uses the preprocessed dataset stored in:

`data_banknote_preprocessing.csv`

The supplied CSV contains **1,135 rows and 5 columns**, consisting of four numerical input features and one target column. The four input features are standardized in the supplied file (approximately zero mean and unit standard deviation).

| Column | Role | Description |
|---|---|---|
| `variance` | Input feature | Variance of the wavelet-transformed image |
| `skewness` | Input feature | Skewness of the wavelet-transformed image |
| `curtosis` | Input feature | Curtosis of the wavelet-transformed image |
| `entropy` | Input feature | Entropy of the image |
| `class` | Target | Binary class label used for classification |

The target distribution in the supplied preprocessed CSV is:

| Class value | Number of records |
|---:|---:|
| 0 | 676 |
| 1 | 459 |
| **Total** | **1,135** |

The CSV has no missing values. The model script uses the four feature columns as `X` and `class` as `y`.

The original dataset is the Banknote Authentication dataset from the UCI Machine Learning Repository. The repository uses a locally stored, preprocessed CSV for model training; the notebook or script does not download the dataset during the CI run.

## Model Training

Model training is implemented in `modelling.py`.

### Algorithm

The project uses **Logistic Regression** from scikit-learn.

```python
model = LogisticRegression(
    C=C_value,
    max_iter=max_iter,
    solver="liblinear"
)
```

### Input Parameters

The training script accepts three command-line parameters:

| Parameter | Type | Default | Description |
|---|---|---:|---|
| `C_value` | Float | `1.0` | Inverse regularization strength for Logistic Regression |
| `max_iter` | Integer | `500` | Maximum number of solver iterations |
| `dataset` | String | `data_banknote_preprocessing.csv` | Path to the preprocessed dataset |

These parameters are also defined in the MLflow Project entry point.

### Training and Evaluation

The script performs the following operations:

1. Reads the preprocessed CSV using Pandas.
2. Separates the input features from the `class` target column.
3. Splits the data into training and testing subsets using an 80:20 ratio and `random_state=42`.
4. Fits the Logistic Regression model.
5. Predicts the class labels for the test subset.
6. Calculates accuracy using `accuracy_score`.

The script prints the test accuracy to the console. The value is also logged to MLflow. No fixed accuracy value is included here because the supplied files do not contain a recorded training-run result.

## MLflow Experiment Tracking

MLflow is used to track the training run and package the resulting model.

The script logs the following information:

| Logged item | MLflow method | Description |
|---|---|---|
| `C` | `mlflow.log_param()` | Regularization parameter |
| `max_iter` | `mlflow.log_param()` | Maximum number of iterations |
| `accuracy` | `mlflow.log_metric()` | Accuracy on the held-out test subset |
| Trained estimator | `mlflow.sklearn.log_model()` | Scikit-learn model stored under the `model` artifact path |

An example of the logging logic:

```python
mlflow.log_param("C", C_value)
mlflow.log_param("max_iter", max_iter)
mlflow.log_metric("accuracy", accuracy)

mlflow.sklearn.log_model(
    sk_model=model,
    artifact_path="model",
    input_example=input_example
)
```

The trained model is logged with an input example consisting of five rows from the training feature set. The GitHub Actions workflow then locates the latest MLflow run and uses its `model` artifact to build a Docker image.

## MLflow Project Configuration

The MLflow Project definition specifies:

- Project name: `banknote-mlflow-project`
- Environment file: `conda.yaml`
- Entry point: `main`
- Parameters: `C_value`, `max_iter`, and `dataset`
- Command: execute `modelling.py` with the supplied parameter values

The configured defaults are:

```yaml
C_value: 1.0
max_iter: 500
dataset: data_banknote_preprocessing.csv
```

The GitHub Actions workflow explicitly supplies these same values when it runs the project.

## GitHub Actions CI Workflow

The workflow is defined in `ci.yml` under the GitHub Actions workflow directory.

### Workflow Triggers

The pipeline runs when:

- A commit is pushed to the `main` branch.
- The workflow is started manually using `workflow_dispatch`.

The supplied workflow does not define a `pull_request` trigger.

### Execution Environment

| Setting | Configuration |
|---|---|
| Runner | `ubuntu-latest` |
| Python | `3.12.7` |
| MLflow | `2.19.0` |
| Model library | scikit-learn |
| Data libraries | Pandas and NumPy |

### Automated Steps

| Step | Action |
|---|---|
| 1. Checkout repository | Uses `actions/checkout@v4` |
| 2. Set up Python | Uses `actions/setup-python@v5` with Python `3.12.7` |
| 3. Install dependencies | Upgrades pip and installs MLflow, scikit-learn, Pandas, and NumPy |
| 4. Run MLflow Project | Executes the project from the `MLProject` directory with the configured parameters |
| 5. Retrieve run ID | Finds the most recent MLflow run ID |
| 6. Build Docker image | Uses `mlflow models build-docker` to package the logged model |
| 7. Authenticate to Docker Hub | Uses the Docker login action and repository secrets |
| 8. Tag and push image | Tags the image as `latest` and pushes it to Docker Hub |

### Docker Hub Authentication

The workflow uses two GitHub Actions repository secrets:

| Secret | Purpose |
|---|---|
| `DOCKER_HUB_USERNAME` | Docker Hub username |
| `DOCKER_HUB_ACCESS_TOKEN` | Docker Hub access token |

These values must be configured in the repository's **Settings → Secrets and variables → Actions**. Credentials must not be written directly into the workflow file or committed to the repository.

## Docker Image

After training, the workflow builds a Docker image from the model logged in the latest MLflow run:

```bash
mlflow models build-docker \
  -m runs:/$RUN_ID/model \
  -n banknote-mlflow
```

The image is then tagged and pushed with the `latest` tag:

```bash
docker tag banknote-mlflow \
  $DOCKER_HUB_USERNAME/banknote-mlflow:latest

docker push \
  $DOCKER_HUB_USERNAME/banknote-mlflow:latest
```

**Docker Hub repository:** [niisaicaa/banknote-mlflow](https://hub.docker.com/r/niisaicaa/banknote-mlflow)

The image is an MLflow model-serving image generated from the logged model. The supplied CI workflow builds and publishes the image; it does not configure deployment to a separate cloud or production server.

## Environment Configuration

The project environment is described in `conda.yaml`.

| Dependency | Version |
|---|---|
| Python | `3.12.7` |
| pip | `<=24.2` |
| MLflow | `2.19.0` |
| scikit-learn | `1.3.2` |
| Pandas | `2.1.4` |
| NumPy | `1.26.4` |
| Matplotlib | `3.8.4` |
| Joblib | `1.4.2` |
| Cloudpickle | `3.0.0` |

**Environment note:** the CI workflow invokes `mlflow run` with `--env-manager=local`. Therefore, the GitHub Actions job uses the Python packages installed directly in the runner rather than creating the Conda environment declared in `conda.yaml`. The Conda file still documents the intended MLflow Project environment for runs that use Conda.

## Repository Structure

The CI commands indicate that the MLflow Project is executed from the `MLProject` directory and that the workflow file is stored under `.github/workflows`.

```text
Final-CI-workflow/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
└── MLProject/
    ├── modelling.py
    ├── data_banknote_preprocessing.csv
    ├── conda.yaml
    ├── MLproject
    └── DockerHub.txt
```

| File | Description |
|---|---|
| `.github/workflows/ci.yml` | GitHub Actions workflow for automated training, Docker image creation, and Docker Hub publishing. |
| `MLProject/modelling.py` | Logistic Regression training script with MLflow logging. |
| `MLProject/data_banknote_preprocessing.csv` | Preprocessed banknote dataset used during model training. |
| `MLProject/conda.yaml` | MLflow Project environment specification. |
| `MLProject/MLproject` | MLflow Project configuration containing the project entry point and parameters. |
| `MLProject/DockerHub.txt` | Text file containing the Docker Hub image reference. |

> **MLflow project file name:** MLflow expects the project descriptor to be named `MLproject` (without a `.txt` extension) in the project directory. The supplied descriptor content was provided as `MLProject.txt`; verify the actual GitHub filename so that `mlflow run .` can discover it on the Linux runner.

## Running the Project Locally

### 1. Prepare the Environment

Create a Conda environment from the provided configuration:

```bash
conda env create -f conda.yaml
conda activate mlflow-banknote-env
```

Alternatively, install the core packages in an existing Python environment:

```bash
pip install mlflow==2.19.0 scikit-learn==1.3.2 pandas==2.1.4 numpy==1.26.4
```

### 2. Run the MLflow Project

From the directory containing the MLflow Project definition and supporting files:

```bash
mlflow run . \
  --env-manager=local \
  -P C_value=1.0 \
  -P max_iter=500 \
  -P dataset=data_banknote_preprocessing.csv
```

### 3. Inspect the MLflow Run

MLflow records the parameters, accuracy metric, and model artifact for the training run. To open the local tracking UI, run:

```bash
mlflow ui
```

Then open the local MLflow UI address displayed in the terminal.

## Scope and Limitations

- **Binary classification:** the model predicts the `class` labels in the preprocessed dataset. The supplied files do not define a separate class-name mapping, so the README does not assign class `0` or `1` to a genuine/counterfeit description.
- **Preprocessed input:** the CI workflow consumes `data_banknote_preprocessing.csv`; preprocessing itself is not performed by the supplied GitHub Actions job.
- **Single evaluation metric:** the training script logs accuracy. It does not currently log precision, recall, F1-score, or a confusion matrix.
- **Train-test split:** the script uses an 80:20 split with `random_state=42`, without specifying stratification.
- **No automated test suite:** the supplied workflow automates training and image publishing but does not include a separate `pytest`, linting, or unit-test step.
- **Image publishing is not deployment:** pushing an image to Docker Hub makes it available as a container artifact, but the workflow does not deploy it to a running service.
- **Latest tag:** the workflow pushes the image with the `latest` tag. Recording immutable version tags or the associated MLflow run ID alongside each image would improve traceability.

## Learning Outcomes

This project demonstrates practical experience with:

- Structuring a machine learning model as an MLflow Project.
- Defining parameters and entry points in an MLflow project descriptor.
- Managing a reproducible Python environment with Conda.
- Training a scikit-learn Logistic Regression model.
- Tracking parameters, metrics, and model artifacts with MLflow.
- Automating model training through GitHub Actions.
- Building Docker images from MLflow model artifacts.
- Managing Docker Hub authentication with GitHub Actions secrets.
- Publishing a versioned machine learning serving image.

---

*This project was developed for learning and portfolio purposes to demonstrate an automated machine learning workflow using MLflow, GitHub Actions, and Docker.*
