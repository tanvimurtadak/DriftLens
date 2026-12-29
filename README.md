# DriftLens — Production ML Monitoring & Data Reliability Platform

**Monitor data quality. Detect distribution shifts. Track model reliability.**

DriftLens is a machine learning monitoring platform designed to identify data distribution changes, monitor incoming batches, track feature-level drift, and maintain persistent alerts.

It provides a monitoring pipeline with statistical drift detection, data quality checks, a drift simulator, a REST API, and an interactive dashboard.

> **Project status:** Core monitoring, simulator integration, API, dashboard, and Docker containerization implemented. Concept drift detection is not yet implemented.

---

## Key Features

### 1. Statistical Drift Detection
- Population Stability Index (PSI).
- Kolmogorov–Smirnov (KS) test for numerical features.
- Chi-square test for categorical features.
- Feature-level drift severity classification.
- Numerical and categorical distribution monitoring.

### 2. Data Quality Monitoring
- Missing-value rate monitoring.
- Missingness drift alerts.
- Required-column validation.
- Schema change detection through API validation.

### 3. Persistent Alert Management
- Feature-level alert tracking.
- Consecutive batch monitoring.
- Alert history.
- Automatic alert resolution when monitored drift disappears.
- Alert reopening when drift returns.

### 4. Drift Simulation
Supports five synthetic drift scenarios:

| Scenario | Description |
|---|---|
| Numeric Drift | Shifts numerical feature distributions |
| Categorical Drift | Changes categorical distributions |
| Missingness Drift | Introduces missing values |
| Concept Drift | Simulates changes in target labels |
| Schema Drift | Simulates missing required columns |

**Note:** Concept drift simulation is implemented, but automatic concept drift detection is not yet implemented.

### 5. Model Performance Monitoring
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- Delayed-label evaluation workflow

### 6. Interactive Dashboard
Built using Streamlit and Plotly.

The dashboard provides:
- Batch uploading.
- Drift simulation.
- Monitoring results.
- Feature-level PSI analysis.
- Drift alerts.
- Monitoring history.

### 7. REST API
Built using FastAPI with endpoints for:
- Batch submission.
- Prediction storage.
- Drift monitoring.
- Delayed label submission.
- Performance evaluation.
- Alert management.

---

## Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Statistical Analysis | SciPy |
| Backend | FastAPI |
| Frontend | Streamlit |
| Visualization | Plotly |
| Database | SQLite |
| Testing | Pytest |
| Containerization | Docker |
| Dataset | UCI Bank Marketing |

---

## System Architecture

```mermaid
flowchart TD
    A[Bank Marketing Dataset] --> B[Data Processing]
    B --> C[Reference Dataset]
    B --> D[Incoming Data Batch]

    D --> E[FastAPI Backend]

    C --> F[Monitoring Engine]
    E --> F

    F --> G[PSI Analysis]
    F --> H[KS Test]
    F --> I[Chi-Square Test]
    F --> J[Missingness Detection]

    G --> K[Alert Manager]
    H --> K
    I --> K
    J --> K

    K --> L[SQLite Database]
    L --> M[Streamlit Dashboard]

    N[Drift Simulator] --> E
```

---

## Project Structure

```text
DriftLens/
│
├── api/
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── reference/
│
├── models/
│   └── baseline_model.joblib
│
├── notebooks/
│
├── reports/
│
├── scripts/
│
├── src/
│   └── driftlens/
│       ├── data/
│       ├── models/
│       │   ├── train.py
│       │   └── predict.py
│       │
│       ├── monitoring/
│       │   ├── psi.py
│       │   ├── statistical_tests.py
│       │   ├── domain_classifier.py
│       │   ├── monitoring_service.py
│       │   └── alert_manager.py
│       │
│       ├── simulation/
│       │   └── drift_simulator.py
│       │
│       └── evaluation/
│           └── performance.py
│
├── tests/
│
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

---

## Dataset

This project uses the **UCI Bank Marketing Dataset**.

Source: [UCI Machine Learning Repository — Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

The dataset contains information about bank marketing campaigns and customer interactions.

The project uses tabular features such as:
- Age
- Job
- Marital status
- Education
- Balance
- Housing loan
- Personal loan
- Campaign information

The `duration` feature is excluded from model inputs to avoid target leakage because it is only known after the call.

---

## Installation and Setup

### Prerequisites

- Python 3.13
- Git
- Docker Desktop (optional, for containerized execution)

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd DriftLens
```

Replace the placeholder with your actual GitHub repository URL.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the tests

```bash
python -m pytest -v
```

### 5. Start the FastAPI backend

```bash
python -m uvicorn api.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 6. Start the Streamlit dashboard

Open another terminal:

```bash
python -m streamlit run dashboard/app.py
```

Dashboard:

http://localhost:8501

---

## Docker Deployment

DriftLens can run inside a Docker container.

### Build the Docker image

```bash
docker build -t driftlens .
```

### Run the container

```bash
docker run --name driftlens-app -p 8000:8000 -p 8501:8501 driftlens
```

### Access the applications

| Service | URL |
|---|---|
| FastAPI | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |
| Streamlit Dashboard | http://localhost:8501 |

### Check running containers

```bash
docker ps
```

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/batches` | Submit a data batch |
| GET | `/batches` | Retrieve batches |
| POST | `/batches/{batch_id}/monitor` | Monitor a batch |
| GET | `/monitoring/history` | Retrieve monitoring history |
| GET | `/batches/{batch_id}/predictions` | Retrieve predictions |
| POST | `/batches/{batch_id}/labels` | Submit actual labels |
| GET | `/batches/{batch_id}/performance` | Evaluate model performance |
| GET | `/alerts` | Retrieve active alerts |
| GET | `/alerts/history` | Retrieve alert history |
| GET | `/performance/history` | Retrieve performance history |

---

## Testing

The project has a test suite covering:
- PSI calculations.
- Statistical drift tests.
- Domain classification.
- Monitoring functionality.
- Model performance evaluation.
- Persistent alert management.
- Drift simulation.

**Latest recorded test result: 53 tests passed.**

Example:

```text
53 passed
```

---

## Important Design Considerations and Limitations

1. Synthetic drift scenarios are controlled demonstrations and do not represent real production incidents.
2. The UCI dataset is used for experimentation rather than a continuous real-world production stream.
3. PSI thresholds are configurable rule-of-thumb indicators, not universal statistical guarantees.
4. Concept drift simulation is available, but automatic concept drift detection requires further development.
5. Model performance evaluation requires actual labels to be submitted through the delayed-label workflow.
6. Docker deployment currently demonstrates local containerized execution, not a production cloud deployment.

---

## Future Improvements

- Implement automated concept drift detection.
- Add automated retraining recommendations.
- Improve monitoring of prediction confidence and distributions.
- Add configurable alert thresholds.
- Introduce more advanced data-quality checks.
- Add automated CI/CD workflows using GitHub Actions.
- Deploy the platform to a cloud environment.
- Improve dashboard reporting and monitoring visualizations.

---

## Author

**Tanvi Murtadak**

BS — Data Science and Applied AI  
Indian Institute of Technology Jodhpur

Interests: Machine Learning, AI Engineering, Data Science, and ML Systems.

---

**DriftLens — Making Machine Learning Systems More Reliable Through Continuous Monitoring.**