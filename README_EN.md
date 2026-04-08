# Outpatient No-Show Prediction and Waiting Window Optimization System

[![CI Tests](https://img.shields.io/github/actions/workflow/status/YOUR_USERNAME/outpatient-noshow-optimizer/test.yml?branch=main&style=flat-square)](https://github.com/YOUR_USERNAME/outpatient-noshow-optimizer/actions)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)](https://www.python.org/)
[![Node.js Version](https://img.shields.io/badge/node.js-18%2B-green?style=flat-square)](https://nodejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

## Project Background

### Industry Pain Points

Hospitals commonly face the problem of **high no-show rates** leading to increased idle clinic time:

- **Resource Waste**: Doctor appointment slots are occupied by invalid reservations, while patients who truly need consultations cannot get appointments
- **Operational Losses**: According to industry data, some specialized hospitals can have no-show rates of 20-30%, causing significant medical resource vacancy
- **Management Challenge**: Traditional scheduling relies on experience, making it difficult to quantify predictions and systematically optimize

### Solution

This system addresses the pain point of "high no-show rates causing increased idle clinic time" by providing a machine learning-based no-show probability prediction and CP-SAT constraint solving for waiting window optimization:

1. **No-Show Prediction**: Uses LightGBM model to predict patient no-show probability, integrating factors such as historical data, lead days before appointment, weather, and department historical no-show rates
2. **Window Optimization**: Based on prediction results, uses Google OR-Tools CP-SAT solver to recommend optimal appointment time windows for each department
3. **Visual Reports**: Generates visual reports including department no-show rate rankings, time slot heatmaps, and optimization comparisons

### Core Value

- **Reduce Idle Clinic Rate**: Through prediction optimization, AUC improves by approximately 15% compared to baseline rules (predict no-show for appointments booked more than 7 days in advance)
- **Quantified Decision-Making**: Transforms abstract "this department has a high no-show rate" into actionable scheduling recommendations
- **Plug and Play**: Provides demo mode for experiencing the complete workflow without configuration

## Technical Solution

### Prediction Model

- **Algorithm**: LightGBM binary classification model
- **Feature Engineering**:
  - Patient historical no-show count/rate
  - Lead days before appointment
  - Day of week, time slot, holidays
  - Department/doctor historical no-show rate
  - Daily weather (temperature, rain probability)
- **No LLM**: Pure statistics + machine learning, avoiding large model hallucination risks

### Optimization Engine

- **Solver**: Google OR-Tools CP-SAT constraint solver
- **Decision Variables**: Bookable quantity for each department and time slot
- **Constraints**:
  - Doctor weekly consultation duration limit
  - Maximum daily waiting capacity per department
  - Automatic reduction of appointments for high no-show rate departments
- **Objective Function**: Maximize Σ appointments × (1 - no-show probability)

### Technology Stack

| Layer | Technology |
|-------|------------|
| Core Engine | Python 3.10+ |
| Prediction Model | LightGBM, scikit-learn |
| Optimization Engine | Google OR-Tools CP-SAT |
| CLI | argparse, TypeScript/yargs |
| Web Visualization | Express, Chart.js |
| Testing | pytest, jest |

## Installation

### Requirements

- Python 3.10+
- Node.js 18+
- npm or yarn

### Install Dependencies

```bash
# 1. Clone the project
git clone <repository-url>
cd outpatient-noshow-optimizer

# 2. Python dependencies
pip install -r requirements.txt

# Install in editable mode (optional, enables CLI tools)
pip install -e .

# 3. Node.js dependencies
cd typescript
npm install
cd ..
```

### Verify Installation

```bash
# Python CLI tools
noshow-predict --help
noshow-optimize --help
noshow-report --help

# Or use python -m method
python -m src.python.cli.main --help
```

## Quick Start

### Method 1: Demo Mode (One-Click Experience)

```bash
# Use built-in example data to demonstrate the complete workflow
python -m src.python.cli.main demo

# Node.js CLI method
cd typescript
npm run cli -- demo
```

Demo mode automatically:
1. Trains model with 200 built-in simulated appointment records
2. Predicts patient no-show probability
3. Runs CP-SAT optimization for scheduling
4. Generates HTML analysis report
5. Starts Web visualization dashboard (optional)

### Method 2: Step-by-Step CLI Usage

```bash
# Step 1: Predict no-show probability
python -m src.python.cli.main predict \
  --input data/sample/sample_appointments.csv \
  --weather data/sample/sample_weather.csv \
  --output output/predictions.csv

# Step 2: Optimize waiting windows
python -m src.python.cli.main optimize \
  --input output/predictions.csv \
  --master-data data/sample/sample_master.csv \
  --output output/optimal_slots.json

# Step 3: Generate analysis report
python -m src.python.cli.main report \
  --input output/predictions.csv \
  --optimal-slots output/optimal_slots.json \
  --master-data data/sample/sample_master.csv \
  --format both
```

### Method 3: Web Visualization Dashboard

```bash
# Start Web server
python -m src.python.cli.main serve

# Or use Node.js CLI
cd typescript
npm run cli -- serve
```

Visit `http://localhost:3000` to view the visualization dashboard.

## Example Data

The project provides two sets of example data:

### data/demo/ (Quick Demo)

| File | Description |
|------|-------------|
| `sample_appointments.csv` | 200 appointment records (2026-04-01 to 2026-05-25) |
| `sample_weather.csv` | 55 days of weather data |
| `sample_master.csv` | Master data for 8 departments, 16 doctors |
| `sample_predictions.json` | Pre-generated prediction results |

Suitable for quickly experiencing the complete workflow.

### data/sample/ (Complete Example Dataset)

| File | Description |
|------|-------------|
| `sample_appointments.csv` | **500** appointment records (2026-03-01 to 2026-05-31) |
| `sample_weather.csv` | 90 days of weather data |
| `sample_master.csv` | Master data for **10 departments, 30 doctors** |
| `sample_predictions_output.csv` | Pre-generated prediction results (with no-show probability) |

You can directly use data in `data/sample/` for training, prediction, and optimization.

## Command Usage

### predict — Predict No-Show Probability

```bash
python -m src.python.cli.main predict [options]

Options:
  --input PATH          Appointment records CSV file path (required)
  --weather PATH        Weather data CSV file path (optional)
  --output PATH         Output file path (required)
  --model PATH          Model file path (default: models/noshow_model.pkl)
  --threshold FLOAT     No-show probability threshold (default: 0.5)
  --show-progress       Show progress bar

Example:
  python -m src.python.cli.main predict \
    --input data/sample/sample_appointments.csv \
    --weather data/sample/sample_weather.csv \
    --output output/predictions.csv \
    --threshold 0.4
```

**Output File Format (CSV)**:

| Field | Description |
|-------|-------------|
| patient_id | Patient ID |
| department | Department |
| doctor | Doctor |
| appointment_date | Appointment date |
| noshow_probability | No-show probability (0-1) |
| prediction | Prediction result (0=show, 1=no-show) |

### optimize — Optimize Waiting Windows

```bash
python -m src.python.cli.main optimize [options]

Options:
  --input PATH          Predictions result CSV file (required)
  --master-data PATH    Department/doctor master data CSV (required)
  --output PATH         Output JSON file path (required)
  --time-limit INT      CP-SAT timeout in seconds (default: 30)
  --department-filter TEXT  Only optimize specified department (optional)
  --max-capacity INT    Maximum daily capacity per department (default: 50)
  --min-departments INT Minimum departments open per time slot (default: 3)
  --max-daily INT       Maximum appointments per person per day (default: 2)

Example:
  python -m src.python.cli.main optimize \
    --input output/predictions.csv \
    --master-data data/sample/sample_master.csv \
    --output output/optimal_slots.json \
    --time-limit 60 \
    --department-filter "Internal Medicine"
```

**Output File Format (JSON)**:

```json
{
  "optimal_slots": [
    {
      "department": "Internal Medicine",
      "doctor": "Dr. Zhang",
      "date": "2026-05-01",
      "time_slot": "MORNING",
      "recommended_slots": 15,
      "expected_noshow_rate": 0.25
    }
  ],
  "total_improvement": "4.49%",
  "solver_status": "OPTIMAL"
}
```

### report — Generate Analysis Report

```bash
python -m src.python.cli.main report [options]

Options:
  --input PATH          Predictions result CSV file (required)
  --master-data PATH    Department/doctor master data CSV (optional)
  --optimal-slots PATH  Optimization result JSON file (optional)
  --format TEXT         Output format: html/json/csv/both (default: html)
  --output-dir PATH     Output directory (default: output)
  --detailed            Generate detailed report (with trend analysis, time slot radar chart)

Example:
  python -m src.python.cli.main report \
    --input output/predictions.csv \
    --optimal-slots output/optimal_slots.json \
    --master-data data/sample/sample_master.csv \
    --format both \
    --detailed
```

### serve — Start Web Visualization Dashboard

```bash
python -m src.python.cli.main serve [options]

Options:
  --port INT     Service port (default: 3000)
  --data-dir      Data directory (default: data/demo)

Example:
  python -m src.python.cli.main serve --port 8080
```

Visit `http://localhost:3000` to view:
- Department no-show rate bar chart
- Time slot no-show probability heatmap
- Before/after optimization idle clinic rate comparison
- High-risk patient table

### demo — One-Click Demo

```bash
python -m src.python.cli.main demo [options]

Options:
  --time-limit INT    Optimization timeout in seconds (default: 30)

Example:
  python -m src.python.cli.main demo
```

## Output Files

### Prediction Output

| File | Format | Description |
|------|--------|-------------|
| `predictions.csv` | CSV | No-show probability for each appointment |
| `predictions.json` | JSON | Same as above, JSON format |

### Optimization Output

| File | Format | Description |
|------|--------|-------------|
| `optimal_slots.json` | JSON | Recommended appointments per department/time slot |
| `optimal_slots.csv` | CSV | Same as above, CSV format |

### Report Output

| File | Format | Description |
|------|--------|-------------|
| `noshow_report.html` | HTML | No-show analysis report (visualized) |
| `report_summary.json` | JSON | Report summary statistics |
| `department_noshow_ranking.csv` | CSV | Department no-show rate ranking |
| `detailed_report.html` | HTML | Detailed report (with trend analysis) |

### Web Dashboard API

| Endpoint | Description |
|----------|-------------|
| `GET /api/predictions` | Prediction results |
| `GET /api/optimizations` | Optimization results |
| `GET /api/departments` | Department list |
| `GET /api/report-summary` | Report summary |

## Directory Structure

```
outpatient-noshow-optimizer/
├── src/python/          # Python core code
│   ├── models/          # Data models and prediction models
│   │   ├── schemas.py           # Data structure definitions
│   │   ├── feature_matrix.py    # Feature engineering
│   │   └── noshow_predictor.py  # LightGBM predictor
│   ├── engine/          # CP-SAT optimization engine
│   │   └── scheduler.py         # Waiting window optimization
│   ├── adapters/        # Data adapter layer
│   │   ├── his_adapter.py       # HIS appointment data
│   │   ├── weather_adapter.py    # Weather data
│   │   └── master_data_adapter.py # Department/doctor master data
│   ├── utils/           # Utility modules
│   │   ├── config.py            # Configuration management
│   │   └── logger.py            # Logging utilities
│   └── cli/             # CLI main entry
│       └── main.py              # argparse CLI
├── typescript/          # TypeScript/Node.js code
│   ├── src/
│   │   ├── cli.ts              # yargs CLI entry
│   │   ├── commands/           # CLI subcommands
│   │   └── server.ts           # Express API server
│   ├── public/          # Web frontend static files
│   └── dist/            # Compiled output
├── data/                # Data directory
│   ├── demo/            # Demo data
│   └── sample/          # Complete example data
├── templates/           # Report templates
│   ├── report_template.html    # Basic report template
│   └── detailed_report.html    # Detailed report template
├── tests/               # Test code
│   ├── test_*.py              # Python pytest tests
│   └── test_*.ts              # TypeScript jest tests
├── scripts/             # Scripts
│   ├── train_model.py         # Model training
│   ├── optimize_schedule.py   # Optimization demo
│   └── generate_sample_data.py # Sample data generation
├── models/              # Model storage
│   └── noshow_model.pkl       # Trained model
├── logs/                # Log directory
└── output/              # Output directory (generated at runtime)
```

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
