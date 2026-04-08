"""Configuration module - reads .env and provides path/model/data config."""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

# Load .env file
load_dotenv()


def _get_env(key: str, default: str) -> str:
    return os.getenv(key, default)


def _get_path_env(key: str, default: str) -> Path:
    return Path(_get_env(key, default))


@dataclass
class Config:
    # Project root
    project_root: Path = Path(__file__).parent.parent.parent.parent.resolve()

    # Data directories
    data_dir: Path = project_root / "data"
    sample_data_dir: Path = data_dir / "sample"
    demo_data_dir: Path = data_dir / "demo"
    output_dir: Path = data_dir / "output"

    # Model paths
    models_dir: Path = project_root / "models"
    noshow_model_path: Path = models_dir / "noshow_model.pkl"

    # Log settings
    logs_dir: Path = project_root / "logs"
    log_file: Path = logs_dir / "noshow_optimizer.log"
    log_level: str = _get_env("LOG_LEVEL", "INFO")

    # Data paths
    appointments_file: Path = Path(_get_env("APPOINTMENTS_FILE", str(sample_data_dir / "sample_appointments.csv")))
    weather_file: Path = Path(_get_env("WEATHER_FILE", str(sample_data_dir / "sample_weather.csv")))
    master_file: Path = Path(_get_env("MASTER_FILE", str(sample_data_dir / "sample_master.csv")))

    # Model parameters
    model_params: dict = None

    # Prediction threshold
    default_threshold: float = float(_get_env("DEFAULT_THRESHOLD", "0.5"))

    # CP-SAT solver settings
    solver_time_limit_secs: int = int(_get_env("SOLVER_TIME_LIMIT", "30"))

    def __post_init__(self):
        # Default model params
        self.model_params = {
            "n_estimators": int(_get_env("N_ESTIMATORS", "100")),
            "max_depth": int(_get_env("MAX_DEPTH", "6")),
            "learning_rate": float(_get_env("LEARNING_RATE", "0.1")),
            "num_leaves": int(_get_env("NUM_LEAVES", "31")),
            "min_child_samples": int(_get_env("MIN_CHILD_SAMPLES", "20")),
        }
        # Ensure directories exist
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def get_appointments_file(self, custom_path: Optional[str] = None) -> Path:
        if custom_path:
            return Path(custom_path)
        return self.appointments_file

    def get_weather_file(self, custom_path: Optional[str] = None) -> Path:
        if custom_path:
            return Path(custom_path)
        return self.weather_file

    def get_master_file(self, custom_path: Optional[str] = None) -> Path:
        if custom_path:
            return Path(custom_path)
        return self.master_file


# Global config instance
config = Config()
