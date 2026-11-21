from pathlib import Path
import os
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

def load_config() -> dict:
    """Load shared YAML configuration from config/config.yaml."""
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_database_url() -> str:
    """Build SQLAlchemy connection URL from environment variables."""
    dialect = os.getenv("DB_DIALECT", "mysql+pymysql")
    user = os.getenv("DB_USER", "root")
    password = os.getenv("DB_PASSWORD", "")
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "3306")
    db_name = os.getenv("DB_NAME", "chess_zeitnot_2010")
    return f"{dialect}://{user}:{password}@{host}:{port}/{db_name}"
