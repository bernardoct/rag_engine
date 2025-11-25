"""Configuration helpers for the contract analyst application."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration."""

    # Company LLM Configuration
    APP_NAME: str = os.getenv("APP_NAME", "")
    EMAIL: str = os.getenv("EMAIL", "")
    CLIENT_ID: str = os.getenv("CLIENT_ID", "")
    CLIENT_SECRET: str = os.getenv("CLIENT_SECRET", "")
    PROCESS_SHEET_PATH: str = os.getenv("PROCESS_SHEET_PATH", "")
    BIGQUERY_PROJECT_ID: str = os.getenv("BIGQUERY_PROJECT_ID", "")
    BIGQUERY_DATASET: str = os.getenv("BIGQUERY_DATASET", "")
    FACILITY_LOCATION: str = os.getenv("FACILITY_LOCATION", "")
    PROCESS_WATER_CSV: str = os.getenv("PROCESS_WATER_CSV", "")
    PROCESS_WASTEWATER_CSV: str = os.getenv("PROCESS_WASTEWATER_CSV", "")
    PROCESS_SITE_COLUMN: str = os.getenv("PROCESS_SITE_COLUMN", "")
    PROCESS_SITE_NAME: str = os.getenv("PROCESS_SITE_NAME", "")
    FACILITY_TYPE: str = os.getenv("FACILITY_TYPE", "")

    @classmethod
    def validate(cls) -> None:
        """Validate that required configuration is present."""
        if not cls.APP_NAME:
            raise ValueError("APP_NAME environment variable is not set.")
        if not cls.EMAIL:
            raise ValueError("EMAIL environment variable is not set.")
        if not cls.CLIENT_ID:
            raise ValueError("CLIENT_ID environment variable is not set.")
        if not cls.CLIENT_SECRET:
            raise ValueError("CLIENT_SECRET environment variable is not set.")
        if not cls.PROCESS_SHEET_PATH:
            raise ValueError("PROCESS_SHEET_PATH environment variable is not set.")
        if not cls.BIGQUERY_PROJECT_ID:
            raise ValueError("BIGQUERY_PROJECT_ID environment variable is not set.")
        if not cls.BIGQUERY_DATASET:
            raise ValueError("BIGQUERY_DATASET environment variable is not set.")
        if not cls.FACILITY_LOCATION:
            raise ValueError("FACILITY_LOCATION environment variable is not set.")
        if not cls.PROCESS_WATER_CSV:
            raise ValueError("PROCESS_WATER_CSV environment variable is not set.")
        if not cls.PROCESS_WASTEWATER_CSV:
            raise ValueError("PROCESS_WASTEWATER_CSV environment variable is not set.")
        if not cls.PROCESS_SITE_COLUMN:
            raise ValueError("PROCESS_SITE_COLUMN environment variable is not set.")
        if not cls.PROCESS_SITE_NAME:
            raise ValueError("PROCESS_SITE_NAME environment variable is not set.")
        if not cls.FACILITY_TYPE:
            raise ValueError("FACILITY_TYPE environment variable is not set.")


config = Config()
