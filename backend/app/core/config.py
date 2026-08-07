"""
Core configuration and settings for the AI Surveillance Platform.
"""
from pydantic import BaseSettings, Field
from typing import List, Optional
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Application
    APP_NAME: str = "AI Surveillance Platform"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    ENVIRONMENT: str = "development"  # development, staging, production

    # API
    API_V1_PREFIX: str = "/api/v1"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Security
    SECRET_KEY: str = Field(
        default="change-this-secret-key-in-production",
        env="SECRET_KEY"
    )
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    ALGORITHM: str = "HS256"

    # Database - PostgreSQL
    DATABASE_HOST: str = Field(default="localhost", env="DATABASE_HOST")
    DATABASE_PORT: int = Field(default=5432, env="DATABASE_PORT")
    DATABASE_NAME: str = Field(default="surveillance_db", env="DATABASE_NAME")
    DATABASE_USER: str = Field(default="postgres", env="DATABASE_USER")
    DATABASE_PASSWORD: str = Field(default="postgres", env="DATABASE_PASSWORD")
    DATABASE_POOL_SIZE: int = Field(default=10, env="DATABASE_POOL_SIZE")
    DATABASE_MAX_OVERFLOW: int = Field(default=20, env="DATABASE_MAX_OVERFLOW")

    # TimescaleDB
    TIMESCALE_ENABLED: bool = Field(default=True, env="TIMESCALE_ENABLED")

    # Redis
    REDIS_HOST: str = Field(default="localhost", env="REDIS_HOST")
    REDIS_PORT: int = Field(default=6379, env="REDIS_PORT")
    REDIS_DB: int = Field(default=0, env="REDIS_DB")
    REDIS_PASSWORD: Optional[str] = Field(default=None, env="REDIS_PASSWORD")

    # Kafka / Message Bus
    KAFKA_ENABLED: bool = Field(default=False, env="KAFKA_ENABLED")
    KAFKA_BOOTSTRAP_SERVERS: str = Field(default="localhost:9092", env="KAFKA_BOOTSTRAP_SERVERS")
    KAFKA_EVENTS_TOPIC: str = "surveillance.events"
    KAFKA_ALERTS_TOPIC: str = "surveillance.alerts"

    # Object Storage (S3/MinIO)
    S3_ENDPOINT_URL: Optional[str] = Field(default=None, env="S3_ENDPOINT_URL")
    S3_ACCESS_KEY: Optional[str] = Field(default=None, env="S3_ACCESS_KEY")
    S3_SECRET_KEY: Optional[str] = Field(default=None, env="S3_SECRET_KEY")
    S3_BUCKET: str = Field(default="surveillance-storage", env="S3_BUCKET")
    S3_REGION: str = Field(default="us-east-1", env="S3_REGION")

    # AI Pipeline
    AI_DEVICE: str = Field(default="cuda", env="AI_DEVICE")  # cuda, cpu
    AI_BATCH_SIZE: int = Field(default=4, env="AI_BATCH_SIZE")
    AI_INFERENCE_fps: int = Field(default=30, env="AI_INFERENCE_FPS")
    AI_DETECTION_MODEL: str = Field(default="yolov8n.pt", env="AI_DETECTION_MODEL")
    AI_TRACKING_MODEL: str = Field(default="bytetrack", env="AI_TRACKING_MODEL")
    AI_REID_MODEL: str = Field(default="fastreid", env="AI_REID_MODEL")
    AI_TENSORRT_ENABLED: bool = Field(default=True, env="AI_TENSORRT_ENABLED")
    AI_DETECTION_CONFIDENCE_THRESHOLD: float = Field(default=0.5, env="AI_DETECTION_CONFIDENCE_THRESHOLD")
    AI_REID_CONFIDENCE_THRESHOLD: float = Field(default=0.7, env="AI_REID_CONFIDENCE_THRESHOLD")

    # Video Processing
    VIDEO_DECODER: str = Field(default="nvdec", env="VIDEO_DECODER")  # nvdec, ffmpeg
    VIDEO_INPUT_WIDTH: int = Field(default=1920, env="VIDEO_INPUT_WIDTH")
    VIDEO_INPUT_HEIGHT: int = Field(default=1080, env="VIDEO_INPUT_HEIGHT")
    VIDEO_OUTPUT_WIDTH: int = Field(default=640, env="VIDEO_OUTPUT_WIDTH")  # For inference
    VIDEO_OUTPUT_HEIGHT: int = Field(default=640, env="VIDEO_OUTPUT_HEIGHT")

    # Camera Management
    CAMERA_RECONNECT_ATTEMPTS: int = Field(default=5, env="CAMERA_RECONNECT_ATTEMPTS")
    CAMERA_RECONNECT_DELAY: int = Field(default=10, env="CAMERA_RECONNECT_DELAY")  # seconds
    CAMERA_HEALTH_CHECK_INTERVAL: int = Field(default=30, env="CAMERA_HEALTH_CHECK_INTERVAL")  # seconds

    # Zone Analytics
    ZONE_DWELL_TIME_THRESHOLD: int = Field(default=300, env="ZONE_DWELL_TIME_THRESHOLD")  # seconds
    ZONE_LOITERING_THRESHOLD: int = Field(default=600, env="ZONE_LOITERING_THRESHOLD")  # seconds

    # Alerts & Notifications
    ALERT_EMAIL_ENABLED: bool = Field(default=False, env="ALERT_EMAIL_ENABLED")
    ALERT_WEBHOOK_ENABLED: bool = Field(default=False, env="ALERT_WEBHOOK_ENABLED")
    ALERT_WEBHOOK_URL: Optional[str] = Field(default=None, env="ALERT_WEBHOOK_URL")
    ALERT_SMS_ENABLED: bool = Field(default=False, env="ALERT_SMS_ENABLED")

    # Data Retention
    RETENTION_DAYS_RAW_EVENTS: int = Field(default=90, env="RETENTION_DAYS_RAW_EVENTS")
    RETENTION_DAYS_VIDEO_CLIPS: int = Field(default=30, env="RETENTION_DAYS_VIDEO_CLIPS")
    RETENTION_DAYS_ANALYTICS: int = Field(default=365, env="RETENTION_DAYS_ANALYTICS")

    # Logging
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # CORS
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:8080"]

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
