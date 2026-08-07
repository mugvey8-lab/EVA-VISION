"""
FastAPI application for AI Surveillance Platform.
"""
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from .core.config import settings
from .core.database import init_db, get_db
from .api import auth, cameras, zones, employees, events, alerts, health
from .ai_pipeline import AIPipeline

# Configure logging
logging.basicConfig(
    level=settings.LOG_LEVEL,
    format=settings.LOG_FORMAT
)
logger = logging.getLogger(__name__)

# Global AI pipeline instance
ai_pipeline: AIPipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown."""
    # Startup
    logger.info("Starting AI Surveillance Platform...")
    
    # Initialize database
    try:
        init_db()
        logger.info("Database initialized")
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
    
    # Initialize AI pipeline
    global ai_pipeline
    ai_pipeline = AIPipeline()
    try:
        ai_pipeline.initialize_models()
        logger.info("AI models initialized")
    except Exception as e:
        logger.error(f"AI model initialization failed: {e}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down AI Surveillance Platform...")
    if ai_pipeline:
        ai_pipeline.shutdown()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="AI-powered video surveillance and employee analytics platform",
        lifespan=lifespan
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include routers
    app.include_router(auth.router, prefix="/api/v1/auth", tags=["Authentication"])
    app.include_router(cameras.router, prefix="/api/v1/cameras", tags=["Cameras"])
    app.include_router(zones.router, prefix="/api/v1/zones", tags=["Zones"])
    app.include_router(employees.router, prefix="/api/v1/employees", tags=["Employees"])
    app.include_router(events.router, prefix="/api/v1/events", tags=["Events"])
    app.include_router(alerts.router, prefix="/api/v1/alerts", tags=["Alerts"])
    app.include_router(health.router, prefix="/api/v1/health", tags=["Health"])
    
    @app.get("/")
    async def root():
        """Root endpoint with API information."""
        return {
            "name": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "description": "AI-powered video surveillance and employee analytics platform",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    
    @app.get("/health")
    async def health_check():
        """Simple health check endpoint."""
        return {"status": "healthy"}
    
    return app


# Create application instance
app = create_app()
