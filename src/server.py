import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config.index import appConfig
from src.config.logging import configure_logging, get_logger

# Configure API logging before importing routes and their service modules.
configure_logging()

from src.middleware.logging_middleware import LoggingMiddleware  # noqa: E402
from src.monitoring import metrics  # noqa: E402
from src.routes.chatRoutes import router as chatRoutes  # noqa: E402
from src.routes.projectFilesRoutes import router as projectFilesRoutes  # noqa: E402
from src.routes.projectRoutes import router as projectRoutes  # noqa: E402

logger = get_logger(__name__)

logger.info("initializing_application", version="1.0.0")

# Create FastAPI app
app = FastAPI(
    title="Six-Figure AI Engineering API",
    description="Backend API for Six-Figure AI Engineering application",
    version="1.0.0",
)

# Add logging middleware (should be first to capture all requests)
app.add_middleware(LoggingMiddleware)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=appConfig["cors_allowed_origins"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger.info("middleware_configured")

app.include_router(projectRoutes, prefix="/api/projects")
app.include_router(projectFilesRoutes, prefix="/api/projects")
app.include_router(chatRoutes, prefix="/api/chats")

logger.info("routes_registered", route_count=3)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    logger.debug("health_check_called")
    snapshot = metrics.snapshot()
    return {
        "status": "healthy",
        "version": "1.0.0",
        "uptime_seconds": snapshot["uptime_seconds"],
    }


@app.get("/metrics")
async def application_metrics():
    """Operational counters and bounded latency summaries for dashboards."""
    return metrics.snapshot()


logger.info("application_ready")
