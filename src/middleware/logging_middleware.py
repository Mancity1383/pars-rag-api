import time
import uuid
from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from src.config.logging import clear_context, get_logger, set_request_id
from src.monitoring import metrics

logger = get_logger(__name__)


class LoggingMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp):
        super().__init__(app)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        supplied_id = request.headers.get("x-request-id", "")
        request_id = (
            supplied_id
            if supplied_id and len(supplied_id) <= 128
            else str(uuid.uuid4())
        )
        set_request_id(request_id)
        request.state.request_id = request_id
        start_time = time.perf_counter()
        metrics.request_started()
        logger.info(
            "request_started",
            method=request.method,
            path=request.url.path,
            query_keys=sorted(request.query_params.keys()),
            client_host=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
        )
        try:
            response = await call_next(request)  # Process the request
            duration = time.perf_counter() - start_time
            route = request.scope.get("route")
            route_path = getattr(route, "path", request.url.path)
            metrics.request_finished(
                request.method, route_path, response.status_code, duration
            )
            logger.info(
                "request_completed",
                method=request.method,
                path=request.url.path,
                route=route_path,
                status_code=response.status_code,
                duration_ms=round(duration * 1000, 2),
            )
            response.headers["X-Request-ID"] = request_id
            return response

        except Exception as e:
            duration = time.perf_counter() - start_time
            metrics.request_finished(request.method, request.url.path, 500, duration)
            logger.error(
                "request_failed",
                method=request.method,
                path=request.url.path,
                duration_ms=round(duration * 1000, 2),
                error_type=type(e).__name__,
                error=str(e),
                exc_info=True,
            )
            raise

        finally:
            clear_context()
