import asyncio
import contextlib
import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .account_purge import run_sweeps
from .api import (
    admin,
    assemblyai_webhook,
    bill_witnesses,
    health,
    internal,
    internal_embeddings,
    internal_search,
    public,
    semantic,
    swipe,
)
from .config import get_settings
from .security_headers import SecurityHeadersMiddleware
from .live_provisional import run_loop as provisional_loop


def configure_app_logging() -> None:
    """Print the app's own INFO logs (provisional records, ready adoptions, sweeps).

    Uvicorn configures only its own loggers, so without this every legtrack_media.*
    and media.* INFO line was dropped and only warnings reached Railway. stdout keeps
    Railway from tagging them as errors. Left alone when the root logger already has a
    handler (a module ran basicConfig), so nothing prints twice.
    """
    if logging.getLogger().handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
    for name in ("legtrack_media", "media"):
        logger = logging.getLogger(name)
        if not logger.handlers:
            logger.addHandler(handler)
        if logger.level == logging.NOTSET:
            logger.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # D24: purge proposals of accounts Clerk no longer has, once a day.
    settings = get_settings()
    tasks = []
    if settings.clerk_secret_key:
        tasks.append(asyncio.create_task(run_sweeps()))
    # Provisional transcripts for hearings the live feed heard end (live_provisional.py).
    if settings.live_feed_url and settings.live_provisional_poll_seconds > 0:
        tasks.append(asyncio.create_task(provisional_loop()))
    yield
    for task in tasks:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def create_app() -> FastAPI:
    configure_app_logging()
    settings = get_settings()
    docs_kwargs = (
        {}
        if settings.enable_openapi_docs
        else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    )
    app = FastAPI(
        title="StateLeg Media API",
        version=__version__,
        lifespan=lifespan,
        **docs_kwargs,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_origin_regex or None,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.include_router(health.router)
    app.include_router(internal.router, prefix="/internal")
    # Secret-header auth of its own (AssemblyAI never holds the service token).
    app.include_router(assemblyai_webhook.router, prefix="/internal")
    app.include_router(bill_witnesses.router, prefix="/internal")
    app.include_router(internal_embeddings.router, prefix="/internal")
    app.include_router(internal_search.router, prefix="/internal")
    app.include_router(admin.router, prefix="/api/modules/media/admin")
    app.include_router(public.router, prefix="/api/modules/media")
    app.include_router(semantic.router, prefix="/api/modules/media")
    app.include_router(swipe.router, prefix="/api/modules/media/admin")
    app.include_router(swipe.reader_router, prefix="/api/modules/media")
    return app


app = create_app()
