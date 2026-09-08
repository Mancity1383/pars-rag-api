"""Single-user identity used by the local, authentication-free API."""

from src.config.index import appConfig
from src.config.logging import get_logger
from src.services.oracle_db import oracle

logger = get_logger(__name__)


def get_current_owner_id() -> str:
    """Return the configured local owner and ensure its database row exists.

    This dependency deliberately does not inspect request headers or accept a
    caller-supplied identity. The API is a local single-user service; adding
    network exposure requires a real authentication layer in front of it.
    """

    owner_id = appConfig["local_owner_id"]
    existing = (
        oracle.table("users").select("clerk_id").eq("clerk_id", owner_id).execute()
    )
    if not existing.data:
        created = oracle.table("users").insert({"clerk_id": owner_id}).execute()
        if not created.data:
            raise RuntimeError("Could not initialize the local owner record")
        logger.info("local_owner_initialized", owner_id=owner_id)
    return owner_id
