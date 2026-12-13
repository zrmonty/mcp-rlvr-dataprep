"""DataBackend Protocol and SQLite/production adapters for WealthTech."""

from mcp_rlvr.domains.wealthtech.adapters.orion import (
    OrionAdapterConfig,
    OrionPortfolioAdapter,
)
from mcp_rlvr.domains.wealthtech.adapters.postgres import (
    PostgresReadReplicaAdapter,
    PostgresReadReplicaConfig,
)
from mcp_rlvr.domains.wealthtech.adapters.protocol import DataBackend, PIIContext
from mcp_rlvr.domains.wealthtech.adapters.redis_cache import (
    RedisLookaheadCacheAdapter,
    RedisLookaheadCacheConfig,
)
from mcp_rlvr.domains.wealthtech.adapters.salesforce import (
    SalesforceFSCAdapter,
    SalesforceFSCConfig,
)
from mcp_rlvr.domains.wealthtech.adapters.sqlite_backend import SQLiteDataBackend

__all__ = [
    "DataBackend",
    "OrionAdapterConfig",
    "OrionPortfolioAdapter",
    "PIIContext",
    "PostgresReadReplicaAdapter",
    "PostgresReadReplicaConfig",
    "RedisLookaheadCacheAdapter",
    "RedisLookaheadCacheConfig",
    "SQLiteDataBackend",
    "SalesforceFSCAdapter",
    "SalesforceFSCConfig",
]
