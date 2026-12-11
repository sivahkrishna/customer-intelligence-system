"""Logging setup. Rule: never log passwords, tokens or secrets."""

import logging


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    # At INFO level SQLAlchemy would print every SQL statement; use SQL_ECHO for that
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)