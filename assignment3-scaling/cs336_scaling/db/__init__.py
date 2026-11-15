import functools
from collections.abc import Generator
from typing import Annotated

from fastapi import Depends
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from cs336_scaling.config import settings_from_env


class Base(DeclarativeBase):
    pass


@functools.cache
def get_engine():
    return create_engine(settings_from_env().database_url, pool_pre_ping=True)


@functools.cache
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(
        bind=get_engine(),
        autoflush=False,
        expire_on_commit=False,
    )


def get_session() -> Generator[Session, None, None]:
    with get_session_factory()() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]


def init_db() -> None:
    import cs336_scaling.db.tables  # noqa: F401
    from sqlalchemy import inspect, text

    with get_engine().begin() as connection:
        connection.execute(text("SELECT pg_advisory_xact_lock(3362026)"))
        if inspect(connection).has_table("experiments"):
            # Add only local execution metadata; preserve all historical tables/columns.
            for definition in (
                "phase TEXT NOT NULL DEFAULT 'exploration'",
                "context JSONB NOT NULL DEFAULT '{}'::jsonb",
                "wall_reserved_seconds DOUBLE PRECISION NOT NULL DEFAULT 0",
                "wall_used_seconds DOUBLE PRECISION",
            ):
                connection.execute(
                    text(
                        f"ALTER TABLE experiments ADD COLUMN IF NOT EXISTS {definition}"
                    )
                )
        Base.metadata.create_all(bind=connection)
        if not connection.scalar(
            text("SELECT count(*) FROM experiments")
        ) and not connection.scalar(text("SELECT count(*) FROM budget_operations")):
            connection.execute(
                text(
                    "INSERT INTO schema_version(version) VALUES (3) ON CONFLICT DO NOTHING"
                )
            )


def init_user_main():
    import argparse
    import os
    from sqlalchemy import select
    from cs336_scaling.budget import lock_budget
    from cs336_scaling.db.tables import UserTable

    p = argparse.ArgumentParser()
    p.add_argument("--user", default="local")
    args = p.parse_args()
    settings_from_env()  # Load .env before reading the local user key.
    key = os.environ.get("A3_API_KEY")
    if not key:
        p.error("A3_API_KEY must be set")
    init_db()
    with get_session_factory().begin() as session:
        lock_budget(session)
        users = list(session.scalars(select(UserTable)))
        if any(u.sunet_id != args.user for u in users):
            raise ValueError("single-user database already belongs to a different user")
        user = session.get(UserTable, args.user)
        if user and user.api_key != key:
            raise ValueError("user already exists with a different key")
        if not user:
            session.add(UserTable(sunet_id=args.user, api_key=key))
    print(f"Local user {args.user} ready")
