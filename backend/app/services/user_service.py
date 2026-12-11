"""Business logic for users. Knows nothing about HTTP."""

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.exceptions import AuthenticationError, ConflictError
from backend.app.core.security import hash_password, verify_password
from backend.app.models import User
from backend.app.schemas.user import UserCreate


def get_user_by_id(db: Session, user_id: int) -> User | None:
    return db.get(User, user_id)


def register_user(db: Session, data: UserCreate) -> User:
    already_taken = db.scalar(
        select(User).where(or_(User.username == data.username, User.email == data.email))
    )
    if already_taken is not None:
        raise ConflictError("That username or email is already registered.")

    user = User(
        username=data.username,
        email=data.email,
        hashed_password=hash_password(data.password),
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        # Two people registering the same name at the same instant: the database decides
        db.rollback()
        raise ConflictError("That username or email is already registered.")
    db.refresh(user)
    return user


def authenticate_user(db: Session, identifier: str, password: str) -> User:
    """Log in with username or email. The error is identical for every kind of failure."""
    identifier = identifier.strip().lower()
    user = db.scalar(
        select(User).where(or_(User.username == identifier, User.email == identifier))
    )
    password_ok = verify_password(password, user.hashed_password if user else None)
    if user is None or not password_ok:
        raise AuthenticationError("Incorrect username or password.")
    return user