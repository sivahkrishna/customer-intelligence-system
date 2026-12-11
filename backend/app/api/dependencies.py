"""Reusable dependencies injected into endpoints with Depends()."""

from typing import Annotated

from fastapi import Depends
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from backend.app.core.exceptions import AuthenticationError
from backend.app.core.security import decode_access_token
from backend.app.database.connection import get_db
from backend.app.models import User
from backend.app.services import user_service

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")

DbSession = Annotated[Session, Depends(get_db)]


def get_current_user(token: Annotated[str, Depends(oauth2_scheme)], db: DbSession) -> User:
    user_id = decode_access_token(token)
    user = user_service.get_user_by_id(db, user_id) if user_id is not None else None
    if user is None:
        raise AuthenticationError("Could not validate credentials.")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]