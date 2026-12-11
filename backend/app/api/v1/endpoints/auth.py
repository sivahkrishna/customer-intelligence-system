"""Authentication endpoints. Thin: validate, call the service, return."""

from typing import Annotated

from fastapi import APIRouter, Depends, status
from fastapi.security import OAuth2PasswordRequestForm

from backend.app.api.dependencies import CurrentUser, DbSession
from backend.app.core.security import create_access_token
from backend.app.schemas.user import Token, UserCreate, UserRead
from backend.app.services import user_service

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=UserRead, status_code=status.HTTP_201_CREATED)
def register(data: UserCreate, db: DbSession):
    """Create an account. The password is stored only as an Argon2 hash."""
    return user_service.register_user(db, data)


@router.post("/login", response_model=Token)
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DbSession):
    """Log in with username (or email) and password. Sent as a form, not JSON."""
    user = user_service.authenticate_user(db, form.username, form.password)
    token, expires_in = create_access_token(user.id)
    return Token(access_token=token, expires_in=expires_in)


@router.get("/me", response_model=UserRead)
def read_current_user(current_user: CurrentUser):
    """Return the logged-in user's profile. Requires a valid token."""
    return current_user