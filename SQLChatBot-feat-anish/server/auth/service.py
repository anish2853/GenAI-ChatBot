from __future__ import annotations

from shared.models.api import LoginRequest, LoginResponse, LogoutRequest, LogoutResponse


class AuthService:
    """Placeholder auth boundary for future persistent auth/session storage."""

    def login(self, request: LoginRequest) -> LoginResponse:
        return LoginResponse(
            success=True,
            user_id=request.username or "anonymous",
            message="Authentication architecture prepared; persistent auth not implemented yet.",
            metadata={"auth_state": "prepared_only"},
        )

    def logout(self, request: LogoutRequest) -> LogoutResponse:
        return LogoutResponse(
            success=True,
            message="Logout boundary prepared; persistent sessions not implemented yet.",
            metadata={"auth_state": "prepared_only", "session_id": request.session_id},
        )
