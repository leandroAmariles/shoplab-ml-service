"""Typed errors: each one carries the stable code and HTTP status the API answers with (contracts/http-api.md)."""

from app.domain.models import UnavailableReason


class ServiceError(Exception):
    code = "SLHD_ML_00007"
    status_code = 500
    message = "Unexpected error"

    def __init__(self, detail: str | None = None):
        super().__init__(self.message)
        self.detail = detail


class InvalidRequestError(ServiceError):
    code = "SLHD_ML_00001"
    status_code = 422
    message = "Invalid request"


class PayloadTooLargeError(ServiceError):
    code = "SLHD_ML_00002"
    status_code = 413
    message = "Request body too large"


class UnauthorizedError(ServiceError):
    code = "SLHD_ML_00003"
    status_code = 401
    message = "Missing or invalid administration credential"


class ReloadDisabledError(ServiceError):
    code = "SLHD_ML_00004"
    status_code = 403
    message = "Model reload is disabled"


class ModelUnavailableError(ServiceError):
    code = "SLHD_ML_00005"
    status_code = 503
    message = "No model is loaded"


class ReloadFailedError(ServiceError):
    code = "SLHD_ML_00006"
    status_code = 502
    message = "Model reload failed"


class InternalError(ServiceError):
    pass


ERROR_CODES: tuple[str, ...] = tuple(
    error.code
    for error in (
        InvalidRequestError,
        PayloadTooLargeError,
        UnauthorizedError,
        ReloadDisabledError,
        ModelUnavailableError,
        ReloadFailedError,
        InternalError,
    )
)


class ModelLoadError(Exception):
    """A registered version could not be obtained or activated. Not an HTTP error by itself."""

    def __init__(self, reason: UnavailableReason, cause: str = ""):
        super().__init__(f"{reason}: {cause}" if cause else str(reason))
        self.reason = reason
        # A short description without addresses or credentials: usually the type of the original exception.
        self.cause = cause
