"""Error raised when the local audit database cannot save an operation."""


class AuditUnavailable(RuntimeError):
    """The application must pause until audit storage can be reached."""
