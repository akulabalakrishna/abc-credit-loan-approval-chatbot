"""Optional settings for the local Streamlit website."""
import os

from storage import AuditUnavailable


def load_local_settings(secrets) -> None:
    """Read optional top-level settings from the private local Secrets file."""
    try:
        for key in ("ADMIN_PASSWORD", "ABC_PII_SALT"):
            value = secrets.get(key)
            if value is not None:
                os.environ[key] = str(value)
    except FileNotFoundError:
        return
    except Exception:
        raise AuditUnavailable("Check the TOML in your local .streamlit/secrets.toml file.") from None
