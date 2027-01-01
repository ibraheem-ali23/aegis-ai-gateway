import re

_SNAPSHOT_DATE = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def strip_snapshot_date(model: str) -> str:
    """Return the name of a model without the date of a snapshot, such as gpt-6-luna-2026-10-01."""
    return _SNAPSHOT_DATE.sub("", model)
