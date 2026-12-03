class EtlError(Exception):
    """The ETL run cannot continue; the message tells the operator what to fix."""
