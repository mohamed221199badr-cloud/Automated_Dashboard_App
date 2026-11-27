"""Small helpers shared by the EDA and Insights engines."""


def fmt(n) -> str:
    """Compact number format for plain-language sentences."""
    return f"{n:,.0f}" if abs(n) >= 100 else f"{n:,.2f}".rstrip("0").rstrip(".")
