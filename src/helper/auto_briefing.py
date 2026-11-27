"""Auto-Briefing generator — يولد ملخص عربي تلقائي بعد رفع البيانات."""
import logging
from typing import Optional, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LLMClient = Callable[[str], str]


def generate_briefing(
    df: pd.DataFrame,
    llm_client: Optional[LLMClient] = None,
) -> str:
    """يولد ملخص عربي (4-5 جمل) يشرح أهم ما في البيانات."""
    raise NotImplementedError("Filled in next commit")
