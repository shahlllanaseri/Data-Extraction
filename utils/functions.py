
import re
from utils import config

def get_next_api_key(api_keys):
    """
    Cycle through a list of API keys using a global counter.

    This helps avoid rate-limiting by rotating across multiple keys.

    Args:
        api_keys (list[str]): A list of API key strings.

    Returns:
        str: The next API key in a round-robin fashion.
    """
    config.counter_index_API = config.counter_index_API + 1
    key = api_keys[(config.counter_index_API + 1) % len(api_keys)]
    return key
