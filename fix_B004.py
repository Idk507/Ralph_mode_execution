"""Fix for PRD item B004

The issue stemmed from potential resource leaks due to the file handle remaining open if an exception occurred prior to the `f.close()` line. By utilizing Python's `with` statement for file operations, the file handle is automatically closed, even if exceptions arise during `f.read()` or `json.loads`. This eliminates leaks and adheres to safe resource management practices. Additionally, catching exceptions and providing a descriptive error message ensures error handling remains user-friendly and robust.
"""

import json

def read_config(path):
    try:
        with open(path) as f:  # Using 'with' ensures file is closed automatically
            data = f.read()
            config = json.loads(data)
        return config
    except Exception as e:
        raise RuntimeError(f"Failed to read config: {e}")
