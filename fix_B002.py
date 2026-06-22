"""Fix for PRD item B002

The root issue was the lack of input validation in the `average()` function, which led to a division by zero when an empty list was processed. To address this, I added a conditional check (`if not numbers`) to validate the input and return `0` for empty lists. Alternatively, an exception could be raised—this depends on project requirements. This aligns with conventions on explicit error handling and safeguards against potential runtime crashes.
"""

def average(numbers):
    if not numbers:  # Check if the list is empty
        return 0  # Return 0 or handle appropriately (e.g., raise ValueError)
    return sum(numbers) / len(numbers)
