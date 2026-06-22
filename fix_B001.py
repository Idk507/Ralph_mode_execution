"""Fix for PRD item B001

The bug stemmed from an incorrect formula to calculate the start index for pagination. By changing the calculation from `page * page_size` to `(page - 1) * page_size`, we correctly align the logic with typical pagination conventions where the first page is `page=1`. I also added type hints and a doctest to conform to project conventions.
"""

def get_page_items(items: list, page: int, page_size: int) -> list:
    """
    Fetch items of the requested page.

    Args:
        items (list): The complete list of items.
        page (int): Page number (1-based).
        page_size (int): Number of items per page.

    Returns:
        list: Items for the requested page.

    Example:
        >>> get_page_items([1, 2, 3, 4, 5], 1, 2)
        [1, 2]
        >>> get_page_items([1, 2, 3, 4, 5], 3, 2)
        [5]
    """
    start = (page - 1) * page_size  # Adjusted formula for 1-based index
    end = start + page_size
    return items[start:end]
