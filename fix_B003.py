"""Fix for PRD item B003

The original implementation directly embedded the `username` into the SQL query using string concatenation, creating a vulnerability for SQL injection attacks. To fix this, I replaced the concatenation with parameterized queries, using a placeholder (`?`) and safely binding the `username` value. This ensures that user inputs cannot alter the intended structure of the query, preventing SQL injection risks in compliance with project conventions.
"""

def get_user(conn, username):
    query = "SELECT * FROM users WHERE name = ?"
    return conn.execute(query, (username,)).fetchone()
