# AGENTS.md — Project Conventions

## Code Style
- Use Python 3.10+ syntax.
- All functions must have type hints.
- Prefer explicit error messages over bare exceptions.

## Testing
- Each fix must include at least one doctest or inline verification comment.

## Security
- Never concatenate user input into SQL queries; use parameterised queries.

## File Handling
- Always use context managers (with open(...)) for file I/O.
