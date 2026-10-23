# Rules for this repository

- Use f-strings for all interpolation in log and print messages. Never use `%` formatting, `.format()`, or logger format arguments.
- Use typed classes with explicit fields and dot access instead of dictionaries for structured application data.
- Use StrEnum instead of Literal for string choices.
- Use callouts in markdown to highlight important information, warnings, and notes.
- Define each tunable value (interval, limit, threshold) once as a named constant or config field. Derive error messages, docstrings, API arguments, and test data from it instead of repeating the literal, so changing the value needs one edit.
- Base configuration files, infrastructure scripts, and non-trivial library usage on examples from the official documentation. Add a one-line comment with the link to the exact docs page next to the code it supports. Open the link first to confirm it loads and covers that code; never cite a URL from memory. If no official page covers a choice, say so in the comment.
- Prefer functions that return a value over helpers that only change global state, and name every function after what it does and acts on (`connect_mlflow`, not `connect`).
- When a comment line follows a code line with the same indentation, put one blank line before the comment. Do not add one when the comment is the first line of a block, such as right after `if ...:`.
