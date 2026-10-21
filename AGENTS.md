# Rules for this repository

- Use f-strings for all interpolation in log and print messages. Never use `%` formatting, `.format()`, or logger format arguments.
- Use typed classes with explicit fields and dot access instead of dictionaries for structured application data.
- Use StrEnum instead of Literal for string choices.
- Use callouts in markdown to highlight important information, warnings, and notes.
- Define each tunable value (interval, limit, threshold) once as a named constant or config field. Derive error messages, docstrings, API arguments, and test data from it instead of repeating the literal, so changing the value needs one edit.
