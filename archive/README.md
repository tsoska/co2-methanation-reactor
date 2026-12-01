# Development archive

Retains original progressively developed scripts and implementation notes **for traceability and regression testing**. This folder is not the recommended execution interface.

- `legacy_scripts/`: historical runnable Python files. To reproduce an old script, use `uv run python -m archive.legacy_scripts.<module>` from the project root.
- `development_notes/`: original stage-specific documentation and old benchmark notes.

Do not delete the archive before verifying that all old studies and diagnostics have been migrated. Original input ZIP should be retained separately as a backup.
