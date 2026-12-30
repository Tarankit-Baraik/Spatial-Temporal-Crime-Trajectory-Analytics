# Data

Everything here except this file and `snapshot.json` is ignored by Git.

- `raw/`: untouched downloads (crime, weather, area boundaries). Never edit these files.
- `snapshot.json`: size, date and SHA-256 checksum of the raw files. The pipeline stops when a raw file does not match it.
- `interim/`: cleaned records.
- `processed/`: daily counts, weather and model predictions.

`python -m src.cli download` fetches raw files that are missing. The city revises old records, so a new download will probably not match the committed checksums, and the command then stops. Delete `snapshot.json` to accept the new files. Results will then differ slightly from the published ones.

Columns and row counts: [`docs/data_dictionary.md`](../docs/data_dictionary.md).
