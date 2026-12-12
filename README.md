# MultiTrack

MultiTrack is a Python library implementing feature tracking approaches based on the normalized cross-correlation and
least-squares matching for usage on rock glaciers.

## Features
- Image alignment based on a reference area
- Creation of a grid of track points
- Feature tracking using the normalized cross-correlation or least-squares matching methods with symmetric and
  asymmetric search windows
- Visualization of movement data
- Calculation of the Level of Detection of a performed tracking
- Removing outliers based on movement bearing and movement rate in the surrounding area
- Tracking on non-georeferenced images and giving the results in pixels
	--> For this the respective shapefiles must be in image coordinates and have no valid CRS. This can be achieved by
deleting the "filename.prj" file from the folder where the "filename.shp" file is stored
- Optional 3D displacement from depth images when working with non-georeferenced photos
- Full documentation: `docs/multitrack_documentation.md`
- Absolute beginner installation + quickstart + input file layout: `docs/absolute_beginner_installation.md`
- Config templates: `configs/`

## Output File Levels

MultiTrack outputs movement data in three processing levels (L0-L2):

- **L0 (Raw)**: All tracked points with no filtering applied
- **L1 (LoD-filtered)**: Points above the Level of Detection threshold (includes outliers)
- **L2 (Valid)**: Points that pass all filters (above LoD AND no outliers)

## Quick start (CLI)

Follow the steps for your platform.

### Linux / macOS
1) Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2) Install the package in editable mode from the repo root (installs all dependencies):
   ```bash
   pip install -e .
   ```
3) Run the pipeline with a config:
   ```bash
   multitrack-run --config configs/your_config.toml
   ```

### Windows (PowerShell)
1) Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
2) Install the package in editable mode from the repo root (installs all dependencies):
   ```powershell
   pip install -e .
   ```
3) Run the pipeline with a config:
   ```powershell
   multitrack-run --config configs/your_config.toml
   ```

Notes:
- Performance of MultiTrack is better on Linux than Windows.
- Supported Python versions are 3.11, 3.12, 3.13, 3.14, and 3.15.
- Input filenames must contain a date token (e.g., `YYYY-MM-DD`, `YYYYMMDD`, or `YYYYMMDD-HHMMSS`). The date token can appear anywhere in the filename (e.g., `HS_2008_09_01.tif` will extract `2008_09_01` as the date).

## Batch Processing

For processing multiple configurations with automatic filtering based on identifiers, use the batch processing command:

```bash
multitrack-batch \
  --table-a path/to/table_a.csv \
  --config-col config_name \
  --class-col-a class \
  --table-b path/to/table_b.csv \
  --identifier-col identifier \
  --class-col-b class
```

### Table A (Config Mapping)

Maps configuration files to classes.

**Required columns:**
- `config_name`: Path to the TOML configuration file
- `class`: Class name for grouping

**Example:**
```csv
config_name,class
configs/example_large.toml,large
configs/example_small.toml,medium
```

### Table B (Identifier Classification)

Maps identifiers to classes.

**Required columns:**
- `identifier`: Identifier extracted from filenames (pattern: `id<identifier>`)
- `class`: Class name for grouping

**Example:**
```csv
identifier,class
9109,large
9110,large
9111,small
```

### Filename Pattern for Batch Processing

**Important:** For batch processing to work, your input image filenames must contain an identifier in the format `id<identifier>`, followed by a date token. Examples:

- `id9109_2024-06-09.tif` → identifier: `9109`, date: `2024-06-09`
- `id9110_HS_2025-07-01.tif` → identifier: `9110`, date: `2025-07-01`
- `id9111_20240901.tif` → identifier: `9111`, date: `20240901`

The identifier can appear anywhere in the filename, but must be preceded by `id`. The date token is extracted as described in the "CSV File Formats" section below.

### How Batch Processing Works

1. Reads Table A and Table B
2. For each configuration in Table A:
   - Gets the class associated with the config
   - Filters Table B to find all identifiers with that class
   - Filters identifiers to only those present in the input folder
   - Processes each identifier separately using the configuration
   - Replaces wildcards (`*`) in vector file names with the identifier

### Wildcard Support in Vector Files

Configuration files support wildcard patterns for vector file names. Supported formats are Shapefile, GeoJSON, and GeoPackage. The `*` wildcard is replaced with the actual identifier during batch processing.

**Example configuration:**
```toml
[geometry]
reference_geometry_filename = "reference_geometry_*.shp"
tracking_geometry_filename = "tracking_geometry_*.shp"
```

For identifier `9109`, this will load `reference_geometry_9109.shp` and `tracking_geometry_9109.shp`.

**Note:** Wildcard patterns are only valid when processing in batch mode with an identifier specified.

**Reference / Tracking Geometry:**
- Reference geometry files can include one or multiple singlepart polygons; they are combined into one reference geometry for alignment.
- Tracking geometry files can include points or one or multiple polygons. Provide an ID column to report stats per polygon; missing IDs are filled with the row index.
- Use `geometry.tracking_geometry_id_column` to choose the ID column name (default: `tracking_id`).

## CSV File Formats

### image_dates.csv

This CSV file maps image names, image IDs, or abbreviated date tokens to full dates. When provided, matching rows **override** the dates extracted from filenames. This is useful when the filename contains an abbreviated date (e.g., `2024`) but you need to specify the full date (e.g., `2024-06-15`), or when your filenames use arbitrary dataset IDs instead of date tokens. If this file is not provided or set to `"none"`, dates are extracted directly from the filenames.

**Required columns:**
- `dataset` or `file` or `year` or `file/year`: The filename without extension, the image ID, or the date token as it appears in the image filename. `year` and `file/year` are legacy aliases.
- `date`: The date in any supported format (see "Supported Date Token Formats" below). Missing parts default to standard values (month=01, day=01, hour=00, minute=00, second=00).

**Example:**
```csv
file;date
HS_2024-06-09;2024-06-15
HS_2025-07-08;2025-07-08
```

Or using date tokens:
```csv
year;date
2018;2018-01-01
2019;2019-06-15
2020;2020-12-31
2024;2024-06        # Will be parsed as 2024-06-01
```

Or using arbitrary dataset IDs from filenames:
```csv
dataset;date
1935002;2024-06-15
1935003;2025-07-08
```

**Note:** The delimiter can be either comma (`,`) or semicolon (`;`).

### image_pairs.csv

This CSV file defines custom image pairs for tracking. It is required when `pairing.mode` is set to `"custom"`.

**Required columns:**
- `dataset_earlier`: The dataset ID or date token of the earlier image
- `dataset_later`: The dataset ID or date token of the later image

Legacy fallback columns `date_earlier` and `date_later` are still accepted.

**Example:**
```csv
dataset_earlier;dataset_later
1935002;1935003
1935002;1935004
1935003;1935004
```

**Important notes:**
- The delimiter can be either comma (`,`) or semicolon (`;`)
- Dataset IDs must match the IDs used in `image_dates.csv` or the internal image IDs; date tokens must match the leading numeric tokens in your image filenames
- The system extracts the leading numeric token from filenames (e.g., `2024-06-09.tif` → `2024-06-09`)
- You can use abbreviated tokens if they uniquely identify the images (e.g., `24` for `2024-06-09.tif` if there's only one image from 2024)

### Supported Date Token Formats

Date tokens in filenames and CSV files are parsed flexibly:

| Format | Examples |
|--------|-----------|
| Year only | `2024`, `24` |
| Year-Month | `2024-09`, `2024_09`, `202409`, `24-09`, `24_09`, `2409` |
| Year-Month-Day | `2024-09-01`, `2024_09_01`, `20240901`, `24-09-01`, `24_09_01`, `240901` |
| With time | `2024-09-01-14-30-45`, `2024_09_01_14_30_45`, `20240901143045` |

**Separators:** `-`, `_`, or none

**Default values:** Missing parts default to: month=01, day=01, hour=00, minute=00, second=00

## Command-Line Options

The `multitrack-run` command supports the following options:

- `--config` (required): Path to TOML configuration file
- `--verbose`: Enable verbose output with detailed information about processing steps
- `--quiet`: Enable quiet mode with minimal output (only essential messages)

### Examples

Run with verbose output:
```bash
multitrack-run --config configs/your_config.toml --verbose
```

Run in quiet mode (minimal output):
```bash
multitrack-run --config configs/your_config.toml --quiet
```

## Project layout

- Code lives under `src/` (src layout). This avoids accidental imports from the repo root
  and keeps project files (docs/configs) clearly separated from Python package code.

## Acknowledgment
The code in this respository is written by Lisa Rehn and Simon Ebert and maintained by Simon Ebert and Lisa Rehn. Its first version is
based on the master thesis "Comparison and Python Implementation of Different Image Tracking Approaches Using the Example
of the Kaiserberg Rock Glacier" by Simon Ebert.


## License
This project is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0) License.
