# Absolute Beginner Installation (CLI)

This guide explains how to install MultiTrack from scratch.
It assumes no prior Python or Git experience.

---

## Linux (Ubuntu / Debian-based)

Install Python 3.11–3.15 and Git:
```bash
sudo apt update
sudo apt upgrade # optional, confirm with "y"
sudo apt install -y python3 python3-venv python3-pip git
```

Download the repository:
```bash
cd ~
git clone https://github.com/lisasophie/MultiTrack.git
cd MultiTrack
```

Create and activate a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the package in editable mode (installs all dependencies):
```bash
pip install -e .
```

Start with the example workflows described in [`docs/example_workflows.md`](example_workflows.md). The two examples are:

- `00_example_two_images`: the smallest workflow with two images
- `01_example_image_series`: several images with an `image_dates.csv` file
- `02_example_non_georeferenced`: an advanced workflow for camera-based images

The example files are placeholders and are not runnable until valid images, shapefiles, CSV content, and TOML settings have been added.

Run the pipeline with a config:
```bash
multitrack-run --config configs/your_config.toml
```

---

## Windows (PowerShell)

Install Python:
- Download any supported Python version from https://www.python.org/downloads/windows/: Python 3.11, 3.12, 3.13, 3.14, or 3.15 (64-bit).
- During installation, check **"Add python.exe to PATH"**
- After successful installation, check **"Disable path length limit"**

Install Git:
- Download from https://git-scm.com/download/win
- Default installer settings are sufficient

Download the repository:
```powershell
cd "$env:USERPROFILE\Documents"
git clone https://github.com/lisasophie/MultiTrack.git
cd MultiTrack
```

Create and activate a virtual environment:
```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

If script execution is blocked, run once:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Install the package in editable mode (installs all dependencies):
```powershell
pip install -e .
```

Start with the example workflows described in [`docs/example_workflows.md`](example_workflows.md). The two examples are:

- `00_example_two_images`: the smallest workflow with two images
- `01_example_image_series`: several images with an `image_dates.csv` file
- `02_example_non_georeferenced`: an advanced workflow for camera-based images

The example files are placeholders and are not runnable until valid images, shapefiles, CSV content, and TOML settings have been added.

Run the pipeline with a config:
```powershell
multitrack-run --config configs\your_config.toml
```

---

## Quickstart (Every Run)

After installation, these are the steps you repeat each time you want to run MultiTrack.

For a first run, use a completed example configuration. The configuration, input folder, and output folder use matching names:

```text
configs/00_example_two_images.toml
input/00_example_two_images/
output/00_example_two_images/
```

Linux:
```bash
cd ~/MultiTrack
source .venv/bin/activate
multitrack-run --config configs/00_example_two_images.toml
```

Windows (PowerShell):
```powershell
cd $env:USERPROFILE\Documents\MultiTrack
.\.venv\Scripts\activate
multitrack-run --config configs\00_example_two_images.toml
```

For your own data, copy an example TOML file, change its input and output paths, and adjust the processing parameters as needed.

---

## Command-Line Options

The `multitrack-run` command supports the following options:

- `--config` (required): Path to TOML configuration file
- `--verbose`: Enable verbose output with detailed information about processing steps
- `--quiet`: Enable quiet mode with minimal output (only essential messages)
- `--no-color`: Disable colored terminal output
- `--log-file PATH`: Write logs to a specific file
- `--log-level LEVEL`: Set file logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`)

### Examples

Run with verbose output:
```bash
multitrack-run --config configs/your_config.toml --verbose
```

Run in quiet mode (minimal output):
```bash
multitrack-run --config configs/your_config.toml --quiet
```

---

## Input Files: Where They Go

Your config file (e.g. `configs/your_config.toml`) controls where input files are read from.
Check and update these entries:

- `paths.input_folder`: folder that contains the input images
- `paths.date_csv_path`: CSV file with image dates (or `"none"` if not used)
- `paths.pairs_csv_path`: CSV file with image pairs (or `"none"` if not used)
- `geometry.tracking_geometry_filename` and `geometry.reference_geometry_filename`: vector files with tracking geometry / reference geometry (`.shp`, `.geojson`, `.json`, `.fgb`, or `.gpkg`). Tracking points and reference points are used directly; polygons generate points.
- Reference geometry files can contain points or one or multiple singlepart polygons; polygon features are combined for alignment.
- Tracking geometry files can contain points or one or multiple polygons. Provide an ID column to report stats per polygon; missing IDs are filled with the row index. Use `geometry.tracking_geometry_id_column` to choose the ID column name (default: `tracking_id`).
- **Optional fallback**: If `reference_geometry_filename` is set to `"none"` or the file doesn't exist, the system will automatically use image bounds as the reference geometry for point-based tracking input.

Example (from `configs/example_config.toml`):
```toml
[paths]
input_folder = "../input/hillshades"
date_csv_path = "../input/hillshades/image_dates.csv"
pairs_csv_path = "../input/hillshades/image_pairs.csv"

[geometry]
reference_geometry_filename = "reference_geometry.shp"
tracking_geometry_filename = "tracking_geometry.shp"
```

---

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

---

## Batch Processing Mode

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
- `identifier`: Identifier extracted from filenames (**pattern: `id<identifier>`**)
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

The identifier can appear anywhere in the filename, but must be preceded by `id`. The date token is still extracted as usual (see "Supported Date Token Formats" above).

### Vector File Wildcards in Batch Mode

Configuration files support wildcard patterns for vector file names. The `*` wildcard is replaced with the actual identifier during batch processing.

**Example configuration:**
```toml
[geometry]
reference_geometry_filename = "reference_geometry_*.shp"
tracking_geometry_filename = "tracking_geometry_*.shp"
```

For identifier `9109`, this will load `reference_geometry_9109.shp` and `tracking_geometry_9109.shp`.

**Note:** Wildcard patterns are only valid when processing in batch mode with an identifier specified.

### How Batch Processing Works

1. Reads Table A and Table B
2. For each configuration in Table A:
   - Gets the class associated with the config
   - Filters Table B to find all identifiers with that class
   - Filters identifiers to only those present in the input folder (by checking for filenames containing `id<identifier>`)
   - Processes each identifier separately using the configuration
   - Replaces wildcards (`*`) in vector file names with the identifier

**Reference / Tracking Geometry:**
- Reference geometry files can include one or multiple singlepart polygons; they are combined into one reference geometry for alignment.
- Tracking geometry files can include one or multiple polygons. Provide an ID column to report statistics per polygon; missing IDs are filled with row indices.
- Use `geometry.tracking_geometry_id_column` to choose the ID column name (default: `tracking_id`).
