#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MultiTrack Pipeline Orchestrator

This module provides the main pipeline orchestrator for MultiTrack, which:
- Loads configuration from TOML files
- Aligns image pairs using cross-correlation
- Tracks movement between images
- Filters outliers and calculates level of detection
- Generates plots and saves results
- Supports caching for improved performance

The main entry point is `run_from_config()` which processes all image pairs
specified in the configuration file.
"""

import argparse
import csv
import hashlib
import os
import sys
import time
import datetime as dt
from pathlib import Path
from typing import Optional
import logging
import warnings

from MultiTrack.DataProcessing.ImageEnhancement import normalize_image_enhancement
from MultiTrack.DataProcessing.ImagePreprocessing import undistort_polygon

try:
    import tomllib
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "tomllib is required to read TOML configs. Use Python 3.11+ or install tomli."
    ) from exc

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS as PyprojCRS

from .ImageTracking.ImagePair import ImagePair
from .ImageTracking.TrackMovement import TrackingPointRatioError
from .Parameters.FilterParameters import FilterParameters
from .Parameters.AlignmentParameters import AlignmentParameters
from .Parameters.TrackingParameters import TrackingParameters

from .Utils import (
    collect_pairs, ensure_dir,abbr_enhancement, abbr_output_units,
    make_effective_extents_from_deltas,processing_hash, hash_directory_name, write_hash_metadata, file_hash
)

from .Cache import (
    alignment_cache_paths, has_enhanced_master_cache, load_alignment_cache,
    save_alignment_cache,
    load_tracking_cache, save_tracking_cache,
    load_lod_cache, save_lod_cache,
)
from .CreateGeometries.HandleGeometries import random_points_on_polygon_by_number
from .ConsoleOutput import ConsoleOutput, get_console, reset_console


def _resolve_config_path(path: str) -> Path:
    """
    Resolve a configuration file path to an absolute path.

    For relative paths, resolves from the repository root (where pyproject.toml
    is located) to keep CLI behavior stable regardless of current working directory.

    Parameters
    ----------
    path : str
        Path to the configuration file (can be relative or absolute).

    Returns
    -------
    Path
        Absolute path to the configuration file.
    """
    path_obj = Path(path)
    if not path_obj.is_absolute():
        # Resolve relative config paths from the repo root to keep CLI stable.
        repo_root = Path(__file__).resolve()
        while repo_root != repo_root.parent and not (repo_root / "pyproject.toml").exists():
            repo_root = repo_root.parent
        path_obj = repo_root / path_obj
    return path_obj


def _load_config(path: str | Path) -> dict:
    """
    Load a TOML configuration file.

    Parameters
    ----------
    path : str or Path
        Path to the TOML configuration file.

    Returns
    -------
    dict
        Dictionary containing the parsed configuration.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    """
    path_obj = Path(path).expanduser()
    if not path_obj.is_absolute():
        path_obj = path_obj.resolve()
    if not path_obj.exists():
        raise FileNotFoundError(f"Config file not found: {path_obj}")
    with path_obj.open("rb") as f:
        return tomllib.load(f)


def _get(cfg: dict, section: str, key: str, default=None):
    """
    Get a configuration value with optional default.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary.
    section : str
        Configuration section name.
    key : str
        Configuration key within the section.
    default : any, optional
        Default value to return if the key is not found. Default is None.

    Returns
    -------
    any
        The configuration value or the default if not found.
    """
    if section not in cfg or key not in cfg[section]:
        return default
    return cfg[section][key]


def _require(cfg: dict, section: str, key: str) -> str:
    """
    Get a required configuration value.

    Parameters
    ----------
    cfg : dict
        Configuration dictionary.
    section : str
        Configuration section name.
    key : str
        Configuration key within the section.

    Returns
    -------
    any
        The configuration value.

    Raises
    ------
    KeyError
        If the configuration value is not found.
    """
    if section not in cfg or key not in cfg[section]:
        raise KeyError(f"Missing required config value: [{section}] {key}")
    return cfg[section][key]


def _as_optional_value(value):
    """
    Convert a value to None if it represents an empty or null value.

    Parameters
    ----------
    value : any
        Value to check.

    Returns
    -------
    any or None
        None if the value is None, empty string, "none", or "null" (case-insensitive).
        Otherwise returns the original value.
    """
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ("", "none", "null"):
        return None
    return value


def _resolve_path(value, base_dir: Path):
    """
    Resolve a path relative to a base directory.

    Parameters
    ----------
    value : str or None
        Path to resolve. If None, returns None.
    base_dir : Path
        Base directory for resolving relative paths.

    Returns
    -------
    str or None
        Absolute path as string, or None if value is None.
    """
    if value is None:
        return None
    path_obj = Path(value)
    if not path_obj.is_absolute():
        path_obj = (base_dir / path_obj).resolve()
    return str(path_obj)


def _find_file_recursive(search_folder: str, filename: str) -> str | None:
    """
    Recursively search for a file by name in a folder and its subfolders.
    
    Parameters
    ----------
    search_folder : str
        The base folder to search in.
    filename : str
        The filename to search for.
    
    Returns
    -------
    str or None
        The full path to the file if found and unique, None if not found.
    
    Raises
    ------
    ValueError
        If the file is found in multiple locations.
    """
    from .ConsoleOutput import get_console
    console = get_console()
    
    matches = []
    search_path = Path(search_folder)
    
    # Recursively search for the file
    for root, dirs, files in os.walk(search_path):
        if filename in files:
            matches.append(str(Path(root) / filename))
    
    # If no matches found, return None
    if not matches:
        return None
    
    # If multiple matches found, raise error
    if len(matches) > 1:
        error_msg = f"Duplicate files found with name '{filename}':\n"
        for match in matches:
            error_msg += f"  - {match}\n"
        console.error(error_msg)
        raise ValueError(
            f"Multiple files with the name '{filename}' found in the input folder "
            "and its subdirectories. Please ensure each file has a unique name. "
            f"See console output for details."
        )
    
    # Return the single match
    return matches[0]


def _resolve_input_path(value: str | None, input_folder: str, config_dir: Path) -> str | None:
    """
    Resolve an input file path, searching recursively in input_folder and its subfolders.
    
    This function implements the following resolution strategy:
    1. If the path is absolute, use it as-is
    2. If the path is relative:
       a. Recursively search for the filename in input_folder and all subfolders
       b. If not found recursively, try to resolve it relative to config_dir (fallback)
    
    Parameters
    ----------
    value : str or None
        Path to resolve. If None, returns None.
    input_folder : str
        The input folder where files are searched first (searches recursively in subfolders).
    config_dir : Path
        The directory containing the config file (fallback for relative paths).

    Returns
    -------
    str or None
        Absolute path as string, or None if value is None.

    Raises
    ------
    ValueError
        If the file is found in multiple locations within input_folder subdirectories.
    """
    if value is None:
        return None
    
    path_obj = Path(value)
    
    # If absolute path, use it directly
    if path_obj.is_absolute():
        return str(path_obj)
    
    # Try recursive search in input_folder first
    recursive_match = _find_file_recursive(input_folder, value)
    if recursive_match is not None:
        return recursive_match
    
    # Fallback: resolve relative to config_dir (original behavior)
    config_path = config_dir / path_obj
    if config_path.exists():
        return str(config_path.resolve())
    
    # File not found anywhere
    return None


def _resolve_required_path(value: str, section: str, key: str,
                           input_folder: str, config_dir: Path) -> str:
    """Resolve a required configured path and report all search locations on failure."""
    resolved = _resolve_input_path(value, input_folder, config_dir)
    if resolved is None:
        raise FileNotFoundError(
            f"Configuration error: [{section}] {key} = {value!r} could not be found. "
            f"Searched in '{input_folder}' and relative to '{config_dir}'."
        )
    return resolved


def _read_polygon_vector(path: str | Path) -> gpd.GeoDataFrame:
    """Read a stable or moving area from a supported vector file."""
    vector_path = Path(path)
    supported_extensions = {".shp", ".geojson", ".json", ".gpkg"}
    if vector_path.suffix.lower() not in supported_extensions:
        supported = ", ".join(sorted(supported_extensions))
        raise ValueError(
            f"Unsupported polygon vector format '{vector_path.suffix}'. "
            f"Supported formats are: {supported}."
        )
    # GeoPackage layer selection is intentionally not exposed; geopandas uses
    # the default layer when reading the file.
    return gpd.read_file(vector_path)


def _crs_label(crs) -> str:
    """
    Get a string label for a coordinate reference system.

    Parameters
    ----------
    crs : any
        Coordinate reference system object or None.

    Returns
    -------
    str
        String representation of the CRS, or "none" if CRS is None.
    """
    return "none" if crs is None else str(crs)


def _normalize_crs(crs):
    """
    Normalize a coordinate reference system to a pyproj CRS object.

    Parameters
    ----------
    crs : any
        Coordinate reference system in any format accepted by pyproj.

    Returns
    -------
    PyprojCRS or None
        Normalized CRS object, or None if input is None.
    """
    if crs is None:
        return None
    return PyprojCRS.from_user_input(crs)


def _resolve_common_crs(polygons_crs, image_path_1, image_path_2):
    """
    Resolve and validate the common coordinate reference system for images and polygons.

    Ensures that both images have the same CRS and that it matches the polygon CRS.

    Parameters
    ----------
    polygons_crs : any
        Coordinate reference system of the polygons.
    image_path_1 : str
        Path to the first image.
    image_path_2 : str
        Path to the second image.

    Returns
    -------
    any
        The common CRS, or None if both images and polygons have no CRS.

    Raises
    ------
    ValueError
        If CRS mismatch is detected between images or between images and polygons.
    """
    with rasterio.open(image_path_1, "r") as file1, rasterio.open(image_path_2, "r") as file2:
        image_crs_1 = file1.crs
        image_crs_2 = file2.crs

    if image_crs_1 is None and image_crs_2 is None:
        image_crs = None
    elif image_crs_1 is None or image_crs_2 is None:
        raise ValueError(
            f"CRS missing in one image: {image_path_1} crs={image_crs_1}, "
            f"{image_path_2} crs={image_crs_2}."
        )
    else:
        if _normalize_crs(image_crs_1) != _normalize_crs(image_crs_2):
            raise ValueError(
                f"Image CRS mismatch: {image_path_1} crs={image_crs_1}, {image_path_2} crs={image_crs_2}."
            )
        image_crs = image_crs_1

    if polygons_crs is None and image_crs is None:
        return None
    if polygons_crs is None or image_crs is None:
        raise ValueError(
            f"CRS missing for {'polygons' if polygons_crs is None else 'images'}; "
            "both polygons and images must have CRS or neither."
        )
    if _normalize_crs(polygons_crs) != _normalize_crs(image_crs):
        raise ValueError(
            f"CRS mismatch between polygons ({polygons_crs}) and images ({image_crs})."
        )
    return image_crs


def run_from_config(config_path: str | Path, verbose: bool = False, quiet: bool = False,
                    use_colors: bool = True, log_file: str = None,
                    log_level: str = 'INFO', log_max_bytes: int = 10 * 1024 * 1024,
                    log_backup_count: int = 5, identifier: Optional[str] = None):
    """
    Run the MultiTrack pipeline from a configuration file.

    This is the main entry point for the MultiTrack pipeline. It processes
    all image pairs specified in the configuration file, performing alignment,
    tracking, filtering, and output generation as configured.

    Parameters
    ----------
    config_path : str
        Path to the TOML configuration file.
    verbose : bool, optional
        Enable verbose output with more detailed information. Default is False.
    quiet : bool, optional
        Enable quiet mode with minimal output. Default is False.
    use_colors : bool, optional
        Use ANSI colors in terminal output. Default is True.
    log_file : str, optional
        Path to log file. If None or "auto", uses "multitrack.log" in the
        output folder. Default is None.
    log_level : str, optional
        Logging level for file output. Must be one of: "DEBUG", "INFO",
        "WARNING", "ERROR", "CRITICAL". Default is "INFO".
    log_max_bytes : int, optional
        Maximum size of log file before rotation in bytes. Default is 10MB.
    log_backup_count : int, optional
        Number of backup log files to keep. Default is 5.
    identifier : Optional[str], optional
        If provided, only process files matching this identifier. Used in batch mode.
        Default is None (single mode, processes all files).

    Raises
    ------
    FileNotFoundError
        If the configuration file or input folder does not exist.
    PermissionError
        If input/output folders are not accessible.
    ValueError
        If configuration values are invalid.
    """
    # ==============================
    # CONFIG (TOML)
    # ==============================

    # Initialize console output
    config_path = _resolve_config_path(config_path)
    cfg = _load_config(config_path)
    config_dir = config_path.parent

    input_folder = _resolve_path(_require(cfg, "paths", "input_folder"), config_dir)
    output_folder = _resolve_path(_require(cfg, "paths", "output_folder"), config_dir)

    # Validate input and output folders
    if not os.path.isdir(input_folder):
        raise FileNotFoundError(f"Input folder does not exist or is not a directory: {input_folder}")
    if not os.access(input_folder, os.R_OK):
        raise PermissionError(f"Input folder is not readable: {input_folder}")
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    if not os.access(output_folder, os.W_OK):
        raise PermissionError(f"Output folder is not writable: {output_folder}")
    
    # If identifier is provided, create identifier subfolder
    if identifier is not None:
        output_folder = os.path.join(output_folder, identifier)
        os.makedirs(output_folder, exist_ok=True)

    # Setup log file path
    if log_file is None or log_file == "auto":
        # Use a single rotating log file instead of timestamped files
        log_file_path = Path(output_folder) / "multitrack.log"
    else:
        log_file_path = Path(log_file)

    # Initialize global console instance with correct settings for use in other modules
    from .ConsoleOutput import get_console
    get_console(verbose=verbose, quiet=quiet, use_colors=use_colors, log_file=log_file_path,
                log_level=log_level, log_max_bytes=log_max_bytes, log_backup_count=log_backup_count)
    
    console = ConsoleOutput(
        verbose=verbose,
        quiet=quiet,
        use_colors=use_colors,
        log_file=log_file_path,
        log_level=log_level,
        log_max_bytes=log_max_bytes,
        log_backup_count=log_backup_count
    )

    # Show banner
    console.show_banner()
    console.config_loaded("Loaded configuration from", config_path)

    date_csv_path = _resolve_input_path(_as_optional_value(_get(cfg, "paths", "date_csv_path")), input_folder, config_dir)
    pairs_csv_path = _resolve_input_path(_as_optional_value(_get(cfg, "paths", "pairs_csv_path")), input_folder, config_dir)

    geometry_section = "geometry"
    point_types = {"Point", "MultiPoint"}
    polygon_types = {"Polygon", "MultiPolygon"}
    poly_outside_filename = _get(cfg, geometry_section, "reference_geometry_filename", "none")
    tracking_geometry_filename = _require(cfg, geometry_section, "tracking_geometry_filename")
    tracking_geometry_id_column = _get(cfg, geometry_section, "tracking_geometry_id_column", "tracking_id")
    image_cropping_buffer = _as_optional_value(_get(cfg, geometry_section, "image_cropping_buffer", None))

    # Replace wildcard in polygon filenames with identifier if provided
    if identifier is not None:
        if '*' in poly_outside_filename:
            poly_outside_filename = poly_outside_filename.replace('*', identifier)
        if '*' in tracking_geometry_filename:
            tracking_geometry_filename = tracking_geometry_filename.replace('*', identifier)
    elif '*' in poly_outside_filename or '*' in tracking_geometry_filename:
        raise ValueError(
            "Wildcard pattern (*) in polygon filenames is only allowed when identifier is specified. "
            "Please provide an identifier or remove the wildcard from the polygon filename."
        )

    pairing_mode = _require(cfg, "pairing", "mode")

    processing_mode = _get(cfg, "processing_mode", "mode", "orthorectified")
    if processing_mode not in {"orthorectified", "pixel", "3d"}:
        raise ValueError("processing_mode.mode must be one of: 'orthorectified', 'pixel', or '3d'")
    use_no_georeferencing = processing_mode in {"pixel", "3d"}
    convert_to_3d_displacement = processing_mode == "3d"
    if use_no_georeferencing:
        # Suppress NotGeoreferencedWarning throughout the script when using non-georeferenced images
        # This is expected behavior for pixel and 3D processing modes.
        warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

        # Pixel coordinates are the canonical unit for non-georeferenced processing.
        # A unit pixel size is retained internally for raster transforms and caches.
        fake_pixel_size = 1.0
        camera_intrinsics_matrix = _as_optional_value(
            _get(cfg, "camera", "camera_intrinsics_matrix", None))
        camera_distortion_coefficients = _as_optional_value(
            _get(cfg, "camera", "camera_distortion_coefficients", None))
        undistort_image = camera_distortion_coefficients is not None
        if convert_to_3d_displacement:
            if camera_intrinsics_matrix is None:
                raise ValueError("processing_mode.mode = '3d' requires tracking_3d.camera_intrinsics_matrix")
            camera_intrinsics_matrix = np.array(camera_intrinsics_matrix)
            if camera_distortion_coefficients is not None:
                camera_distortion_coefficients = np.array(camera_distortion_coefficients)

            camera_to_3d_coordinates_transform = _as_optional_value(
                _get(cfg, "tracking_3d", "camera_to_3d_coordinates_transform", None))
            if camera_to_3d_coordinates_transform is not None:
                camera_to_3d_coordinates_transform = np.array(camera_to_3d_coordinates_transform)
        else:
            camera_to_3d_coordinates_transform = None
    else:
        fake_pixel_size = None
        convert_to_3d_displacement = False
        undistort_image = False
        camera_intrinsics_matrix = None
        camera_distortion_coefficients = None
        camera_to_3d_coordinates_transform = None

    if use_no_georeferencing:
        warnings.filterwarnings(
            "ignore",
            message=r".*'crs' was not provided\.  The output dataset will not have projection information defined.*",
            category=UserWarning,
            module=r"pyogrio\..*",
        )
        console.info(
            "Vector outputs use pixel/3D coordinates without CRS projection metadata "
            "because processing_mode is 'pixel' or '3d'."
        )

    downsample_factor = _as_optional_value(_get(cfg, "downsampling", "downsample_factor", 1))
    downsample_factor = int(downsample_factor) if downsample_factor is not None else 1

    do_alignment = bool(_get(cfg, "flags", "do_alignment", True))
    do_tracking = bool(_get(cfg, "flags", "do_tracking", True))
    do_filtering = bool(_get(cfg, "flags", "do_filtering", True))
    # LoD is part of the filtering/quality stage by default. It remains an
    # explicit separate option so users can calculate LoD without filtering.
    do_lod_calculation = bool(_get(cfg, "flags", "do_lod_calculation", do_filtering))
    display_plots = bool(_get(cfg, "output", "display_plots", False))

    use_alignment_cache = bool(_get(cfg, "cache", "use_alignment_cache", True) if do_alignment else False)
    use_tracking_cache = bool(_get(cfg, "cache", "use_tracking_cache", True) if do_tracking else False)
    use_lod_cache = bool(_get(cfg, "cache", "use_lod_cache", use_tracking_cache) if do_lod_calculation else False)

    if not use_alignment_cache and (use_tracking_cache or use_lod_cache):
        console.warning("Cache configuration may be inconsistent:")
        console.warning(
            "Alignment cache is disabled, but tracking and/or LoD cache is enabled.",
            indent=4,
        )
        console.warning(
            "Cached tracking and LoD results may have been calculated using a different alignment.",
            indent=4,
        )
        console.warning(
            "Consider enabling alignment cache or disabling the dependent caches.",
            indent=4,
        )

    if not use_tracking_cache and use_lod_cache:
        console.warning("Cache configuration may be inconsistent:")
        console.warning(
            "Tracking cache is disabled, but LoD cache is enabled.",
            indent=4,
        )
        console.warning(
            "Cached LoD results may have been calculated using different tracking results.",
            indent=4,
        )
        console.warning(
            "Consider enabling tracking cache or disabling the LoD cache.",
            indent=4,
        )

    # Suppress known Matplotlib clipping message emitted via logging (not warnings module).
    # Matplotlib emits this through logger 'matplotlib.image' at WARNING level.
    class _SuppressImshowClippingFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return "Clipping input data to the valid range for imshow with RGB data" not in record.getMessage()

    logging.getLogger("matplotlib.image").addFilter(_SuppressImshowClippingFilter())

    # Keep warnings-filter variant as fallback for environments/versions that emit a warning instead.
    warnings.filterwarnings(
        "ignore",
        message=r".*Clipping input data to the valid range for imshow with RGB data.*",
        category=UserWarning,
    )

    # output units mode (required)
    output_units_mode = _require(cfg, "output_units", "mode")
    if output_units_mode not in ("per_year", "per_second", "per_hour", "per_day", "total"):
        raise ValueError(
            f"Invalid output_units.mode: '{output_units_mode}'. "
            "Must be one of 'per_second', 'per_hour', 'per_day', 'per_year' or 'total'."
        )
    # Bounds for the colormap of the velocity plot
    min_cmap_value = _as_optional_value(_get(cfg, "output_units", "min_cmap_value", None))
    max_cmap_value = _as_optional_value(_get(cfg, "output_units", "max_cmap_value", None))

    # adaptive tracking window options
    use_adaptive_tracking_window = bool(_get(cfg, "tracking", "use_adaptive_tracking_window", False))

    # ==============================
    # PARAMETERS (alignment, tracking, filter)
    # ==============================
    # Get image_bands from tracking configuration (used by both alignment and tracking).
    # Older configs may still define this in [image], so keep that as a fallback.
    image_bands = _as_optional_value(_get(cfg, "image", "image_bands", None))
    unit_name_distance = _as_optional_value(_get(cfg, "output_units", "unit_name_distance", None))
    image_mask_filename = _as_optional_value(_get(cfg, "paths", "image_mask_path", "none"))
    image_mask_path = _resolve_input_path(image_mask_filename, input_folder, config_dir)
    mask_config = _get(cfg, "image_enhancement", "mask", [["nodata"], [0], "none"])
    try:
        mask_types, nodata_values, custom_mode = mask_config
        image_mask_mode = custom_mode if "custom" in mask_types else "none"
    except (TypeError, ValueError):
        raise ValueError("image_enhancement.mask must be [types, nodata_values, custom_mode].")
    if image_mask_mode == "none":
        image_mask_mode = "include"
    image_mask_types = mask_types
    image_mask_nodata_values = nodata_values
    if image_mask_mode not in {"include", "exclude"}:
        raise ValueError("image_mask.mode must be either 'include' or 'exclude'.")
    configured_steps = _get(cfg, "image_enhancement", "image_enhancement_steps",
                             _get(cfg, "image_enhancement", "steps", []))
    # The enhancement step list is the activation switch.
    do_image_enhancement = bool(configured_steps)
    mask_step_enabled = do_image_enhancement and "mask" in configured_steps
    if mask_step_enabled and image_mask_path:
        mask_identity = f"{Path(image_mask_path).resolve()}|{image_mask_mode}"
        mask_code = "M_" + hashlib.sha256(mask_identity.encode("utf-8")).hexdigest()[:8].upper()
    else:
        mask_code = "M_none"

    alignment_params = AlignmentParameters({
        "number_of_control_points": _require(cfg, "alignment", "number_of_control_points"),
        # search extent tuple: (right, left, down, up) in pixels around the control cell
        "control_search_extent_px": tuple(_require(cfg, "alignment", "control_search_extent_px")),
        "control_cell_size": _require(cfg, "alignment", "control_cell_size"),
        "cross_correlation_threshold_alignment": _require(cfg, "alignment", "cross_correlation_threshold_alignment"),
        "maximal_alignment_movement": _as_optional_value(_get(cfg, "alignment", "maximal_alignment_movement"))
    })

    tracking_params = TrackingParameters({
        "image_bands": image_bands,
        "distance_of_tracked_points_px": _require(cfg, "tracking", "distance_of_tracked_points_px"),
        "movement_cell_size": _require(cfg, "tracking", "movement_cell_size"),
        "minimum_valid_tracking_point_ratio": _get(cfg, "tracking", "minimum_valid_tracking_point_ratio", 0.0),
        # search extent tuple: (right, left, down, up) in pixels around the movement cell
        # usually this refers to the offset in px between the images,
        # but if the adaptive mode is used, this means the expected offset in px per year
        "search_extent_px": tuple(_require(cfg, "tracking", "search_extent_px")),
        "initial_shift_values": _as_optional_value(_get(cfg, "tracking", "initial_shift_values")),
        "initial_estimate_mode": _get(cfg, "tracking", "initial_estimate_mode", "count"),
        "nb_initial_estimate_peaks": _get(cfg, "tracking", "nb_initial_estimate_peaks", 1),
        "correlation_threshold_initial_estimates": _get(cfg, "tracking", "correlation_threshold_initial_estimates",None),
        "multi_scale_initialization_downsample_factors": _get(cfg, "tracking", "multi_scale_initialization_downsample_factors", [1]),
        "min_distance_initial_estimates": _get(cfg, "tracking", "min_distance_initial_estimates", 1),
    })

    filter_params = FilterParameters({
        "cross_correlation_threshold_movement": _require(cfg, "tracking", "cross_correlation_threshold_movement"),
        "level_of_detection_quantile": _require(cfg, "filter", "level_of_detection_quantile"),
        "number_of_points_for_level_of_detection": _require(cfg, "filter", "number_of_points_for_level_of_detection"),
        "difference_movement_bearing_threshold": _require(cfg, "filter", "difference_movement_bearing_threshold"),
        "difference_movement_bearing_moving_window_size": _require(cfg, "filter", "difference_movement_bearing_moving_window_size"),
        "standard_deviation_movement_bearing_threshold": _require(cfg, "filter", "standard_deviation_movement_bearing_threshold"),
        "standard_deviation_movement_bearing_moving_window_size": _require(cfg, "filter", "standard_deviation_movement_bearing_moving_window_size"),
        "difference_movement_rate_threshold": _require(cfg, "filter", "difference_movement_rate_threshold"),
        "difference_movement_rate_moving_window_size": _require(cfg, "filter", "difference_movement_rate_moving_window_size"),
        "standard_deviation_movement_rate_threshold": _require(cfg, "filter", "standard_deviation_movement_rate_threshold"),
        "standard_deviation_movement_rate_moving_window_size": _require(cfg, "filter", "standard_deviation_movement_rate_moving_window_size"),
        "maximal_fraction_depth_change_of_3d_displacement": _as_optional_value(
            _get(cfg, "filter", "maximal_fraction_depth_change_of_3d_displacement", None)
        ),
    })
    if not do_lod_calculation and not use_lod_cache:
        filter_params.level_of_detection_quantile = None
        filter_params.number_of_points_for_level_of_detection = None
    if not do_filtering:
        filter_params.difference_movement_bearing_threshold = None
        filter_params.difference_movement_bearing_moving_window_size = None
        filter_params.standard_deviation_movement_bearing_threshold = None
        filter_params.standard_deviation_movement_bearing_moving_window_size = None
        filter_params.difference_movement_rate_threshold = None
        filter_params.difference_movement_rate_moving_window_size = None
        filter_params.standard_deviation_movement_rate_threshold = None
        filter_params.standard_deviation_movement_rate_moving_window_size = None
        filter_params.maximal_fraction_depth_change_of_3d_displacement = None

    downsample_tracking_results_resolution = _as_optional_value(_get(cfg, "filter", "downsample_tracking_results_resolution"),)


    # ==============================
    # IMAGE ENHANCEMENT PARAMETERS
    # ==============================
    image_enhancement = normalize_image_enhancement(
        cfg,
        enabled=do_image_enhancement,
    )
    band_mode = _get(cfg, "image_enhancement", "band_mode", "replace")
    if band_mode not in {"replace", "append", "append_no_originals"}:
        raise ValueError(
            "image_enhancement.band_mode must be 'replace', 'append', or 'append_no_originals'."
        )
    if band_mode != "replace":
        method_counts = {}
        for step in image_enhancement:
            method = step.get("type")
            method_counts[method] = method_counts.get(method, 0) + 1
        for method, count in method_counts.items():
            if count > 1:
                console.warning(
                    f"Enhancement method '{method}' occurs {count} times in band mode '{band_mode}'. "
                    "Each occurrence is applied independently to the original bands; results are appended separately."
                )
    enhancement_code = abbr_enhancement(image_enhancement)
    enhancement_code = enhancement_code + "_" + mask_code
    
    # Output units code (combined with enhancement for cache key)
    output_units_code = abbr_output_units(output_units_mode)
    enhancement_code = enhancement_code + "_" + output_units_code

    # ==============================
    # SAVE OPTIONS (final outputs)
    # ==============================
    write_truecolor_aligned = bool(_get(cfg, "save", "write_truecolor_aligned", False))
    save_files = list(_require(cfg, "save", "files"))
    if not save_files:
        raise ValueError("save_files list cannot be empty. At least one output file type must be specified.")

    # Allow JPG/JPEG only if explicitly opted into fake georeferencing
    extensions = (".tif", ".tiff") if not use_no_georeferencing else (".tif", ".tiff", ".jpg", ".jpeg", ".png")

    # Collect pairs, optionally filtering by identifier
    if identifier is not None:
        datetime_pairs, id_to_file, id_to_date, id_to_date_user_string, id_hastime_from_filename, id_to_identifier = collect_pairs(
            input_folder=input_folder,
            date_csv_path=date_csv_path,
            pairs_csv_path=pairs_csv_path,
            pairing_mode=pairing_mode,
            extensions=extensions,
            identifier=identifier
        )
    else:
        datetime_pairs, id_to_file, id_to_date, id_to_date_user_string, id_hastime_from_filename = collect_pairs(
            input_folder=input_folder,
            date_csv_path=date_csv_path,
            pairs_csv_path=pairs_csv_path,
            pairing_mode=pairing_mode,
            extensions=extensions
        )

    console.info(f"Image pairs to process ({pairing_mode}): {len(datetime_pairs)}")

    # Load polygons
    poly_outside = None
    poly_outside_filename_resolved = _as_optional_value(poly_outside_filename)
    if poly_outside_filename_resolved is not None:
        # Resolve polygon path: check input_folder first, then support absolute paths
        poly_outside_path = _resolve_input_path(poly_outside_filename_resolved, input_folder, config_dir)
        try:
            poly_outside = _read_polygon_vector(poly_outside_path)
            if use_no_georeferencing:
                poly_outside = poly_outside.set_crs(None, allow_override=True)
            reference_types = set(poly_outside.geometry.geom_type.dropna())
            if reference_types and not (reference_types <= point_types or reference_types <= polygon_types):
                raise ValueError(
                    "Reference geometry file must contain either only point geometries or only polygon geometries."
                )
            if reference_types <= point_types:
                poly_outside = gpd.GeoDataFrame(
                    geometry=poly_outside.geometry.explode(index_parts=False).reset_index(drop=True),
                    crs=poly_outside.crs,
                )
            # Allow multiple polygon features: combine to one reference polygon
            elif len(poly_outside) > 0:
                poly_outside = gpd.GeoDataFrame(
                    geometry=[poly_outside.union_all()],
                    crs=poly_outside.crs,
                )
        except Exception as e:
            console.warning(f"Could not load reference geometry file '{poly_outside_filename_resolved}': {e}")
            console.warning("Using fallback mode (image bounds minus tracking geometry as reference geometry).")
            poly_outside = None
    
    # Resolve polygon path: check input_folder first, then support absolute paths
    tracking_geometry_path = _resolve_required_path(
        tracking_geometry_filename,
        geometry_section,
        "tracking_geometry_filename",
        input_folder,
        config_dir,
    )
    if not os.path.exists(tracking_geometry_path):
        raise FileNotFoundError(f"Tracking geometry file does not exist: {tracking_geometry_path}")
    tracking_geometry = _read_polygon_vector(tracking_geometry_path)
    if len(tracking_geometry) == 0:
        raise ValueError(f"Tracking geometry file is empty: {tracking_geometry_path}")
    if use_no_georeferencing:
        tracking_geometry = tracking_geometry.set_crs(None, allow_override=True)

    geometry_types = set(tracking_geometry.geometry.geom_type.dropna())
    if geometry_types and not (geometry_types <= point_types or geometry_types <= polygon_types):
        raise ValueError(
            "Tracking geometry file must contain either only point geometries or only polygon geometries."
        )
    tracking_geometry_is_points = geometry_types <= point_types

    if tracking_geometry_is_points:
        tracking_groups = [("tracking", gpd.GeoDataFrame(
            geometry=tracking_geometry.geometry.explode(index_parts=False).reset_index(drop=True),
            crs=tracking_geometry.crs,
        ))]
        console.info(
            f"Loaded {len(tracking_groups[0][1])} user-defined tracking points from "
            f"'{tracking_geometry_filename}'."
        )
        console.info("distance_of_tracked_points_px is ignored for point geometries.")
    else:
        tracking_geometry = tracking_geometry[tracking_geometry.geometry.notna()]
        if len(tracking_geometry) == 0:
            raise ValueError(f"Tracking geometry file contains no valid geometries: {tracking_geometry_path}")

    # Ensure moving ID column exists and is filled (single- or multi-feature shapefiles)
    _missing_col = tracking_geometry_id_column not in tracking_geometry.columns
    if _missing_col:
        tracking_geometry[tracking_geometry_id_column] = pd.Series([None] * len(tracking_geometry))
    missing_id_mask = tracking_geometry[tracking_geometry_id_column].isna() | (tracking_geometry[tracking_geometry_id_column].astype(str).str.strip() == "")
    if missing_id_mask.any():
        # Only warn if there are multiple polygons (single polygon doesn't need differentiation)
        if len(tracking_geometry) > 1:
            console.warning(
                f"Tracking geometries missing '{tracking_geometry_id_column}' values. Filling with row indices as strings."
            )
        # Always fill missing values so the grouping doesn't fail
        tracking_geometry.loc[missing_id_mask, tracking_geometry_id_column] = (
            tracking_geometry.loc[missing_id_mask].index.astype(str)
        )

    # Group moving polygons by ID and dissolve geometry per ID
    if tracking_geometry_is_points:
        tracking_geometry_groups = tracking_groups
    else:
        tracking_geometry_groups = []
        for id_value, group_df in tracking_geometry.groupby(tracking_geometry_id_column):
            union_geom = group_df.union_all()
            tracking_geometry_groups.append(
                (str(id_value), gpd.GeoDataFrame(geometry=[union_geom], crs=group_df.crs))
            )

    # CRS validation
    if poly_outside is not None:
        poly_outside_crs = poly_outside.crs
        tracking_geometry_crs = tracking_geometry.crs
        if (poly_outside_crs is None) != (tracking_geometry_crs is None):
            raise ValueError(
                "Geometry CRS mismatch: reference geometry has "
                + _crs_label(poly_outside_crs)
                + ", moving area has "
                + _crs_label(tracking_geometry_crs)
            )
        if poly_outside_crs is not None and _normalize_crs(poly_outside_crs) != _normalize_crs(tracking_geometry_crs):
            raise ValueError(
                "Geometry CRS mismatch: reference geometry has "
                + _crs_label(poly_outside_crs)
                + ", moving area has "
                + _crs_label(tracking_geometry_crs)
            )
        polygons_crs = poly_outside_crs
    else:
        # When poly_outside is None, use polygon_inside CRS
        polygons_crs = tracking_geometry.crs

    # track_code and filter_code may depend on pair-specific overrides, so they are computed per pair

    successes, skipped = [], []
    result_paths = []

    # Start overall timer
    start_time = time.time()
    for token1, token2 in datetime_pairs:
            if token1 not in id_to_date or token2 not in id_to_date:
                skipped.append((token1, token2, "Date missing in CSV"))
                continue
            if token1 not in id_to_file or token2 not in id_to_file:
                skipped.append((token1, token2, "Input image missing"))
                continue

            filename_1 = id_to_file[token1]
            filename_2 = id_to_file[token2]
            dt1 = id_to_date[token1]
            dt2 = id_to_date[token2]

            dt1_string = id_to_date_user_string[token1]
            dt2_string = id_to_date_user_string[token2]


            # Image pair header
            pair_id_short = f"{dt1_string} -> {dt2_string}"
            if identifier is not None:
                pair_id_short += f"; id: {identifier}"
            console.section_header("PREPROCESSING", "Loading and preparing images", f"({pair_id_short})", level=2)
            enhancement_labels = {
                "mask": "mask",
                "clahe": "CLAHE",
                "percentile_stretch": "percentile stretch",
                "adaptive_gamma": "adaptive gamma",
                "histogram_matching": "histogram matching",
                "local_contrast_normalization": "local contrast normalization",
                "multi_scale_retinex": "multi-scale Retinex",
                "difference_of_gaussians": "difference of Gaussians",
                "unsharp_masking": "unsharp masking",
                "naof": "NAOF",
                "gradient_magnitude": "gradient magnitude",
            }
            if do_image_enhancement:
                enhancement_names = [
                    enhancement_labels.get(step.get("type"), step.get("type", "unknown"))
                    for step in image_enhancement
                ]
                console.info(
                    f"Image enhancement planned: {len(enhancement_names)} step(s): "
                    f"{', '.join(enhancement_names)}"
                )
            else:
                console.info("Image enhancement disabled; loading and preparing images.")
            console.processing("Loading image files and preparing the image pair.")
            console.info_verbose(f"File 1: {filename_1}")
            console.info_verbose(f"File 2: {filename_2}")

            image_crs = None if use_no_georeferencing else _resolve_common_crs(polygons_crs, filename_1, filename_2)

            try:
                # compute time between observations
                time_between_observations = dt2 - dt1
                console.info_verbose(f"Time between observations: {ConsoleOutput.format_duration(time_between_observations)}")
            except Exception as e:
                console.warning("Was not able to compute time delta between observations")

            # alignment: convert user-entered deltas -> effective extents
            base_align_deltas = alignment_params.control_search_extent_px
            effective_align_extents = make_effective_extents_from_deltas(
                deltas=base_align_deltas,
                cell_size=alignment_params.control_cell_size,
                years_between=1.0,
                cap_per_side=None
            )

            # use deltas for folder code (so names reflect what user typed)
            pair_alignment_config_for_code = {
                "number_of_control_points": alignment_params.number_of_control_points,
                "control_cell_size": alignment_params.control_cell_size,
                "cross_correlation_threshold_alignment": alignment_params.cross_correlation_threshold_alignment,
                "control_search_extent_px": base_align_deltas,
            }

            # movement: convert user-entered deltas -> effective extents
            base_track_deltas = tracking_params.search_extent_px

            # ToDo: Adapt this to variable timesteps
            years_between_observations_float = time_between_observations / dt.timedelta(days=365.25)
            adaptive_extents = make_effective_extents_from_deltas(
                deltas=base_track_deltas,
                cell_size=tracking_params.movement_cell_size,
                years_between=years_between_observations_float if use_adaptive_tracking_window else 1.0,
                cap_per_side=None
            )


            pair_tracking_config = {
                "image_bands": image_bands,
                "distance_of_tracked_points_px": tracking_params.distance_of_tracked_points_px,
                "movement_cell_size": tracking_params.movement_cell_size,
                "minimum_valid_tracking_point_ratio": tracking_params.minimum_valid_tracking_point_ratio,
                "search_extent_deltas": base_track_deltas,
                "search_extent_px_effective": adaptive_extents,
                "use_adaptive_tracking_window": tracking_params.use_adaptive_tracking_window,
                "initial_estimate_mode": tracking_params.initial_estimate_mode,
                "nb_initial_estimate_peaks": tracking_params.nb_initial_estimate_peaks,
                "correlation_threshold_initial_estimates": tracking_params.correlation_threshold_initial_estimates,
                "min_distance_initial_estimates": tracking_params.min_distance_initial_estimates,
                "multi_scale_initialization_downsample_factors": tracking_params.multi_scale_initialization_downsample_factors
            }
            
            enhancement_config = {
                "enabled": do_image_enhancement,
                "steps": image_enhancement,
                "band_mode": band_mode,
                "mask": {"path": image_mask_path, "mode": image_mask_mode,
                         "types": image_mask_types, "nodata_values": image_mask_nodata_values,
                         "content_hash": file_hash(image_mask_path) if "custom" in image_mask_types else None},
            }
            enhancement_digest = processing_hash("enhancement", enhancement_config)
            enhancement_code = hash_directory_name("enhancement", enhancement_digest)

            alignment_config = {
                "parameters": alignment_params.to_dict(),
                "effective_control_search_extent_px": effective_align_extents,
                "image_bands": image_bands,
                "enhancement": enhancement_config,
                "use_no_georeferencing": bool(use_no_georeferencing),
                "fake_pixel_size": fake_pixel_size,
                "downsample_factor": int(downsample_factor),
                "undistort_image": undistort_image,
                "camera_intrinsics_matrix": camera_intrinsics_matrix,
                "camera_distortion_coefficients": camera_distortion_coefficients,
                "convert_to_3d_displacement": convert_to_3d_displacement,
                "camera_to_3d_coordinates_transform": camera_to_3d_coordinates_transform,
            }
            alignment_digest = processing_hash("alignment", alignment_config)
            align_code = hash_directory_name("alignment", alignment_digest) if do_alignment else "a_none"

            tracking_config = {
                "parameters": pair_tracking_config,
                "use_adaptive_tracking_window": use_adaptive_tracking_window,
                "initial_shift_values": tracking_params.initial_shift_values,
                "initial_estimate_mode": tracking_params.initial_estimate_mode,
                "nb_initial_estimate_peaks": tracking_params.nb_initial_estimate_peaks,
                "correlation_threshold_initial_estimates": tracking_params.correlation_threshold_initial_estimates,
                "min_distance_initial_estimates": tracking_params.min_distance_initial_estimates,
                "convert_to_3d_displacement": convert_to_3d_displacement,
                "camera_to_3d_coordinates_transform": camera_to_3d_coordinates_transform,
                "output_units_mode": output_units_mode,
            }
            tracking_digest = processing_hash("tracking", tracking_config)
            track_code = hash_directory_name("tracking", tracking_digest) if do_tracking else "t_none"

            filter_config = {
                "parameters": vars(filter_params),
                "output_units_mode": output_units_mode,
                "downsample_tracking_results_resolution": downsample_tracking_results_resolution,
            }
            filter_digest = processing_hash("filter", filter_config)
            filter_code = hash_directory_name("filter", filter_digest) if do_filtering else "f_none"

            # Determine if alignment will be performed or loaded from cache
            will_do_alignment = do_alignment
            will_load_alignment_cache = False
            if do_alignment and use_alignment_cache:
                # We'll try to load from cache, but we don't know yet if it exists
                # For directory structure, we assume alignment will be done
                will_load_alignment_cache = True


            # Directories
            # Use formatted dates for directory names (guaranteed correct, handles all date formats)
            base_pair_dir = os.path.join(output_folder, f"{dt1_string.replace(' ','_')}_{dt2_string.replace(' ','_')}")
            enhancement_dir = os.path.join(base_pair_dir, enhancement_code)
            align_dir  = os.path.join(enhancement_dir, align_code)
            track_dir  = os.path.join(align_dir,     track_code)
            filter_dir = os.path.join(track_dir,     filter_code)
            for d in (enhancement_dir, align_dir, track_dir, filter_dir):
                ensure_dir(d)
            write_hash_metadata(enhancement_dir, "enhancement", enhancement_config, enhancement_digest)
            write_hash_metadata(align_dir, "alignment", alignment_config, alignment_digest)
            write_hash_metadata(track_dir, "tracking", tracking_config, tracking_digest)
            write_hash_metadata(filter_dir, "filter", filter_config, filter_digest)
            console.info_verbose(f"Results directory: {Path(filter_dir).resolve()}")

            # Params for ImagePair:
            #   - effective extents in the fields the algorithms read
            #   - user-entered deltas in separate keys for logging
            param_dict = {}
            param_dict.update(filter_params.to_dict())
            param_dict.update(alignment_params.to_dict())
            param_dict.update(tracking_params.to_dict())

            param_dict["control_search_extent_px"]          = effective_align_extents   # used by code
            param_dict["control_search_extent_deltas"]      = base_align_deltas         # user input (for logs)
            param_dict["search_extent_px"]                  = adaptive_extents          # used by code
            param_dict["search_extent_deltas"]              = base_track_deltas         # user input (for logs)
            param_dict["use_no_georeferencing"]             = bool(use_no_georeferencing)
            if fake_pixel_size is not None:
                param_dict["fake_pixel_size"] = float(fake_pixel_size)
            param_dict["downsample_factor"]                 = int(downsample_factor)
            param_dict["undistort_image"]                   = undistort_image
            param_dict["camera_intrinsics_matrix"]          = camera_intrinsics_matrix
            param_dict["camera_distortion_coefficients"]    = camera_distortion_coefficients
            param_dict["convert_to_3d_displacement"]        = convert_to_3d_displacement
            param_dict["camera_to_3d_coordinates_transform"]= camera_to_3d_coordinates_transform
            # Image enhancement parameters
            param_dict["image_enhancement"]                = image_enhancement
            param_dict["image_enhancement_band_mode"]     = band_mode
            param_dict["image_mask_path"]                 = image_mask_path
            param_dict["image_mask_mode"]                 = image_mask_mode
            param_dict["image_mask_types"]                = image_mask_types
            param_dict["image_mask_nodata_values"]        = image_mask_nodata_values
            # Output units mode
            param_dict["output_units_mode"]                 = output_units_mode
            # Unit name (if specified, for plotting)
            param_dict["unit_name_distance"]                = unit_name_distance
            # Adaptive tracking window
            param_dict["use_adaptive_tracking_window"]      = use_adaptive_tracking_window
            # Image bands (ensure both key names are available for compatibility)
            param_dict["image_bands"]                      = image_bands
            param_dict["crs"]                               = image_crs
            param_dict["tracking_geometry_id_column"]      = tracking_geometry_id_column


            image_pair = ImagePair(parameter_dict=param_dict)
            image_pair.load_images_from_file(
                filename_1=filename_1,
                observation_date_1=dt1,
                filename_2=filename_2,
                observation_date_2=dt2)
            if image_pair.image1_observation_date_user_string is None:
                image_pair.image1_observation_date_user_string = id_to_date_user_string[token1]
            if image_pair.image2_observation_date_user_string is None:
                image_pair.image2_observation_date_user_string = id_to_date_user_string[token2]

            if image_cropping_buffer is not None:
                # Spatial intersection
                if poly_outside is not None and (tracking_geometry.crs != image_pair.crs or poly_outside.crs != image_pair.crs):
                    raise ValueError("CRS mismatch between one of the defined polygons and the image")
                polygon_crs = tracking_geometry.crs
                required_image_bounding_box = tracking_geometry.union_all()
                if poly_outside is not None:
                    required_image_bounding_box = required_image_bounding_box.union(poly_outside.union_all())
                required_image_bounding_box = required_image_bounding_box.buffer(image_cropping_buffer)
                image_pair.crop_images_to_polygon(required_image_bounding_box, polygon_crs)



            # A cached alignment is based on the enhanced images. Reuse its
            # enhanced master when available so enhancement is not repeated.
            can_reuse_enhanced_master = (
                do_alignment
                and use_alignment_cache
                and do_image_enhancement
                and os.path.isfile(alignment_cache_paths(align_dir, token1, token2)[0])
                and has_enhanced_master_cache(align_dir, token1)
            )

            # Optional image enhancement before alignment/tracking.
            if (do_image_enhancement and not can_reuse_enhanced_master
                    and hasattr(image_pair, "enhance_images")):
                console.info("Image pair loaded; starting configured enhancement steps.")
                image_pair.enhance_images()
            elif can_reuse_enhanced_master:
                console.info(
                    "Cached enhanced master and aligned images found; "
                    "skipping repeated image enhancement."
                )

            # alignment with cache
            if do_alignment:
                console.section_header("ALIGNMENT", "Co-registering image pair", f"({pair_id_short})", level=2)
                used_cache_alignment = False
                if use_alignment_cache:
                    used_cache_alignment = load_alignment_cache(image_pair, align_dir, token1, token2)
                    if used_cache_alignment:
                        console.cache_info("loaded", align_dir, f"{dt1_string}->{dt2_string}", cache_type="alignment")

                if not used_cache_alignment:
                    console.parameter_summary({
                        "Number of control points": alignment_params.number_of_control_points,
                        "Control cell size": f"{alignment_params.control_cell_size} px",
                        "Search extent": f"{alignment_params.control_search_extent_px} px",
                        "Cross-correlation threshold": alignment_params.cross_correlation_threshold_alignment,
                        "Maximal alignment movement": alignment_params.maximal_alignment_movement
                    })
                    
                    # When poly_outside is None, align_images will use a fallback reference area.
                    try:
                        with console.timer("Alignment", verbose=True):
                                image_pair.align_images(
                                    poly_outside, polygon_inside=(None if tracking_geometry_is_points else tracking_geometry),
                                    compute_truecolor_aligned=write_truecolor_aligned,
                                )
                    except ValueError as e:
                        console.error(f"Alignment failed for pair {dt1_string} -> {dt2_string}: {e}")
                        console.error("Skipping this pair. Please check your alignment parameters or input data.")
                        skipped.append((token1, token2, f"Alignment failed: {str(e)}"))
                        continue
                    
                    if not image_pair.valid_alignment_possible:
                        skipped.append((token1, token2, "Alignment not possible"))
                        continue
                
                # Save alignment results only if not loaded from cache
                if not used_cache_alignment:
                    save_alignment_cache(
                        image_pair, align_dir, token1, token2,
                        align_params=alignment_params.__dict__,
                        filenames={token1: filename_1, token2: filename_2},
                        dates={token1: dt1_string, token2: dt2_string},
                        save_truecolor_aligned=write_truecolor_aligned,
                        save_enhanced_master=do_image_enhancement,
                    )
                    console.cache_info("saved", align_dir, f"{dt1_string}->{dt2_string}", cache_type="alignment")

            else:
                console.section_header("ALIGNMENT", "Co-registering image pair", f"({pair_id_short})", level=2)
                console.info("Alignment is disabled (skipping this step).")
                image_pair.valid_alignment_possible = True
                image_pair.images_aligned = False
                used_cache_alignment = False


            # ==============================
            # TRACKING (optional)
            # ==============================
            used_cache_tracking = False
            if do_tracking:
                console.section_header("TRACKING", "Detecting movement between images", f"({pair_id_short})", level=2)
                if use_tracking_cache:
                    used_cache_tracking = load_tracking_cache(image_pair, track_dir, token1, token2)
                    if (used_cache_tracking and image_pair.convert_to_3d_displacement
                            and image_pair._lod_displacement_column() not in image_pair.tracking_results.columns):
                        used_cache_tracking = False
                        image_pair.tracking_results = None
                        console.warning("3D tracking cache has no pixel LoD measurement; recomputing.")
                    if image_pair.convert_to_3d_displacement & (image_pair.coordinate_system_unit_name == "pixel") | (image_pair.coordinate_system_unit_name is None):
                        image_pair.coordinate_system_unit_name = "meter"
                    if used_cache_tracking:
                        if use_no_georeferencing and getattr(image_pair.tracking_results, "crs", None) is not None:
                            used_cache_tracking = False
                            image_pair.tracking_results = None
                            console.warning("CRS not compatible with no-georef; recomputing.")
                        else:
                            console.cache_info("loaded", track_dir, f"{dt1_string}->{dt2_string}", cache_type="tracking")


                if not used_cache_tracking:
                    adaptive_info = f" (scaled by {years_between_observations_float:.3f} years)" if use_adaptive_tracking_window else " (disabled)"
                    console.parameter_summary({
                        "Image bands": image_pair.image_bands,
                        "Distance of tracked points": f"{tracking_params.distance_of_tracked_points_px} px",
                        "Movement cell size": f"{tracking_params.movement_cell_size} px",
                        "Search extent": f"{tracking_params.search_extent_px} px",
                        "Minimum valid point ratio": f"{tracking_params.minimum_valid_tracking_point_ratio:.1%}",
                        "Adaptive tracking window": f"enabled{adaptive_info}"
                    })

                    # Track points regardless of alignment status
                    # If images are not aligned, track_points() will issue a warning
                    with console.timer("Tracking", verbose=True):
                        tracked_points_list = []
                        tracking_quality = []
                        for tracking_id_value, tracking_gdf in tracking_geometry_groups:
                            try:
                                if tracking_geometry_is_points:
                                    tracked_sub = image_pair.track_points(points_to_be_tracked=tracking_gdf)
                                else:
                                    tracked_sub = image_pair.track_points(tracking_area=tracking_gdf)
                            except TrackingPointRatioError as exception:
                                console.warning(
                                    f"Tracking geometry '{tracking_id_value}' skipped: only "
                                    f"{exception.accepted_count} of {exception.original_count} points passed "
                                    f"threshold ({exception.accepted_ratio:.1%}; minimum required: "
                                    f"{exception.minimum_ratio:.1%})."
                                )
                                continue
                            quality = dict(getattr(image_pair, "tracking_quality", {}))
                            quality["tracking_id"] = tracking_id_value
                            tracking_quality.append(quality)
                            console.success(
                                f"Used {quality['accepted_point_count']} points for tracking "
                                f"({quality['accepted_ratio']:.1%} of "
                                f"{quality['original_point_count']} points passed threshold; "
                                f"minimum required: {quality['minimum_ratio']:.1%})."
                            )
                            tracked_sub[tracking_geometry_id_column] = tracking_id_value
                            tracked_points_list.append(tracked_sub)
                        if not tracked_points_list:
                            message = (
                                "No tracking areas passed the minimum valid tracking point ratio. "
                                "Skipping this pair."
                            )
                            console.error(f"Tracking failed for pair {dt1_string} -> {dt2_string}: {message}")
                            console.error("Skipping this pair. Please check the tracking parameters or input data.")
                            skipped.append((token1, token2, message))
                            continue
                        tracked_points = pd.concat(tracked_points_list, ignore_index=True)
                        image_pair.tracking_quality = tracking_quality
                    image_pair.tracking_results = tracked_points
                
                # Save tracking results only if not loaded from cache
                if not used_cache_tracking:
                    save_tracking_cache(
                        image_pair,
                        track_dir,
                        token1,
                        token2,
                        track_params=pair_tracking_config,
                        filenames={token1: filename_1, token2: filename_2},
                        dates={token1: dt1_string, token2: dt2_string},
                    )
                    console.cache_info("saved", track_dir, f"{dt1_string}->{dt2_string}", cache_type="tracking")
            else:
                console.info("Tracking is disabled (alignment-only run).")


            # ==============================
            # FILTERING + PLOTS + SAVING (optional)
            # ==============================
            if do_tracking:
                if do_lod_calculation:
                    console.section_header("FILTERING", "Removing outliers from tracking results", f"({pair_id_short})", level=2)
                    console.parameter_summary({
                        "Cross-correlation threshold": filter_params.cross_correlation_threshold_movement,
                        "LoD quantile": filter_params.level_of_detection_quantile,
                        "Number of points for LoD": filter_params.number_of_points_for_level_of_detection,
                        "Bearing difference threshold": filter_params.difference_movement_bearing_threshold,
                        "Bearing difference window size": filter_params.difference_movement_bearing_moving_window_size,
                        "Bearing std-dev threshold": filter_params.standard_deviation_movement_bearing_threshold,
                        "Bearing std-dev window size": filter_params.standard_deviation_movement_bearing_moving_window_size,
                        "Rate difference threshold": filter_params.difference_movement_rate_threshold,
                        "Rate difference window size": filter_params.difference_movement_rate_moving_window_size,
                        "Rate std-dev threshold": filter_params.standard_deviation_movement_rate_threshold,
                        "Rate std-dev window size": filter_params.standard_deviation_movement_rate_moving_window_size,
                    })

                    # First: Load or calculate Level of Detection
                    used_cache_lod = False
                    if use_lod_cache:
                        used_cache_lod = load_lod_cache(image_pair, track_dir, token1, token2)
                        if used_cache_lod:
                            if use_no_georeferencing and getattr(image_pair.level_of_detection_points, "crs", None) is not None:
                                used_cache_lod = False
                                image_pair.level_of_detection_points = None
                                console.warning("CRS not compatible with no-georef; recomputing.")
                            else:
                                console.cache_info("loaded", track_dir, f"{dt1_string}->{dt2_string}", cache_type="LoD")

                    if not used_cache_lod:
                        if poly_outside is not None:
                            lod_polygon = poly_outside
                        else:
                            # Use image bounds as the fallback reference area for point-based tracking input.
                            lod_polygon = gpd.GeoDataFrame(
                                geometry=(image_pair.image_bounds if tracking_geometry_is_points else
                                          image_pair.image_bounds.difference(tracking_geometry)),
                                crs=image_pair.crs
                            )
                            lod_polygon = lod_polygon.rename(columns={0: 'geometry'})
                            lod_polygon.set_geometry('geometry', inplace=True)
                        if image_pair.undistort_image:
                            lod_polygon = undistort_polygon(lod_polygon, image_pair.image1_matrix_original.shape[-2:],
                                                               image_pair.camera_intrinsics_matrix,
                                                               image_pair.camera_distortion_coefficients)
                        lod_points = random_points_on_polygon_by_number(
                            lod_polygon,
                            filter_params.number_of_points_for_level_of_detection
                        )
                        image_pair.calculate_lod(lod_points, filter_parameters_lod_points=filter_params)
                    
                    # Save LoD results only if not loaded from cache
                    if not used_cache_lod:
                        save_lod_cache(
                            image_pair,
                            track_dir,
                            token1,
                            token2,
                            filenames={token1: filename_1, token2: filename_2},
                            dates={token1: dt1_string, token2: dt2_string},
                        )
                        console.cache_info("saved", track_dir, f"{dt1_string}->{dt2_string}", cache_type="LoD")
                if do_filtering:
                    # Second: Apply LoD filtering (remove points below detection threshold)
                    image_pair.filter_lod_points()
                    
                    # Third: Apply outlier filtering (statistical filters on remaining points)
                    image_pair.filter_outliers(filter_parameters=filter_params)
                else:
                    console.section_header("FILTERING", "Removing outliers from tracking results", f"({pair_id_short})", level=2)
                    console.info("Filtering is disabled (skipping this step).")

                if display_plots:
                    image_pair.plot_tracking_results_with_valid_mask()

                # write a small CSV with valid fraction
                try:
                    df_vf = image_pair.tracking_results
                    if tracking_geometry_id_column in df_vf.columns:
                        grouped = df_vf.groupby(tracking_geometry_id_column)["valid"].mean()
                        valid_rows = [(f"{dt1_string}_{dt2_string}", str(k), float(v)) for k, v in grouped.items()]
                    else:
                        valid_rows = [(f"{dt1_string}_{dt2_string}", "all", float(df_vf["valid"].mean()))]
                except Exception:
                    valid_rows = [(f"{dt1_string}_{dt2_string}", "all", None)]
                valid_csv = os.path.join(filter_dir, "valid_results_fraction.csv")
                with open(valid_csv, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["pair", tracking_geometry_id_column, "valid_fraction"])
                    for pair_label, id_val, vf in valid_rows:
                        w.writerow([pair_label, id_val, vf if vf is not None else "NA"])

                # final results go to the filter level
                console.section_header("OUTPUT", "Saving results", f"({pair_id_short})", level=2)
                if save_files:
                    console.processing("Saving results.")
                    image_pair.save_full_results(filter_dir, save_files=save_files,min_cmap_value=min_cmap_value, max_cmap_value=max_cmap_value)
                    console.success("Saved results.")
                    console.file_list("", save_files)
                else:
                    console.info("No output files configured (skipping this step).")
                    image_pair.save_full_results(filter_dir, save_files=save_files)
            else:
                console.section_header("FILTERING", "Removing outliers from tracking results", f"({pair_id_short})", level=2)
                console.info("Filtering is disabled (skipping this step).")
                console.section_header("OUTPUT", "Saving results", f"({pair_id_short})", level=2)
                console.info("Skipping filtering, plotting and saving of movement products (alignment-only mode).")
                # Alignment-only outputs exist in align_dir:
                # - aligned_image_<token2>.tif
                # - alignment_control_points_<token1>_<token2>.geojson
                # - alignment_meta_<token1>_<token2>.json
                        # Mark this pair as successfully processed

            # Extract identifier from year IDs for summary display
            identifier_from_id = None
            if '_' in token1:
                identifier_from_id = token1.split('_')[1]
            successes.append((dt1_string, dt2_string, identifier_from_id))
            result_paths.append(Path(filter_dir if do_tracking else align_dir).resolve())

    # Print summary with total elapsed time
    total_elapsed = time.time() - start_time
    console.print_summary(successes, skipped, total_elapsed=total_elapsed)
    if successes:
        console.print("\n==================================================")
        console.print("MultiTrack processing finished")
        console.print("\nResults directories:")
        for result_path in result_paths:
            console.print(str(result_path))
        console.print("==================================================")


# CLI entry point
# ==============================
# MAIN
# ==============================
def main(argv=None):
    """
    Command-line interface entry point for MultiTrack.

    Parses command-line arguments and runs the pipeline.

    Parameters
    ----------
    argv : list, optional
        Command-line arguments. If None, uses sys.argv. Default is None.
    """
    parser = argparse.ArgumentParser(
        description="MultiTrack: Image alignment and movement tracking pipeline"
    )
    parser.add_argument("--config", required=True, help="Path to TOML config file")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument("--quiet", action="store_true", help="Enable quiet mode (minimal output)")
    parser.add_argument("--no-color", action="store_true", help="Disable colored output")
    parser.add_argument("--log-file", type=str, default=None,
                       help="Path to log file (default: multitrack.log in output folder)")
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
                       help="Logging level for file output (default: INFO)")
    parser.add_argument("--log-max-bytes", type=int, default=10 * 1024 * 1024,
                       help="Maximum log file size before rotation (default: 10MB)")
    parser.add_argument("--log-backup-count", type=int, default=5,
                       help="Number of backup log files to keep (default: 5)")
    args = parser.parse_args()
    try:
        run_from_config(args.config, verbose=args.verbose, quiet=args.quiet,
                        use_colors=not args.no_color, log_file=args.log_file,
                        log_level=args.log_level, log_max_bytes=args.log_max_bytes,
                        log_backup_count=args.log_backup_count)
    except Exception as e:
        get_console().error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
