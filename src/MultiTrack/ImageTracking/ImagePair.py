import os
import math
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.plot
import shapely
from shapely.geometry import box
import scipy
import sklearn
import datetime as dt
from pyproj import CRS as PyprojCRS

from ..Utils import make_effective_extents_from_deltas, normalize_image_shape, extract_datetime_from_token

# Parameter classes
from ..Parameters.TrackingParameters import TrackingParameters
from ..Parameters.FilterParameters import FilterParameters
from ..Parameters.AlignmentParameters import AlignmentParameters

# Alignment and Tracking functions
from .TrackMovement import track_movement_lsm, move_indices_from_transformation_matrix
from .ImageInterpolator import ImageInterpolator
from ..CreateGeometries.HandleGeometries import (
    crop_images_to_intersection,
    georeference_tracked_points,
    grid_points_on_polygon_by_distance, make_safe_bounds_from_buffer,
    crop_images_to_polygon
)
from ..CreateGeometries.DepthImageConversion import calculate_displacement_from_depth_images

# filter functions
from ..DataProcessing.DataPostprocessing import (
    filter_lod_points,
    filter_outliers_full,
)

# DataPreProcessing
from ..DataProcessing.ImageEnhancement import (
    ImageProcessingState,
    apply_image_enhancement_state,
    apply_histogram_matching,
    mask_for_grid,
)
from ..DataProcessing.ImagePreprocessing import (
    undistort_camera_image,
    convert_to_float32,
    harmonize_dtypes,
    harmonize_resolution,
    check_channels_compatible,
    undistort_polygon
)
from .AlignImages import align_images_lsm_scarce, move_image_matrix_from_transformation
# Plotting
from ..Plots.MakePlots import (
    plot_movement_of_points,
    plot_movement_of_points_with_valid_mask)
# Date Handling
from ..ConsoleOutput import get_console


class ImagePair:
    """
    Main class for processing and tracking movement between two images.

    Workflow:
    - Load and preprocess images (georeferenced or non-georeferenced/fake georef)
    - Align images (cross-correlation / LSM)
    - Track movement between images
    - Filter outliers and compute level of detection (LoD)
    - Save results (vector/raster products, masks, statistics)

    Supported modes include optional camera undistortion, fake georeferencing with
    synthetic pixel size, image enhancement, downsampling, and 3D displacement from
    depth images. Output units can be yearly or total.

    Parameters
    ----------
    parameter_dict : dict, optional
        Configuration for alignment, tracking, filtering, output units, georeferencing
        mode (real vs fake), pixel size overrides, downsample factor, image enhancement settings,
        camera calibration, and 3D displacement.

    Attributes
    ----------
    images_aligned : bool
        Whether the two images have been aligned.
    valid_alignment_possible : bool or None
        Whether a valid alignment was possible.
    image1_matrix : np.ndarray
        Matrix of the first (reference) image.
    image1_transform : Affine
        Transform of the first image.
    image1_observation_date : datetime
        Observation date of the first image.
    image2_matrix : np.ndarray
        Matrix of the second (aligned) image.
    image2_transform : Affine
        Transform of the second image.
    image2_observation_date : datetime
        Observation date of the second image.
    image_bounds : gpd.GeoDataFrame
        Bounds of the images as a GeoDataFrame.
    tracked_control_points : gpd.GeoDataFrame
        Control points used for alignment.
    tracking_results : gpd.GeoDataFrame
        Results of movement tracking.
    level_of_detection : float
        Calculated level of detection.
    level_of_detection_points : gpd.GeoDataFrame
        Points used for LoD calculation.
    """

    def __init__(self, parameter_dict: dict = None):
        self.images_aligned = False
        self.valid_alignment_possible = None
        # self.mask_array = None

        # Data
        self.image1_matrix = None
        self.image1_valid_mask = None
        self.image1_transform = None
        self.image1_observation_date = None
        self.image1_observation_date_user_string = None
        self.image2_matrix = None
        self.image2_valid_mask = None
        self.image2_transform = None
        self.image2_observation_date = None
        self.image2_observation_date_user_string = None
        self.image_bounds = None

        self.alignment_transformation_matrix = None

        # Optional: store original (true-color) matrices for writing aligned products
        self.image1_matrix_original = None
        self.image2_matrix_original = None
        self.image2_matrix_truecolor = None

        # Optional: Store position images corresponding to non-georeferenced images for 3d displacement calculation
        self.depth_image1 = None
        self.depth_image2 = None
        self.reuse_first_depth_image = False

        self.tracking_quality = None

        # Parameters (check for distinct subsets in the parameter dict or
        self.alignment_parameters = AlignmentParameters(parameter_dict=parameter_dict)
        # self.alignment_parameters = AlignmentParameters(parameter_dict=parameter_dict.get("alignment_parameters"))
        self.tracking_parameters:TrackingParameters = TrackingParameters(parameter_dict=parameter_dict)
        # self.tracking_parameters: TrackingParameters | None = TrackingParameters(parameter_dict=parameter_dict.get("tracking_parameters", None))
        self.filter_parameters:FilterParameters | None = FilterParameters(parameter_dict=parameter_dict)
        # self.filter_parameters:FilterParameters | None = FilterParameters(parameter_dict=parameter_dict.get("filter_parameters"))

        # Moving-area ID column name (propagated to outputs)
        self.tracking_geometry_id_column = (
            parameter_dict.get("tracking_geometry_id_column", "tracking_id")
            if parameter_dict else "tracking_id"
        )
        # Fake georef switches (fed via run_pipeline param_dict)
        self.use_no_georeferencing = bool(
            parameter_dict.get("use_no_georeferencing", False)) if parameter_dict else False
        self.fake_pixel_size = float(parameter_dict.get("fake_pixel_size", 1.0)) if parameter_dict else 1.0
        self.downsample_factor = int(parameter_dict.get("downsample_factor", 1)) if parameter_dict else 1
        if self.downsample_factor < 1:
            self.downsample_factor = 1

        # Meta-Data and results
        self.crs = parameter_dict.get("crs", None)
        self.image_bands = parameter_dict.get("image_bands", [0,1,2])
        self.coordinate_system_unit_name = parameter_dict.get("unit_name_distance", None)
        self.time_between_observations = None
        self.use_adaptive_tracking_window = parameter_dict.get("use_adaptive_tracking_window", False)
        self.tracked_control_points = None
        self.tracking_results = None
        self.level_of_detection = None
        self.level_of_detection_points = None
        self.convert_to_3d_displacement = parameter_dict.get("convert_to_3d_displacement", False)
        self.undistort_image = parameter_dict.get("undistort_image", False)
        self.camera_intrinsics_matrix = parameter_dict.get("camera_intrinsics_matrix", None)
        self.camera_distortion_coefficients = parameter_dict.get("camera_distortion_coefficients", None)
        self.camera_to_3d_coordinates_transform = parameter_dict.get("camera_to_3d_coordinates_transform", None)
        # Image enhancement parameters
        self.image_enhancement = parameter_dict.get("image_enhancement", [])
        self.image_mask_path = parameter_dict.get("image_mask_path")
        self.image_mask_mode = parameter_dict.get("image_mask_mode", "include")
        self.image_mask_types = parameter_dict.get("image_mask_types", [])
        self.image_mask_nodata_values = parameter_dict.get("image_mask_nodata_values", [])
        self.image_enhancement_band_mode = parameter_dict.get("image_enhancement_band_mode", "replace")
        # Image bands (delegates to tracking_parameters.image_bands)
        self.image_bands = parameter_dict.get("image_bands")
        # Adaptive tracking window
        self.use_adaptive_tracking_window = parameter_dict.get("use_adaptive_tracking_window", False)
        # Output units mode
        self.output_units_mode = parameter_dict.get("output_units_mode", "per_year")
        if self.convert_to_3d_displacement:
            self.displacement_column_name = "3d_displacement_distance_" + self.output_units_mode
        else:
            self.displacement_column_name = "movement_distance_" + self.output_units_mode

        self.safe_image_bounds_tracking = None
        self.safe_image_bounds_alignment = None
        self._validate_image_bands()

    def _validate_image_bands(self):
        # Validate image bands
        if self.image_bands is not None:
            # Accept both single integer and list/tuple of integers
            if isinstance(self.image_bands, int):
                if self.image_bands < 0:
                    raise ValueError(f"image_bands must be a non-negative integer, got {self.image_bands}")
            elif isinstance(self.image_bands, (list, tuple)):
                if len(self.image_bands) == 0:
                    raise ValueError(f"image_bands cannot be empty")
                if any(not isinstance(b, int) or b < 0 for b in self.image_bands):
                    raise ValueError(f"image_bands must contain non-negative integers, got {self.image_bands}")
            else:
                raise ValueError(
                    f"image_bands must be an integer or list/tuple of integers, got {type(self.image_bands)}")

    def _effective_pixel_size(self) -> float:
        """
        Calculate the effective pixel size in CRS units.

        Assumes square pixels and returns the maximum of the absolute values
        of the transform's a and e coefficients.

        Returns
        -------
        float
            Pixel size in CRS units, or 1.0 if no transform is available.
        """
        if self.image1_transform is None:
            return 1.0
        a = float(self.image1_transform.a)
        e = float(self.image1_transform.e)
        return max(abs(a), abs(e))

    def _downsample_array(self, arr: np.ndarray, factor: int) -> np.ndarray:
        """
        Downsample an array by a given factor.

        Parameters
        ----------
        arr : np.ndarray
            Array to downsample (2D or 3D).
        factor : int
            Downsampling factor (must be >= 1).

        Returns
        -------
        np.ndarray
            Downsampled array.
        """
        if factor <= 1:
            return arr
        if arr.ndim == 3:
            return arr[:, ::factor, ::factor]
        return arr[::factor, ::factor]

    def _downsample_transform(self, transform, factor: int):
        """
        Downsample an affine transform by a given factor.

        Parameters
        ----------
        transform : Affine
            Affine transform to downsample.
        factor : int
            Downsampling factor (must be >= 1).

        Returns
        -------
        Affine
            Downsampled transform.
        """
        if factor <= 1:
            return transform
        from affine import Affine
        return transform * Affine.scale(factor, factor)

    def select_image_channels(self, selected_channels=None):
        """
        Select specific image channels from multi-band images.

        Parameters
        ----------
        selected_channels : int | list[int] | tuple[int] | None, optional
            Channel index/indices to select. ``None`` keeps the original channels.
            Only applied when images are 3D (bands, height, width).
        """
        if selected_channels is None:
            return

        def _select_channels(arr, label):
            if arr.ndim == 3:
                return arr[selected_channels, :, :]
            if arr.ndim == 2:
                channels = selected_channels
                if isinstance(channels, int):
                    channels = [channels]
                if list(channels) == [0]:
                    return arr
            raise ValueError(
                f"Cannot select channel(s) {selected_channels} from {label} with shape {arr.shape}."
            )

        self.image1_matrix = _select_channels(self.image1_matrix, "image 1")
        self.image2_matrix = _select_channels(self.image2_matrix, "image 2")


    def make_safe_bounds(self,buffer_to_image_bounds: int):
        safe_bounds = make_safe_bounds_from_buffer(
            px_size=self._effective_pixel_size(),
            buffer=buffer_to_image_bounds,
            base_polygon=self.image_bounds.geometry[0],
            crs=self.crs)
        return safe_bounds


    def load_images_from_file(self, filename_1: str, observation_date_1: str | dt.datetime,
                              filename_2: str, observation_date_2: str,
                              NA_value: float = None):
        """
        Load two image files, crop/align extents, harmonize dtypes/resolution, and store metadata. Selects image channels
        based on the image pairs image_bands property

        Behavior depends on georeferencing:
        - Georeferenced: validates CRS match; crops to intersection; checks channel compatibility;
          harmonizes dtype/resolution; optional downsample; sets buffered ``image_bounds``.
        - Fake georeferencing (missing CRS or ``use_no_georeferencing``): reads arrays, optional camera
          undistortion, converts to uint16, optional depth image loading, top-left crops to common size,
          creates synthetic transform, checks channels, harmonizes dtype/resolution, optional downsample;
          sets bounds in pixel space.

        Common steps: parse observation dates, replace ``NA_value`` with 0 if provided, store originals
        (for true-color outputs), and select channels.

        Parameters
        ----------
        filename_1 : str
            Path to the first image (assumed earlier observation).
        observation_date_1 : str
            Observation date of the first image (ISO-style, multiple formats accepted by ``parse_date``).
        filename_2 : str
            Path to the second image.
        observation_date_2 : str
            Observation date of the second image.
        NA_value : float, optional
            If provided, pixels equal to this value are set to 0 in both images.

        Returns
        -------
        None
        """
        # Validate file existence before opening
        if not os.path.exists(filename_1):
            raise FileNotFoundError(f"Image file does not exist: {filename_1}")
        if not os.path.exists(filename_2):
            raise FileNotFoundError(f"Image file does not exist: {filename_2}")
        
        # Suppress NotGeoreferencedWarning when opening non-georeferenced images
        # This is expected behavior when use_no_georeferencing = true
        if self.use_no_georeferencing:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
                file1 = rasterio.open(filename_1, 'r')
                file2 = rasterio.open(filename_2, 'r')
        else:
            file1 = rasterio.open(filename_1, 'r')
            file2 = rasterio.open(filename_2, 'r')

        # Choose path: true georef vs fake georef
        no_crs_either = (file1.crs is None) or (file2.crs is None)
        force_fake = self.use_no_georeferencing or no_crs_either

        factor = getattr(self, "downsample_factor", 1)
        if factor is None or factor < 1:
            factor = 1

        if not force_fake:
            if file1.crs != file2.crs:
                raise ValueError("Got images with crs " + str(file1.crs) + " and " + str(file2.crs) +
                                 " but the two images must have the same crs.")
            if self.crs is not None:
                if self.crs != file1.crs:
                    raise ValueError(
                        "Specified crs of data in config to be " + str(self.crs) + "but images are given with crs" +
                        str(file1.crs))
            else:
                self.crs = file1.crs

            crs_obj = PyprojCRS.from_user_input(file1.crs)

            self.coordinate_system_unit_name = crs_obj.axis_info[0].unit_name if crs_obj.is_projected else "pixel"

            # Spatial intersection (true georef)
            poly1 = box(*file1.bounds)
            poly2 = box(*file2.bounds)
            intersection = poly1.intersection(poly2)

            ([self.image1_matrix, self.image1_transform],
             [self.image2_matrix, self.image2_transform]) = crop_images_to_intersection(file1, file2)

            # Store original matrices for true-color alignment output (before harmonization)
            self.image1_matrix_original = self.image1_matrix.copy()
            self.image2_matrix_original = self.image2_matrix.copy()

            self.select_image_channels(self.image_bands)

            # Check compatibility after selecting the configured bands. This
            # allows grayscale tracking from source files with extra alpha or
            # metadata bands.
            check_channels_compatible(self.image1_matrix, self.image2_matrix)

            # Harmonize datatypes
            self.image1_matrix, self.image2_matrix = harmonize_dtypes(self.image1_matrix, self.image2_matrix)
            self.image1_matrix = convert_to_float32(self.image1_matrix)
            self.image2_matrix = convert_to_float32(self.image2_matrix)

            # Harmonize resolution if necessary
            self.image1_matrix, self.image2_matrix, self.image1_transform, self.image2_transform = harmonize_resolution(
                self.image1_matrix, self.image2_matrix, self.image1_transform, self.image2_transform)

            if factor > 1:
                self.image1_matrix = self._downsample_array(self.image1_matrix, factor)
                self.image2_matrix = self._downsample_array(self.image2_matrix, factor)
                self.image1_matrix_original = self._downsample_array(self.image1_matrix_original, factor)
                self.image2_matrix_original = self._downsample_array(self.image2_matrix_original, factor)
                self.image1_transform = self._downsample_transform(self.image1_transform, factor)
                self.image2_transform = self._downsample_transform(self.image2_transform, factor)
            

            # Keep search windows inside valid area
            px_size = max(-file1.transform[4], file1.transform[0]) * factor  # pixel size (>0)

            # Store bounds polygon for safe bounds calculation (will be computed after else block)
            bounds_poly = intersection
            safe_px_size_bounds = px_size

        else:
            # FAKE georeferencing path (e.g., JPGs)
            arr1 = file1.read()  # (bands, rows, cols)
            arr2 = file2.read()

            arr1 = normalize_image_shape(arr1)
            arr2 = normalize_image_shape(arr2)

            if self.undistort_image:
                arr1 = undistort_camera_image(arr1, self.camera_intrinsics_matrix, self.camera_distortion_coefficients)
                arr2 = undistort_camera_image(arr2, self.camera_intrinsics_matrix, self.camera_distortion_coefficients)


            # Store original matrices for true-color alignment output (before harmonization and dtype change)
            self.image1_matrix_original = arr1.copy()
            self.image2_matrix_original = arr2.copy()

            self.image1_matrix = arr1
            self.image2_matrix = arr2


            if self.convert_to_3d_displacement:
                basename1 = os.path.splitext(os.path.basename(filename_1))[0]
                basename2 = os.path.splitext(os.path.basename(filename_2))[0]
                depth_image1_path = os.path.join(os.path.dirname(filename_1), "Depth_images", basename1
                                                 + "_depth.tiff")
                depth_image2_path = os.path.join(os.path.dirname(filename_2), "Depth_images", basename2
                                                 + "_depth.tiff")
                
                # The first depth image is required (or can be taken as a generic depth_image.tiff from the respective
                # folder). If the second one is missing, reuse the first image as an explicit fallback.
                if not os.path.exists(depth_image1_path):
                    if os.path.exists(os.path.join(os.path.dirname(filename_1), "Depth_images", "depth_image.tiff")):
                        console = get_console()
                        depth_image1_path = os.path.join(os.path.dirname(filename_1), "Depth_images", "depth_image.tiff")
                        console.warning("Did not find a corresponding depth image for the first image, but found "
                                        "a generic file depth_image.tiff in the respective folder. Using this as depth image.")
                    else:
                        raise FileNotFoundError(f"Depth image file does not exist: {depth_image1_path}")

                depth_image1 = rasterio.open(depth_image1_path, 'r').read()
                depth_image1 = np.squeeze(depth_image1)
                if os.path.exists(depth_image2_path):
                    depth_image2 = rasterio.open(depth_image2_path, 'r').read()
                    depth_image2 = np.squeeze(depth_image2)
                else:
                    depth_image2 = None
                    self.reuse_first_depth_image = True
                    console = get_console()
                    console.warning(
                        "No depth image found for the second image. "
                        "The depth image of the first image will be reused; "
                        "depth change cannot be measured."
                    )

                if self.undistort_image:
                    depth_image1 = undistort_camera_image(depth_image1, self.camera_intrinsics_matrix,
                                                          self.camera_distortion_coefficients)
                    if depth_image2 is not None:
                        depth_image2 = undistort_camera_image(depth_image2, self.camera_intrinsics_matrix,
                                                              self.camera_distortion_coefficients)
                self.depth_image1 = depth_image1
                self.depth_image2 = depth_image1 if depth_image2 is None else depth_image2

            # Top-left crop to common size
            h = min(self.image1_matrix.shape[-2], self.image2_matrix.shape[-2])
            w = min(self.image1_matrix.shape[-1], self.image2_matrix.shape[-1])
            self.image1_matrix = self.image1_matrix[..., :h, :w]
            self.image2_matrix = self.image2_matrix[..., :h, :w]


            # Create synthetic transform first (needed for harmonize_resolution)
            from affine import Affine
            px = float(self.fake_pixel_size)
            tform = Affine(px, 0, 0, 0, -px, 0)  # x = px*col ; y = -px*row
            self.image1_transform = tform
            self.image2_transform = tform

            self.select_image_channels(self.image_bands)

            # Check compatibility after selecting the configured bands. This
            # keeps the channel check consistent with the georeferenced path.
            check_channels_compatible(self.image1_matrix, self.image2_matrix)

            # Harmonize dtypes (may already be uint16, but verifies)
            self.image1_matrix, self.image2_matrix = harmonize_dtypes(self.image1_matrix, self.image2_matrix)
            self.image1_matrix = convert_to_float32(self.image1_matrix)
            self.image2_matrix = convert_to_float32(self.image2_matrix)

            # Harmonize resolution if necessary (before applying downsample_factor)
            self.image1_matrix, self.image2_matrix, self.image1_transform, self.image2_transform = harmonize_resolution(
                self.image1_matrix, self.image2_matrix, self.image1_transform, self.image2_transform)

            if factor > 1:
                self.image1_matrix = self._downsample_array(self.image1_matrix, factor)
                self.image2_matrix = self._downsample_array(self.image2_matrix, factor)
                if self.convert_to_3d_displacement:
                    self.depth_image1 = self._downsample_array(self.depth_image1, factor)
                    self.depth_image2 = self._downsample_array(self.depth_image2, factor)

            # Bounds in that CRS (pixel grid space)
            from rasterio.transform import array_bounds
            bounds_poly = box(*array_bounds(w, h, tform))
            safe_px_size_bounds = px


        # Set image_bounds for fallback alignment mode (when reference_area is None)
        # This is used by align_images() when reference_geometry_filename is "none"
        # Similar logic to load_images_from_matrix_and_transform()
        # Keep a spatial validity mask even when image enhancement is disabled.
        self.image1_valid_mask = np.isfinite(self.image1_matrix)
        self.image2_valid_mask = np.isfinite(self.image2_matrix)
        if self.image1_matrix.ndim == 3:
            self.image1_valid_mask = np.all(self.image1_valid_mask, axis=0)
            self.image2_valid_mask = np.all(self.image2_valid_mask, axis=0)
        mask_enabled = any(step.get("type") == "mask" for step in self.image_enhancement)
        if mask_enabled and "nodata" in self.image_mask_types:
            for value in self.image_mask_nodata_values:
                self.image1_valid_mask &= ~np.all(self.image1_matrix == value, axis=0) if self.image1_matrix.ndim == 3 else self.image1_matrix != value
                self.image2_valid_mask &= ~np.all(self.image2_matrix == value, axis=0) if self.image2_matrix.ndim == 3 else self.image2_matrix != value
        if mask_enabled and self.image_mask_path and "custom" in self.image_mask_types:
            self.image1_valid_mask &= mask_for_grid(
                self.image_mask_path, self.image1_matrix.shape[-2:], self.image1_transform, self.crs,
                mode=self.image_mask_mode
            )
            self.image2_valid_mask &= mask_for_grid(
                self.image_mask_path, self.image2_matrix.shape[-2:], self.image2_transform, self.crs,
                mode=self.image_mask_mode
            )
        px_size = safe_px_size_bounds
        ext = getattr(self.tracking_parameters, "search_extent_px", None)
        if not ext:
            raise ValueError("TrackingParameters.search_extent_px must be set (tuple posx,negx,posy,negy).")
        eff_search_radius_px = max(ext)

        image_bounds = gpd.GeoDataFrame(
            gpd.GeoDataFrame({'geometry': [bounds_poly]}, crs=self.crs))
        # set correct geometry column
        image_bounds = image_bounds.rename(columns={0: "geometry"})
        image_bounds.set_geometry("geometry", inplace=True)
        self.image_bounds = image_bounds


        self.image1_observation_date, self.image1_observation_date_user_string =(
            extract_datetime_from_token(observation_date_1)) if type(observation_date_1) is not dt.datetime else observation_date_1, None

        self.image2_observation_date, self.image2_observation_date_user_string =(
            extract_datetime_from_token(observation_date_2)) if type(observation_date_2) is not dt.datetime else observation_date_2, None
        # Calculate delta t between observations
        self.time_between_observations = self.image2_observation_date - self.image1_observation_date

        # Use one numeric representation for enhancement, alignment, and tracking.
        self.image1_matrix = convert_to_float32(self.image1_matrix)
        self.image2_matrix = convert_to_float32(self.image2_matrix)

        if NA_value is not None:
            self.image1_matrix[self.image1_matrix == NA_value] = np.nan
            self.image2_matrix[self.image2_matrix == NA_value] = np.nan


        # Compute effective buffer if needed
        if ((self.tracking_parameters.search_extent_px is not None) &
                (self.tracking_parameters.search_extent_full_cell is None)):
            self.tracking_parameters.search_extent_full_cell = (
                make_effective_extents_from_deltas(
                    self.tracking_parameters.search_extent_px,
                    self.tracking_parameters.movement_cell_size,
                    years_between=self.time_between_observations.total_seconds()/ (3600.0 * 24.0 * 365.25) if self.use_adaptive_tracking_window else 1.0,
                    cap_per_side=None
                ))
        else:
            raise ValueError("Set exactly one of 'search_extent_px' and 'search_extent_full_cell'.")


        if ((self.alignment_parameters.control_search_extent_px is not None) &
            (self.alignment_parameters.control_search_extent_full_cell is None)):
            self.alignment_parameters.control_search_extent_full_cell = (
                make_effective_extents_from_deltas(
                    self.alignment_parameters.control_search_extent_px,
                    self.alignment_parameters.control_cell_size,
                    years_between=1.0,
                    cap_per_side=None
                )
            )
        else:
            raise ValueError("Set exactly one of 'control_search_extent_px' and 'control_search_extent_full_cell'.")


        self.safe_image_bounds_tracking = self.make_safe_bounds(max(getattr(self.tracking_parameters, "search_extent_px", None))
            + getattr(self.tracking_parameters, "movement_cell_size", None)/2)


        self.safe_image_bounds_alignment = self.make_safe_bounds(
            buffer_to_image_bounds=max(getattr(self.alignment_parameters, "control_search_extent_px", None))
            + getattr(self.alignment_parameters, "control_cell_size", None)/2)

        # Record selected image bands. Selection already happened before compatibility checks.
        if self.image_bands is None and self.image1_matrix.ndim == 3:
            self.image_bands = self.image1_matrix.shape[0]

        if type(observation_date_1) is not dt.datetime:
            self.image1_observation_date, self.image1_observation_date_user_string = extract_datetime_from_token(observation_date_1)
        if type(observation_date_2) is not dt.datetime:
            self.image2_observation_date, self.image2_observation_date_user_string = extract_datetime_from_token(observation_date_2)

    def crop_images_to_polygon(self, cropping_polygon: shapely.Polygon, polygon_crs: pyproj.crs.CRS):
        transform1_before_cropping = self.image1_transform
        transform2_before_cropping = self.image2_transform

        self.image1_matrix, self.image1_transform = crop_images_to_polygon(self.image1_matrix, transform1_before_cropping,
                                                                          self.crs,cropping_polygon, polygon_crs)
        self.image2_matrix, self.image2_transform = crop_images_to_polygon(self.image2_matrix, transform2_before_cropping,
                                                                          self.crs,cropping_polygon, polygon_crs)

        self.image1_matrix_original, _ = crop_images_to_polygon(self.image1_matrix_original, transform1_before_cropping,
                                                                          self.crs,cropping_polygon, polygon_crs)
        self.image2_matrix_original, _ = crop_images_to_polygon(self.image2_matrix_original, transform2_before_cropping,
                                                                          self.crs,cropping_polygon, polygon_crs)

    def align_images(self, reference_area: gpd.GeoDataFrame | None, polygon_inside: gpd.GeoDataFrame | None = None,
                     *, compute_truecolor_aligned: bool = False) -> None:
        """
        Align images by tracking control points in a stable reference area.

        Re-checks channel compatibility, harmonizes dtype/resolution, validates CRSs,
        and intersects the reference area with ``image_bounds``. If ``reference_area`` is
        ``None``, uses ``image_bounds`` minus ``polygon_inside`` (must be provided).
        Updates ``image2_matrix`` and ``image2_transform`` and stores georeferenced
        control points.

        Parameters
        ----------
        reference_area : gpd.GeoDataFrame or None
            Stable area used for alignment. If None, computed from ``image_bounds`` and
            ``polygon_inside``.
        polygon_inside : gpd.GeoDataFrame, optional
            Moving area polygon, required when ``reference_area`` is None.
        compute_truecolor_aligned : bool, optional
            Also resample the original image for true-color output. Default is False.

        Returns
        -------
        None
        """
        console = get_console()

        # Harmonization checks - performed during alignment, not during load, to avoid
        # unnecessary processing when alignment is loaded from cache
        
        # Check channel compatibility
        check_channels_compatible(self.image1_matrix, self.image2_matrix)
        
        # Harmonize datatypes
        self.image1_matrix, self.image2_matrix = harmonize_dtypes(self.image1_matrix, self.image2_matrix)
        
        # Harmonize resolution if necessary
        self.image1_matrix, self.image2_matrix, self.image1_transform, self.image2_transform = harmonize_resolution(
            self.image1_matrix, self.image2_matrix, self.image1_transform, self.image2_transform)
        # Validate reference_area if provided
        if reference_area is not None:
            if len(reference_area) == 0:
                raise ValueError("Reference area GeoDataFrame is empty.")
            if 'geometry' not in reference_area.columns:
                raise ValueError("Reference area GeoDataFrame must contain a 'geometry' column.")
        
        # Handle fallback mode when reference_area is None
        if reference_area is None:
            if polygon_inside is None:
                # Point-based tracking input has no area to subtract. In that
                # case the complete image bounds are the fallback reference area.
                reference_geometry = self.image_bounds
            else:
                reference_geometry = self.image_bounds.difference(polygon_inside)
            reference_area = gpd.GeoDataFrame(
                geometry=reference_geometry,
                crs=self.crs
            )
            reference_area = reference_area.rename(columns={0: 'geometry'})
            reference_area.set_geometry('geometry', inplace=True)
            console.warning(
                "Using image bounds as reference area because no reference area was provided. "
                "This may result in slightly lower alignment quality. "
                "Consider increasing number_of_control_points to compensate."
            )
        
        if reference_area.crs != self.crs:
            raise ValueError("Got reference area with crs " + str(reference_area.crs) + " and images with crs "
                             + str(self.crs) + ". Reference area and images are supposed to have the same crs.")

        reference_geometry_types = set(reference_area.geometry.geom_type.dropna())
        if self.undistort_image and not reference_geometry_types <= {"Point", "MultiPoint"}:
            reference_area = undistort_polygon(reference_area, self.image1_matrix_original.shape[-2:],
                                               self.camera_intrinsics_matrix,
                                               self.camera_distortion_coefficients)
            self.safe_image_bounds_alignment = self.make_safe_bounds(max(getattr(self.alignment_parameters, "control_search_extent_px", None))
            + getattr(self.alignment_parameters, "control_cell_size", None)/2)

        reference_area_safe_bounds = gpd.GeoDataFrame(reference_area.intersection(self.safe_image_bounds_alignment))
        reference_area_safe_bounds.rename(columns={0: 'geometry'}, inplace=True)
        reference_area_safe_bounds.set_geometry('geometry', inplace=True)
        
        # Check if reference_area is empty after intersection
        if len(reference_area_safe_bounds) == 0 or reference_area_safe_bounds.geometry.iloc[0].is_empty:
            raise ValueError(
                "Reference area is empty after intersection with image bounds. "
                "This may happen if the moving area covers the entire image."
            )

        if self.depth_image1 is not None:
            if self.depth_image2 is None:
                raise ValueError("Got depth image for time point 1, but not for time point 2.")

            _, new_image2_matrix, tracked_control_points, alignment_transformation_matrix = align_images_lsm_scarce(
                image1_matrix=self.image1_matrix,
                image2_matrix=self.image2_matrix,
                image_transform=self.image1_transform,
                reference_area=reference_area_safe_bounds,
                alignment_parameters=self.alignment_parameters,
                return_alignment_transformation_matrix=True,
                valid_mask1=self.image1_valid_mask,
                valid_mask2=self.image2_valid_mask,
            )
            minimum_valid_points = max(
                6,
                math.ceil(self.alignment_parameters.number_of_control_points * 0.2),
            )
            if len(tracked_control_points) < minimum_valid_points:
                self.valid_alignment_possible = False
                self.images_aligned = False
                return
            self.alignment_transformation_matrix = alignment_transformation_matrix
            if not self.reuse_first_depth_image:
                self.depth_image2 = move_image_matrix_from_transformation(
                    self.depth_image2,
                    alignment_transformation_matrix,
                    target_shape=self.depth_image1.shape[-2:],
                )
                console.success("Depth image resampled.")

        else:
            _, new_image2_matrix, tracked_control_points, alignment_transformation_matrix = align_images_lsm_scarce(
                image1_matrix=self.image1_matrix,
                image2_matrix=self.image2_matrix,
                image_transform=self.image1_transform,
                reference_area=reference_area_safe_bounds,
                alignment_parameters=self.alignment_parameters,
                valid_mask1=self.image1_valid_mask,
                valid_mask2=self.image2_valid_mask,
                return_alignment_transformation_matrix=True,
            )
            minimum_valid_points = max(
                6,
                math.ceil(self.alignment_parameters.number_of_control_points * 0.2),
            )
            if len(tracked_control_points) < minimum_valid_points:
                self.valid_alignment_possible = False
                self.images_aligned = False
                return
            self.alignment_transformation_matrix = alignment_transformation_matrix

        # The aligned second image uses image 1's grid. Keep the user mask in
        # that same grid for subsequent tracking.
        self.image2_valid_mask = self.image1_valid_mask.copy()
        self.valid_alignment_possible = True

        self.time_between_observations = self.image2_observation_date - self.image1_observation_date

        self.tracked_control_points = georeference_tracked_points(tracked_control_points,
                                                                  self.image1_transform,
                                                                  self.crs,
                                                                  self.time_between_observations,
                                                                  self.output_units_mode)

        # Apply singleton dimension removal to image1_matrix as well for consistency
        self.image1_matrix = np.squeeze(self.image1_matrix)
        self.image2_matrix = new_image2_matrix
        self.image2_transform = self.image1_transform

        self.images_aligned = True

        # Avoid resampling the original image unless true-color output is requested.
        self.image2_matrix_truecolor = None
        if compute_truecolor_aligned:
            self.compute_truecolor_aligned_from_control_points()

    def compute_truecolor_aligned_from_control_points(self):
        """
        Rebuild a true-color aligned version of image2 using alignment control points.

        This method uses the same least-squares affine model and spline resampling
        approach as in align_images_lsm_scarce, but applies it to the original
        (potentially multi-band) second image.

        Raises
        ------
        ValueError
            If no tracked control points are available or no original second image is stored.
        """
        if self.tracked_control_points is None or len(self.tracked_control_points) == 0:
            raise ValueError("no tracked control points available – cannot compute true-color alignment.")

        if self.image2_matrix_original is None:
            raise ValueError("no original second image stored – cannot compute true-color alignment.")

        df = self.tracked_control_points

        required_cols = ["row", "column", "movement_row_direction", "movement_column_direction"]
        if not all(col in df.columns for col in required_cols):
            raise ValueError("tracked control points are missing required pixel columns for reconstruction.")

        # input: original pixel positions (row, column)
        linear_model_input = np.column_stack([df["row"].values, df["column"].values])

        # output: new positions after shift (row + drow, col + dcol)
        linear_model_output = np.column_stack([
            df["row"].values + df["movement_row_direction"].values,
            df["column"].values + df["movement_column_direction"].values,
        ])

        # fit affine transform (same approach as in alignimages.align_images_lsm_scarce)
        transformation_linear_model = sklearn.linear_model.LinearRegression()
        transformation_linear_model.fit(linear_model_input, linear_model_output)

        sampling_transformation_matrix = np.array([
            [transformation_linear_model.coef_[0, 0],
             transformation_linear_model.coef_[0, 1],
             transformation_linear_model.intercept_[0]],
            [transformation_linear_model.coef_[1, 0],
             transformation_linear_model.coef_[1, 1],
             transformation_linear_model.intercept_[1]],
        ])

        # build output index grid (rows, cols) in the aligned image grid
        # use the shape of self.image1_matrix (reference image)
        if self.image1_matrix is None:
            raise ValueError("image1_matrix is not set – cannot infer output grid size.")

        if self.image1_matrix.ndim == 2:
            out_rows, out_cols = self.image1_matrix.shape
        else:
            # assume (bands, rows, cols)
            out_rows = self.image1_matrix.shape[-2]
            out_cols = self.image1_matrix.shape[-1]

        indices = np.array(
            np.meshgrid(np.arange(0, out_rows), np.arange(0, out_cols))
        ).T.reshape(-1, 2).T

        # move indices according to the affine transform
        moved_indices = move_indices_from_transformation_matrix(sampling_transformation_matrix, indices)

        # warp the original second image (can be single- or multi-band)
        src = self.image2_matrix_original

        # ImageInterpolator squeezes singleton dimensions, so the output shape is set explicitly here to keep a
        # (1, rows, cols) source as (1, rows, cols).
        spline = ImageInterpolator(src)
        moved = spline.ev(moved_indices[0, :], moved_indices[1, :]).reshape(src.shape[:-2] + (out_rows, out_cols))

        self.image2_matrix_truecolor = moved

    def track_points(self, tracking_area: gpd.GeoDataFrame = None,
                     points_to_be_tracked: gpd.GeoDataFrame = None) -> gpd.GeoDataFrame:
        """
        Creates a grid of points based on the polygon given in tracking_area. Tracks these points using the specified
        tracking parameters. Georeferences these points and returns the respective GeoDataFrame including a column with
        yearly movement rates for each point.
        Parameters
        ----------
        tracking_area: gpd:GeoDataFrame
            A one-element GeoDataFrame containing the polygon defining the tracking area.

        Returns
        -------
        georeferenced_tracked_points: gpd.GeoDataFrame
        """
        if (tracking_area is None) == (points_to_be_tracked is None):
            raise ValueError("Provide exactly one of tracking_area or points_to_be_tracked.")
        tracking_input = tracking_area if tracking_area is not None else points_to_be_tracked
        if len(tracking_input) == 0:
            raise ValueError("Tracking input GeoDataFrame is empty.")
        if 'geometry' not in tracking_input.columns:
            raise ValueError("Tracking input GeoDataFrame must contain a 'geometry' column.")
        
        console = get_console()
        if tracking_input.crs != self.crs:
            raise ValueError("Got tracking input with crs " + str(tracking_input.crs) + " and images with crs "
                             + str(self.crs) + ". Tracking area and images are supposed to have the same crs.")

        if self.undistort_image:
            if points_to_be_tracked is not None:
                raise ValueError("Direct tracking points are not supported with image undistortion.")
            tracking_input = undistort_polygon(tracking_input, self.image1_matrix_original.shape[-2:],
                                               self.camera_intrinsics_matrix,
                                               self.camera_distortion_coefficients)
            self.safe_image_bounds_tracking = self.make_safe_bounds(
                np.max(np.array(getattr(self.tracking_parameters, "search_extent_px", None))))

        if not self.images_aligned:
            console = get_console()
            console.warning("Images have not been aligned. Any resulting velocities are likely invalid.")
        # spacing in px -> recalculate into CRS
        px_size = self._effective_pixel_size()
        dp_px = float(self.tracking_parameters.distance_of_tracked_points_px)
        spacing_crs = dp_px * px_size

        if self.safe_image_bounds_tracking is None:
            self.safe_image_bounds_tracking = self.make_safe_bounds(
                max(getattr(self.tracking_parameters, "search_extent_px", None))
                + getattr(self.tracking_parameters, "movement_cell_size", None) / 2)

        if points_to_be_tracked is not None:
            points_to_be_tracked = tracking_input[tracking_input.geometry.intersects(
                self.safe_image_bounds_tracking.geometry.iloc[0])].copy()
        else:
            tracking_area = gpd.GeoDataFrame(tracking_area.intersection(self.safe_image_bounds_tracking))
            tracking_area = tracking_area.rename(columns={0: 'geometry'})
            tracking_area.set_geometry('geometry', inplace=True)
        if points_to_be_tracked is None:
            points_to_be_tracked = grid_points_on_polygon_by_distance(
                polygon=tracking_area,
                distance_of_points=spacing_crs,
                distance_px=dp_px,
                pixel_size=px_size,
            )
        original_point_count = len(points_to_be_tracked)


        if len(points_to_be_tracked) == 0:
            console.warning("No tracking points fall within image bounds!")

        tracked_points = track_movement_lsm(self.image1_matrix, self.image2_matrix, self.image1_transform,
                                            points_to_be_tracked=points_to_be_tracked,
                                            tracking_parameters=self.tracking_parameters,
                                            alignment_tracking=False,
                                            valid_mask1=self.image1_valid_mask,
                                            valid_mask2=self.image2_valid_mask,
                                            cross_correlation_threshold=self.filter_parameters.cross_correlation_threshold_movement if self.filter_parameters is not None else None,
                                            task_label="[~] Tracking points for movement tracking")
        # Use the same counts as the ratio check in track_movement_lsm.
        # Returned rows also include matches below the correlation threshold
        # so that postprocessing can flag them and export rejection masks.
        original_point_count = tracked_points.attrs["original_point_count"]
        accepted_point_count = tracked_points.attrs["accepted_point_count"]
        self.tracking_quality = {
            "original_point_count": original_point_count,
            "accepted_point_count": accepted_point_count,
            "accepted_ratio": accepted_point_count / original_point_count if original_point_count else 0.0,
            "minimum_ratio": self.tracking_parameters.minimum_valid_tracking_point_ratio,
        }
        if self.convert_to_3d_displacement:
            georeferenced_tracked_points = calculate_displacement_from_depth_images(
                tracked_points, depth_image_time1=self.depth_image1,
                depth_image_time2=self.depth_image2, camera_intrinsics_matrix=self.camera_intrinsics_matrix,
                camera_to_3d_coordinates_transform=self.camera_to_3d_coordinates_transform,
                time_between_observations=self.time_between_observations,
                output_unit_mode=self.output_units_mode)
            if (self.coordinate_system_unit_name == "pixel") | (self.coordinate_system_unit_name is None):
                self.coordinate_system_unit_name = "meter"
        else:
            georeferenced_tracked_points = georeference_tracked_points(
                tracked_pixels=tracked_points, raster_transform=self.image1_transform, crs=tracking_input.crs,
                time_between_observations=self.time_between_observations,
                output_unit_mode=self.output_units_mode)
        if self.convert_to_3d_displacement:
            self._add_pixel_lod_measurement(georeferenced_tracked_points)
        return georeferenced_tracked_points

    def _add_pixel_lod_measurement(self, tracked_points: gpd.GeoDataFrame) -> None:
        """Add the pixel displacement in the configured output time unit for 3D LoD."""
        source_column = "movement_distance_pixels"
        target_column = "movement_distance_pixels_" + self.output_units_mode
        if source_column not in tracked_points.columns:
            tracked_points[target_column] = np.nan
            return

        if self.output_units_mode == "total":
            tracked_points[target_column] = tracked_points[source_column]
        elif self.output_units_mode == "per_year":
            factor = self.time_between_observations.total_seconds() / (86400 * 365.25)
            tracked_points[target_column] = tracked_points[source_column] / factor
        elif self.output_units_mode == "per_second":
            tracked_points[target_column] = tracked_points[source_column] / self.time_between_observations.total_seconds()
        elif self.output_units_mode == "per_day":
            tracked_points[target_column] = tracked_points[source_column] / (self.time_between_observations.total_seconds() / 86400)
        elif self.output_units_mode == "per_hour":
            tracked_points[target_column] = tracked_points[source_column] / self.time_between_observations.total_seconds() * 3600
        else:
            raise ValueError(f"Did not recognize output unit mode {self.output_units_mode}")

    def _lod_displacement_column(self) -> str:
        """Return the displacement column used for LoD filtering."""
        if self.convert_to_3d_displacement:
            return "movement_distance_pixels_" + self.output_units_mode
        return self.displacement_column_name

    def perform_point_tracking(self, reference_area: gpd.GeoDataFrame, tracking_area: gpd.GeoDataFrame) -> None:
        """
        Perform alignment (if needed) and movement tracking in one call.

        Runs ``align_images`` if not yet aligned, then ``track_points`` on the
        supplied tracking area and stores results in ``tracking_results``.

        Parameters
        ----------
        reference_area : gpd.GeoDataFrame
            Area used for alignment (must share CRS with the images).
        tracking_area : gpd.GeoDataFrame
            Area used to generate the tracking point grid (must share CRS).

        Returns
        -------
        None
        """
        if not getattr(self, "images_aligned", False):
            self.align_images(reference_area)
            if not self.valid_alignment_possible:
                return
        tracked_points = self.track_points(tracking_area)
        self.tracking_results = tracked_points

    def plot_images(self) -> None:
        """
        Plot the two raster images separately.

        Displays both images on the current matplotlib canvas with their
        observation dates as titles.

        Returns
        -------
        None
        """
        cmap = "Grays" if len(self.image1_matrix.shape) == 2 else None

        rasterio.plot.show(self.image1_matrix_original, title="Image 1, Observation date: "
                                                     + (self.image1_observation_date.strftime("%d-%m-%Y"))
                                                if (type(self.image1_observation_date) in [dt.datetime,dt.date]) else "",
                           cmap=cmap)
        rasterio.plot.show(self.image2_matrix_original, title="Image 2, Observation date: "
                                                     + (self.image2_observation_date.strftime("%d-%m-%Y"))
                                                if (type(self.image1_observation_date) in [dt.datetime,dt.date]) else "",
                           cmap=cmap)

    def plot_tracking_results(self) -> None:
        """
        Plot the first raster image with movement vectors.

        Displays the first image with tracked points and their movement
        vectors overlaid.

        Returns
        -------
        None
        """
        if self.tracking_results is not None:
            plot_movement_of_points(self.image1_matrix_original, self.image1_transform, self.tracking_results,
                                    vmin=self.level_of_detection,
                                    unit_name_distance=self.coordinate_system_unit_name,
                                    unit_name_time=self.output_units_mode[4:])
        else:
            console = get_console()
            console.warning("No results calculated yet. Plot not provided")

    def plot_tracking_results_with_valid_mask(self) -> None:
        """
        Plot the first raster image with movement vectors and validity mask.

        Displays the first image with tracked points and their movement vectors.
        Points with zero movement rate (below LoD) are shown in gray.

        Returns
        -------
        None
        """
        if self.tracking_results is not None:
            plot_movement_of_points_with_valid_mask(self.image1_matrix_original, self.image1_transform, self.tracking_results,
                                                    unit_name_distance=self.coordinate_system_unit_name,
                                                    unit_name_time=self.output_units_mode[4:],
                                                    vmin=self.level_of_detection)
        else:
            console = get_console()
            console.warning("No results calculated yet. Plot not provided")

    def filter_outliers(self, filter_parameters: FilterParameters):
        """
        Filter outliers from tracking results.

        Runs all outlier filters independently on the original tracking_results snapshot
        and combines masks at the end (no sequential dependency between filters).

        Parameters
        ----------
        filter_parameters : FilterParameters
            Parameters for filtering. Includes settings for:
            - Level of detection calculation
            - Movement bearing outlier filtering
            - Movement rate outlier filtering

        Returns
        -------
        None
        """
        if not self.valid_alignment_possible:
            return
        console = get_console()
        console.processing("Filtering outliers. This may take a moment.")
        self.filter_parameters = filter_parameters
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="All-NaN slice encountered",
                category=RuntimeWarning,
            )
            self.tracking_results = filter_outliers_full(self.tracking_results, filter_parameters,
                                                         self.displacement_column_name)


    def track_lod_points(self, points_for_lod_calculation: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Track movement on stable points for level of detection calculation.

        Performs tracking on points in an area assumed to be stable (no real
        movement) to calculate the level of detection.

        Parameters
        ----------
        points_for_lod_calculation : gpd.GeoDataFrame
            Points in the stable area for calculating the level of detection.

        Returns
        -------
        tracked_points : gpd.GeoDataFrame
            The tracked points which can be used for calculating the LoD.
        """
        points = points_for_lod_calculation[points_for_lod_calculation.geometry.intersects(self.safe_image_bounds_tracking.geometry.iloc[0])]

        points = points[~points.geometry.is_empty]

        points = gpd.GeoDataFrame(
            geometry=points["geometry"],
            crs=self.crs
        )

        points = points.rename(columns={0: 'geometry'})
        points.set_geometry('geometry', inplace=True)


        tracking_parameters = self.tracking_parameters
        if tracking_parameters.initial_shift_values is not None:
            tracking_parameters.initial_shift_values = [0,0]

        tracked_points = track_movement_lsm(
            image1_matrix=self.image1_matrix, image2_matrix=self.image2_matrix, image_transform=self.image1_transform,
            points_to_be_tracked=points, tracking_parameters=self.tracking_parameters, alignment_tracking=False,
            save_columns=["movement_row_direction",
                          "movement_column_direction",
                          "movement_distance_pixels",
                          "movement_bearing_pixels",
                          "correlation_coefficient",
                          ],
            task_label="[~] Tracking points for LoD",
            valid_mask1=self.image1_valid_mask,
            valid_mask2=self.image2_valid_mask,
            cross_correlation_threshold=self.filter_parameters.cross_correlation_threshold_movement if self.filter_parameters is not None else None,
        )
        tracked_control_pixels_valid = tracked_points[tracked_points["movement_row_direction"].notna()]

        if len(tracked_control_pixels_valid) == 0:
            raise ValueError(
                "Was not able to track any points with a cross-correlation higher than the cross-correlation "
                "threshold. Cross-correlation values were " + str(
                    list(tracked_points[
                             "correlation_coefficient"])) + " (None-values may signify problems during tracking).")

        console = get_console()
        console.info(f"Used {len(tracked_control_pixels_valid)} pixels for LoD calculation.")

        if self.convert_to_3d_displacement:
            tracked_points = calculate_displacement_from_depth_images(
                tracked_control_pixels_valid,self.depth_image1,self.depth_image2,
                camera_intrinsics_matrix=self.camera_intrinsics_matrix,
                camera_to_3d_coordinates_transform=self.camera_to_3d_coordinates_transform,
                time_between_observations=self.time_between_observations,
                output_unit_mode=self.output_units_mode)
            self._add_pixel_lod_measurement(tracked_points)
        else:
            tracked_points = georeference_tracked_points(tracked_control_pixels_valid,
                                                         self.image1_transform,
                                                         crs=self.crs,
                                                         time_between_observations=self.time_between_observations,
                                                         output_unit_mode=self.output_units_mode)

        return tracked_points

    def calculate_lod(self, points_for_lod_calculation: gpd.GeoDataFrame,
                      filter_parameters_lod_points: FilterParameters = None) -> None:
        """
        Calculate the Level of Detection (LoD) for the image pair.

        The LoD is calculated by tracking movement in a stable area (assumed
        to have no real movement) and computing a quantile of the observed
        movement rates. This represents the minimum detectable movement
        given the image quality and processing parameters.

        Parameters
        ----------
        points_for_lod_calculation : gpd.GeoDataFrame
            Points in the stable area for calculating the level of detection.
            A random distribution is recommended to avoid bias from the
            evenly-spaced grid used for alignment.
        filter_parameters_lod_points : FilterParameters, optional
            Filter parameters containing the quantile for LoD calculation.
            If None, uses the filter_parameters already set on the ImagePair.

        Returns
        -------
        None
        """

        # Set used filter parameters if given as a variable, also set them as correct object for ImagePair
        if filter_parameters_lod_points is None:
            if self.filter_parameters is None:
                return
            else:
                filter_parameters_lod_points = self.filter_parameters
        else:
            self.filter_parameters = filter_parameters_lod_points

        if self.safe_image_bounds_tracking is None:
            self.safe_image_bounds_tracking = self.make_safe_bounds(
                max(getattr(self.tracking_parameters, "search_extent_px", None))
                + getattr(self.tracking_parameters, "movement_cell_size", None) / 2)

        points_for_lod_calculation = gpd.GeoDataFrame(
            points_for_lod_calculation[points_for_lod_calculation.geometry.intersects(self.safe_image_bounds_tracking.geometry.iloc[0])])

        points_for_lod_calculation.rename(columns={0: 'geometry'}, inplace=True)
        points_for_lod_calculation.set_geometry('geometry', inplace=True)


        # check if a LoD filter parameter is provided, if this is None, don't perform LoD calculation
        if (filter_parameters_lod_points.level_of_detection_quantile is None
                or filter_parameters_lod_points.number_of_points_for_level_of_detection is None):
            return

        level_of_detection_quantile = filter_parameters_lod_points.level_of_detection_quantile

        unfiltered_level_of_detection_points = self.track_lod_points(
            points_for_lod_calculation=points_for_lod_calculation)
        self.level_of_detection_points = unfiltered_level_of_detection_points
        filter_parameters_lod_points.difference_movement_bearing_threshold = 360
        filter_parameters_lod_points.standard_deviation_movement_bearing_threshold = 360

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="All-NaN slice encountered",
                category=RuntimeWarning,
            )
            filtered_level_of_detection_points = filter_outliers_full(
                unfiltered_level_of_detection_points,
                filter_parameters_lod_points,
                self.displacement_column_name)
        self.level_of_detection_points = filtered_level_of_detection_points

        lod_displacement_column = self._lod_displacement_column()
        self.level_of_detection = np.nanquantile(filtered_level_of_detection_points.loc[filtered_level_of_detection_points["valid"],lod_displacement_column],
                                                 level_of_detection_quantile)

        if self.convert_to_3d_displacement:
            unit_name_spatial = "pixel"
        elif points_for_lod_calculation.crs is not None:
            crs_obj = PyprojCRS.from_user_input(points_for_lod_calculation.crs)
            unit_name_spatial = crs_obj.axis_info[0].unit_name if crs_obj.is_projected else "meter"
        elif self.coordinate_system_unit_name is not None:
            unit_name_spatial = self.coordinate_system_unit_name
        else:
            unit_name_spatial = "pixel"
        console = get_console()
        console.success(f"Found level of detection with quantile {level_of_detection_quantile} as {np.round(self.level_of_detection, decimals=4)} {unit_name_spatial}/{self.output_units_mode[4:]}")

    def filter_lod_points(self) -> None:
        """
        Filter points below the level of detection.

        Sets the movement distance of all points that fall below the calculated
        level of detection to 0 and their movement bearing to NaN. This
        directly modifies the tracking_results dataframe.

        Returns
        -------
        None
        """

        if not self.valid_alignment_possible:
            return
        lod_displacement_column = self._lod_displacement_column()
        lod_unit = "pixel" if self.convert_to_3d_displacement else self.coordinate_system_unit_name
        self.tracking_results = filter_lod_points(self.tracking_results, self.level_of_detection,
                                                  lod_displacement_column, velocity_unit = lod_unit + " " + self.output_units_mode.replace("_", " "))


    def enhance_images(self):
        """
        Apply configured image enhancement steps in-place.

        Mutates ``image1_matrix`` and ``image2_matrix``.

        Returns
        -------
        None
        """
        console = get_console()
        mask_enabled = any(step.get("type") == "mask" for step in self.image_enhancement)
        enhancement_mask_required = any(
            step.get("type") in {
                "percentile_stretch", "adaptive_gamma", "histogram_matching",
                "local_contrast_normalization",
                "multi_scale_retinex", "difference_of_gaussians", "naof",
                "unsharp_masking",
                "gradient_magnitude",
            }
            for step in self.image_enhancement
        )
        enhancement_masks = (None, None)
        if enhancement_mask_required:
            enhancement_masks = (
                self._enhancement_valid_mask(self.image1_matrix, self.image1_transform),
                self._enhancement_valid_mask(self.image2_matrix, self.image2_transform),
            )
        original_state1 = apply_image_enhancement_state(self.image1_matrix, [], valid_mask=enhancement_masks[0])
        original_state2 = apply_image_enhancement_state(self.image2_matrix, [], valid_mask=enhancement_masks[1])
        state1 = original_state1
        state2 = original_state2
        appended1 = []
        appended2 = []
        steps = self.image_enhancement
        step_labels = {
            "mask": "Mask", "clahe": "CLAHE", "percentile_stretch": "percentile stretch",
            "adaptive_gamma": "adaptive gamma", "histogram_matching": "histogram matching",
            "local_contrast_normalization": "local contrast normalization",
            "multi_scale_retinex": "multi-scale Retinex", "difference_of_gaussians": "difference of Gaussians",
            "unsharp_masking": "unsharp masking", "naof": "NAOF", "gradient_magnitude": "gradient magnitude",
        }
        for index, step in enumerate(steps, start=1):
            step_name = step_labels.get(step.get("type"), step.get("type", "unknown"))
            console.processing(f"Enhancement {index}/{len(steps)}: {step_name}")
            source1 = original_state1 if self.image_enhancement_band_mode != "replace" else state1
            source2 = original_state2 if self.image_enhancement_band_mode != "replace" else state2
            result1 = ImageProcessingState(source1.image.copy(), source1.valid_mask.copy())
            result2 = ImageProcessingState(source2.image.copy(), source2.valid_mask.copy())
            if step.get("type") == "histogram_matching":
                if step["parameters"]["reference"] == "first":
                    result2.image = apply_histogram_matching(
                        source2.image, source1.image, source2.valid_mask, source1.valid_mask
                    )
                else:
                    result1.image = apply_histogram_matching(
                        source1.image, source2.image, source1.valid_mask, source2.valid_mask
                    )
            elif step.get("type") != "mask":
                result1 = apply_image_enhancement_state(source1.image, [step], valid_mask=source1.valid_mask)
                result2 = apply_image_enhancement_state(source2.image, [step], valid_mask=source2.valid_mask)
            if self.image_enhancement_band_mode == "replace":
                state1, state2 = result1, result2
            elif step.get("type") != "mask":
                appended1.append(result1)
                appended2.append(result2)
            console.success(f"Enhancement {index}/{len(steps)} completed: {step_name}")
        if self.image_enhancement_band_mode != "replace":
            if not appended1:
                appended1 = [original_state1]
                appended2 = [original_state2]
            states1 = appended1 if self.image_enhancement_band_mode == "append_no_originals" else [original_state1] + appended1
            states2 = appended2 if self.image_enhancement_band_mode == "append_no_originals" else [original_state2] + appended2
            state1 = apply_image_enhancement_state(
                np.concatenate([s.image for s in states1], axis=0) if self.image1_matrix.ndim == 3 else np.stack([s.image for s in states1]),
                [], valid_mask=original_state1.valid_mask
            )
            state2 = apply_image_enhancement_state(
                np.concatenate([s.image for s in states2], axis=0) if self.image2_matrix.ndim == 3 else np.stack([s.image for s in states2]),
                [], valid_mask=original_state2.valid_mask
            )
        self.image1_matrix = state1.image
        self.image2_matrix = state2.image
        self.image1_valid_mask = state1.valid_mask
        self.image2_valid_mask = state2.valid_mask
        if mask_enabled and "nodata" in self.image_mask_types:
            for value in self.image_mask_nodata_values:
                self.image1_valid_mask &= ~np.all(self.image1_matrix == value, axis=0) if self.image1_matrix.ndim == 3 else self.image1_matrix != value
                self.image2_valid_mask &= ~np.all(self.image2_matrix == value, axis=0) if self.image2_matrix.ndim == 3 else self.image2_matrix != value
        if mask_enabled and self.image_mask_path and "custom" in self.image_mask_types:
            self.image1_valid_mask &= mask_for_grid(self.image_mask_path, self.image1_matrix.shape[-2:], self.image1_transform, self.crs, mode=self.image_mask_mode)
            self.image2_valid_mask &= mask_for_grid(self.image_mask_path, self.image2_matrix.shape[-2:], self.image2_transform, self.crs, mode=self.image_mask_mode)

        step_names = [step_labels.get(step.get("type"), step.get("type")) for step in self.image_enhancement]
        if step_names:
            console.info(f"Image enhancement applied: {', '.join(step_names)}")
            console.info_verbose("Image enhancement steps:")
            for index, step_name in enumerate(step_names, start=1):
                console.info_verbose(f"{index}. {step_name}", indent=2)

    def _enhancement_valid_mask(self, image, transform):
        """Build the existing image validity mask before percentile calculation."""
        valid = np.isfinite(image)
        valid = valid if image.ndim == 2 else np.all(valid, axis=0)
        mask_enabled = any(step.get("type") == "mask" for step in self.image_enhancement)
        if mask_enabled and "nodata" in self.image_mask_types:
            for value in self.image_mask_nodata_values:
                valid &= ~(image == value if image.ndim == 2 else np.all(image == value, axis=0))
        if mask_enabled and self.image_mask_path and "custom" in self.image_mask_types:
            valid &= mask_for_grid(
                self.image_mask_path, image.shape[-2:], transform, self.crs,
                mode=self.image_mask_mode,
            )

        return valid


    def save_full_results(self, folder_path: str, save_files: list,min_cmap_value:float | None=None,max_cmap_value:float | None=None) -> None:
        """
        Save tracking outputs (vectors, rasters, masks, statistics) into ``folder_path``.

        Notes / conventions:
        - "valid" points are those marked True in ``tracking_results['valid']``.
        - "LoD-filtered" rasters keep all points above LoD (``is_below_LoD == False``), regardless of outlier flags.
        - "all" rasters include every tracked point without filtering.
        - "outlier-filtered" rasters exclude only outliers; LoD-below points remain unless excluded by ``valid``.
        - Outlier masks write value 1 where the specific outlier reason is true (0/NaN elsewhere).
        - Vector outputs use FlatGeobuf; rasters use GTiff (masks/metrics) or JPEG (raw images).
        - Statistics text is written when ``"statistical_results_txt"`` is requested.

        Parameters
        ----------
        folder_path : str
            Target folder for all outputs.
        save_files : list
            Tokens controlling what to save. Supported tokens include:

            Movement results (by processing level):
            - "L0_movement-bearing_raw_tif"    - All tracked points, no filters
            - "L0_movement-rate_raw_tif"       - All tracked points, no filters
            - "L1_movement-bearing_above-LoD_tif" - Points above LoD (includes outliers)
            - "L1_movement-rate_above-LoD_tif"    - Points above LoD (includes outliers)
            - "L2_movement-bearing_above-LoD_filtered_tif" - Fully validated (above LoD AND no outliers)
            - "L2_movement-rate_above-LoD_filtered_tif"    - Fully validated (above LoD AND no outliers)

            Result outputs:
            - "tracking_results_fgb"        - Full tracking results per point (.fgb)
            - "tracking_results_figure_jpg" - Tracking visualization plot (.jpg)
            - "statistical_results_txt"     - Summary statistics (.txt)

            Masks (show which points passed/failed each filter):
            - "mask_invalid_tif"     - Invalid points (failed cross-correlation)
            - "mask_LoD_tif"         - Points below Level of Detection
            - "mask_outlier_md_tif"  - Outliers by mean difference filter
            - "mask_outlier_msd_tif" - Outliers by mean standard deviation filter
            - "mask_outlier_bd_tif"  - Outliers by bearing difference filter
            - "mask_outlier_bsd_tif" - Outliers by bearing standard deviation filter

            Diagnostics:
            - "parameters_txt"             - All configuration parameters (.txt)
            - "first_image_matrix_jpg"     - Raw first image matrix (.jpg)
            - "second_image_matrix_jpg"    - Raw second image matrix (.jpg)
            - "LoD_points_fgb"             - Level of Detection points (.fgb)
            - "alignment_points_fgb"       - Alignment control points (.fgb)

        Returns
        -------
        None
        """
        os.makedirs(folder_path, exist_ok=True)

        save_datetime_user_string1 = self.image1_observation_date_user_string if self.image1_observation_date_user_string is not None else self.image1_observation_date.isoformat().replace(" ","_")
        save_datetime_user_string2 = self.image2_observation_date_user_string if self.image2_observation_date_user_string is not None else self.image2_observation_date.isoformat().replace(" ","_")

        save_datetime_part_user_string = (save_datetime_user_string1 + "_" + save_datetime_user_string2).replace(" ", "_").replace(":","-")

        # --- Save full tracking results if requested ---
        if "tracking_results_fgb" in save_files:
            self.tracking_results.to_file(
                f"{folder_path}/tracking_results_{save_datetime_part_user_string}.fgb",
                driver="FlatGeobuf"
            )



        # --- Prepare common subsets and guards ---
        tr_all = self.tracking_results
        tracking_geometry_id_col = (
            self.tracking_geometry_id_column
            if self.tracking_geometry_id_column in tr_all.columns else None
        )
        tr_valid = tr_all.loc[tr_all["valid"]].copy()

        has_lod_col = "is_below_LoD" in tr_all.columns
        tr_above_lod = tr_all.loc[~tr_all["is_below_LoD"]].copy() if has_lod_col else tr_all.copy()

        # Outlier columns may or may not be present; guard accordingly
        has_md = "is_movement_rate_difference_outlier" in tr_all.columns
        has_msd = "is_movement_rate_standard_deviation_outlier" in tr_all.columns
        has_bd = "is_bearing_difference_outlier" in tr_all.columns
        has_bsd = "is_bearing_standard_deviation_outlier" in tr_all.columns

        if any([has_md, has_msd, has_bd, has_bsd]):
            is_outlier = (
                    (tr_all["is_bearing_difference_outlier"] if has_bd else False)
                    | (tr_all["is_bearing_standard_deviation_outlier"] if has_bsd else False)
                    | (tr_all["is_movement_rate_difference_outlier"] if has_md else False)
                    | (tr_all["is_movement_rate_standard_deviation_outlier"] if has_msd else False)
            )
        else:
            # No outlier annotation present
            is_outlier = pd.Series(False, index=tr_all.index)

        tr_without_outliers = tr_all.loc[~is_outlier].copy()

        # --- Helper to make grids safely (avoids errors if empty) ---
        def _make_raster(df, measurements):
            if df.empty:
                # return no grid
                return None

            bounds = df.geometry.total_bounds
            height = np.abs(bounds[3] - bounds[1])
            width = np.abs(bounds[2] - bounds[0])

            # Calculate resolution and therefore full raster dimensions from distance of tracked points for raster cells
            # as large as possible without burning several points to the same raster pixel
            res = float(self.tracking_parameters.distance_of_tracked_points_px) * self._effective_pixel_size()
            height = int(np.ceil(height / res)) + 1  # + 1 needed for proper centering of points w.r.t. raster grid
            width = int(np.ceil(width / res)) + 1  # + 1 needed for proper centering of points w.r.t. raster grid


            transform = rasterio.transform.from_origin(bounds[0] - res / 2, bounds[3] + res / 2, res, res)
            crs = df.crs

            data = {}
            for measurement in measurements:
                shapes = ((geometry, value) for geometry, value in zip(df.geometry, df[measurement]))
                data[measurement] = rasterio.features.rasterize(
                    shapes=shapes,
                    out_shape=(height, width),
                    transform=transform,
                    fill=np.nan,
                    dtype="float32"
                )
            return {
                "raster": data,
                "transform": transform,
                "crs": crs
            }

        def _save_raster_as_file(path, raster, transform, crs, driver="GTiff"):
            if driver == "JPEG":
                dtype = "uint8"
            else:
                dtype = "float32"
            if raster.ndim == 2:
                raster_to_write = raster[np.newaxis, ...]
                count = 1
            elif raster.ndim == 3:
                raster_to_write = raster
                count = raster.shape[0]
            else:
                raise ValueError("Expecting raster to be 2D or 3D, but supplied raster with shape" + str(raster.shape))
            with rasterio.open(
                    path,
                    "w",
                    driver=driver,
                    height=raster_to_write.shape[-2],
                    width=raster_to_write.shape[-1],
                    transform=transform,
                    crs=crs,
                    count=count,
                    nodata=np.nan,
                    dtype=dtype
            ) as dst:
                dst.write(raster_to_write)

        # --- Save input images if requested ---

        if "first_image_matrix_jpg" in save_files:
            image1_matrix_uint = (self.image1_matrix * self.image1_matrix_original.max()/self.image1_matrix.max())

            _save_raster_as_file(
                path=f"{folder_path}/image_{save_datetime_user_string1}.jpeg",
                raster=image1_matrix_uint.astype(np.uint8),
                transform=self.image1_transform,
                crs=self.crs,
                driver="JPEG"
            )

        if "second_image_matrix_jpg" in save_files:
            image2_matrix_uint = (self.image2_matrix * self.image2_matrix_original.max()/self.image2_matrix.max())
            _save_raster_as_file(
                path=f"{folder_path}/image_{save_datetime_user_string2}.jpeg",
                raster=image2_matrix_uint.astype(np.uint8),
                transform=self.image1_transform,
                crs=self.crs,
                driver="JPEG"
            )
        if "first_image_depth_matrix" in save_files:
            _save_raster_as_file(
                path=f"{folder_path}/image_{save_datetime_user_string1}_depth.tif",
                raster=self.depth_image1.astype(np.uint8),
                transform=self.image1_transform,
                crs=self.crs,
                driver="GTiff"
            )

        if "second_image_depth_matrix" in save_files:
            _save_raster_as_file(
                path=f"{folder_path}/image_{save_datetime_user_string2}_depth.tif",
                raster=self.depth_image2.astype(np.uint8),
                transform=self.image1_transform,
                crs=self.crs,
                driver="GTiff"
            )

        # Grids for various subsets

        meas = ["movement_bearing_pixels", self.displacement_column_name]

        raster_valid = _make_raster(tr_valid, meas)
        raster_outlier_filtered = _make_raster(tr_without_outliers, meas)
        raster_lod_filtered = _make_raster(tr_above_lod, meas)  # above LoD, keep outliers
        raster_all = _make_raster(tr_all, meas)  # absolutely all points

        # --- Save requested rasters ---

        # L2: Fully validated rasters (above LoD AND no outliers)
        if raster_valid is not None:
            if "L2_movement-bearing_above-LoD_filtered_tif" in save_files:
                _save_raster_as_file(
                    path=f"{folder_path}/L2_movement-bearing_above-LoD_filtered_{save_datetime_part_user_string}.tif",
                    raster=raster_valid["raster"]["movement_bearing_pixels"],
                    transform=raster_valid["transform"],
                    crs=raster_valid["crs"]
                )

            if "L2_movement-rate_above-LoD_filtered_tif" in save_files:
                _save_raster_as_file(
                    path=f"{folder_path}/L2_movement-rate_above-LoD_filtered_{save_datetime_part_user_string}.tif",
                    raster=raster_valid["raster"][self.displacement_column_name],
                    transform=raster_valid["transform"],
                    crs=raster_valid["crs"]
                )

        # L1: LoD-filtered rasters (keep all points above LoD, including outliers)
        if raster_lod_filtered is not None:
            if "L1_movement-bearing_above-LoD_tif" in save_files:
                _save_raster_as_file(
                    path=f"{folder_path}/L1_movement-bearing_above-LoD_{save_datetime_part_user_string}.tif",
                    raster=raster_lod_filtered["raster"]["movement_bearing_pixels"],
                    transform=raster_lod_filtered["transform"],
                    crs=raster_lod_filtered["crs"]
                )
            if "L1_movement-rate_above-LoD_tif" in save_files:
                _save_raster_as_file(
                    path=f"{folder_path}/L1_movement-rate_above-LoD_{save_datetime_part_user_string}.tif",
                    raster=raster_lod_filtered["raster"][self.displacement_column_name],
                    transform=raster_lod_filtered["transform"],
                    crs=raster_lod_filtered["crs"]
                )

        # L0: Raw rasters (all tracked points, no filters)
        if raster_all is not None:
            if "L0_movement-bearing_raw_tif" in save_files:
                _save_raster_as_file(
                    path=f"{folder_path}/L0_movement-bearing_raw_{save_datetime_part_user_string}.tif",
                    raster=raster_all["raster"]["movement_bearing_pixels"],
                    transform=raster_all["transform"],
                    crs=raster_all["crs"]
                )

            if "L0_movement-rate_raw_tif" in save_files:
                _save_raster_as_file(
                    path=f"{folder_path}/L0_movement-rate_raw_{save_datetime_part_user_string}.tif",
                    raster=raster_all["raster"][self.displacement_column_name],
                    transform=raster_all["transform"],
                    crs=raster_all["crs"]
                )

        # --- Masks ---

        # invalid mask: marks all non-valid points
        if "mask_invalid_tif" in save_files:
            invalid_mask = tr_all.loc[~tr_all["valid"]].copy()
            invalid_mask["invalid_int"] = 1  # write 1 where invalid (more intuitive and consistent for masks)
            invalid_raster = _make_raster(invalid_mask, ["invalid_int"])
            if invalid_raster is not None:
                _save_raster_as_file(
                    path=f"{folder_path}/mask_invalid_{save_datetime_part_user_string}.tif",
                    raster=invalid_raster["raster"]["invalid_int"],
                    transform=invalid_raster["transform"],
                    crs=invalid_raster["crs"]
                )

        # reason-specific outlier masks
        def _write_reason_mask(flag_col: str, token: str, filename_root: str):
            if token in save_files and flag_col in tr_all.columns:
                mask_df = tr_all.loc[tr_all[flag_col]].copy()
                if not mask_df.empty:
                    mask_df["mask_int"] = 1
                    mask_grid = _make_raster(mask_df, ["mask_int"])
                    if mask_grid is not None:
                        _save_raster_as_file(
                            path=f"{folder_path}/{filename_root}_{save_datetime_part_user_string}.tif",
                            raster=mask_grid["raster"]["mask_int"],
                            transform=mask_grid["transform"],
                            crs=mask_grid["crs"]
                        )

        _write_reason_mask("is_movement_rate_difference_outlier", "mask_outlier_md_tif", "mask_outlier_md")
        _write_reason_mask("is_movement_rate_standard_deviation_outlier", "mask_outlier_msd_tif", "mask_outlier_msd")
        _write_reason_mask("is_bearing_difference_outlier", "mask_outlier_bd_tif", "mask_outlier_bd")
        _write_reason_mask("is_bearing_standard_deviation_outlier", "mask_outlier_bsd_tif", "mask_outlier_bsd")
        _write_reason_mask("is_depth_fraction_invalid", "mask_outlier_depth_fraction_tif", "mask_outlier_depth_fraction")
        _write_reason_mask("is_below_correlation_threshold", "mask_below_correlation_threshold_tif", "mask_below_correlation_threshold")

        # LoD points
        if "LoD_points_fgb" in save_files and self.level_of_detection_points is not None:
            self.level_of_detection_points.to_file(
                f"{folder_path}/LoD_points_{save_datetime_part_user_string}.fgb",
                driver="FlatGeobuf"
            )

        if "alignment_points_fgb" in save_files and self.tracked_control_points is not None:
            self.tracked_control_points.to_file(
                f"{folder_path}/alignment_points_{save_datetime_part_user_string}.fgb",
                driver="FlatGeobuf"
            )

        # --- Statistics text file (robust to missing columns) ---
        if "statistical_results_txt" in save_files:
            total_number_of_points = len(tr_all)
            number_of_points_below_lod = int(tr_all["is_below_LoD"].sum()) if has_lod_col else 0
            number_of_outliers = int(is_outlier.sum())
            valid_lod_points = 0
            total_lod_points = 0
            if hasattr(self, "level_of_detection_points") & (self.level_of_detection_points is not None):
                valid_lod_points = int(self.level_of_detection_points["valid"].sum())
                total_lod_points = len(self.level_of_detection_points)

            def _nan_stat(series, fn):
                try:
                    return fn(series)
                except Exception:
                    return np.nan

            # Determine unit label for statistics
            unit_label = "per " + self.output_units_mode[4:] if self.output_units_mode[0:4] == "per_" else "total"
            
            with (open(
                    f"{folder_path}/statistical_results_{save_datetime_part_user_string}.txt",
                    "w",
            ) as statistics_file):
                lod_str = (
                    f"{self.level_of_detection:.2f}"
                    if getattr(self, "level_of_detection", None) is not None
                    else "NA"
                )
                statistics_file.write(f"Level of Detection (q{self.filter_parameters.level_of_detection_quantile}): {lod_str}\n")

                quality = getattr(self, "tracking_quality", [])
                if isinstance(quality, dict):
                    quality = [quality]
                statistics_file.write(
                    "Minimum valid tracking point ratio: "
                    f"{self.tracking_parameters.minimum_valid_tracking_point_ratio:.2%}\n"
                )
                for item in quality:
                    statistics_file.write(
                        f"Tracking area {item.get('moving_id', 'all')}: "
                        f"{item.get('accepted_point_count', 0)} of "
                        f"{item.get('original_point_count', 0)} points accepted "
                        f"({item.get('accepted_ratio', 0.0):.2%})\n"
                    )

                statistics_file.write(
                    "Total number of points: " + str(total_number_of_points) + "\n"
                    + "thereof\n"
                    + "\tbelow LoD: " + str(number_of_points_below_lod)
                    + " (" + str(np.round(
                        (number_of_points_below_lod / total_number_of_points * 100) if total_number_of_points else 0,
                        2)) + "%)\n"
                    + "\toutliers: " + str(number_of_outliers)
                    + " (" + str(
                        np.round((number_of_outliers / total_number_of_points * 100) if total_number_of_points else 0,
                                 2)) + "%)\n"
                )
                # Breakdowns if available
                if has_bd:
                    statistics_file.write(
                        "\t\t" + str(
                            int(tr_all["is_bearing_difference_outlier"].sum())) + " bearing difference outliers\n"
                    )
                if has_bsd:
                    statistics_file.write(
                        "\t\t" + str(int(tr_all[
                                             "is_bearing_standard_deviation_outlier"].sum())) + " bearing standard deviation outliers\n"
                    )
                if has_md:
                    statistics_file.write(
                        "\t\t" + str(int(tr_all[
                                             "is_movement_rate_difference_outlier"].sum())) + " movement rate difference outliers\n"
                    )
                if has_msd:
                    statistics_file.write(
                        "\t\t" + str(int(tr_all[
                                             "is_movement_rate_standard_deviation_outlier"].sum())) + " movement rate standard deviation outliers\n"
                    )
                if (getattr(self.filter_parameters, "maximal_fraction_depth_change_of_3d_displacement", None) is not None) & (self.displacement_column_name == "3d_displacement_distance_per_year"):
                    statistics_file.write(
                        "\t" + str(int(tr_all["is_depth_fraction_invalid"].sum())) + " invalid due to high fraction of depth change\n"
                    )

                statistics_file.write(
                    "Valid points: " + str(len(tr_valid)) + " ("
                    + str(np.round((len(tr_valid) / total_number_of_points * 100) if total_number_of_points else 0,
                                   2)) + "%)\n"
                )

                # Helper to format stats
                def _fmt(x):
                    return "NA" if x is None or np.isnan(x) else f"{x:.2f}"

                # Per-polygon breakdown if available
                if tracking_geometry_id_col is not None:
                    statistics_file.write(
                        f"\nPer tracking geometry statistics (by '{tracking_geometry_id_col}'):\n"
                    )

                    def _pct(num, denom):
                        return f"{(num / denom * 100):.2f}%" if denom else "0.00%"

                    for id_val, df_id_all in tr_all.groupby(tracking_geometry_id_col):
                        df_id_no_out = df_id_all
                        if tracking_geometry_id_col in tr_without_outliers.columns:
                            df_id_no_out = tr_without_outliers[tr_without_outliers[tracking_geometry_id_col] == id_val]
                        df_id_valid = df_id_all
                        if tracking_geometry_id_col in tr_valid.columns:
                            df_id_valid = tr_valid[tr_valid[tracking_geometry_id_col] == id_val]
                        df_id_above_lod = df_id_all
                        if tracking_geometry_id_col in tr_above_lod.columns:
                            df_id_above_lod = tr_above_lod[tr_above_lod[tracking_geometry_id_col] == id_val]

                        n_total = len(df_id_all)
                        n_valid = len(df_id_valid)
                        n_below_lod = int(df_id_all["is_below_LoD"].sum()) if has_lod_col and "is_below_LoD" in df_id_all.columns else 0
                        n_outliers = int(is_outlier.loc[df_id_all.index].sum()) if not is_outlier.empty else 0

                        statistics_file.write(
                            f"  polygon={id_val} | total: {n_total} | valid: {n_valid} ({_pct(n_valid, n_total)})"
                            + (f" | below LoD: {n_below_lod} ({_pct(n_below_lod, n_total)})" if has_lod_col else "")
                            + f" | outliers: {n_outliers} ({_pct(n_outliers, n_total)})\n"
                        )

                        def _stat_block(df_ref, title):
                            statistics_file.write(
                                f"    {title}:\n"
                                + f"      Mean: {_fmt(np.nanmean(df_ref[self.displacement_column_name]))}\n"
                                + f"      Median: {_fmt(np.nanmedian(df_ref[self.displacement_column_name]))}\n"
                                + f"      Standard deviation: {_fmt(np.nanstd(df_ref[self.displacement_column_name]))}\n"
                                + f"      Q90: {_fmt(np.nanquantile(df_ref[self.displacement_column_name], 0.9))}\n"
                                + f"      Q99: {_fmt(np.nanquantile(df_ref[self.displacement_column_name], 0.99))}\n"
                            )

                        # Movement including points below LoD (outliers removed when available)
                        df_poly_including = df_id_no_out if not df_id_no_out.empty else df_id_all
                        _stat_block(df_poly_including, f"Movement ({unit_label}) including points below LoD")

                        # Movement excluding points below LoD
                        df_poly_excluding = df_id_valid if not df_id_valid.empty else df_id_above_lod
                        _stat_block(df_poly_excluding, f"Movement ({unit_label}) excluding points below LoD")

                        # Movement of LoD points for this polygon (if available)
                        df_poly_lod = None
                        if hasattr(self, "level_of_detection_points") and self.level_of_detection_points is not None:
                            if tracking_geometry_id_col in self.level_of_detection_points.columns:
                                df_poly_lod = self.level_of_detection_points[
                                    self.level_of_detection_points[tracking_geometry_id_col] == id_val
                                ]
                        if df_poly_lod is not None and len(df_poly_lod) > 0:
                            df_used_lod_points_poly = df_poly_lod[df_poly_lod["valid"]] if "valid" in df_poly_lod.columns else df_poly_lod
                            statistics_file.write(
                                f"    Movement ({unit_label}) of (valid) LoD points:\n"
                                + f"      Mean: {_fmt(np.nanmean(df_used_lod_points_poly[self.displacement_column_name]))}\n"
                                + f"      Median: {_fmt(np.nanmedian(df_used_lod_points_poly[self.displacement_column_name]))}\n"
                                + f"      Standard deviation: {_fmt(np.nanstd(df_used_lod_points_poly[self.displacement_column_name]))}\n"
                                + f"      Q90: {_fmt(np.nanquantile(df_used_lod_points_poly[self.displacement_column_name], 0.9))}\n"
                                + f"      Q99: {_fmt(np.nanquantile(df_used_lod_points_poly[self.displacement_column_name], 0.99))}\n"
                                + f"      Used points: {len(df_used_lod_points_poly)} points\n"
                            )

                        # Total movement between images
                        distance_series_id = None
                        if not df_id_valid.empty and "movement_distance" in df_id_valid.columns:
                            distance_series_id = df_id_valid["movement_distance"]
                        elif "movement_distance" in df_id_all.columns:
                            distance_series_id = df_id_all["movement_distance"]

                        statistics_file.write(
                            "    Total movement between images:\n"
                            + f"      Mean: {_fmt(_nan_stat(distance_series_id, np.nanmean))}\n"
                            + f"      Median: {_fmt(_nan_stat(distance_series_id, np.nanmedian))}\n"
                            + f"      Standard deviation: {_fmt(_nan_stat(distance_series_id, np.nanstd))}\n"
                            + f"      Q90: {_fmt(_nan_stat(distance_series_id, lambda s: np.nanquantile(s, 0.9)))}\n"
                            + f"      Q99: {_fmt(_nan_stat(distance_series_id, lambda s: np.nanquantile(s, 0.99)))}\n"
                        )

                        statistics_file.write("\n")

                statistics_file.write("Overall statistics (all polygons combined):\n")

                ref_df1 = tr_without_outliers if not tr_without_outliers.empty else tr_all
                statistics_file.write(
                    f"  Movement ({unit_label}) including points below LoD:\n"
                    + f"    Mean: {_fmt(np.nanmean(ref_df1[self.displacement_column_name]))}\n"
                    + f"    Median: {_fmt(np.nanmedian(ref_df1[self.displacement_column_name]))}\n"
                    + f"    Standard deviation: {_fmt(np.nanstd(ref_df1[self.displacement_column_name]))}\n"
                    + f"    Q90: {_fmt(np.nanquantile(ref_df1[self.displacement_column_name], 0.9))}\n"
                    + f"    Q99: {_fmt(np.nanquantile(ref_df1[self.displacement_column_name], 0.99))}\n"
                )

                ref_df2 = tr_valid if not tr_valid.empty else tr_above_lod
                statistics_file.write(
                    f"  Movement ({unit_label}) excluding points below LoD:\n"
                    + f"    Mean: {_fmt(np.nanmean(ref_df2[self.displacement_column_name]))}\n"
                    + f"    Median: {_fmt(np.nanmedian(ref_df2[self.displacement_column_name]))}\n"
                    + f"    Standard deviation: {_fmt(np.nanstd(ref_df2[self.displacement_column_name]))}\n"
                    + f"    Q90: {_fmt(np.nanquantile(ref_df2[self.displacement_column_name], 0.9))}\n"
                    + f"    Q99: {_fmt(np.nanquantile(ref_df2[self.displacement_column_name], 0.99))}\n"
                )

                if hasattr(self, "level_of_detection_points") & (self.level_of_detection_points is not None
                ) and len(self.level_of_detection_points) > 0:
                    df_used_lod_points = self.level_of_detection_points[
                        self.level_of_detection_points["valid"]] if "valid" in self.level_of_detection_points.columns else self.level_of_detection_points
                    statistics_file.write(
                        f"    Movement ({unit_label}) of (valid) LoD points:\n"
                        + f"      Mean: {_fmt(np.nanmean(df_used_lod_points[self.displacement_column_name]))}\n"
                        + f"      Median: {_fmt(np.nanmedian(df_used_lod_points[self.displacement_column_name]))}\n"
                        + f"      Standard deviation: {_fmt(np.nanstd(df_used_lod_points[self.displacement_column_name]))}\n"
                        + f"      Q90: {_fmt(np.nanquantile(df_used_lod_points[self.displacement_column_name], 0.9))}\n"
                        + f"      Q99: {_fmt(np.nanquantile(df_used_lod_points[self.displacement_column_name], 0.99))}\n"
                        + f"      Used points: {len(df_used_lod_points)} points\n"
                    )

                distance_series = ref_df2.get("movement_distance")
                statistics_file.write(
                    "  Total movement between images:\n"
                    + f"    Mean: {_fmt(_nan_stat(distance_series, np.nanmean))}\n"
                    + f"    Median: {_fmt(_nan_stat(distance_series, np.nanmedian))}\n"
                    + f"    Standard deviation: {_fmt(_nan_stat(distance_series, np.nanstd))}\n"
                    + f"    Q90: {_fmt(_nan_stat(distance_series, lambda s: np.nanquantile(s, 0.9)))}\n"
                    + f"    Q99: {_fmt(_nan_stat(distance_series, lambda s: np.nanquantile(s, 0.99)))}\n"
                )

        # --- Parameter logs ---
        # --- Save parameters if requested ---
        if "parameters_txt" in save_files:
            with open(
                    f"{folder_path}/parameters_{save_datetime_part_user_string}.txt",
                    "w",
            ) as text_file:
                text_file.write(self.alignment_parameters.__str__())

            if self.tracking_parameters is not None:
                with open(
                        f"{folder_path}/parameters_{save_datetime_part_user_string}.txt",
                        "a",
                ) as text_file:
                    text_file.write(self.tracking_parameters.__str__())

            if self.filter_parameters is not None:
                with open(
                        f"{folder_path}/parameters_{save_datetime_part_user_string}.txt",
                        "a",
                ) as text_file:
                    text_file.write(self.filter_parameters.__str__())

        # --- Plots and LoD annotation  ---
        if min_cmap_value is None:
            min_cmap_value = self.level_of_detection
        if "tracking_results_figure_jpg" in save_files:
            if self.level_of_detection is not None:
                if "mask_LoD_tif" in save_files and has_lod_col:
                    lod_mask = tr_all.loc[tr_all["is_below_LoD"]].copy()
                    lod_mask["is_below_LoD_int"] = 1  # write 1 where below LoD
                    lod_raster = _make_raster(lod_mask, ["is_below_LoD_int"])
                    if lod_raster is not None:
                        _save_raster_as_file(
                            path=f"{folder_path}/mask_below_LoD_{save_datetime_part_user_string}.tif",
                            raster=lod_raster["raster"]["is_below_LoD_int"],
                            transform=lod_raster["transform"],
                            crs=lod_raster["crs"]
                        )

            plot_movement_of_points_with_valid_mask(
                self.image1_matrix_original,
                self.image1_transform,
                self.tracking_results,
                save_path=f"{folder_path}/tracking_results_{save_datetime_part_user_string}.jpg",
                unit_name_distance=self.coordinate_system_unit_name,
                unit_name_time=self.output_units_mode[4:],
                vmin=min_cmap_value,vmax=max_cmap_value,
                user_date_string = self.image1_observation_date_user_string + " to " + self.image2_observation_date_user_string
            )
        else:
            plot_movement_of_points(
                self.image1_matrix_original,
                self.image1_transform,
                self.tracking_results,
                save_path=f"{folder_path}/tracking_results_{save_datetime_part_user_string}.jpg",
                unit_name_distance=self.coordinate_system_unit_name,
                unit_name_time=self.output_units_mode,
                vmin=min_cmap_value,vmax=max_cmap_value,
                user_date_string = self.image1_observation_date_user_string + " to " + self.image2_observation_date_user_string
            )

    def load_results(self, file_path, reference_area):
        """
        Load previously saved tracking results from a file.

        Parameters
        ----------
        file_path : str
            Path to the file containing saved tracking results.
        reference_area : gpd.GeoDataFrame
            Reference area for alignment (required for proper coordinate handling).

        Returns
        -------
        None
        """
        saved_tracking_results = gpd.read_file(file_path)
        saved_tracking_results = saved_tracking_results.loc[
            :, ["row", "column", "movement_row_direction", "movement_column_direction",
                "movement_distance_pixels", "movement_bearing_pixels", "movement_distance",
                self.displacement_column_name, "geometry"]]
        saved_tracking_results["valid"] = True
        self.align_images(reference_area)
        self.tracking_results = saved_tracking_results
