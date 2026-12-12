import multiprocessing
from functools import partial
from multiprocessing import shared_memory

import geopandas as gpd
import numpy as np
import pandas as pd
import tqdm
from skimage.feature import match_template, peak_local_max
from skimage.transform import downscale_local_mean
import struct


from ..CreateGeometries.HandleGeometries import get_raster_indices_from_points
from ..CreateGeometries.HandleGeometries import get_submatrix_symmetric, get_submatrix_rect_from_extents
from .TrackingResults import TrackingResults
from ..Parameters.AlignmentParameters import AlignmentParameters
from ..Parameters.TrackingParameters import TrackingParameters
from .ImageInterpolator import ImageInterpolator
from ..ConsoleOutput import get_console


MINIMUM_VALID_TEMPLATE_FRACTION = 1.0


class TrackingPointRatioError(ValueError):
    """Raised when too few points pass the tracking correlation threshold."""

    def __init__(self, original_count, accepted_count, minimum_ratio):
        self.original_count = original_count
        self.accepted_count = accepted_count
        self.minimum_ratio = minimum_ratio
        self.accepted_ratio = accepted_count / original_count if original_count else 0.0
        super().__init__(
            f"only {accepted_count} of {original_count} tracking points passed the "
            f"cross-correlation threshold ({self.accepted_ratio:.1%}); the required "
            f"minimum is {minimum_ratio:.1%}"
        )


def _points_with_valid_tracking_windows(rows, cols, masks, cell_size):
    """Keep points whose template windows contain enough valid pixels."""
    half_cell = int(np.ceil(float(cell_size) / 2.0))
    row_radius = half_cell
    col_radius = half_cell
    valid = np.zeros(len(rows), dtype=bool)

    for index, (row, col) in enumerate(zip(rows, cols)):
        row_start = row - row_radius
        row_stop = row + row_radius + 1
        col_start = col - col_radius
        col_stop = col + col_radius + 1
        if row_start < 0 or col_start < 0:
            continue
        if any(row_stop > mask.shape[0] or col_stop > mask.shape[1] for mask in masks):
            continue
        valid[index] = all(
            mask[row_start:row_stop, col_start:col_stop].mean()
            >= MINIMUM_VALID_TEMPLATE_FRACTION
            for mask in masks
        )
    return valid
#
# def track_cell_cc(tracked_cell_matrix: np.ndarray,
#                   search_cell_matrix: np.ndarray,
#                   tracking_parameters: TrackingParameters = None,
#                   search_center=None):
#     # skimage expects float arrays
#     tracked = tracked_cell_matrix.astype(np.float32)
#     search = search_cell_matrix.astype(np.float32)
#
#     # Guard against invalid/empty windows and dimensionality mismatches
#     if tracked.size == 0 or search.size == 0:
#         return None
#     if tracked.ndim != search.ndim:
#         return None
#     if tracked.ndim not in (2, 3):
#         return None
#     if tracked.ndim == 3 and tracked.shape[0] != search.shape[0]:
#         return None
#
#     # --- Normalized cross-correlation ---
#     try:
#         if search.ndim == 2:
#             corr_map = match_template(
#                 search,
#                 tracked,
#                 pad_input=False
#             )
#         else:
#             corrs = []
#             for c in range(search.shape[0]):
#                 corr = match_template(
#                     search[c],
#                     tracked[c],
#                     pad_input=False
#                 )
#                 corrs.append(corr)
#
#             corr_map = np.mean(corrs, axis=0)
#     except ValueError:
#         return None
#
#     # match_template can return empty/degenerate maps near borders; reject safely
#     if getattr(corr_map, "size", 0) == 0 or np.ndim(corr_map) != 2:
#         return None
#     if corr_map.shape[0] == 0 or corr_map.shape[1] == 0:
#         return None
#
#     if tracking_parameters is not None:
#         min_distance_initial_estimates = getattr(tracking_parameters, "min_distance_initial_estimates", 1)
#         nb_initial_estimates = getattr(tracking_parameters, "nb_initial_estimate_peaks", 1)
#         initial_estimate_mode = getattr(tracking_parameters, "initial_estimate_mode", "count")
#         correlation_threshold = getattr(tracking_parameters, "correlation_threshold_initial_estimates", None)
#
#         if initial_estimate_mode == "count":
#             peaks = peak_local_max(corr_map, num_peaks=nb_initial_estimates,
#                                    min_distance=min_distance_initial_estimates)
#         elif initial_estimate_mode == "threshold":
#             peaks = peak_local_max(corr_map,
#                                    threshold_abs=correlation_threshold,
#                                    min_distance=min_distance_initial_estimates)
#         else:
#             raise ValueError("Unknown initial estimates mode " + str(initial_estimate_mode))
#     else:  # Default fallback when tracking parameters are not given (this happens normally in alignment mode)
#         peaks = peak_local_max(corr_map, num_peaks=1,
#                                min_distance=1)
#
#     if peaks is None or len(peaks) == 0:
#         return None
#
#     peaks = np.asarray(peaks)
#     # Guard against rare malformed outputs under multiprocessing/error states
#     if peaks.size == 0:
#         return None
#     if peaks.ndim == 1:
#         if peaks.size != 2:
#             return None
#         peaks = np.expand_dims(peaks, axis=0)
#     if peaks.ndim != 2 or peaks.shape[1] != 2:
#         return None
#
#     # --- Convert top-left index to center coordinates ---
#     template_center_row = tracked.shape[-2] // 2
#     template_center_col = tracked.shape[-1] // 2
#
#     peaks_centered = peaks + np.array([template_center_row, template_center_col])
#
#     # --- Define search center ---
#     if search_center is None:
#         central_row = search_cell_matrix.shape[-2] / 2
#         central_col = search_cell_matrix.shape[-1] / 2
#     else:
#         central_row, central_col = map(float, search_center)
#
#     # --- Movement ---
#     movement = np.floor(
#         peaks_centered -
#         np.array([central_row, central_col])
#     )
#
#     if movement.ndim == 1:
#         movement = np.expand_dims(movement, axis=0)
#     if movement.ndim != 2 or movement.shape[1] != 2:
#         return None
#
#     return movement
#
def _downsample(arr: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return arr
    h, w = arr.shape[-2:]
    arr = arr[..., :(h // factor) * factor, :(w // factor) * factor]
    factors = (1,) * (arr.ndim - 2) + (factor, factor)   # leave channel axis untouched
    return downscale_local_mean(arr, factors).astype(np.float32)

def _track_single_scale(tracked, search, tracking_parameters, search_center, factor: int | float = 1.):
    """Your original body, operating on already-float32 (and possibly downsampled) arrays.
    Returns movement in the *current* resolution, or None."""
    if tracked.size == 0 or search.size == 0:
        return None
    if tracked.ndim != search.ndim or tracked.ndim not in (2, 3):
        return None
    if tracked.ndim == 3 and tracked.shape[0] != search.shape[0]:
        return None

    try:
        if search.ndim == 2:
            corr_map = match_template(search, tracked, pad_input=False)
        else:
            corr_map = np.mean([match_template(search[c], tracked[c], pad_input=False)
                                for c in range(search.shape[0])], axis=0)
    except ValueError:
        return None

    if getattr(corr_map, "size", 0) == 0 or np.ndim(corr_map) != 2:
        return None

    if tracking_parameters is not None:
        min_dist = getattr(tracking_parameters, "min_distance_initial_estimates", 1)
        min_dist = max(1, min_dist // factor)
        nb_est = getattr(tracking_parameters, "nb_initial_estimate_peaks", 1)
        mode = getattr(tracking_parameters, "initial_estimate_mode", "count")
        thr = getattr(tracking_parameters, "correlation_threshold_initial_estimates", None)
        if mode == "count":
            peaks = peak_local_max(corr_map, num_peaks=nb_est, min_distance=min_dist)
        elif mode == "threshold":
            peaks = peak_local_max(corr_map, threshold_abs=thr, min_distance=min_dist)
        else:
            raise ValueError("Unknown initial estimates mode " + str(mode))
    else:
        peaks = peak_local_max(corr_map, num_peaks=1, min_distance=1)
    if peaks is None or len(peaks) == 0:
        return None
    peaks = np.asarray(peaks)
    if peaks.ndim == 1:
        if peaks.size != 2:
            return None
        peaks = peaks[None, :]
    if peaks.ndim != 2 or peaks.shape[1] != 2:
        return None

    template_center = np.array([tracked.shape[-2] // 2, tracked.shape[-1] // 2])
    peaks_centered = peaks + template_center

    if search_center is None:
        center = np.array([search.shape[-2] / 2, search.shape[-1] / 2])
    else:
        center = np.array(list(map(float, search_center)))

    return np.floor(peaks_centered - center)

def track_cell_cc(tracked_cell_matrix: np.ndarray,
                  search_cell_matrix: np.ndarray,
                  tracking_parameters: TrackingParameters | None = None,
                  search_center=None,
                  min_template_size: int = 5):
    tracked_full = tracked_cell_matrix.astype(np.float32)
    search_full = search_cell_matrix.astype(np.float32)

    if tracked_full.size == 0 or search_full.size == 0:
        return None
    if tracking_parameters is not None:
        downsampling_factors = tracking_parameters.multi_scale_initialization_downsample_factors
    else:
        downsampling_factors = [1]
    all_movements = []
    for f in downsampling_factors:
        f = int(f)

        # Skip scales where the template becomes too small to correlate meaningfully
        if min(tracked_full.shape[-2:]) // f < min_template_size:
            continue

        tracked = _downsample(tracked_full, f)
        search = _downsample(search_full, f)

        sc = None if search_center is None else (float(search_center[0]) / f,
                                                 float(search_center[1]) / f)

        movement = _track_single_scale(tracked, search, tracking_parameters, sc, factor=f)
        if movement is None:
            continue

        all_movements.append(movement * f)   # back to original resolution
    if not all_movements:
        return None
    return np.vstack(all_movements)


def move_indices_from_transformation_matrix(transformation_matrix: np.ndarray, indices: np.ndarray):
    """
    Given a list of n indices (as an np.array with shape (2,n)), calculates the position of these indices after applying
    the given extended transformation matrix, which is a (2,3)-shaped np.array.
    Parameters
    ----------
    transformation_matrix: np.array
        The affine transformation matrix to be applied to the indices, as a (2,3)-shaped np.array, where the entries at
        [0:1,2] are the shift values and the other entries are the linear transformation matrix.
    indices: np.array
        Indices to apply the transformation matrix to. Expected to have shape (2,n), where n is the number of points.

    Returns
    -------
    movement_indices: np.array
        The indices after applying the transformation matrix, as a (2,n)-shaped np.array.
    """

    indices_h = np.vstack([indices, np.ones(indices.shape[1])])
    moved_indices = (transformation_matrix @ indices_h)[0:2]

    return moved_indices


def perform_lsm_loop(tracked_cell_matrix:np.ndarray, search_cell_spline: ImageInterpolator,
                     indices: np.ndarray,
                     coefficients: list[float | int],
                     transformation_matrix: np.ndarray,
                     central_row,central_column)-> TrackingResults:

    iteration = 0
    # Point to check the stopping condition. If the distance between the previous and current central point is smaller
    # than 0.1 (pixels), the iteration halts. For the first comparison, this point is initialized as NaN which has
    # distance > 0.1 to the central point always
    previous_moved_central_point = np.array([central_row, central_column])

    while iteration < 50:
        moved_indices = move_indices_from_transformation_matrix(transformation_matrix=transformation_matrix,
                                                                indices=indices)
        # value and both first derivatives of the search cell at the moved indices, in one batched evaluation
        moved_cell_matrix, moved_cell_matrix_dx, moved_cell_matrix_dy = search_cell_spline.ev_all(
            moved_indices[0, :], moved_indices[1, :])
        moved_cell_matrix = moved_cell_matrix.reshape(tracked_cell_matrix.shape)
        moved_cell_matrix_dx = moved_cell_matrix_dx.reshape(tracked_cell_matrix.shape)
        moved_cell_matrix_dy = moved_cell_matrix_dy.reshape(tracked_cell_matrix.shape)

        x = indices[0, :].reshape(tracked_cell_matrix.shape[-2:])
        y = indices[1, :].reshape(tracked_cell_matrix.shape[-2:])

        moved_cell_matrix_dx_times_x = moved_cell_matrix_dx * x[..., :, :]
        moved_cell_matrix_dx_times_y = moved_cell_matrix_dx * y[..., :, :]
        moved_cell_matrix_dy_times_x = moved_cell_matrix_dy * x[..., :, :]
        moved_cell_matrix_dy_times_y = moved_cell_matrix_dy * y[..., :, :]

        # Residuals: (H*W*C,)
        residuals = (tracked_cell_matrix - moved_cell_matrix).reshape(-1)

        # Jacobian: (H*W*C, 8)
        J = np.column_stack([
            moved_cell_matrix_dx_times_x.reshape(-1),
            moved_cell_matrix_dx_times_y.reshape(-1),
            moved_cell_matrix_dx.reshape(-1),
            moved_cell_matrix_dy_times_x.reshape(-1),
            moved_cell_matrix_dy_times_y.reshape(-1),
            moved_cell_matrix_dy.reshape(-1),
            np.ones(tracked_cell_matrix.shape).reshape(-1),
            moved_cell_matrix.reshape(-1),
        ])

        # Check for NaN values before fitting
        if np.any(np.isnan(J)) or np.any(np.isnan(residuals)):
            return TrackingResults(movement_rows=np.nan, movement_cols=np.nan, tracking_method="least-squares",
                                   tracking_success=False)

        coefficient_adjustment, *_ = np.linalg.lstsq(J, residuals, rcond=None)

        # adjust coefficients accordingly
        coefficients += coefficient_adjustment
        # calculate transformation matrix form of the coefficients
        transformation_matrix = np.array([[coefficients[0], coefficients[1], coefficients[2]],
                                           [coefficients[3], coefficients[4], coefficients[5]]])

        # Calculate impact of the coefficient adjustment on the resulting movement rate for a stopping condition
        [new_central_row, new_central_column] = (np.matmul(np.array([[coefficients[0], coefficients[1]],
                                                                    [coefficients[3], coefficients[4]]]),
                                                          np.array([central_row, central_column]))
                                                + np.array([coefficients[2], coefficients[5]]))
        # define the position of the newly calculated central point
        new_moved_central_point = np.array([new_central_row, new_central_column])
        # if the adjustment results in less than 0.1 pixel adjustment between the considered points, stop the iteration
        if np.linalg.norm(previous_moved_central_point - np.array([new_central_row, new_central_column])) < 0.1:
            # with open("numbers.bin", "ab") as f:
            #     f.write(struct.pack("d", iteration))
            break

        # continue iteration and redefine the previous moved central point
        previous_moved_central_point = new_moved_central_point
        iteration += 1

    if iteration == 50:
        return TrackingResults(movement_rows=np.nan, movement_cols=np.nan, tracking_method="least-squares",
                               tracking_success=False)

    moved_indices = move_indices_from_transformation_matrix(transformation_matrix=transformation_matrix,
                                                            indices=indices)
    moved_cell_matrix = search_cell_spline.ev(moved_indices[0, :], moved_indices[1, :]).reshape(
        tracked_cell_matrix.shape)

    # flatten the comparison cell matrix
    moved_cell_submatrix_vector = moved_cell_matrix.flatten()

    if moved_cell_submatrix_vector.size == 0:
        return TrackingResults(movement_rows=np.nan, movement_cols=np.nan, tracking_method="least-squares",
                               tracking_success=False)

    moved_cell_submatrix_vector = moved_cell_submatrix_vector - np.mean(moved_cell_submatrix_vector)
    moved_cell_norm = np.linalg.norm(moved_cell_submatrix_vector)
    if moved_cell_norm == 0.:
        return TrackingResults(movement_rows=np.nan, movement_cols=np.nan, tracking_method="least-squares",
                               tracking_success=False)
    moved_cell_submatrix_vector = moved_cell_submatrix_vector / moved_cell_norm
    tracked_cell_vector = tracked_cell_matrix.flatten()
    if tracked_cell_vector.size == 0:
        return TrackingResults(movement_rows=np.nan, movement_cols=np.nan, tracking_method="least-squares",
                               tracking_success=False)
    tracked_cell_vector = tracked_cell_vector - np.mean(tracked_cell_vector)
    tracked_cell_norm = np.linalg.norm(tracked_cell_vector)
    if tracked_cell_norm == 0.:
        return TrackingResults(movement_rows=np.nan, movement_cols=np.nan, tracking_method="least-squares",
                               tracking_success=False)
    tracked_cell_vector = tracked_cell_vector / tracked_cell_norm
    corr = float(np.dot(tracked_cell_vector, moved_cell_submatrix_vector))

    [shift_rows, shift_columns] = [new_central_row - central_row, new_central_column - central_column]

    tracking_results = TrackingResults(movement_rows=shift_rows, movement_cols=shift_columns,
                                       tracking_method="least-squares", tracking_success=True,
                                       cross_correlation_coefficient=corr,
                                       rmse=np.sqrt(np.mean(np.square(residuals))))
    return tracking_results


def track_cell_lsm(tracked_cell_matrix: np.ndarray, search_cell_matrix: np.ndarray,
                   tracking_parameters: TrackingParameters| None = None,
                   initial_shift_values: list | None = None, search_center=None) -> TrackingResults:
    """
    Tracks the movement of a given image section ('tracked_cell_matrix') within a given search cell
    ('search_cell_matrix') using the least-squares approach. Initial shift values can be provided, otherwise the cross-
    correlation approach is used to determine the optimal initial shift value.
    Parameters
    ----------
    tracked_cell_matrix: np.ndarray
        The array representing a section of the first image, which is compared to sections of the search_cell_matrix.
    search_cell_matrix: np.ndarray
        An array, which delimits the area in which possible matching image sections are searched.
    initial_shift_values: np.array=None
        Initial shift values in the format [initial_movement_rows, initial_movement_cols] to be used in the first step
        of the least-squares optimization problem.
    Returns
    -------
    tracking_results: TrackingResults
        An instance of the class TrackingResults containing the results of the tracking, that is the shift of the rows
        and columns at the central pixel respectively, as well as the corresponding extended transformation matrix. If
        the tracking does not provide valid results (e.g. because no valid initial values were found or the optimization
        problem did not converge after 50 iterations), the shift values and the transformation matrix are set to np.nan
        and None, respectively.
    """
    # Assure the same number of channels for multi-channel image processing
    if tracked_cell_matrix.ndim == 3:
        if tracked_cell_matrix.shape[0] != search_cell_matrix.shape[0]:
            raise ValueError("The tracked cell matrix and the search cell matrix contain different number of channels "
                             "(Shape mismatch of the two matrices in axis 0).")

    # assign indices in respect to indexing in the search cell matrix
    if search_center is None:
        central_row = np.round(search_cell_matrix.shape[-2] / 2)
        central_column = np.round(search_cell_matrix.shape[-1] / 2)
    else:
        central_row = float(search_center[0])
        central_column = float(search_center[1])

    indices = np.array(np.meshgrid(np.arange(np.ceil(central_row - tracked_cell_matrix.shape[-2] / 2),
                                             np.ceil(central_row + tracked_cell_matrix.shape[-2] / 2)),
                                   np.arange(np.ceil(central_column - tracked_cell_matrix.shape[-1] / 2),
                                             np.ceil(central_column + tracked_cell_matrix.shape[-1] / 2)))
                       ).T.reshape(-1, 2).T

    if initial_shift_values is None:
        initial_shift_values = track_cell_cc(
            tracked_cell_matrix, search_cell_matrix, search_center=search_center,
            tracking_parameters=tracking_parameters
        )

    if initial_shift_values is None or len(initial_shift_values) == 0:
        initial_shift_values = [[0, 0]]

    # initialize the transformation with the given initial shift values and the identity matrix as linear transformation

    # Interpolator for the image. If search_cell_matrix.ndim == 2, this is a direct wrapper for
    # scipy.interpolate.RectBivariateSpline (and should behave exactly equivalently)
    # If search_cell_matrix.ndim == 3, it expands the RectBivariateSpline functionality to apply interpolation only in
    # the last two axes, while the first axis is treated as containing several (independent) image channels
    search_cell_spline = ImageInterpolator(search_cell_matrix)


    lsm_results = []
    for initial_shift_value_estimate in initial_shift_values:
        coefficients = [1, 0, initial_shift_value_estimate[0], 0, 1, initial_shift_value_estimate[1], 0, 1]
        # calculate transformation matrix form of the coefficients
        transformation_matrix = np.array([[coefficients[0], coefficients[1], coefficients[2]],
                                          [coefficients[3], coefficients[4], coefficients[5]]])
        lsm_tracking_result = perform_lsm_loop(tracked_cell_matrix, search_cell_spline,indices,
                                               coefficients, transformation_matrix, central_row,
                                               central_column,)
        if lsm_tracking_result.tracking_success:
            lsm_results.append(lsm_tracking_result)
    if len(lsm_results) == 0:
        return TrackingResults(movement_rows=np.nan, movement_cols=np.nan, tracking_method="least-squares",
                               tracking_success=False)
    best_match_tracking_result = min(lsm_results, key=lambda x: x.rmse)
    return best_match_tracking_result


def track_cell_lsm_parallelized(central_index: np.ndarray, shm1_name, shm2_name, shape1, shape2, dtype,
                                tracked_cell_size,
                                tracking_parameters: TrackingParameters | None= None,
                                control_search_extents=None,
                                search_extents=None,
                                initial_shift_values: list | None = None) -> TrackingResults | None:
    """
    Helper function for letting the least-squares approach run parallelized. It takes only a np.ndarray that represents
    one central index that should be tracked. All the other tracking variables (tracked and search cell sizes and the
    image data have to be declared separately as global variables.
    Parameters
    ----------
    central_index: np.ndarray
        A np.ndarray that represents one central index to be tracked
    shm1_name: str
        Name of the shared memory for image matrix 1
    shm2_name: str
        Name of the shared memory for image matrix 2
    shape1: np.ndarray
        Shape of the first image matrix
    shape2: np.ndarray
        Shape of the second image matrix
    dtype:
        Data type of the image matrices (to read from shared memory)
    tracked_cell_size: int
        Size of the tracked cell (assumed to be quadratic)
    search_extents: np.ndarray=None
        Extents of the search area given as a tuple (pos_x, neg_x, pos_y, neg_y)
    initial_shift_values: list=None
        Initital shift values to circumvent rough cross-correlation guess and directly try to track using the Least
        Squares Matching approach.

    Returns
    -------
     tracking_results: TrackingResults
        An instance of the class TrackingResults containing the results of the tracking, that is the shift of the rows
        and columns at the central pixel respectively, as well as the corresponding extended transformation matrix. If the tracking does not
        provide valid results (e.g. because no valid initial values were found or the optimization problem did not
        converge after 50 iterations), the shift values and the transformation matrix are set to np.nan and None,
        respectively.
    """
    # Get matrices from shared memory
    shm1 = multiprocessing.shared_memory.SharedMemory(name=shm1_name)
    shm2 = multiprocessing.shared_memory.SharedMemory(name=shm2_name)
    try:
        shared_image_matrix1 = np.ndarray(shape1, dtype=dtype, buffer=shm1.buf)
        shared_image_matrix2 = np.ndarray(shape2, dtype=dtype, buffer=shm2.buf)

        # Extract the tracked (template) cell from image1
        track_cell1 = get_submatrix_symmetric(
            central_index=central_index,
            shape=(tracked_cell_size, tracked_cell_size),
            matrix=shared_image_matrix1
        )

        # Build the search window from extents
        if control_search_extents is not None:
            # Alignment mode
            search_area2, center_in_search = get_submatrix_rect_from_extents(
                central_index=np.array(central_index),
                extents=control_search_extents,
                matrix=shared_image_matrix2
            )
            search_center = center_in_search
        elif search_extents is not None:
            # Movement mode
            search_area2, center_in_search = get_submatrix_rect_from_extents(
                central_index=np.array(central_index),
                extents=search_extents,
                matrix=shared_image_matrix2
            )
            search_center = center_in_search
        else:
            # No extents configured (should be prevented earlier)
            return TrackingResults(
                movement_rows=np.nan, movement_cols=np.nan,
                tracking_method="least-squares",
                transformation_matrix=None, tracking_success=False
            )

        # Guard against empty windows (e.g., near borders)
        if getattr(search_area2, "size", 0) == 0:
            return TrackingResults(
                movement_rows=np.nan, movement_cols=np.nan,
                tracking_method="least-squares",
                transformation_matrix=None, tracking_success=False
            )
        tracking_results = track_cell_lsm(track_cell1, search_area2, search_center=search_center,
                                           initial_shift_values=initial_shift_values,
                                          tracking_parameters=tracking_parameters)
        return tracking_results
    except:
        console = get_console()
        console.warning("Error while performing LSM loop on shared memory. Skipping the current point. This is a bug and should be reported.")
    finally:
        # Close shared memory handles (don't unlink - only creator does that)
        shm1.close()
        shm2.close()


def track_movement_lsm(image1_matrix, image2_matrix, image_transform, points_to_be_tracked: gpd.GeoDataFrame,
                       tracking_parameters: TrackingParameters = None, alignment_parameters: AlignmentParameters = None,
                       alignment_tracking: bool = False,
                       save_columns: list[str] = None, task_label: str = "Tracking points",
                       valid_mask1: np.ndarray = None, valid_mask2: np.ndarray = None,
                       cross_correlation_threshold: float | int | None = None) -> pd.DataFrame:
    """
    Calculates the movement of given points between two aligned raster image matrices (with the same transform)
    using the least-squares approach.
    Parameters
    ----------
    image1_matrix :
        A numpy array with 2 or three dimensions, where the last two dimensions give the image height and width
        respectively and for a threedimensional array, the first dimension gives the channels of the raster image.
        This array should represent the earlier observation.
    image2_matrix :
        A numpy array of the same format as image1_matrix representing the second observation.
    image_transform :
        An object of the class Affine as provided by the rasterio package. The two images are assumed to be aligned
        (for example as a result of align_images) and therefore have the same transform.
    points_to_be_tracked :
        A GeoPandas-GeoDataFrame giving the position of points that will be tracked. Points will be converted to matrix
        indices for referencing during tracking.
    tracking_parameters : TrackingParameters
        The tracking parameters used for tracking
    alignment_tracking : bool = False
        If the tracking parameters for alignment from the tracking parameters class should be used. Defaults to False,
        i.e. it used the tracking parameters associated with movement (e.g. movement_cell_size instead of
        alignment_cell_size)
    save_columns: list[str] = None
        The columns to be saved to the results dataframe. Default is None, which will save "movement_row_direction",
        "movement_column_direction", "movement_distance_pixels", and "movement_bearing_pixels".
        Possible further values are: "transformation_matrix" and "correlation_coefficient".
    valid_mask1, valid_mask2 : np.ndarray, optional
        Two-dimensional validity masks for the corresponding images. Points
        whose complete template windows contain invalid pixels in either image
        are excluded before tracking.
    Returns
    ----------
    tracked_pixels: A DataFrame containing one row for every tracked pixel, specifying the position of the tracked pixel
    (in terms of matrix indices) and the movement in x- and y-direction in pixels. Invalid matchings are marked by
    NaN values for the movement.
    """

    if len(points_to_be_tracked) == 0:
        raise ValueError("No points provided in the points to be tracked GeoDataFrame. Please provide a GeoDataFrame"
                         "with  at least one element.")

    original_point_count = len(points_to_be_tracked)

    if (valid_mask1 is None) != (valid_mask2 is None):
        raise ValueError("Both valid masks must be provided together.")
    if valid_mask1 is not None:
        expected_shape1 = image1_matrix.shape[-2:]
        expected_shape2 = image2_matrix.shape[-2:]
        if valid_mask1.shape != expected_shape1 or valid_mask2.shape != expected_shape2:
            raise ValueError("Validity masks must match the spatial image dimensions.")
        rows, cols = get_raster_indices_from_points(points_to_be_tracked, image_transform)
        in_bounds = (
            (rows >= 0) & (rows < expected_shape1[0]) &
            (cols >= 0) & (cols < expected_shape1[1]) &
            (rows >= 0) & (rows < expected_shape2[0]) &
            (cols >= 0) & (cols < expected_shape2[1])
        )
        if alignment_tracking:
            cell_size = alignment_parameters.control_cell_size
        else:
            cell_size = tracking_parameters.movement_cell_size
        valid_points = np.zeros(len(points_to_be_tracked), dtype=bool)
        valid_indices = np.flatnonzero(in_bounds)
        valid_points[valid_indices] = _points_with_valid_tracking_windows(
            rows[valid_indices],
            cols[valid_indices],
            (valid_mask1, valid_mask2),
            cell_size,
        )
        points_to_be_tracked = points_to_be_tracked.loc[valid_points].reset_index(drop=True)
        if len(points_to_be_tracked) == 0:
            raise ValueError("No points remain after applying the image validity masks.")

    # extract relevant parameters
    if alignment_tracking:
        if alignment_parameters is None:
            raise ValueError("alignment_tracking=True requires alignment_parameters.")
        movement_cell_size = alignment_parameters.control_cell_size
        if cross_correlation_threshold is None:
            cross_correlation_threshold = alignment_parameters.cross_correlation_threshold_alignment
        elif alignment_parameters.cross_correlation_threshold_alignment is not None:
            get_console().warning("Got cross-correlation threshold from function signature and alignment parameters."
                                  "Using function signature threshold " + str(cross_correlation_threshold) + ".")
        initial_shift_values = getattr(alignment_parameters, "initial_shift_values", None)
    else:
        if tracking_parameters is None:
            raise ValueError("alignment_tracking=False requires tracking_parameters.")
        movement_cell_size = tracking_parameters.movement_cell_size
        initial_shift_values = tracking_parameters.initial_shift_values

    if image1_matrix.ndim != image2_matrix.ndim:
        raise ValueError("The two matrices have different numbers of dimensions, possibly because of a channel "
                         "mismatch between the two images.")

    # Check image sizes and create shared memory for image1_matrix
    if image1_matrix.nbytes == 0:
        raise ValueError("Image1 matrix has zero size. Cannot create shared memory.")
    
    shared_memory_image1 = shared_memory.SharedMemory(create=True, size=image1_matrix.nbytes)
    shared_image_matrix1 = np.ndarray(image1_matrix.shape, dtype=image1_matrix.dtype, buffer=shared_memory_image1.buf)
    shared_image_matrix1[:] = image1_matrix[:]
    shape_image1 = image1_matrix.shape

    # Check image sizes and create shared memory for image2_matrix
    if image2_matrix.nbytes == 0:
        raise ValueError("Image2 matrix has zero size. Cannot create shared memory.")
    
    shared_memory_image2 = shared_memory.SharedMemory(create=True, size=image2_matrix.nbytes)
    shared_image_matrix2 = np.ndarray(image2_matrix.shape, dtype=image1_matrix.dtype, buffer=shared_memory_image2.buf)
    shared_image_matrix2[:] = image2_matrix[:]
    shape_image2 = image2_matrix.shape

    if shared_image_matrix1.dtype != shared_image_matrix1.dtype:
        raise ValueError("The datatypes of image1 and image2 must be identical.")
    image1_dtype = image1_matrix.dtype

    # Configure which asymmetric extents to use depending on mode.
    # Movement mode reads TrackingParameters.search_extent_px,
    # Alignment mode reads AlignmentParameters.control_search_extent_px.
    shared_search_extents = None
    shared_control_search_extents = None
    full_cell_shared_search_extents = None  # Will hold the appropriate extents based on mode

    if alignment_tracking:
        if getattr(alignment_parameters, "control_search_extent_px", None):
            shared_control_search_extents = tuple(int(v) for v in alignment_parameters.control_search_extent_px)
        else:
            raise ValueError("Alignment: control_search_extent_full_cell must be set (tuple posx,negx,posy,negy)."
                             "Transformation from relative extents to full cell extents can be achieved using the"
                             "function 'make_effective_extents_from_deltas' in the Utils module")
    else:
        if getattr(tracking_parameters, "search_extent_px", None):
            shared_search_extents = tuple(int(v) for v in tracking_parameters.search_extent_px)
        else:
            raise ValueError("Movement: search_extent_full_cell must be set (tuple posx,negx,posy,negy)."
                             "Transformation from relative extents to full cell extents can be achieved using the"
                             "function 'make_effective_extents_from_deltas' in the Utils module")
    # Keep mode-specific initial shifts. For alignment mode this was set above from
    # alignment_parameters and must not be overwritten from tracking_parameters.




    # create list of central indices in terms of the image matrix
    rows, cols = get_raster_indices_from_points(points_to_be_tracked, image_transform)
    tracking_input_point_count = len(points_to_be_tracked)
    points_to_be_tracked_matrix_indices = np.array([rows, cols]).transpose()
    list_of_central_indices = points_to_be_tracked_matrix_indices.tolist()
    # build partial function
    partial_lsm_tracking_function = partial(
        track_cell_lsm_parallelized,
        shm1_name=shared_memory_image1.name,
        shm2_name=shared_memory_image2.name,
        shape1=shape_image1,
        shape2=shape_image2,
        dtype=image1_dtype,
        tracked_cell_size=movement_cell_size,
        control_search_extents=shared_control_search_extents if alignment_tracking else None,
        search_extents=shared_search_extents if not alignment_tracking else None,
        initial_shift_values=initial_shift_values,
        tracking_parameters=tracking_parameters
    )

    tracking_results = []
    failed_in_pool = False
    try:
        procs = max(1, multiprocessing.cpu_count() - 1)
        with multiprocessing.Pool(processes=procs) as pool:
            tracking_results = list(
                tqdm.tqdm(
                    pool.imap(partial_lsm_tracking_function, list_of_central_indices),
                    total=len(list_of_central_indices),
                    desc=task_label,
                    unit="points",
                    smoothing=0.1,
                    disable=get_console().quiet,
                    bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {unit}[{remaining}, {rate_fmt}]"
                )
            )
    except Exception as e:
        failed_in_pool = True
        get_console().warning("Failed to assemble multiprocessing. Error: " + str(e))
    finally:
        # Clean-up image matrices from shared memory - always execute, even on error
        try:
            shared_memory_image1.close()
            shared_memory_image1.unlink()
        except Exception:
            pass  # Ignore cleanup errors
        try:
            shared_memory_image2.close()
            shared_memory_image2.unlink()
        except Exception:
            pass  # Ignore cleanup errors

    if failed_in_pool or len(tracking_results) != len(list_of_central_indices):
        # Robust continuation: preserve output cardinality by filling failed/missing points with invalid results
        n_missing = len(list_of_central_indices) - len(tracking_results)
        if n_missing > 0:
            get_console().warning(
                f"Tracking results incomplete ({len(tracking_results)}/{len(list_of_central_indices)}). "
                f"Filling {n_missing} points with NaN results."
            )
        else:
            get_console().warning(
                "Tracking results could not be assembled reliably. "
                "Filling all points with NaN results."
            )

        nan_result = TrackingResults(
            movement_rows=np.nan,
            movement_cols=np.nan,
            tracking_method="least-squares",
            transformation_matrix=None,
            cross_correlation_coefficient=np.nan,
            tracking_success=False
        )

        if failed_in_pool and len(tracking_results) == 0:
            tracking_results = [nan_result for _ in list_of_central_indices]
        elif len(tracking_results) < len(list_of_central_indices):
            tracking_results.extend([nan_result for _ in range(n_missing)])
        elif len(tracking_results) > len(list_of_central_indices):
            tracking_results = tracking_results[:len(list_of_central_indices)]

    # access the respective tracked point coordinates and its movement
    def _safe_component(results_obj, attr_name):
        if isinstance(results_obj, TrackingResults):
            return getattr(results_obj, attr_name, np.nan)
        return np.nan

    movement_row_direction = [_safe_component(results, "movement_rows") for results in tracking_results]
    movement_column_direction = [_safe_component(results, "movement_cols") for results in tracking_results]
    # create dataframe with all tracked points results
    tracked_pixels = pd.DataFrame({"row": rows, "column": cols})

    if save_columns is None:
        save_columns = ["movement_row_direction", "movement_column_direction",
                        "movement_distance_pixels", "movement_bearing_pixels"]
    if "movement_row_direction" in save_columns:
        tracked_pixels["movement_row_direction"] = movement_row_direction
    if "movement_column_direction" in save_columns:
        tracked_pixels["movement_column_direction"] = movement_column_direction
    if "movement_distance_pixels" in save_columns:
        # calculate the movement distance in pixels from the movement along the axes for the whole results dataframe
        tracked_pixels["movement_distance_pixels"] = np.linalg.norm(
            tracked_pixels.loc[:, ["movement_row_direction", "movement_column_direction"]], axis=1)
    if "movement_bearing_pixels" in save_columns:
        # Calculate bearing in radians (mathematical convention: 0° = East)
        tracked_pixels["movement_bearing_pixels"] = np.arctan2(-tracked_pixels["movement_row_direction"],
                                                               tracked_pixels["movement_column_direction"])
        tracked_pixels.loc[tracked_pixels['movement_bearing_pixels'] < 0, 'movement_bearing_pixels'] \
            = tracked_pixels['movement_bearing_pixels'] + 2 * np.pi
        # Convert to degrees
        tracked_pixels['movement_bearing_pixels'] = np.degrees(tracked_pixels['movement_bearing_pixels'])
        # Convert from mathematical convention (0° = East) to geographic convention (0° = North)
        tracked_pixels['movement_bearing_pixels'] = (90 - tracked_pixels['movement_bearing_pixels']) % 360
    if "transformation_matrix" in save_columns:
        tracked_pixels["transformation_matrix"] = [
            (results.transformation_matrix if isinstance(results, TrackingResults) else None)
            for results in tracking_results
        ]

    # Add correlation coefficient column BEFORE filtering on it
    tracked_pixels["correlation_coefficient"] = [
        (results.cross_correlation_coefficient if isinstance(results, TrackingResults) else np.nan)
        for results in tracking_results
    ]

    # Filter by correlation threshold - handle case where column might not exist
    if ("correlation_coefficient" in tracked_pixels.columns) and (cross_correlation_threshold is not None):
        tracked_pixels_above_cc_threshold = tracked_pixels[
            tracked_pixels["correlation_coefficient"] > cross_correlation_threshold]
    else:
        tracked_pixels_above_cc_threshold = tracked_pixels.copy()
    if alignment_tracking:
        if len(tracked_pixels_above_cc_threshold) == 0:
            tracked_pixels.sort_values(by=["correlation_coefficient"], inplace=True, ascending=False)
            raise ValueError(
                "Was not able to track any points with a cross-correlation higher than the cross-correlation "
                "threshold. The highest cross-correlation values were\n" + str(tracked_pixels[["row", "column","correlation_coefficient"]].head(10)) + "\n(None-values may signify problems during tracking).")
        # Keep rejected matches so alignment output can document every generated
        # control point and explain why it was not used for the transformation.
        return tracked_pixels

    if "correlation_coefficient" not in save_columns and "correlation_coefficient" in tracked_pixels_above_cc_threshold.columns:
        tracked_pixels_above_cc_threshold = tracked_pixels_above_cc_threshold.drop(columns="correlation_coefficient")

    minimum_ratio = getattr(tracking_parameters, "minimum_valid_tracking_point_ratio", 0.0) if not alignment_tracking else 0.0
    accepted_count = len(tracked_pixels_above_cc_threshold)
    if minimum_ratio > 0.0 and (
        original_point_count == 0 or accepted_count / original_point_count < minimum_ratio
    ):
        raise TrackingPointRatioError(original_point_count, accepted_count, minimum_ratio)

    # Preserve counts for callers that need to report tracking quality. The returned
    # dataframe retains matches below the correlation threshold for postprocessing.
    tracked_pixels.attrs["original_point_count"] = original_point_count
    tracked_pixels.attrs["tracking_input_point_count"] = tracking_input_point_count
    tracked_pixels.attrs["accepted_point_count"] = accepted_count

    # Return the results
    return tracked_pixels[~np.isnan(tracked_pixels["correlation_coefficient"])]
