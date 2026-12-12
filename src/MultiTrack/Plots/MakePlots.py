import geopandas as gpd

from ..ConsoleOutput import get_console
import matplotlib.pyplot as plt
import numpy as np
import rasterio.plot
from pyproj import CRS as PyprojCRS
from datetime import datetime


def _prepare_raster_for_plotting(raster_matrix: np.ndarray | None, context_label: str = "plot"):
    """
    Prepare raster input for robust plotting with rasterio/matplotlib.

    For 3D inputs with more than 3 bands, this falls back to band 1 as
    grayscale visualization and emits a console message in standard output
    formatting.
    """
    if raster_matrix is None:
        return None

    arr = np.asarray(raster_matrix)
    if arr.ndim == 2:
        return arr

    if arr.ndim != 3:
        # Defensive fallback for unexpected dimensions
        get_console().warning(
            f"Unexpected raster shape {arr.shape} for {context_label}. Trying to squeeze for plotting."
        )
        arr = np.squeeze(arr)
        return arr

    # Heuristic: the axis with smallest size is treated as channel/band axis.
    # This works for common forms: (bands, rows, cols) and (rows, cols, bands).
    channel_axis = int(np.argmin(arr.shape))
    n_channels = int(arr.shape[channel_axis])

    if n_channels not in (3, 4):
        get_console().warning(
            f"Raster for {context_label} has {n_channels} bands. Using band 1 in grayscale for visualization."
        )
        get_console().info_verbose(
            f"Original raster shape: {arr.shape}; detected band axis: {channel_axis}."
        )
        if channel_axis == 0:
            return arr[0, :, :]
        if channel_axis == 1:
            return arr[:, 0, :]
        return arr[:, :, 0]

    return arr


def plot_raster_and_geometry(raster_matrix: np.ndarray, raster_transform, geometry: gpd.GeoDataFrame, alpha=0.6):
    """
    Plots a matrix representing a raster image with given transform and the geometries of a given GeoDataFrame in one
    figure.
    Parameters
    ----------
    raster_matrix: np.ndarray
        The matrix representing the raster image to be plotted.
    raster_transform
        An object of the class Affine as used by the rasterio package, which gives the transform of the raster image to
        the coordinate reference system of the geometry GeoDataFrame.
    geometry: gpd.GeoDataFrame
        The geometry to be plotted.
    alpha=0.6
        The opacity of the plotted geometry (which will be plotted on top of the raster image).
    Returns
    ----------
    None
    """

    raster_matrix = _prepare_raster_for_plotting(raster_matrix, context_label="raster+geometry plot")
    plot_extent = rasterio.plot.plotting_extent(raster_matrix, raster_transform)
    fig, ax = plt.subplots()
    geometry.plot(ax=ax, color="blue", alpha=alpha, markersize=1)
    rasterio.plot.show(raster_matrix, transform=raster_transform, ax=ax, cmap="Greys")
    plt.show()


def plot_movement_of_points(raster_matrix: np.ndarray | None, raster_transform, point_movement: gpd.GeoDataFrame,
                            point_color: str | None = None, masking_polygon: gpd.GeoDataFrame | None = None, fig=None, ax=None,
                            save_path: str | None = None, show_arrows: bool = True, unit_name_distance: str | None = None,
                            unit_name_time: str | None = None,vmin: float | int | None=0.,vmax:float | int | None=None,
                            user_date_string: str | None = None):

    """
    Plots the movement of tracked points as a geometry on top of a given raster image matrix. Velocity is shown via a
    colour scale, while the movement direction is shown with arrows for selected pixels.
    Parameters
    ----------
    raster_matrix: np.ndarray
        The matrix representing the raster image to be plotted.
    raster_transform :
        An object of the class Affine as used by the rasterio package, which gives the transform of the raster image to
        the coordinate reference system of the geometry GeoDataFrame.
    point_movement: gpd.GeoDataFrame
        A GeoDataFrame containing the columns "row", "column" giving the position of the points expressed in matrix
        indices, as well as "movement_column_direction", "movement_row_direction" and "movement_distance_per_year". The
        unit of the movement is taken from the coordinate reference system of this GeoDataFrame.
    point_color: str = None
        Forces all the points to have a single color specified via this string. If None, a colormap is used to denote
        different movement velocities.
    masking_polygon: gpd.GeoDataFrame = None
        A single-element GeoDataFrame to allow masking the plotted points to a certain area. If None, the points will
        not be masked.
    fig: plt.figure = None
        Specifies the figure for plotting multiple results simultaneously.
    ax: plt.ax = None
        Specifies the axes on which to plot the movement of tracked points. If None (the default) the figure is plotted
        onto a new canvas. If fig, ax are not provided, but save_path is, the figure is only saved and not displayed.
    save_path : str = None
        The file location, where the created plot is stored. When no path is given (the default), the figure is not
        saved.
    show_arrows: bool = True
        Whether to show direction arrows on the resulting image
    unit_name_distance: str = None
        Name of the unit for distances to display in the plot (e.g. cm, m, ...)
    unit_name_time: str = None
        Name of the unit for time to display in the plot (e.g. year, month, day, ...)
    vmin: float | int | None=0.
        Minimum value for the cmap. If None, inferred from the plotted data
    vmax:str | None=None
        Maximum value for the cmap. If None, inferred from the plotted data
    user_date_string: str | None = None
        Date of the observation in user format to include in the title of the plot
    Returns
    ----------
    None
    """
    if point_movement.empty:
        get_console().info(
            "Plot layer skipped (empty GeoDataFrame). This usually occurs when a subset is empty after filtering."
        )
        if ax is None and fig is None:
            fig, ax = plt.subplots(dpi=200)
        if raster_matrix is not None:
            raster_matrix = _prepare_raster_for_plotting(raster_matrix, context_label="movement plot")
            cmap = "Grays" if len(raster_matrix.shape) == 2 else None
            rasterio.plot.show(raster_matrix, transform=raster_transform, ax=ax, cmap=cmap)
        plt.title("Movement velocity (no valid points)")
        if save_path is not None and fig is not None:
            fig.savefig(save_path, bbox_inches='tight')
        return

    # Fallback for None unit names
    if unit_name_distance is None:
        if point_movement.crs is not None:
            crs_obj = PyprojCRS.from_user_input(point_movement.crs)
            unit_name_distance = crs_obj.axis_info[0].unit_name if crs_obj.is_projected else "meter"
        else:
            unit_name_distance = "pixel"
    if unit_name_time is None:
        unit_name_time = "year"

    # --- Estimate median point spacing in map units ---

    median_spacing = np.nanmedian(np.diff(np.unique(point_movement["column"].to_numpy())))

    if not np.isfinite(median_spacing):
        median_spacing = 1.0

    show_figure = False
    if ax is None and fig is None:
        fig, ax = plt.subplots(dpi=200)
        if save_path is None:
            show_figure = True

    if masking_polygon is not None:
        masking_polygon = masking_polygon.to_crs(crs=point_movement.crs)
        point_movement = gpd.overlay(point_movement, masking_polygon, how="intersection")

    point_size = np.clip((median_spacing ** 2) * 0.02, 2, 30)

    # Determine displacement column name (supports both per_year and total modes)
    displacement_column_name = None
    for col in ["3d_displacement_distance_total", "3d_displacement_distance_per_second",
                "3d_displacement_distance_per_hour", "3d_displacement_distance_per_day",
                "3d_displacement_distance_per_year",
                "movement_distance_total", "movement_distance_per_second",
                "movement_distance_per_hour", "movement_distance_per_day",
                "movement_distance_per_year"]:
        if col in list(point_movement.columns):
            displacement_column_name = col
            break

    if displacement_column_name is None:
        raise ValueError("Could not find any displacement column. "
                         "Expected one of: '3d_displacement_distance_total', '3d_displacement_distance_per_second',"
                "'3d_displacement_distance_per_hour', '3d_displacement_distance_per_year',"
                "'movement_distance_total', 'movement_distance_per_second',"
                "'movement_distance_per_hour', 'movement_distance_per_year'")
    legend_title_part = "Point velocity in "


    if point_color is None:
        try:
            point_movement.plot(ax=ax, column=displacement_column_name, legend=True, markersize=point_size, marker=".",
                                alpha=1.0,legend_kwds={"label":legend_title_part + unit_name_distance + " / " + unit_name_time},
                                vmin=vmin,vmax=vmax
                                    )
        except Exception as e:
            raise ValueError(f"Could not plot using column '{displacement_column_name}': {e}")

    else:
        point_movement.plot(ax=ax, color=point_color, markersize=point_size, marker=".", alpha=1.0,
                                vmin=0)

    ax.ticklabel_format(scilimits=(-3, 4))
    if raster_matrix is not None:
        raster_matrix = _prepare_raster_for_plotting(raster_matrix, context_label="movement plot")
        cmap = "Grays" if len(raster_matrix.shape) == 2 else None
        rasterio.plot.show(raster_matrix, transform=raster_transform, ax=ax, cmap=cmap)



    # Arrow plotting
    if show_arrows:


        # arrow_spacing = median_spacing * 7
        # arrow_length = median_spacing * 5

        point_location_rows = point_movement["row"].sort_values().unique()
        point_location_columns = point_movement["column"].sort_values().unique()

        arrow_spacing = len(point_location_rows) // 20 # in tracked points --> plot an arrow every that many tracked points
        arrow_length = np.abs(np.diff(point_location_rows)).min() * arrow_spacing * 0.8 # in crs units / pixel

        for row in point_location_rows[::arrow_spacing]:
            for column in point_location_columns[::arrow_spacing]:
                arrow_point = point_movement[(point_movement["row"] == row) & (point_movement["column"] == column)]
                if arrow_point.empty:
                    continue
                # Only plot arrows for valid tracking results
                if not arrow_point["valid"].all():
                    continue
                arrow_x = float(arrow_point.geometry.x.iloc[0])
                arrow_y = float(arrow_point.geometry.y.iloc[0])
                dx = float(arrow_point["movement_column_direction"].values.item())
                dy = float(-arrow_point["movement_row_direction"].values.item())
                norm = np.hypot(dx, dy)
                if norm == 0:
                    continue

                dx /= norm
                dy /= norm

                # Check if arrow head would leave the image and don't plot arrow in this case
                if ((arrow_x + (dx * arrow_length)) > raster_matrix.shape[-1]) or (arrow_y + (dy * arrow_length)) < -raster_matrix.shape[-2]:
                    continue
                ax.arrow(
                    arrow_x,
                    arrow_y,
                    dx * arrow_length,
                    dy * arrow_length,
                    width = arrow_length * 0.12,
                    head_width=arrow_length * 0.36,
                    head_length=arrow_length * 0.25,
                    color="black",
                    alpha=1,
                    length_includes_head=True,
                    zorder=5
                )



    datetime_part_title = "\nPeriod: " + user_date_string if user_date_string is not None else ""
    if displacement_column_name[0:2] == "3d":
        plt.title("3d-displacement distance per " + unit_name_time + datetime_part_title)
        ax.set_xlabel("Pixel (columns)")
        ax.set_ylabel("Pixel (rows)")
    else:
        fig.suptitle("Movement velocity in " + unit_name_distance + " per " + unit_name_time + datetime_part_title)

    if show_figure:
        fig.show()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches='tight')


def plot_movement_of_points_with_valid_mask(raster_matrix: np.ndarray, raster_transform,
                                            point_movement: gpd.GeoDataFrame,
                                            save_path: str = None,
                                            unit_name_distance: str = None,
                                            unit_name_time: str = "year",
                                            vmin=0,vmax=None,
                                            user_date_string: str | None = None
                                            ):
    """
    Plots the movement of tracked points as a geometry on top of a given raster image matrix. Velocity is shown via a
    colour scale, while the movement direction is shown with arrows for selected pixels.
    Parameters
    ----------
    raster_matrix: np.ndarray
        The matrix representing the raster image to be plotted.
    raster_transform :
        An object of the class Affine as used by the rasterio package, which gives the transform of the raster image to
        the coordinate reference system of the geometry GeoDataFrame.
    point_movement: gpd.GeoDataFrame
        A GeoDataFrame containing the columns "row", "column" giving the position of the points expressed in matrix
        indices, as well as "movement_column_direction", "movement_row_direction" and "movement_distance_per_year". The
        unit of the movement is taken from the coordinate reference system of this GeoDataFrame.
    save_path : str = None
        The file location, where the created plot is stored. When no path is given (the default), the figure is not
        saved.
    unit_name_distance : str = None
        The unit name of distances to label the colorbar of displacement values
    unit_name_time : str = "year"
        The unit name for time to label the plots
    vmin,vmax=0,None
        Bounds of the colorscale for showing velocities. If not supplied, default to minimum and maximum valid velocities
    user_date_string: str | None = None
        Date of the observation in user format to include in the title of the plot
    Returns
    ----------
    None
    """
    fig, ax = plt.subplots(dpi=200)
    point_movement_valid = point_movement[point_movement["valid"]]
    point_movement_invalid = point_movement[~point_movement["valid"]]

    plot_movement_of_points(None, raster_transform, point_movement_invalid, point_color="gray",
                            show_arrows=False, fig=fig, ax=ax,user_date_string=user_date_string)
    plot_movement_of_points(raster_matrix, raster_transform, point_movement_valid, fig=fig, ax=ax, save_path=None,
                            unit_name_distance=unit_name_distance,
                            unit_name_time=unit_name_time,
                            vmin=vmin,vmax=vmax)

    if save_path is None:
        fig.show()
    else:
        fig.savefig(save_path, bbox_inches='tight')


def plot_distribution_of_point_movement(moving_points: gpd.GeoDataFrame):
    """
    Plots the distribution of point movement as a scatter plot.
    
    Creates a scatter plot showing the movement in row and column directions
    for all tracked points. The plot includes grid lines and axes at the
    origin for reference.
    
    Parameters
    ----------
    moving_points : gpd.GeoDataFrame
        A GeoDataFrame containing tracked points with columns
        "movement_row_direction" and "movement_column_direction".
    
    Returns
    -------
    None
        Displays the plot using plt.show().
    """
    fig, ax = plt.subplots()
    ax.grid(True, which='both')

    ax.axhline(y=0, color='k')
    ax.axvline(x=0, color='k')
    # ax.set_xlim((-1,1))
    # ax.set_ylim((-1,1))
    ax.scatter(moving_points["movement_row_direction"],
               moving_points["movement_column_direction"])
    plt.show()
