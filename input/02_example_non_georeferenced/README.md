# Example 02: Non-georeferenced images

This folder contains the input data for a non-georeferenced MultiTrack workflow. It is intended for image sequences captured with a camera rather than georeferenced raster data.

## Required files

```text
image_01.jpg
image_02.jpg
image_pairs.csv
tracking_geometry.shp
tracking_geometry.shx
tracking_geometry.dbf
tracking_geometry.prj
reference_geometry.shp
reference_geometry.shx
reference_geometry.dbf
reference_geometry.prj
```

The four files with the same base name form one shapefile. The tracking-geometry shapefile defines the area or points to track. The reference-geometry shapefile defines the reference geometry used for image alignment.

`image_pairs.csv` defines which images are compared. Since the images are not georeferenced, the configuration must set `processing_mode.mode` to `pixel` (or `3d` when depth images are available). Camera parameters are required for `3d` and may be used for lens undistortion.

The matching configuration file is:

```text
configs/02_example_non_georeferenced.toml
```

The input and output paths in that file must point to this folder and to:

```text
output/02_example_non_georeferenced/
```

Depth images and 3D displacement conversion are not part of this initial example. They can be added as a later extension.

The files currently present are empty placeholders and must be replaced with valid data before running MultiTrack.
