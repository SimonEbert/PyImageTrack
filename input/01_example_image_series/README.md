# Example 01: Image series

This folder contains the input data for a MultiTrack time-series workflow. Several images are compared over time, usually using consecutive image pairs.

## Required files

```text
image_01.tif
image_02.tif
image_03.tif
image_dates.csv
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

`image_dates.csv` provides the dates associated with the images. The image identifiers in this file must match the image filenames or the date tokens extracted from them.

The matching configuration file is:

```text
configs/01_example_image_series.toml
```

The input and output paths in that file must point to this folder and to:

```text
output/01_example_image_series/
```

The files currently present are empty placeholders and must be replaced with valid data before running MultiTrack.
