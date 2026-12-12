# Example 00: Two images

This folder contains the input data for the simplest MultiTrack workflow: comparing two images.

## Required files

```text
image_01.tif
image_02.tif
tracking_geometry.shp
tracking_geometry.shx
tracking_geometry.dbf
tracking_geometry.prj
reference_geometry.shp
reference_geometry.shx
reference_geometry.dbf
reference_geometry.prj
```

The four files with the same base name form one shapefile. Do not provide only the `.shp` file; the accompanying files are required by the geospatial data format.

The tracking-geometry shapefile defines the area or points to track. The reference-geometry shapefile defines the reference geometry used for image alignment.

The matching configuration file is:

```text
configs/00_example_two_images.toml
```

The input and output paths in that file must point to this folder and to:

```text
output/00_example_two_images/
```

The files currently present are empty placeholders and must be replaced with valid data before running MultiTrack.
