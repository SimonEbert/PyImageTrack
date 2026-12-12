M	.gitignore
M	README.md
M	configs/example_config.toml
M	docs/absolute_beginner_installation.md
M	docs/example_workflows.md
R091	docs/pyimagetrack_documentation.md	docs/multitrack_documentation.md
M	input/00_example_two_images/README.md
R100	input/00_example_two_images/stable_area.dbf	input/00_example_two_images/reference_geometry.dbf
R100	input/00_example_two_images/stable_area.prj	input/00_example_two_images/reference_geometry.prj
R100	input/00_example_two_images/stable_area.shp	input/00_example_two_images/reference_geometry.shp
R100	input/00_example_two_images/stable_area.shx	input/00_example_two_images/reference_geometry.shx
M	input/01_example_image_series/README.md
R100	input/01_example_image_series/stable_area.dbf	input/01_example_image_series/reference_geometry.dbf
R100	input/01_example_image_series/stable_area.prj	input/01_example_image_series/reference_geometry.prj
R100	input/01_example_image_series/stable_area.shp	input/01_example_image_series/reference_geometry.shp
R100	input/01_example_image_series/stable_area.shx	input/01_example_image_series/reference_geometry.shx
M	input/02_example_non_georeferenced/README.md
R100	input/02_example_non_georeferenced/stable_area.dbf	input/02_example_non_georeferenced/reference_geometry.dbf
R100	input/02_example_non_georeferenced/stable_area.prj	input/02_example_non_georeferenced/reference_geometry.prj
R100	input/02_example_non_georeferenced/stable_area.shp	input/02_example_non_georeferenced/reference_geometry.shp
R100	input/02_example_non_georeferenced/stable_area.shx	input/02_example_non_georeferenced/reference_geometry.shx
M	pyproject.toml
R097	src/PyImageTrack/BatchProcessor.py	src/MultiTrack/BatchProcessor.py
R090	src/PyImageTrack/Cache.py	src/MultiTrack/Cache.py
R089	src/PyImageTrack/ConsoleOutput.py	src/MultiTrack/ConsoleOutput.py
R099	src/PyImageTrack/CreateGeometries/DepthImageConversion.py	src/MultiTrack/CreateGeometries/DepthImageConversion.py
R097	src/PyImageTrack/CreateGeometries/HandleGeometries.py	src/MultiTrack/CreateGeometries/HandleGeometries.py
R100	src/PyImageTrack/CreateGeometries/__init__.py	src/MultiTrack/CreateGeometries/__init__.py
R100	src/PyImageTrack/DataProcessing/DataPostprocessing.py	src/MultiTrack/DataProcessing/DataPostprocessing.py
R099	src/PyImageTrack/DataProcessing/ImageEnhancement.py	src/MultiTrack/DataProcessing/ImageEnhancement.py
R099	src/PyImageTrack/DataProcessing/ImagePreprocessing.py	src/MultiTrack/DataProcessing/ImagePreprocessing.py
R100	src/PyImageTrack/DataProcessing/__init__.py	src/MultiTrack/DataProcessing/__init__.py
R080	src/PyImageTrack/ImageTracking/AlignImages.py	src/MultiTrack/ImageTracking/AlignImages.py
R100	src/PyImageTrack/ImageTracking/ImageInterpolator.py	src/MultiTrack/ImageTracking/ImageInterpolator.py
R088	src/PyImageTrack/ImageTracking/ImagePair.py	src/MultiTrack/ImageTracking/ImagePair.py
R099	src/PyImageTrack/ImageTracking/TrackMovement.py	src/MultiTrack/ImageTracking/TrackMovement.py
R100	src/PyImageTrack/ImageTracking/TrackingResults.py	src/MultiTrack/ImageTracking/TrackingResults.py
R100	src/PyImageTrack/ImageTracking/__init__.py	src/MultiTrack/ImageTracking/__init__.py
R099	src/PyImageTrack/Parameters/AlignmentParameters.py	src/MultiTrack/Parameters/AlignmentParameters.py
R100	src/PyImageTrack/Parameters/FilterParameters.py	src/MultiTrack/Parameters/FilterParameters.py
R099	src/PyImageTrack/Parameters/TrackingParameters.py	src/MultiTrack/Parameters/TrackingParameters.py
A	src/MultiTrack/Parameters/__init__.py
R099	src/PyImageTrack/Plots/MakePlots.py	src/MultiTrack/Plots/MakePlots.py
R100	src/PyImageTrack/Plots/__init__.py	src/MultiTrack/Plots/__init__.py
R094	src/PyImageTrack/Utils.py	src/MultiTrack/Utils.py
R094	src/PyImageTrack/__init__.py	src/MultiTrack/__init__.py
R080	src/PyImageTrack/run_pipeline.py	src/MultiTrack/run_pipeline.py
D	src/PyImageTrack/Parameters/__init__.py
M	tests/test_example_configs.py
M	tests/test_image_enhancement_masks.py
M	tests/test_integration_components.py
M	tests/test_polygon_vector_formats.py
A	tests/test_tracking_quality.py
M	tests/test_utils.py
