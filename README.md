# This is a repository for FIB-SEM data processing and analysis
The main features of this workflow:
-   Performs analysis of image noise statistics that allows determining optimal ratio of InLens and ESB signals for fused image with increased SNR.
-   Performs image flattening to correct for non-uniform detector sensitivity.
-   Allows various transformation models for stack registration (Rigid Translation, Translation and Scale, Similarity Transformation, Affine Transformation, as well as Regularized Affine Transformation).
-   Allows for evaluation of the registration quality using various metrics (Normalized Sum of Absolute Differences, Normalized Cross-Correlation, Normalized Mutual Information, Fourier Shell Correlation).
-   The resulting registered stack can be saved as a single MRC or HDF5 file or as a sharded OME-ZARR (v2 or v3) store viewable in Neuroglancer.
-   Can be performed on a single workstation (with decent number of cores and memory). A month-long FIB-SEM acquisition takes about 2-3 days to process.
-   Supports multi-tile, multi-layer mosaic (montage) acquisitions, including MSEM hexagonal mFOV layouts: global bundle-adjustment stitching with separate intra-layer and inter-layer constraint weights, per-tile multiplicative intensity normalization, and robust detection / invalidation / replacement of outlier tiles. The position solve is connectivity-aware (only the largest connected group of tiles anchors the solution; isolated tile islands and whole mFOVs without a valid tile are placed from canonical / neighbouring-mFOV positions instead of being dragged to the mosaic center), and the intensity solve can exclude blank / dark / corrupt frames and implausible overlap ratios.

## "Register_FIB-SEM_stack_DASK_v4_example1.ipynb" - Example Python Notebook for perfroming FIB-SEM stack registration of cultured cell sample.

## "Register_FIB-SEM_stack_DASK_v4_example2.ipynb" - Example Python Notebook for perfroming FIB-SEM stack registration of tissue sample.

## "Register_FIB-SEM_stack_DASK_v4_AMST.ipynb" - Python Notebook which performs FIB-SEM stack registration of AMST dataset and compares the results with AMST registration [1]
1. J. Hennies et al, "AMST: Alignment to Median Smoothed Template for Focused Ion Beam Scanning Electron Microscopy Image Stacks", Sci. Rep. 10, 2004 (2020).

## "Evaluate_FIB-SEM_MRC_stack_registrations.ipynb" - Python Notebook for evaluating FIB-SEM stack registration (works with stacks saved into MRC files, uses DASK)

## "FIBSEM_montage_sample68_subset_7MFOV_v3_distortion_corrected_ZARR3.ipynb" - Python Notebook for stitching a multi-tile, multi-layer MSEM montage (7 mFOVs) with distortion correction, and saving the result as a sharded OME-ZARR v3 store with a Neuroglancer link.

## "FIB-SEM_destreaking_and_smoothing_MRC_example.ipynb" - Python Notebook demonstrating FFT-based de-streaking and smoothing of an MRC stack.

In order to run the Python Notebook code, first, install basic Anaconda:
https://www.anaconda.com/products/individual

I have recently (2024) come across a problem. RANSAC implementation in skimage.measure (from skimage.measure.ransac) started working unreliably and frequently converges to incorrect solution with very small number of inliers.
I am not 100% sure on the exact source of this behavior. I think the problem is caused by a modification in function _dynamic_max_trials_ in scikit-image package (specifically, skimage.measure.fit.py) from version 0.19.2 to 0.20.00. So, for now I have created my own copies of the skimage.measure._dynamic_max_trials_ and skimage.measure.ransac

This package uses OpenCV implementation of SIFT. SIFT is part of standard OpenCV releases for version 3.4.1 or earlier. If you have newer version of OpenCV-python installed, SIFT will most likely be not part of it (because of patent issues), and the Python command sift = cv2.xfeatures2d.SIFT_create() will generate error. In this case replace it with a version supporting SIFT using these commands (in anaconda command window):

Uninstall the OpenCV:
```bash
pip uninstall opencv-python
```

Then install the contrib version of OpenCV:
```bash
pip install opencv-contrib-python
```

Then use pip to install the repository from testpypi
```bash
pip install --index-url https://test.pypi.org/simple/ FIBSEM_gs_py
```

Or install the repository from github (you will need to have Git app installed first)
```bash
pip install git+https://github.com/gleb-shtengel/FIB-SEM.git#egg=FIBSEM_gs_py
```

## General Help Functions  (FIBSEM_help_functions_gs.py)
    get_spread(data, window=501, porder=3)
        Calculates spread - standard deviation of the (signal - Sav-Gol smoothed signal).
    get_min_max_thresholds(image, **kwargs)
        Determines the data range (min and max) with given fractional thresholds for cumulative distribution.
    radial_profile(data, center)
        Calculates radially average profile of the 2D array (used for FRC and auto-correlation).
    radial_profile_select_angles(data, center, **kwargs)
        Calculates radially average profile of the 2D array (used for FRC) within a select range of angles (astart = 89, astop = 91, symm=4).
    build_kernel_FFT_zero_destreaker_radii_angles(data, **kwargs)
        Builds a de-streaking kernel to zero FFT data within a select range of angles.
    build_kernel_FFT_zero_destreaker_XY(data, **kwargs)
        Builds a de-streaking kernel to zero FFT data within a select ranges of x and y.
    build_kernel_FFT_destreaker_autodetect(data, **kwargs)
        Builds a de-streaking kernel to zero FFT data within a select range of angles by comparing the absolute value of FFT to radially averaged FFT profile. 
    smooth(x, window_len=11, window='hanning')
        smooth the data using a window with requested size.
    add_scale_bar(ax, **kwargs)
        Add a scale bar to the existing plot.

## Single Frame Image Processing Functions  (FIBSEM_gs.py)
    Single_Image_SNR(img, **kwargs)
        Estimates SNR based on a single image.
        Calculates SNR of a single image base on auto-correlation analysis after [1].   
        [1] J. T. L. Thong et al, Single-image signal-to-noise ratio estimation. Scanning, 328–336 (2001).
    Single_Image_Noise_ROIs(img, Noise_ROIs, Hist_ROI, **kwargs)
        Analyses the noise statistics in the selected ROI's of the EM data
    Single_Image_Noise_Statistics(img, **kwargs)
        Analyses the noise statistics of the EM data image.
    Single_Image_Noise_Statistics_custom(img, **kwargs)
        Same noise-vs-intensity analysis as above, with an optional gradient filter_array and
        improved contrast visualization. Reports SNR0f/SNR1f (filtered pixels only) and
        SNR0a/SNR1a (all pixels, Poisson-corrected).
    Perform_2D_fit(img, estimator, **kwargs)
        Bin the image and then perform 2D polynomial fit on the binned image.
    calculate_gradient_map(img, ** kwargs)
        Computes 2D Gradient of the image.
    polynomial_surface_fast(shape, intercept, coefs, degree, bins)
        Evaluate the polynomial field-flattening correction surface term-by-term.
    flatten_image_fast(img, intercept, coefs, degree, bins)
        Flatten a single image using polynomial fit coefficients, without full-size intermediates.

## Two-Frame Image Processing Functions  (FIBSEM_gs.py)
    check_registration(img0, img1, **kwargs)
        Debugging tool. Perform SIFT registration check on two images. Will perform SIFT, and then report Residual Errors and plot residual error histograms
    mutual_information_2d(x, y, sigma=1, bin=256, normalized=False)
        Computes (normalized) mutual information between two 1D variate from a joint histogram.
    Two_Image_NCC_SNR(img1, img2, **kwargs)
        Estimate normalized cross-correlation and SNR of two images. After:
        [1] J. Frank, L. AI-Ali, Signal-to-noise ratio of electron micrographs obtained by cross correlation. Nature 256, 4 (1975).
        [2] J. Frank, in: Computer Processing of Electron Microscopic Images. Ed. P.W. Hawkes (Springer, Berlin, 1980).
        [3] M. Radermacher, T. Ruiz, On cross-correlations, averages and noise in electron microscopy. Acta Crystallogr. Sect. F Struct. Biol. Commun. 75, 12–18 (2019).
    Two_Image_FSC(img1, img2, **kwargs)
        Perform Fourier Shell Correlation to determine the image resolution, after [1].
        [1] M. van Heel, and M. Schatz, "Fourier shell correlation threshold criteria," Journal of Structural Biology 151, 250-262 (2005)

## MRC stack Functions  (FIBSEM_gs.py)
    analyze_mrc_stack_registration(mrc_filename, **kwargs)
        Read MRC stack and analyze registration - calculate NSAD, NCC, and MI.
    show_eval_box_mrc_stack(mrc_filename, **kwargs)
        Read MRC stack and display the eval box for each frame from the list.
    bin_crop_mrc_stack(mrc_filename, **kwargs)
        Bins and crops a 3D mrc stack along X-, Y-, or Z-directions and saves it into MRC or HDF5 format
    plot_cross_sections_mrc_stack(mrc_filename, **kwargs)
        Read MRC stack and plot the ortho cross-sections.
    destreak_mrc_stack_with_kernel(mrc_filename, destreak_kernel, data_min, data_max, **kwargs)
        Read MRC stack, destreak the data by performing FFT, multiplying it by kernel, and performing inverse FFT, and save it.
    smooth_mrc_stack_with_kernel(mrc_filename, smooth_kernel, data_min, data_max, **kwargs)
        Read MRC stack, smooth the data by performing 2D-convolution with smooth_kernel, and save the data.
    destreak_smooth_mrc_stack_with_kernels(mrc_filename, destreak_kernel, smooth_kernel, data_min, data_max, **kwargs)
        Read MRC stack, apply FFT de-streaking and 2D-convolution smoothing in a single pass, and save it.
    merge_tiff_files_mrc_stack(fls_tiff, **kwargs)
        Bins and crops a stack tiff files (frames) along X-, Y-, or Z-directions and saves them into MRC or HDF5 file.
    mrc_stack_estimate_resolution_blobs_2D(mrc_filename, **kwargs)
        Estimate transitions in the images inside mrc_stack, uses select_blobs_LoG_analyze_transitions(frame_eval, **kwargs).
    mrc_stack_plot_2D_blob_examples(results_xlsx, **kwargs)
        Generates a figure with blob examples based on xlsx file created by mrc_stack_estimate_resolution_blobs_2D.

## TIF stack Functions  (FIBSEM_gs.py)
    analyze_tif_stack_registration(tif_filename, **kwargs)
        Read TIF stack and analyze registration - calculate NSAD, NCC, and MI.
    show_eval_box_tif_stack(tif_filename, **kwargs)
        Read TIF stack and display the eval box for each frame from the list.

## TIF to OME-ZARR Conversion Functions  (tif_stack_to_zarr.py)
    tif_stack_to_zarr(tif_files, output_zarr_path, client=None, **kwargs)
        Main entry point. Convert an ordered list of TIF files into an OME-ZARR (OME-NGFF v0.4)
        store, parallelised over a Dask client. Each (Z-slab, Y-strip) pair is one independent
        task that reads only the needed rows via tifffile.memmap, so per-worker RAM stays bounded.
        After s0 is written, downsampled pyramid levels (s1, s2, …) are built one chunk per
        Dask task. Output is compatible with Neuroglancer (zarr2:// source).
    create_zarr_store(output_zarr_path, nz, ny, nx, dtype, **kwargs)
        Create an empty OME-ZARR v2 store with all pyramid levels (s0, s1, …) pre-allocated and
        OME-NGFF v0.4 multiscales metadata written.
    write_ome_zarr_metadata(root_store, n_levels, **kwargs)
        Write OME-NGFF v0.4 multiscales metadata (paths 's0','s1',…) with per-level scale and
        translation coordinate transformations. Compatible with Neuroglancer.
    write_strip_to_zarr(output_zarr_path, tif_files, z_start, z_end, y_start, y_end, **kwargs)
        Worker function that reads a Y-strip [y_start, y_end) from TIF files [z_start, z_end)
        via tifffile.memmap and writes the resulting sub-block into a zarr level. Used as the
        unit of parallel work in tif_stack_to_zarr; safe to run on multiple workers concurrently
        because every task writes a non-overlapping region.
    finalize_pyramid(output_zarr_path, n_pyramid_levels, downsample_factor, **kwargs)
        Build downsampled pyramid levels (s1, s2, …) from s0 in an existing OME-ZARR store.
        One independent Dask task per output zarr chunk, so no large graph is serialised to the
        scheduler.
    rechunk_s0(zarr_path, chunk_z, chunk_y, chunk_x, client=None, **kwargs)
        Rechunk the s0 array of an OME-ZARR store in place via a temporary store.  Useful when
        s0 was written with chunk_z=1 (for safe concurrent writes) and needs to be converted to
        the target chunking for downstream use. Each chunk copy is one Dask task; peak extra
        disk use is ~1× the size of s0.
    convert_ome_zarr_v2_to_v3(src_path, dst_path, client=None, **kwargs)
        Convert an OME-ZARR v2 store to ZARR v3 with sharding, optional axis reordering
        (e.g. ZYX → XYZ), an F-order TransposeCodec on the inner chunks, and a configurable
        compressor (zstd / blosc / gzip). All pyramid levels in the source are converted; one
        Dask task per output shard keeps the task graph small. Returns
        {"dst": zarr.Group, "dst_path": str, "neuroglancer_link": str}.
        Default chunk_size=(32,32,32), shard_size=(1024,1024,1024), axis_order='xyz',
        transpose_codec=True, compression='zstd'. Requires zarr ≥ 3.0.
    generate_neuroglancer_link(zarr_path, **kwargs)
        Build a Neuroglancer URL for a local or remote OME-ZARR store. Pass zarr_format=2 (default,
        emits "|zarr2:") for a v2 store, or zarr_format=3 (emits "|zarr3:") for a v3 store.
        Optional display_axes_order (e.g. ["x","y","z"]) controls Neuroglancer's display dim order.

## Helper Functions for analysis of transformation matrix produced by FiJi-based workflow  (FIBSEM_gs.py)
    read_transformation_matrix_from_xf_file(xf_filename)
        Reads transformation matrix created by FiJi-based workflow from *.xf file.
    analyze_transformation_matrix(transformation_matrix, xf_filename)
        Analyzes the transformation matrix created by FiJi-based workflow.

## Mosaic / Montage Helper Functions  (FIBSEM_mosaic_dataset_gs.py)
    build_weight_array(shape, **kwargs)
        Build a 2D weight array (e.g. cosine taper) used for blending overlapping tiles when
        assembling a montage.
    split_translation_int_fract(transformation_matrix)
        Split a transformation matrix into a large integer-pixel shift plus a small fractional
        residual transformation. The integer part can be applied by indexing (no resampling),
        leaving only the small residual to be handled with sub-pixel interpolation.
    combine_deformation_fields(DF1, DF2, interpolation=cv2.INTER_LINEAR)
        Compose two deformation fields: DFjoint = DF2 ∘ DF1 (apply DF1 first, then DF2).
    transform_tile(tile_params, deformation_field, **kwargs)
        Apply the full per-tile transformation chain (left_crop → nonlinear deformation field
        → affine transformation matrix) and return the warped tile, ready to be added to a
        montage.
    remap_tile(img, deformation_field, **kwargs)
        Wrapper around cv2.remap that works around its SHRT_MAX (32 767 px) image-size limit
        by tiling the input internally. Used by transform_tile to apply deformation fields to
        large mosaic tiles.
    overlay_montage_grid(ax, montage_object, **kwargs)
        Overlay tile-boundary lines on an existing matplotlib axis showing a montage image –
        useful for visually inspecting tile placement and overlap.
    find_Transform_ECC(img1, img2, **kwargs)
        Determine the 2D transformation between two images using cv2.findTransformECC, run only
        on the overlapping bands of the two images (much faster than running on the full
        images).  Used for tile-pair alignment when SIFT keypoints are scarce.
    find_Transform_ECC_DASK(params, deformation_field)
        Dask-friendly wrapper of find_Transform_ECC. The deformation field is passed once as a
        shared_data future since it is the same for every tile pair.
    assemble_layer(params, deformation_field, **kwargs)
        Worker function that assembles a single mosaic layer (one Z-pane) from per-tile
        transformation matrices. Called by assemble_layer_mosaic and save_stack.
    compute_tile_overlap_intensities(params)
        Dask worker function for compute_overlap_intensity_ratios. Loads one tile and
        computes mean/percentile across one or more ROI sub-regions of it, returning a
        {roi_id: value} dict so that the parent gathers per-pair stats with each tile
        read at most once.

## Mosaic Reporting Functions  (FIBSEM_mosaic_dataset_gs.py)
    generate_report_mill_rate_montage_xlsx(Mill_Rate_Data_xlsx, **kwargs)
        Generate a report plot of mill-rate evaluation from a montage XLSX summary file.
    generate_report_mill_rate_montage_parquet(Mill_Rate_Data_parquet, **kwargs)
        Same report, reading the montage summary from a Parquet file.
    generate_report_SEM_param_mosaic_stack_xlsx(FIBSEM_Data_xlsx, **kwargs)
        Generate a report plot of SEM parameters (working distance, EHT, scan rate, etc.) vs
        frame, across the whole mosaic stack.
    generate_report_SEM_param_mosaic_stack_parquet(FIBSEM_Data_parquet, **kwargs)
        Same report, reading from a Parquet file.
    generate_report_SEM_param_mosaic_layer_xlsx(FIBSEM_Data_xlsx, **kwargs)
        Generate a report plot of SEM parameters per mosaic layer.
    generate_report_SEM_param_mosaic_layer_parquet(FIBSEM_Data_parquet, **kwargs)
        Same report, reading from a Parquet file.
    generate_report_data_minmax_montage_parquet(minmax_parquet_file, **kwargs)
        Generate a report plot of per-frame data Min/Max values from a montage Parquet file.
    analyze_minmax_outliers_montage_parquet(minmax_parquet_file, **kwargs)
        Detect outlier frames (anomalous Min/Max) from a montage Parquet file and emit a report.
    generate_outliers_report(outliers, **kwargs)
        Generate a quick summary figure (and optional thumbnails) of outlier tiles flagged by any
        upstream detector.

## Helper Functions for Results Presentation  (FIBSEM_gs.py)
    read_kwargs_xlsx(file_xlsx, kwargs_sheet_name, **kwargs)  [in FIBSEM_help_functions_gs.py]
        Reads (SIFT processing) kwargs from XLSX file and returns them as dictionary.
    generate_report_mill_rate_xlsx(Mill_Rate_Data_xlsx, **kwargs)
        Generate Report Plot for mill rate evaluation from XLSX spreadsheet file.
    generate_report_mill_rate_parquet(Mill_Rate_Data_parquet, **kwargs)
        Generate Report Plot for mill rate evaluation from Parquet file.
    generate_report_ScanRate_EHT_xlsx(ScanRate_EHT_Data_xlsx, **kwargs)
        Generate Report Plot for Scan Rate and EHT from XLSX spreadsheet file.
    generate_report_ScanRate_EHT_parquet(ScanRate_EHT_Data_parquet, **kwargs)
        Generate Report Plot for Scan Rate and EHT from Parquet file.
    generate_report_FOV_center_shift_xlsx(FOV_center_shift_xlsx, **kwargs)
        Generate Report Plot for FOV center shift from XLSX spreadsheet file.
    generate_report_FOV_center_shift_parquet(FOV_center_shift_parquet, **kwargs)
        Generate Report Plot for FOV center shift from Parquet file.
    generate_report_data_minmax_xlsx(minmax_xlsx_file, **kwargs)
        Generate Report Plot for data Min-Max from XLSX spreadsheet file.
    generate_report_data_minmax_parquet(minmax_parquet_file, **kwargs)
        Generate Report Plot for data Min-Max from Parquet file.
    generate_report_transf_matrix_from_xlsx(transf_matrix_xlsx_file, **kwargs)
        Generate Report Plot for Transformation Matrix from XLSX spreadsheet file.
    generate_report_transf_matrix_details(transf_matrix_bin_file, *kwarrgs)
        Generate a detailed breakdown plot of the transformation matrix components from the
        saved binary transformation-matrix file.
    generate_report_from_xls_registration_summary(file_xlsx, **kwargs)
        Generate Report Plot for FIB-SEM data set registration from XLSX spreadsheet file.
    plot_registrtion_quality_xlsx(data_files, labels, **kwargs)
        Read and plot together multiple registration quality summaries (generated by the FIBSEM_dataset.transform_and_save method or by analyze_mrc_stack_registration function).


## class FIBSEM_frame  (FIBSEM_gs.py)
    A class representing single FIB-SEM data frame. ©G.Shtengel 10/2021 gleb.shtengel@gmail.com.
    Contains the info/settings on a single FIB-SEM data frame and the procedures that can be performed on it.

    Attributes (only some more important are listed here):
    ----------
    fname : str
        filename of the individual data frame
    header : str
        1024 bytes - header
    FileVersion : int
        file version number
    ChanNum : int
        Number of channels
    EightBit : int
        8-bit data switch: 0 for 16-bit data, 1 for 8-bit data
    ScalingS : 2D array of floats
        scaling parameters allowing to convert I16 data into actual electron counts 
    Sample_ID : str
        Sample_ID
    Notes : str
        Experiment notes
    DetA : str
        Detector A name
    DetB : str
        Detector B name ('None' if there is no Detector B)
    XResolution : int
        number of pixels - frame size in horisontal direction
    YResolution : int
        number of pixels - frame size in vertical direction

    Methods:
    ----------
    print_header()
        Prints a formatted content of the file header.
    display_images()
        Display auto-scaled detector images without saving the figure into the file.
    save_images_jpeg(**kwargs)
        Display auto-scaled detector images and save the figure into JPEG file (s).
    save_images_tif(images_to_save = 'Both')
        Save the detector images into TIF file (s).
    get_image_min_max(image_name = 'ImageA', thr_min = 1.0e-4, thr_max = 1.0e-3, nbins=256, disp_res = False)
        Calculates the data range of the EM data.
    RawImageA_8bit_thresholds(thr_min = 1.0e-3, thr_max = 1.0e-3, data_min = -1, data_max = -1, nbins=256)
        Convert the Image A into 8-bit array.
    RawImageB_8bit_thresholds(thr_min = 1.0e-3, thr_max = 1.0e-3, data_min = -1, data_max = -1, nbins=256)
        Convert the Image B into 8-bit array.
    save_snapshot(**kwargs)
        Builds an image that contains both the Detector A and Detector B (if present) images as well as a table with important FIB-SEM parameters.
    analyze_noise_ROIs(Noise_ROIs, Hist_ROI ,**kwargs)
        Analyses the noise statistics in the selected ROI's of the EM data. (Calls Single_Image_Noise_ROIs(img, Noise_ROIs, Hist_ROI, **kwargs)). This function is somewhat obsolete. When possible – use a method analyze_noise_statistics(**kwargs), which calls Single_Image_Noise_Statistics(img, **kwargs). That is a more powerful and accurate way of analysing the noise distribution.
    analyze_noise_statistics(**kwargs)
        Analyses the noise statistics of the EM data image. (Calls Single_Image_Noise_Statistics(img, **kwargs)).
    analyze_SNR_autocorr(**kwargs)
        Estimates SNR using auto-correlation analysis of a single image. (Calls Single_Image_SNR(img, **kwargs)).
    show_eval_box(**kwargs)
        Show the box used for evaluating the noise.
    determine_field_fattening_parameters(**kwargs)
        Perfrom 2D polynomial fit (calls Perform_2D_fit(Img, estimator, **kwargs)) and determine the field-flattening parameters.
    flatten_image(**kwargs)
        Flatten the image(s). Image flattening parameters must be pre-determined (determine_field_fattening_parameters).
    flatten_image_fast(**kwargs)
        Flatten the image(s) from the stored polynomial coefficients, without building
        full-resolution correction arrays. Faster and lower-memory than flatten_image.
    pad_and_save(**kwargs)
        Pad FIBSEM frame and re-save.


## class FIBSEM_dataset  (FIBSEM_gs.py)
    A class representing a FIB-SEM data set. ©G.Shtengel 10/2021 gleb.shtengel@gmail.com.
    Contains the info/settings on the FIB-SEM dataset and the procedures that can be performed on it.

    Attributes:
    ----------
    fls : array of str
        filenames for the individual data frames in the set
    data_dir : str
        data direcory (path)
    Sample_ID : str
            Sample ID
    ftype : int
        file type (0 - Shan Xu's .dat, 1 - tif)
    fnm_reg : str
        filename for the final registed dataset
    thr_min : float
        CDF threshold for determining the minimum data value. Default 1e-3.
    thr_max : float
        CDF threshold for determining the maximum data value. Default 1e-3.
    nbins : int
        number of histogram bins for building the PDF and CDF
    U8_conversion : str
        Range selection for U8 conversion. Options are: 'global', 'sliding', and 'local'. Default is 'local'.
    SIFT_nfeatures : int
        SIFT libary default is 0. The number of best features to retain.
        The features are ranked by their scores (measured in SIFT algorithm as the local contrast)
    SIFT_nOctaveLayers : int
        SIFT libary default  is 3. The number of layers in each octave.
        3 is the value used in D. Lowe paper. The number of octaves is computed automatically from the image resolution.
    SIFT_contrastThreshold : double
        SIFT libary default  is 0.04. The contrast threshold used to filter out weak features in semi-uniform (low-contrast) regions.
        The larger the threshold, the less features are produced by the detector.
        The contrast threshold will be divided by nOctaveLayers when the filtering is applied.
        When nOctaveLayers is set to default and if you want to use the value used in
        D. Lowe paper (0.03), set this argument to 0.09.
    SIFT_edgeThreshold : double
        SIFT libary default  is 10. The threshold used to filter out edge-like features.
        Note that its meaning is different from the contrastThreshold,
        i.e. the larger the edgeThreshold, the less features are filtered out
        (more features are retained).
    SIFT_sigma : double
        SIFT library default is 1.6.  The sigma of the Gaussian applied to the input image at the octave #0.
        If your image is captured with a weak camera with soft lenses, you might want to reduce the number.
    TransformType : object reference
        Transformation model used by SIFT for determining the transformation matrix from Key-Point pairs.
        Choose from the following options:
            ShiftTransform - only x-shift and y-shift
            XScaleShiftTransform  -  x-scale, x-shift, y-shift
            ScaleShiftTransform - x-scale, y-scale, x-shift, y-shift
            AffineTransform -  full Affine (x-scale, y-scale, rotation, shear, x-shift, y-shift)
            RegularizedAffineTransform - full Affine (x-scale, y-scale, rotation, shear, x-shift, y-shift) with regularization on deviation from ShiftTransform
    l2_matrix : 2D float array
        matrix of regularization (shrinkage) parameters
    targ_vector = 1D float array
        target vector for regularization
    solver : str
        Solver used for SIFT ('RANSAC' or 'LinReg')
    drmax : float
        In the case of 'RANSAC' - Maximum distance for a data point to be classified as an inlier.
        In the case of 'LinReg' - outlier threshold for iterative regression
    max_iter : int
        Max number of iterations in the iterative procedure above (RANSAC or LinReg)
    BFMatcher : boolean
        If True, the BF Matcher is used for keypont matching, otherwise FLANN will be used
    save_matches : boolean
        If True, matches will be saved into individual files
    save_res_png  : boolean
        Save PNG images of the intermediate processing statistics and final registration quality check
    dtp : Data Type
        Python data type for saving. Deafult is int16, the other option currently is uint8.
    zbin_factor : int
        Bbinning factor in z-direction (milling direction). Data will be binned when saving the final result. Default is 1
    eval_metrics : list of str
            list of evaluation metrics to use. default is ['NSAD', 'NCC', 'NMI', 'FSC']
    fnm_types : list of strings
            File type(s) for output data. Options are: ['h5', 'mrc'].
            Defauls is 'mrc'. 'h5' is BigDataViewer HDF5 format, uses npy2bdv package. Use empty list if do not want to save the data.
    flipY : boolean
        If True, the registered data will be flipped along Y-axis when saved. Default is False.
    preserve_scales : boolean
        If True, the cumulative transformation matrix will be adjusted using the settings defined by fit_params below.
    fit_params : list
        Example: ['SG', 501, 3]  - perform the above adjustment using Savitzky-Golay (SG) filter with parameters - window size 501, polynomial order 3.
        Other options are:
            ['LF'] - use linear fit with forces start points Sxx and Syy = 1 and Sxy and Syx = 0
            ['PF', 2]  - use polynomial fit (in this case of order 2)
    int_order : int
        The order of interpolation (when transforming the data).
            The order has to be in the range 0-5:
                0: Nearest-neighbor
                1: Bi-linear (default)
                2: Bi-quadratic
                3: Bi-cubic
                4: Bi-quartic
                5: Bi-quintic
    subtract_linear_fit : [boolean, boolean]
        List of two Boolean values for two directions: X- and Y-.
        If True, the linear slopes along X- and Y- directions (respectively)
        will be subtracted from the cumulative shifts.
        This is performed after the optimal frame-to-frame shifts are recalculated for preserve_scales = True.
    pad_edges : boolean
        If True, the data will be padded before transformation to avoid clipping.
    ImgB_fraction : float
            fractional ratio of Image B to be used for constructing the fuksed image:
            ImageFused = ImageA * (1.0-ImgB_fraction) + ImageB * ImgB_fraction
    evaluation_box : list of 4 int
            evaluation_box = [top, height, left, width] boundaries of the box used for evaluating the image registration.
            if evaluation_box is not set or evaluation_box = [0, 0, 0, 0], the entire image is used.

    Methods:
    ----------
    SIFT_evaluation(eval_fls = [], **kwargs)
        Evaluate SIFT settings and perfromance of few test frames (eval_fls = [], **kwargs).
    convert_raw_data_to_tif_files(**kwargs)
        Convert binary ".dat" files into ".tif" files.
    evaluate_FIBSEM_statistics(**kwargs)
        Evaluates parameters of FIBSEM data set (data Min/Max, Working Distance, Milling Y Voltage, FOV center positions).
    extract_keypoints(**kwargs)
        Extract Key-Points and Descriptors.
    determine_transformations(**kwargs)
        Determine transformation matrices for sequential frame pairs.
    process_transformation_matrix(**kwargs)
        Calculate cumulative transformation matrix.
    calculate_residual_deformation_fields(**kwargs)
        Calculates residual deformation fields for transformation IN ADDITION to that determined by transformation_matrix (above).
    save_parameters(**kwargs)
        Save transformation attributes and parameters (including transformation matrices).
    check_for_nomatch_frames(thr_npt, **kwargs)
        Check for frames with low number of Key-Point matches, exclude them and re-calculate the cumulative transformation matrix.
    transform_and_save(**kwargs)
        Transform the frames using the cumulative transformation matrix and save the data set into .mrc file.
    show_eval_box(**kwargs)
        Show the box used for evaluating the registration quality.
    estimate_SNRs(**kwargs)
        Estimate SNRs in Image A and Image B based on single-image SNR calculation.
    evaluate_ImgB_fractions(ImgB_fractions, frame_inds, **kwargs)
        Calculate NCC and SNR vs Image B fraction over a set of frames.
    estimate_resolution_blobs_2D(**kwargs)
        Estimate transitions in the image, uses select_blobs_LoG_analyze_transitions(**kwargs).


## class FIBSEM_mosaic_dataset  (FIBSEM_mosaic_dataset_gs.py)
    A class representing a stack of FIB-SEM mosaics (montages) - multiple z-panes consisting of multiple tiles.
    Contains the info/settings on the FIB-SEM montage and the procedures that can be performed on it.
    ©G.Shtengel 01/2026 gleb.shtengel@gmail.com.

    Attributes:
    ----------
    Mostly the same as for class FIBSEM_dataset.
    Unique Attributes:
    data_dir : str
        Data directory (path).
    fnm_mosaic_stack : str
        Filename for registered mosaic stack.
    shape : tuple of two int (self.ny_tiles, self.nX_tiles)
    ny_tiles : int
        # of rows per layer (# of tiles along Y-axis)
    nx_tiles : int
        # of columns per layer(# of tiles along X-axis)
    nz_tiles: int
        # of layers (# of tiles along Z-axis)
    intralayer_weight : float, default 1.0
        Weight for pairwise constraints within a single Z-layer.
    interlayer_weight : float, default 100.0
        Weight for pairwise constraints for tiles between adjacent Z-layers.(100–10000 typical).
    add_reverse_edges : bool, default False
        If True, adds both (i->j) and (j->i) with same weight (increases robustness).
    TPM : int
        Tiles per mFOV for hexagonal MSEM layouts. Default 91.
    avg_disp : (TPM, 2) float array
        Canonical hexagonal mFOV displacement pattern, stored by check_mfov_hexagonal_pattern.
    tile_I0s : 2D float array (nz_tiles, n_tiles_per_layer)
        Per-tile dark-count offset.
    tile_scales : 2D float array (nz_tiles, n_tiles_per_layer)
        Per-tile multiplicative intensity scale factor from solve_intensity_normalization.
    bad_intensity_tiles : 2D bool array (nz_tiles, n_tiles_per_layer)
        Tiles flagged by flag_bad_intensity_tiles (blank / dark / corrupt frames). Ignored by the
        intensity solve and the intensity report.
    _last_connectivity : dict
        Summary of the most recent connectivity check in the position solve: n_main_tiles,
        n_island_tiles, n_islands, n_no_pair_tiles.

    Methods:
    ----------
    find_tile_pairs(layer_id, tile_id, **kwargs)
        Identify intra-layer and inter-layer tile pairs that share an overlap region for a given
        layer / tile set. Used as input to transformation determination and to bundle solving.
    compute_index_pairs_and_geometry(**kwargs)
        Compute all FirstPixels-derived geometry: neighbor index_pairs, per-pair overlap
        bounds/areas, montage size, and the weighted constraint matrix A_csr. Called during
        init and whenever FirstPixels change.
    save_parameters(**kwargs)
        Save transformation attributes and parameters (including transformation matrices).
    evaluate_FIBSEM_statistics(**kwargs)
        Evaluates parameters of FIBSEM data set (data Min/Max, Working Distance, Milling Y Voltage, FOV center positions).
    generate_I0_SNR_report(**kwargs)
        Report plot of per-tile I0 (dark count) and SNR across the stack.
    generate_intensity_report(**kwargs)
        Report plot of per-tile mean/percentile intensities across the stack; optionally
        rescales tile_scales. Tiles flagged in bad_intensity_tiles are left out of the curves,
        the layer averages and the rescaling (exclude_bad_tiles=False to include them).
    compute_frame_intensity_ratios(**kwargs)
        Required precondition for solve_intensity_normalization(method='mean'/'percentile').
    extract_keypoints(**kwargs)
        Extract Key-Points and Descriptors.
    determine_interlayer_FirstPixel_drifts(test_tile_ids, **kwargs)
        Estimate (and optionally remove) inter-layer FirstPixels drifts from composite SIFT
        key-point clouds, so each Z-layer's tiles are placed consistently before solving.
    analyze_kpt_statistics(**kwargs)
        Report per-tile-pair keypoint match statistics produced by extract_keypoints /
        determine_transformations_SIFT (counts, residual errors, drop reasons).
    histogram_valid_matches_per_tile(**kwargs)
        Histogram of valid SIFT pair-connections (edges) per tile; report tiles with zero or
        exactly one valid match.
    plot_matches_per_tile(**kwargs)
        Plot 2D maps of the number of SIFT matches per tile, flagging low-connectivity tiles.
    determine_transformations_SIFT(**kwargs)
        Determine transformation matrices for frame pairs using SIFT.
    SIFT_evaluation(index_pair, **kwargs)
        Evaluate SIFT performance on a given index_pair.
    ECC_evaluation(index_pair, **kwargs)
        Evaluate ECC performance on a given index_pair.
    determine_transformations_ECC(**kwargs)
        Determine transformation matrices for frame pairs using ECC. Uses find_Transform_ECC(img1, img2, **kwargs).
    compute_solved_pair_overlap_bounds(**kwargs)
        Public post-solve helper.
    compute_overlap_intensity_ratios(**kwargs)
        Required for method='overlap_mean'/'overlap_percentile'.
    compute_detector_target_intensity_ratios(**kwargs)
        Required for intensity normalization when using target_damp > 0.
        Optionally plots per-Z-layer detector intensity trends, which reveal when the single global ratio is a poor target.
    solve_stack_stitching(**kwargs)
        Solve mosaic stack stitching (perform bundle optimization). Methods: 'ECC', 'SIFT',
        'SIFT-ECC', 'SIFT-Affine' (full per-tile affine from all inlier keypoint matches).
        replace_unconstrained_tiles (default True) gives tiles with no valid constraint their
        canonical mFOV-hexagon positions instead of their initialised defaults.
        connectivity_check (default True): only tiles in the largest connected component of the
        valid-pair graph (intra- and inter-layer pairs, whole stack) define the global shift and the
        mFOV centers; tiles in small islands are treated as unconstrained, because an isolated
        group would otherwise be placed at the center of the mosaic. mFOVs with no valid tile at
        all are placed from the nearest orphan_neighbors (default 6) mFOVs of the same layer that
        have solved tiles, using the nominal spacing between them. Set connectivity_check=False for
        the previous behavior.
    analyze_solve_residuals(**kwargs)
        Analyze per-pair residual errors from the most recent stack solve, flag outlier pairs
        (robust MAD test), and optionally invalidate them in place for a re-solve. Can split
        intra-layer residuals into horizontal and vertical, and exclude tiles flagged elsewhere.
    check_mfov_hexagonal_pattern(**kwargs)
        Validate the hexagonal mFOV tile layout (MSEM) from FirstPixels or tr_matr; report
        tiles deviating from the canonical hex pattern.
    replace_tiles_with_canonical_mfov_positions(outliers=None, **kwargs)
        Overwrite tr_matr translations of the selected tiles with their canonical mFOV-hexagon
        positions. With outliers=None, targets every tile that takes part in no valid pair.
        By default (connectivity_check=True) tiles outside the main connected component do not
        contribute to the mFOV-center estimate; an explicit tile_valid_flat mask overrides this, and
        orphan mFOVs are placed from neighbouring mFOVs (orphan_neighbors).
    invalidate_pairs_for_tiles(outliers, **kwargs)
        Invalidate the pairwise constraints involving a set of outlier tiles, so a subsequent
        solve_stack_stitching() drops them. Accepts outliers from any detector in this class.
    restore_transformation_valid(**kwargs)
        Undo invalidate_pairs_for_tiles from its snapshot.
    get_interlayer_pairs_mask(tile_indices)
        Boolean mask over constraint rows selecting the inter-layer pairs involving given tiles.
    recalculate_FirstPixels_from_tr_matr(update=True, round_to_int=False)
        Recompute FirstPixels from the current tr_matr translations.
    solve_intensity_normalization(**kwargs)
        Solve a global per-tile multiplicative scale factor so that overlapping tile
        regions match in intensity across the whole stack. Five methods, each consuming
        pre-computed intensity ratios:
            'SIFT'                - matched-keypoint intensities (requires determine_transformations_SIFT)
            'mean' / 'percentile' - whole-frame stats (requires compute_frame_intensity_ratios)
            'overlap_mean' / 'overlap_percentile' - per-pair overlap-ROI stats (requires compute_overlap_intensity_ratios)
        Optional regularization: 
            - tikhonov_damp (per-tile L2 toward 1.0)
            - target_damp (per-pair L2 toward detector-prior ratios from compute_detector_target_intensity_ratios)
            - anchor_damp (per-tile L2 toward each tile's own measured whole-frame log-intensity — Z-local and detector-aware).
        Robustness controls:
            - ratio_range (default (0.25, 4.0), None disables): pairs whose intensity ratio is outside
              the range are dropped from the solve (dark / blank overlaps give ratios like 0.0003 or 3500).
            - exclude_bad_tiles (default True): if flag_bad_intensity_tiles() has been run, pairs touching
              flagged tiles are dropped, flagged tiles get no anchor row, and after the solve their scale is
              set to the median scale of the good tiles of the same layer.
            - bad_tile_fill ('layer' default, or 'sfov'): reference group for that median. 'sfov' uses the good
              tiles of the same layer with the same tile index within the mFOV (tile % TPM, i.e. same detector);
              an SFOV with no good tile in the layer falls back to the layer median.
            - fill_bad_tile_I0s (default False): also replace flagged tiles' I0 in self.tile_I0s with the same
              median rule. Originals are kept in self.tile_I0s_original and every call starts from them
              (set tile_I0s_original = None after recomputing I0s).
    flag_bad_intensity_tiles(**kwargs)
        Flag tiles with anomalous whole-frame intensity (dmeans - I0 non-positive, or deviating by more
        than log_thr = 0.25 in ln from the same tile in +/- half_window = 3 neighbouring layers, after
        removing the layer-wide median deviation so that uniform per-layer gain changes are not flagged).
        Stores the result in self.bad_intensity_tiles. Requires evaluate_FIBSEM_statistics() and
        generate_I0_SNR_report() (tile_I0s).
    generate_transformation_report(**kwargs)
        Generate Report Plot for transformation summary. 
        plot_traces selects whether the drawn traces include common-mode layer drift ('shifted', default) or match the detection metric ('deviation').
    assemble_layer_mosaic(layer_id, **kwargs)
        Assemble layer mosaic based on transformation matrices for each tile.
        Options to save snapshot, save mosaic as FIBSEM_frame (dat file) or save images as JPG or PNG.
    determine_mosaic_flattening_parameters(**kwargs)
        Perform a 2D polynomial fit to characterise per-tile detector non-uniformity.
        (analogous to FIBSEM_frame.determine_field_fattening_parameters but at the mosaic level).
    flatten_layer_mosaic(layer_mosaics, **kwargs)
        Apply previously-determined flattening parameters to assembled layer mosaics.
    save_stack(**kwargs)
        Assemble all layers based on transformation matrices for each tile and save them into stack.
    save_stack_zarr3(**kwargs)
        Assemble and save the registered stack as a multiscale OME-ZARR v3 (sharded) store
        with a Neuroglancer link.
