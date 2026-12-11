# Crop Image Segmentation with R-MCE and CHIO

A Python and MATLAB project that automatically selects intensity thresholds for segmenting crop and leaf images.

## Workflow

1. **Load the image.** Convert a crop or leaf image to grayscale and build its intensity histogram.
2. **Score candidate thresholds.** Recursive Minimum Cross Entropy (R-MCE) uses a lookup table of histogram moments to evaluate how well each candidate preserves intensity information.
3. **Search for thresholds.** The Coronavirus Herd Immunity Optimizer (CHIO) searches for thresholds with the lowest score.
4. **Inspect the result.** Apply the thresholds to create intensity classes and export the segmented image, histogram and convergence plot. The CLI reports PSNR, SSIM and runtime.

Summer research internship project by Abdul, Anish, Babitha and Challa Sriya, mentored by Dr. Arun Kumar Yadav.

## Run in Python

```sh
python -m pip install -r requirements.txt
python main.py
```

`python main.py` uses a built-in demo image. To use your own image, place it in `data/images/` and pass its path. Outputs go to `outputs/` by default. The [batch runner](run_experiments.py) compares threshold counts across a folder of images.

## MATLAB and comparison scripts

The [Colab notebook](notebooks/rmce_chio_colab.ipynb) runs the Python workflow on an uploaded image.

- [MATLAB demo](matlab/main_demo.m) implements R-MCE and CHIO. Set the input image path in the script and run it with Image Processing Toolbox.
- [Python comparison pipeline](run_pipeline.py) uses Lab lightness, Gaussian and bilateral filtering, and a grid search over threshold pairs. Place `WHEAT.jpg` or `BANANA_LEAVES.jpg` beside the script and run `python run_pipeline.py`. Results go to `results/`.
- [MATLAB validation script](matlab/FINAL_VALIDATION.m) runs the Lab and Gaussian comparison on a local wheat image.

## Project results

These images record example outputs from the comparison work. The original crop input images are required to reproduce them.

![Wheat image segmentation and preprocessing results](docs/results/wheat.png)

- [Banana-leaf segmentation](docs/results/banana-leaves.png)
- [MATLAB result](docs/results/matlab.png)
- [Method notes](docs/method_notes.md) and [references](docs/references.md)
