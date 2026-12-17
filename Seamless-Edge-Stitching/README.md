# OpenCV Implementation of Seamless Image Stitching using the Fast Marching Method
**Project Owner:** Mia Good \
**Course:** CSS 587, University of Washington Bothell \

**Original Authors:** W. Pan, A. Li, Y. Wu, Z. Deng, and X. Liu \
**Original Paper Title:** Research on seamless image stitching based on fast marching method
https://ietresearch.onlinelibrary.wiley.com/doi/epdf/10.1049/ipr2.12925 

This program stitches two overlapping images into one image. It reimplements the method of Pan et al. in C++ with OpenCV. The program finds a seam through the overlap of the two images using a cost map and the fast marching method, optimizes the seam, and blends the images along the seam with Poisson blending.


## An overall rough flow of the program is as follows:

- Detect features in 2 images using SIFT
- Estimate a homography with RANSAC
- Warp the images onto the same plane
- Find the boundaries of each warped image
- Find the cross points of the images, these are the seam's start and end
- Using the image boundaries, the region where the images overlap is extracted from both images
- The feature maps (color, edge, texture, saliency) are computed using the cropped pair of images. 
	- Color uses the Euclidean RGB distance between the two images at each pixel
	- Edge merges the left and right edge maps per pixel by taking the maximum.
	- Texture takes the per-pixel difference between the left and right texture components
	- Saliency merges the left and right saliency maps per pixel by taking the maximum.
- Combine the 4 feature maps into a weighted cost map using weight coefficients
- Build the potential field from the starting seam point with FMM, use the weight map as the cost
- Extract the full minimum-cost seamline from the field (gradient descent)
- Perform a seamline path optimization: evaluate, truncate, resolve.
- Fuse the images along the seamline with Poisson fusion

## Requirements
- C++17 compiler (developed with Visual Studio on Windows)
- OpenCV 4.11 with the contrib modules (the `saliency` module is required)
- OpenCV modules used: `core`, `imgproc`, `imgcodecs`, `highgui`, `features2d`, `calib3d`, `photo`, `saliency`

## Build
1. Create a Visual Studio C++ console project and add all `.h` and `.cpp` files.
2. Set the C++ language standard to ISO C++17 for all configurations (Project Properties > C/C++ > Language). The program uses `std::filesystem`.
3. Add the OpenCV include and library directories and link the OpenCV libraries for the build configuration.
4. Add the provided image dataset or your own images to test.
5. To match the run times reported in the paper the project should be built and run in Release.

## Folders
- `InputImages/` holds the input images. It must be in the working directory.
- `OutputImages/` holds the results. It is created by the program if it does not exist.

The nine test pairs from Pan et al. are listed in `Main.cpp`:

| Pair | Left image | Right image |
|---|---|---|
| a | 067.jpg | 068.jpg |
| b | 023.jpg | 024.jpg |
| c | 013.jpg | 014.jpg |
| d | 029.jpg | 030.jpg |
| e | 055.jpg | 056.jpg |
| f | 059.jpg | 060.jpg |
| g | 039.jpg | 040.jpg |
| h | 002.png | 003.png |
| i | 020.png | 021.png |

## Usage

Run the program with no arguments. By default, it stitches the pair set by `LEFT_PATH` and `RIGHT_PATH` at the top of `Main.cpp`, displays the result, and saves it to `OutputImages/default/output.jpg`. Press any key to close the window.

Other runs are turned on by uncommenting lines at the end of `main()`:

- `stitchPairs(pairNames, leftPaths, rightPaths)` stitches every pair in the lists and saves each result to `OutputImages/<pair name>/output.jpg`.
- `runTests({ "test" }, { LEFT_PATH }, { RIGHT_PATH })` runs the tests on the default pair.
- `runTests(pairNames, leftPaths, rightPaths)` runs the tests on every pair in the lists.

The tests save their images to `OutputImages/<pair name>/` and write seam quality and timing results for every pair to `OutputImages/results.csv`. To also save the feature maps, cost map and potential field, uncomment `testFeatures` in `runTests()`.

The left image of each pair is warped onto the right image's frame. Each pair must be listed with the left image first.

## Files

| File | Contents |
|---|---|
| `Main.cpp` | Program entry point. Loads images, stitches one or more pairs, and runs the tests. |
| `ImageAligner.h/.cpp` | Aligns the images with SIFT matches and a RANSAC homography, places both on a shared canvas, and finds the overlap and the seam start and end points. |
| `CostMap.h/.cpp` | Builds the color, edge, texture and saliency feature maps and combines them into a weighted cost map. |
| `PotentialField.h/.cpp` | Builds the potential field over the cost map with the fast marching method. |
| `Seam.h/.cpp` | Extracts the seam from the potential field by gradient descent, evaluates it with SDSIM and MAE, and optimizes it. |
| `Blend.h/.cpp` | Joins the images along the seam and applies Poisson blending. |
| `Tests.h/.cpp` | Test functions that display and save the results of each stage, and a batch test that writes results to a CSV file. |

## Parameters

| Parameter | Value | Location |
|---|---|---|
| Truncation range | 15 seam points | `RANGE` in `Main.cpp` |
| Color window | 5 x 5 | `CostMap::calculateColorMap` |
| Lateral inhibition radius, standard deviation, strength | 3, 1.5, 0.8 | `CostMap::calculateEdgeMap` |
| TV-L1 lambda, iterations | 0.5, 30 | `CostMap::calculateTextureMap` |
| Threshold ratio alpha | 0.3 | `ALPHA` in `CostMap.h` |
| SSIM window | 35 x 35 | `Seam::calculateSDSIM` |
| Gradient descent step | 0.5 px | `Seam::extractSeam` |
| Poisson extension past the seam | 5 px | `Blend::blendPoisson` |

## Limitations

- The two image outlines must cross at exactly two points. Other pairs stop with an error message.
- Alignment uses a single global homography, so pairs with large parallax can show doubled objects in the overlap.
- The texture and saliency maps use TV-L1 denoising and fine-grained static saliency in place of the CLRP and GBVS methods of the original paper.

## Reference

[1] 