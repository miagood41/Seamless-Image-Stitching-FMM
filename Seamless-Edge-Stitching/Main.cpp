/*
* File:   Main.cpp
* Author: Mia Good
* 
* Purpose:      This program stitches two overlapping images into one image, using a seam
*               found through a fast marching potential field and blended together with 
*               Poisson blending.
* 
* Description:  Program entry point. Stitches the pair in LEFT_PATH and RIGHT_PATH and shows
*               the result. Also holds helpers to load images, stitch a pair, stitch several
*               pairs, run the tests, and save or display the output.
* 
* Assumptions:  Input images are in InputImages/ and OutputImages/ can be written to.
*               Each pair is listed left image first, and the two images overlap.
*
* Code Use:     Run with no arguments. Edit LEFT_PATH and RIGHT_PATH to choose the pair.
*               Uncomment stitchPairs or runTests in main to stitch or test the pairs in
*               pairNames, leftPaths and rightPaths.
*/

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>
#include "ImageAligner.h"
#include "Seam.h"
#include "Blend.h"
#include "Tests.h"
using namespace cv;
using std::vector;
using std::string;

// Images to stitch
const string LEFT_PATH  = "InputImages/039.jpg";
const string RIGHT_PATH = "InputImages/040.jpg";

// Number of seam points averaged when finding the truncation point
const int RANGE = 15;

/*
 * @brief Loads two color images
 *
 * @param file1 The file path of the first image.
 * @param file2 The file path of the second image.
 * @param img1  The first image.
 * @param img2  The second image.
 * @return      True if both images are loaded, false otherwise.
 * @pre         Both images exist at the given path.
 * @post        If true, img1 and img2 hold color images.
 */
bool loadImages(const string& file1, const string& file2, Mat& img1, Mat& img2)
{
	img1 = imread(file1, IMREAD_COLOR);
	img2 = imread(file2, IMREAD_COLOR);

	if (img1.empty() || img2.empty())
	{
		std::cout << "Error: An image could not be read or is empty."
			<< std::endl;
		return false;
	}

	return true;
}

/*
* @brief Stitches two images and returns the blended result. Runs alignment, seam finding,
*        seam evaluation, seam optimization and blending in order.
* 
* @param img1  The left image.
* @param img2  The right image.
* @return      The stitched image on a shared canvas.
* @pre         img1 and img2 are color images that overlap.
* @post        img1 and img2 are unchanged. 
*              Throws std::runtime_error or cv::Exception if a stage fails.
*/
Mat stitchPair(const Mat& img1, const Mat& img2)
{
	ImageAligner aligner(img1, img2);
	aligner.alignImages();

	Seam seamline(aligner.getLeftOverlap(), aligner.getRightOverlap(), aligner.getMask(),
		aligner.getSeamStart(), aligner.getSeamEnd());

	seamline.findSeam();
	seamline.evaluateSeam();
	seamline.optimizeSeam(RANGE);

	Blend blend(aligner.getLeftCanvas(), aligner.getRightCanvas(), aligner.getLeftImageMask(),
		aligner.getMask(), aligner.getROI(), aligner.getLeftCorners(), aligner.getRightCorners(),
		aligner.getOverlapCorners(), seamline.getSeam());

	blend.blendImages();

	return blend.getBlendedImage();
}

/*
* @brief Saves the stitched image to the given path, displays it and waits for
*        a key press.
* 
* @param img   The stitched image.
* @param path  The file path to save the image to.
* @pre         img is not empty.
* @post        Any missing folders in path are created and img is saved to path.
*              The image is displayed until a key is pressed.
*/
void outputStitched(const Mat& img, const string& path)
{
	std::filesystem::create_directories(std::filesystem::path(path).parent_path());
	imwrite(path, img);
	imshow("Output", img);
	waitKey(0);
}

/*
* @brief Stitches each image pair and saves the result to
*        OutputImages/<pair name>/output.jpg.
* @param pairNames   The name of each pair, used for its output folder.
* @param leftPaths   The file path of each pair's left image.
* @param rightPaths  The file path of each pair's right image.
* @pre               The three lists are the same length and list each pair in the same order.
* @post              Each result is saved.
*                    Each result is displayed until a key is pressed.
*                    Each failed pair has an error printed.
*/
void stitchPairs(const vector<string>& pairNames, const vector<string>& leftPaths,
	const vector<string>& rightPaths)
{
	for (int i = 0; i < (int)pairNames.size(); i++)
	{
		std::cout << "Pair " << pairNames[i] << std::endl;

		Mat img1, img2, output;
		if (!loadImages(leftPaths[i], rightPaths[i], img1, img2))
		{
			continue;
		}

		try
		{
			output = stitchPair(img1, img2);
		}
		catch (const std::runtime_error& e)
		{
			std::cout << "Stopped: " << e.what() << std::endl;
			continue;
		}
		catch (const cv::Exception& e)
		{
			std::cout << "OpenCV error: " << e.what() << std::endl;
			continue;
		}
		catch (const std::exception& e)
		{
			std::cout << "Error: " << e.what() << std::endl;
			continue;
		}

		outputStitched(output, "OutputImages/" + pairNames[i] + "/output.jpg");
	}
}

/*
* @brief Runs overlay and stitch tests on each image pair in the lists, then writes 
*        to the results CSV. The lists can hold a single pair or several pairs.
* 
* @param pairNames   The name of each pair, used for its output folder and CSV row.
* @param leftPaths   The file path of each pair's left image.
* @param rightPaths  The file path of each pair's right image.
* @pre               The three lists are the same length and list each pair in the same order.
* @post              Each pair's test images are saved to OutputImages/<pair name>/ and the
*                    results are written to OutputImages/results.csv.
*/
void runTests(const vector<string>& pairNames, const vector<string>& leftPaths,
	const vector<string>& rightPaths)
{
	for (int p = 0; p < (int)pairNames.size(); p++)
	{
		string outputFolder = "OutputImages/" + pairNames[p] + "/";
		std::cout << "Pair " << pairNames[p] << std::endl;

		//tests::testFeatures(leftPaths[p], rightPaths[p], outputFolder);
		tests::testOverlay(leftPaths[p], rightPaths[p], RANGE, outputFolder);
		tests::testStitch(leftPaths[p], rightPaths[p], RANGE, outputFolder);
	}

	tests::testResults(pairNames, leftPaths, rightPaths, RANGE, "OutputImages/results.csv");
}

/*
* @brief Stitches the pair in LEFT_PATH and RIGHT_PATH and shows the result.
* Holds the image pair lists used by stitchPairs and runTests.
* 
* @return      Returns 0 when the program finishes.
* @pre         LEFT_PATH and RIGHT_PATH name two overlapping color images.
* @post        The stitched result is saved to OutputImages/default/output.jpg and displayed.
*              If the pair fails, its error is printed.
*/
int main()
{
	// Default. Stitch a single pair of images in LEFT_PATH and RIGHT_PATH
	stitchPairs({ "default" }, { LEFT_PATH }, { RIGHT_PATH });

	// Tests outputs for a single pair in LEFT_PATH and RIGHT_PATH
	//runTests({ "test" }, { LEFT_PATH }, { RIGHT_PATH });
	
	// Image Pairs. Uncomment code below to run multiple pairs of images
	vector<string> pairNames = { "a", "b", "c", "d", "e", "f", "g", "h", "i" };
	vector<string> leftPaths = {
		"InputImages/067.jpg",
		"InputImages/023.jpg",
		"InputImages/013.jpg",
		"InputImages/029.jpg",
		"InputImages/055.jpg",
		"InputImages/059.jpg",
		"InputImages/039.jpg",
		"InputImages/002.png",
		"InputImages/020.png"
	};

	vector<string> rightPaths = {
		"InputImages/068.jpg",
		"InputImages/024.jpg",
		"InputImages/014.jpg",
		"InputImages/030.jpg",
		"InputImages/056.jpg",
		"InputImages/060.jpg",
		"InputImages/040.jpg",
		"InputImages/003.png",
		"InputImages/021.png"
	};

	// * Uncomment to stitch every pair in the lists
	//stitchPairs(pairNames, leftPaths, rightPaths);

	// Tests outputs on every pair in the lists
	//runTests(pairNames, leftPaths, rightPaths);

	return 0;
}