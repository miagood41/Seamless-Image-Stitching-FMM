#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>
#include "ImageAligner.h"
#include "Seam.h"
#include "Blend.h"
using namespace cv;
using std::vector;
using std::string;

const int SCALE = 4;
const int RANGE = 15;

namespace tests {
	void testFeatures(const string& leftPath, const string& rightPath, const string& outputFolder);
	void testOverlay(const string& leftPath, const string& rightPath, int range, const string& outputFolder);
	void testStitch(const string& leftPath, const string& rightPath, int range, const string& outputFolder);
	void testResults(const vector<string>& pairNames, const vector<string>& leftPaths,
		const vector<string>& rightPaths, int range, const string& csvPath);
}

/*
 * @brief Loads two color images from the working directory
 *
 * @param file1 The file name of the first image.
 * @param file2 The file name of the second image.
 * @param img1  The first image.
 * @param img2  The second image.
 * @return      True if both images are loaded, false otherwise.
 * @pre         Both images exist in the working directory.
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

// Contains method calls for the full sequence of events
// Takes two images, returns one back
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

void outputStitched(const Mat& img)
{
	imwrite("OutputImages/output.jpg", img);
	imshow("Output", img);
	waitKey(0);
}

// Shows an image in a resizable window at a readable size, then waits for a key
void showResult(const Mat& img, const string& title)
{
	namedWindow(title, WINDOW_NORMAL);
	int windowWidth = 1200;
	int windowHeight = windowWidth * img.rows / img.cols;
	resizeWindow(title, windowWidth, windowHeight);
	imshow(title, img);
	waitKey(0);
}
int main()
{
	/* Temporarily disabled for the demo video
	// Load two images, assumed to be overlapping with large parallax
	string filepath1 = "040.jpg";
	string filepath2 = "039.jpg";
	Mat img1, img2, output;
	if (!loadImages(filepath1, filepath2, img1, img2))
	{
		return -1;
	}

	try
	{
		output = stitchPair(img1, img2);
	}
	catch (const std::runtime_error& e)
	{
		std::cout << "Stopped: " << e.what() << std::endl;
		return -1;
	}
	catch (const cv::Exception& e)
	{
		std::cout << "OpenCV error: " << e.what() << std::endl;
		return -1;
	}

	if (!output.empty())
	{
		outputStitched(output);
	}
	*/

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

	// Positions of the pairs to run, where 0 is pair a and 8 is pair i
	vector<int> selectedPairs = { 0, 1, 2, 3, 4, 5, 6, 7, 8 };

	for (int s = 0; s < selectedPairs.size(); s++)
	{
		int p = selectedPairs[s];
		string outputFolder = "OutputImages/" + pairNames[p] + "/";
		std::cout << "Pair " << pairNames[p] << std::endl;

		// Stitch the pair once, to show the final result before and after the tests
		Mat leftImage = imread(leftPaths[p]);
		Mat rightImage = imread(rightPaths[p]);
		Mat result;
		try
		{
			result = stitchPair(leftImage, rightImage);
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

		showResult(result, "Final output");

		//tests::testFeatures(leftPaths[p], rightPaths[p], outputFolder);
		tests::testOverlay(leftPaths[p], rightPaths[p], RANGE, outputFolder);
		tests::testStitch(leftPaths[p], rightPaths[p], RANGE, outputFolder);

		//showResult(result, "Final output");
	}

	//tests::testResults(pairNames, leftPaths, rightPaths, RANGE, "OutputImages/results.csv");

	return 0;
}