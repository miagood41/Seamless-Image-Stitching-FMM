/*
* File:   Tests.h
* Author: Mia Good
*
* Description:  Declares the test functions in namespace tests. Each test runs part of the
*               program on an image pair, then displays and saves the results for that stage.
*               testResults runs the full program on a list of pairs and writes seam quality
*               and timing results to a CSV file.
*
* Assumptions:  Output folders can be created and written to. A display is available for the
*               imshow windows, except in testResults, which only writes files.
*
* Code Use:     Include in Main.cpp. Each test takes the image paths and an output folder.
*               testResults takes lists of pairs and a CSV path.
*/

#pragma once
#include <string>
#include <vector>

namespace tests
{
	/*
	* @brief Aligns an image pair, then displays and saves the overlaps, the four feature
	*        maps, the cost map and the potential field.
	*
	* @param leftPath      The file path of the left image.
	* @param rightPath     The file path of the right image.
	* @param outputFolder  The folder the images are saved to, ending in a slash.
	* @pre                 Both images exist, are color, and overlap.
	* @post                The images are saved to outputFolder and displayed until a key is
	*                      pressed. Load, alignment and OpenCV errors are printed.
	*/
	void testFeatures(const std::string& leftPath, const std::string& rightPath,
		const std::string& outputFolder);

	/*
	* @brief Draws the optimized seam over an even mix of both overlaps, so misaligned areas
	*        appear doubled.
	*
	* @param leftPath      The file path of the left image.
	* @param rightPath     The file path of the right image.
	* @param range         The number of seam points averaged when finding the truncation point.
	* @param outputFolder  The folder the image is saved to, ending in a slash.
	* @pre                 Both images exist, are color, and overlap.
	* @post                The overlay is saved to outputFolder as overlay.png and displayed
	*                      until a key is pressed. Load, alignment and OpenCV errors are printed.
	*/
	void testOverlay(const std::string& leftPath, const std::string& rightPath,
		int range, const std::string& outputFolder);

	/*
	* @brief Aligns an image pair, then runs the seam and blend tests on it.
	*
	* @param leftPath      The file path of the left image.
	* @param rightPath     The file path of the right image.
	* @param range         The number of seam points averaged when finding the truncation point.
	* @param outputFolder  The folder the images are saved to, ending in a slash.
	* @pre                 Both images exist, are color, and overlap.
	* @post                The seam's results before and after optimization are printed. The
	*                      seam image, blend mask and blended image are saved to outputFolder,
	*                      and the seam and blended images are displayed until a key is pressed.
	*                      Load, alignment and OpenCV errors are printed.
	*/
	void testStitch(const std::string& leftPath, const std::string& rightPath,
		int range, const std::string& outputFolder);

	/*
	* @brief Runs the full program on each image pair and writes one CSV row per pair.
	*
	* @param pairNames   The name of each pair, used for its CSV row and output folder.
	* @param leftPaths   The file path of each pair's left image.
	* @param rightPaths  The file path of each pair's right image.
	* @param range       The number of seam points averaged when finding the truncation point.
	* @param csvPath     The file path of the CSV file.
	* @pre               The three lists are the same length and list each pair in the same order.
	* @post              The CSV holds a header row and one row per pair, with image size,
	*                    overlap percentage, seam quality before and after optimization,
	*                    truncation details and the time for each stage. Each stitched image
	*                    is saved to OutputImages/<pair name>/stitched.png. A failed pair has
	*                    its error written to the status column.
	*/
	void testResults(const std::vector<std::string>& pairNames,
		const std::vector<std::string>& leftPaths,
		const std::vector<std::string>& rightPaths,
		int range, const std::string& csvPath);
}