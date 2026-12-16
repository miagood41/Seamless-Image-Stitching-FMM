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
	void testFeatures(const std::string& leftPath, const std::string& rightPath,
		const std::string& outputFolder);

	void testOverlay(const std::string& leftPath, const std::string& rightPath,
		int range, const std::string& outputFolder);

	void testStitch(const std::string& leftPath, const std::string& rightPath,
		int range, const std::string& outputFolder);

	void testResults(const std::vector<std::string>& pairNames,
		const std::vector<std::string>& leftPaths,
		const std::vector<std::string>& rightPaths,
		int range, const std::string& csvPath);
}