/*
* File:   Tests.cpp
* Author: Mia Good
* 
* Description:  Test and visualization functions for each stage of the program: feature maps,
*               cost map, potential field, seam, overlay and blend. Also runs a batch test 
*               that writes seam quality and timing results for each image pair to a CSV file.
* 
* Assumptions:  Output folders can be created and written to. A display is available for the 
*               imshow windows, except in testResults, which only writes files.
* 
* Code Use:     Called from Main.cpp through the declarations in Tests.h. Each test 
*               takes the image paths and an output folder. testResults takes lists of pairs
*               and a CSV path.
*/

#include "Tests.h"
#include "ImageAligner.h"
#include "CostMap.h"
#include "PotentialField.h"
#include "Seam.h"
#include "Blend.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using std::cout;
using std::endl;
using std::string;
using std::vector;
using std::runtime_error;

namespace tests
{
	/*
	* @brief Draws each seam point as a filled circle on a copy of the image.
	*
	* @param image  The image to draw on.
	* @param seam   The seam points, in the image's space.
	* @param color  The circle color, in BGR.
	* @return       A copy of the image with the seam drawn on it.
	* @pre          image is a 3-channel image.
	* @post         The original image is unchanged.
	*/
	Mat drawSeam(const Mat& image, const vector<Point>& seam, Scalar color)
	{
		Mat view = image.clone();
		for (int i = 0; i < (int)seam.size(); i++)
		{
			circle(view, seam[i], 1, color, -1);
		}
		return view;
	}

	/*
	* @brief Prints the number of seam points and the seam's mean SDSIM and mean MAE.
	*
	* @param seam  The seam to print.
	* @pre         The seam has been found and evaluated.
	* @post        The seam is unchanged.
	*/
	void printSeam(const Seam& seam)
	{
		cout << "Seam points: " << seam.getSeam().size() << endl;
		cout << "Mean SDSIM:  " << seam.getMeanSDSIM() << endl;
		cout << "Mean MAE:    " << seam.getMeanMAE() << endl;
	}

	/*
	* @brief Returns the number of seconds elapsed since the given start time.
	*
	* @param start  The start time.
	* @return       The seconds elapsed.
	* @pre          start is earlier than the current time.
	* @post         None.
	*/
	double secondsSince(std::chrono::steady_clock::time_point start)
	{
		std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
		return elapsed.count();
	}

	/*
	* @brief Replaces commas and newlines with semicolons so the text stays in one CSV column.
	*
	* @param text  The text to clean, passed by value.
	* @return      The cleaned text.
	* @pre         None.
	* @post        The caller's string is unchanged.
	*/
	string cleanForCsv(string text)
	{
		for (int i = 0; i < (int)text.size(); i++)
		{
			if (text[i] == ',' || text[i] == '\n') { text[i] = ';'; }
		}
		return text;
	}

	/*
	* @brief Displays the color map and saves it as color_map.png.
	*
	* @param costMap       The cost map object holding the color map.
	* @param outputFolder  The folder the image is saved to, ending in a slash.
	* @pre                 buildCostMap() has been called on costMap and outputFolder exists.
	* @post                The image is saved and shown. It stays on screen until the caller
	*                      calls waitKey().
	*/
	void testColorMap(const CostMap& costMap, const string& outputFolder)
	{
		Mat colorMap = costMap.getColorMap();
		imwrite(outputFolder + "color_map.png", colorMap);
		imshow("Color map", colorMap);
	}

	/*
	* @brief Displays the edge map and saves it as edge_map.png.
	*
	* @param costMap       The cost map object holding the edge map.
	* @param outputFolder  The folder the image is saved to, ending in a slash.
	* @pre                 buildCostMap() has been called on costMap and outputFolder exists.
	* @post                The image is saved and shown. It stays on screen until the caller
	*                      calls waitKey().
	*/
	void testEdgeMap(const CostMap& costMap, const string& outputFolder)
	{
		Mat edgeMap = costMap.getEdgeMap();
		imwrite(outputFolder + "edge_map.png", edgeMap);
		imshow("Edge map", edgeMap);
	}

	/*
	* @brief Displays the texture map and saves it as texture_map.png.
	*
	* @param costMap       The cost map object holding the texture map.
	* @param outputFolder  The folder the image is saved to, ending in a slash.
	* @pre                 buildCostMap() has been called on costMap and outputFolder exists.
	* @post                The image is saved and shown. It stays on screen until the caller
	*                      calls waitKey().
	*/
	void testTextureMap(const CostMap& costMap, const string& outputFolder)
	{
		Mat textureMap = costMap.getTextureMap();
		imwrite(outputFolder + "texture_map.png", textureMap);
		imshow("Texture map", textureMap);
	}

	/*
	* @brief Displays the saliency map and saves it as saliency_map.png.
	*
	* @param costMap       The cost map object holding the saliency map.
	* @param outputFolder  The folder the image is saved to, ending in a slash.
	* @pre                 buildCostMap() has been called on costMap and outputFolder exists.
	* @post                The image is saved and shown. It stays on screen until the caller
	*                      calls waitKey().
	*/
	void testSaliencyMap(const CostMap& costMap, const string& outputFolder)
	{
		Mat saliencyMap = costMap.getSaliencyMap();
		imwrite(outputFolder + "saliency_map.png", saliencyMap);
		imshow("Saliency map", saliencyMap);
	}

	/*
	* @brief Displays the cost map and saves it as cost_map.png. Values are scaled to 0 to 255
	*        within the overlap mask.
	*
	* @param costMap       The cost map object.
	* @param imageMask     The overlap mask.
	* @param outputFolder  The folder the image is saved to, ending in a slash.
	* @pre                 buildCostMap() has been called on costMap and outputFolder exists.
	* @post                The image is saved and shown. It stays on screen until the caller
	*                      calls waitKey().
	*/
	void testCostMap(const CostMap& costMap, const Mat& imageMask, const string& outputFolder)
	{
		Mat costView;
		normalize(costMap.getCostMap(), costView, 0, 255, NORM_MINMAX, CV_8U, imageMask);
		imwrite(outputFolder + "cost_map.png", costView);
		imshow("Cost map", costView);
	}

	/*
	* @brief Builds the potential field from the seam start, then displays it and saves it as
	*        potential_field.png. Arrival times are shown with a JET color map, pixels outside
	*        the overlap are black, and the seam start is circled in white.
	*
	* @param costMap       The cost map object.
	* @param imageMask     The overlap mask.
	* @param start         The seam start point, in overlap space.
	* @param outputFolder  The folder the image is saved to, ending in a slash.
	* @pre                 buildCostMap() has been called on costMap, start lies inside the
	*                      mask, and outputFolder exists.
	* @post                The image is saved and shown. It stays on screen until the caller
	*                      calls waitKey().
	*/
	void testPotentialField(const CostMap& costMap, const Mat& imageMask, Point start, const string& outputFolder)
	{
		PotentialField field(costMap.getCostMap(), imageMask);
		Mat arrivalTime = field.buildPotentialField(start);

		// Blocked pixels are infinite, so set them to 0 before scaling
		Mat arrivalView = arrivalTime.clone();
		arrivalView.setTo(0, imageMask == 0);
		normalize(arrivalView, arrivalView, 0, 255, NORM_MINMAX, CV_8U, imageMask);

		Mat colorView;
		applyColorMap(arrivalView, colorView, COLORMAP_JET);
		colorView.setTo(Scalar(0, 0, 0), imageMask == 0);
		circle(colorView, start, 6, Scalar(255, 255, 255), 2);

		imwrite(outputFolder + "potential_field.png", colorView);
		imshow("Potential field", colorView);
	}

	/*
	* @brief Finds, evaluates and optimizes the seam, printing its results before and after
	*        optimization. The first seam is drawn in red and the optimized seam in cyan, then
	*        the image is displayed and saved as seam.png.
	*
	* @param seam          The seam object to run.
	* @param leftOverlap   The left overlap the seams are drawn on.
	* @param range         The number of seam points averaged when finding the truncation point.
	* @param outputFolder  The folder the image is saved to, ending in a slash.
	* @pre                 seam has been constructed and outputFolder exists.
	* @post                seam holds the optimized seam. The image is saved and shown. It stays
	*                      on screen until the caller calls waitKey().
	*/
	void testSeam(Seam& seam, const Mat& leftOverlap, int range, const string& outputFolder)
	{
		seam.findSeam();
		seam.evaluateSeam();
		cout << "First seam" << endl;
		printSeam(seam);
		vector<Point> firstSeam = seam.getSeam();

		seam.optimizeSeam(range);
		cout << "Optimized seam" << endl;
		printSeam(seam);
		vector<Point> optimizedSeam = seam.getSeam();

		Mat view = drawSeam(leftOverlap, firstSeam, Scalar(0, 0, 255));
		view = drawSeam(view, optimizedSeam, Scalar(255, 255, 0));
		imwrite(outputFolder + "seam.png", view);
		imshow("Seam", view);
	}

	/*
	* @brief Blends the images, saves the blend mask and blended image, and displays the
	*        blended image.
	*
	* @param blend         The blend object to run.
	* @param outputFolder  The folder the images are saved to, ending in a slash.
	* @pre                 blend was constructed with the final seam and outputFolder exists.
	* @post                blend holds the blended image. The images are saved and the blended
	*                      image is shown. It stays on screen until the caller calls waitKey().
	*/
	void testBlend(Blend& blend, const string& outputFolder)
	{
		blend.blendImages();

		imwrite(outputFolder + "blend_mask.png", blend.getBlendMask());
		//imshow("Blend mask", blend.getBlendMask());

		imwrite(outputFolder + "blended_image.png", blend.getBlendedImage());
		imshow("Blended image", blend.getBlendedImage());
	}

	/*
	* @brief Loads and aligns the pair, saves and displays both overlaps, builds the cost map,
	*        then runs the four feature map tests, the cost map test and the potential field
	*        test before waiting for a key.
	*
	* @pre   Both image paths are valid.
	* @post  runtime_error and cv::Exception are caught and printed.
	*/
	void testFeatures(const string& leftPath, const string& rightPath, const string& outputFolder)
	{
		Mat leftImage = imread(leftPath);
		Mat rightImage = imread(rightPath);
		if (leftImage.empty() || rightImage.empty())
		{
			cout << "Could not load images." << endl;
			return;
		}

		try
		{
			std::filesystem::create_directories(outputFolder);

			ImageAligner aligner(leftImage, rightImage);
			aligner.alignImages();

			imwrite(outputFolder + "left_overlap.png", aligner.getLeftOverlap());
			imwrite(outputFolder + "right_overlap.png", aligner.getRightOverlap());
			imshow("Left overlap", aligner.getLeftOverlap());
			imshow("Right overlap", aligner.getRightOverlap());

			CostMap costMap(aligner.getLeftOverlap(), aligner.getRightOverlap(), aligner.getMask());
			costMap.buildCostMap();

			testColorMap(costMap, outputFolder);
			testEdgeMap(costMap, outputFolder);
			testTextureMap(costMap, outputFolder);
			testSaliencyMap(costMap, outputFolder);
			testCostMap(costMap, aligner.getMask(), outputFolder);
			testPotentialField(costMap, aligner.getMask(), aligner.getSeamStart(), outputFolder);
			waitKey(0);
		}
		catch (const runtime_error& e)
		{
			cout << "Stopped: " << e.what() << endl;
		}
		catch (const cv::Exception& e)
		{
			cout << "OpenCV error: " << e.what() << endl;
		}
	}

	/*
	* @brief Loads and aligns the pair, mixes both overlaps at half strength, then finds,
	*        evaluates and optimizes the seam. The seam is drawn in red and its start and end
	*        are circled in yellow.
	*
	* @pre   Both image paths are valid.
	* @post  runtime_error and cv::Exception are caught and printed.
	*/
	void testOverlay(const string& leftPath, const string& rightPath, int range, const string& outputFolder)
	{
		Mat leftImage = imread(leftPath);
		Mat rightImage = imread(rightPath);
		if (leftImage.empty() || rightImage.empty())
		{
			cout << "Could not load images." << endl;
			return;
		}

		try
		{
			std::filesystem::create_directories(outputFolder);
			ImageAligner aligner(leftImage, rightImage);
			aligner.alignImages();

			Mat overlay;
			addWeighted(aligner.getLeftOverlap(), 0.5, aligner.getRightOverlap(), 0.5, 0, overlay);

			Seam seam(aligner.getLeftOverlap(), aligner.getRightOverlap(), aligner.getMask(),
				aligner.getSeamStart(), aligner.getSeamEnd());
			seam.findSeam();
			seam.evaluateSeam();
			seam.optimizeSeam(range);

			Mat view = drawSeam(overlay, seam.getSeam(), Scalar(0, 0, 255));
			circle(view, aligner.getSeamStart(), 6, Scalar(0, 255, 255), 2);
			circle(view, aligner.getSeamEnd(), 6, Scalar(0, 255, 255), 2);
			imwrite(outputFolder + "overlay.png", view);
			namedWindow("Overlay", WINDOW_NORMAL);
			imshow("Overlay", view);
			waitKey(0);
		}
		catch (const runtime_error& e)
		{
			cout << "Stopped: " << e.what() << endl;
		}
		catch (const cv::Exception& e)
		{
			cout << "OpenCV error: " << e.what() << endl;
		}
	}

	/*
	* @brief Loads and aligns the pair, runs testSeam() to find the optimized seam, then
	*        builds a Blend object from it and runs testBlend() before waiting for a key.
	*
	* @pre   Both image paths are valid.
	* @post  runtime_error and cv::Exception are caught and printed.
	*/
	void testStitch(const string& leftPath, const string& rightPath, int range, const string& outputFolder)
	{
		Mat leftImage = imread(leftPath);
		Mat rightImage = imread(rightPath);
		if (leftImage.empty() || rightImage.empty())
		{
			cout << "Could not load images." << endl;
			return;
		}

		try
		{
			std::filesystem::create_directories(outputFolder);

			ImageAligner aligner(leftImage, rightImage);
			aligner.alignImages();

			Seam seam(aligner.getLeftOverlap(), aligner.getRightOverlap(), aligner.getMask(),
				aligner.getSeamStart(), aligner.getSeamEnd());

			// Find, evaluate and optimize the seam before blending
			testSeam(seam, aligner.getLeftOverlap(), range, outputFolder);

			Blend blend(aligner.getLeftCanvas(), aligner.getRightCanvas(), aligner.getLeftImageMask(),
				aligner.getMask(), aligner.getROI(), aligner.getLeftCorners(), aligner.getRightCorners(),
				aligner.getOverlapCorners(), seam.getSeam());

			testBlend(blend, outputFolder);

			waitKey(0);
		}
		catch (const runtime_error& e)
		{
			cout << "Stopped: " << e.what() << endl;
		}
		catch (const cv::Exception& e)
		{
			cout << "OpenCV error: " << e.what() << endl;
		}
	}

	/*
	* @brief Writes the CSV header, then for each pair times the alignment, seam finding,
	*        evaluation, optimization and blending stages. The seam counts as truncated if
	*        it changed, and the truncation index is the first point where the two seams
	*        differ. The percent changes compare the optimized seam to the first seam.
	*
	* @pre   csvPath can be opened for writing.
	* @post  A pair that fails to load or stitch gets a row with only its name and error.
	*        Prints a message and returns without running any pair if the CSV cannot be opened.
	*/
	void testResults(const vector<string>& pairNames, const vector<string>& leftPaths,
		const vector<string>& rightPaths, int range, const string& csvPath)
	{
		std::ofstream csv(csvPath);
		if (!csv.is_open())
		{
			cout << "Could not open " << csvPath << endl;
			return;
		}

		csv << "pair,width,height,overlap_percent,"
			<< "seam_length_first,sdsim_first,mae_first,"
			<< "truncated,truncation_index,"
			<< "seam_length_optimized,sdsim_optimized,mae_optimized,"
			<< "sdsim_change_percent,mae_change_percent,"
			<< "time_align,time_find_seam,time_evaluate,time_optimize,time_blend,"
			<< "time_stitching,time_total,"
			<< "status" << endl;

		for (int p = 0; p < (int)pairNames.size(); p++)
		{
			cout << "Running " << pairNames[p] << endl;

			Mat leftImage = imread(leftPaths[p]);
			Mat rightImage = imread(rightPaths[p]);
			if (leftImage.empty() || rightImage.empty())
			{
				csv << pairNames[p] << ",,,,,,,,,,,,,,,,,,,,,could not load images" << endl;
				continue;
			}

			try
			{
				std::chrono::steady_clock::time_point totalStart = std::chrono::steady_clock::now();

				// Alignment
				std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
				ImageAligner aligner(leftImage, rightImage);
				aligner.alignImages();
				double timeAlign = secondsSince(start);

				// Overlap as a percentage of the right image
				double overlapArea = countNonZero(aligner.getMask());
				double rightArea = (double)rightImage.cols * rightImage.rows;
				double overlapPercent = 100.0 * overlapArea / rightArea;

				Seam seam(aligner.getLeftOverlap(), aligner.getRightOverlap(), aligner.getMask(),
					aligner.getSeamStart(), aligner.getSeamEnd());

				// Find the first seam
				start = std::chrono::steady_clock::now();
				seam.findSeam();
				double timeFind = secondsSince(start);

				// Evaluate the first seam
				start = std::chrono::steady_clock::now();
				seam.evaluateSeam();
				double timeEvaluate = secondsSince(start);

				vector<Point> firstSeam = seam.getSeam();
				float sdsimFirst = seam.getMeanSDSIM();
				float maeFirst = seam.getMeanMAE();

				// Optimize the seam. When the seam is truncated, optimizeSeam() also evaluates
				// the new seam, so this time includes a second evaluation.
				start = std::chrono::steady_clock::now();
				seam.optimizeSeam(range);
				double timeOptimize = secondsSince(start);

				vector<Point> optimizedSeam = seam.getSeam();
				float sdsimOptimized = seam.getMeanSDSIM();
				float maeOptimized = seam.getMeanMAE();

				// The seam was truncated if it changed. The truncation
				// index is the first point where the two seams differ.
				bool truncated = false;
				int truncationIndex = -1;
				int shorterLength = (int)std::min(firstSeam.size(), optimizedSeam.size());
				for (int i = 0; i < shorterLength; i++)
				{
					if (firstSeam[i] != optimizedSeam[i])
					{
						truncated = true;
						truncationIndex = i;
						break;
					}
				}
				if (!truncated && firstSeam.size() != optimizedSeam.size())
				{
					truncated = true;
					truncationIndex = shorterLength;
				}

				// Blend
				start = std::chrono::steady_clock::now();
				Blend blend(aligner.getLeftCanvas(), aligner.getRightCanvas(), aligner.getLeftImageMask(),
					aligner.getMask(), aligner.getROI(), aligner.getLeftCorners(), aligner.getRightCorners(),
					aligner.getOverlapCorners(), optimizedSeam);
				blend.blendImages();
				double timeBlend = secondsSince(start);

				double timeTotal = secondsSince(totalStart);

				// Stitching time covers every stage after alignment
				double timeStitching = timeFind + timeEvaluate + timeOptimize + timeBlend;

				// Percent change from the first seam to the optimized seam
				double sdsimChange = 100.0 * (sdsimOptimized - sdsimFirst) / sdsimFirst;
				double maeChange = 100.0 * (maeOptimized - maeFirst) / maeFirst;

				// Save the stitched image in the pair's own folder
				string pairFolder = "OutputImages/" + pairNames[p] + "/";
				std::filesystem::create_directories(pairFolder);
				imwrite(pairFolder + "stitched.png", blend.getBlendedImage());

				csv << pairNames[p] << ","
					<< rightImage.cols << "," << rightImage.rows << "," << overlapPercent << ","
					<< firstSeam.size() << "," << sdsimFirst << "," << maeFirst << ","
					<< (truncated ? "yes" : "no") << "," << truncationIndex << ","
					<< optimizedSeam.size() << "," << sdsimOptimized << "," << maeOptimized << ","
					<< sdsimChange << "," << maeChange << ","
					<< timeAlign << "," << timeFind << "," << timeEvaluate << ","
					<< timeOptimize << "," << timeBlend << ","
					<< timeStitching << "," << timeTotal << ","
					<< "ok" << endl;
			}
			catch (const runtime_error& e)
			{
				csv << pairNames[p] << ",,,,,,,,,,,,,,,,,,,,," << cleanForCsv(e.what()) << endl;
				cout << "Stopped: " << e.what() << endl;
			}
			catch (const cv::Exception& e)
			{
				csv << pairNames[p] << ",,,,,,,,,,,,,,,,,,,,," << cleanForCsv(e.what()) << endl;
				cout << "OpenCV error: " << e.what() << endl;
			}
		}

		csv.close();
		cout << "Results written to " << csvPath << endl;
	}
}