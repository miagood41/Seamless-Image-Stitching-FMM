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
* Code Use:     Called from Main.cpp through the declarations in namespace tests. Each test 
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
	* The original image is left unchanged.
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
	*/
	void printSeam(const Seam& seam)
	{
		cout << "Seam points: " << seam.getSeam().size() << endl;
		cout << "Mean SDSIM:  " << seam.getMeanSDSIM() << endl;
		cout << "Mean MAE:    " << seam.getMeanMAE() << endl;
	}

	/*
	* @brief Returns the number of seconds elapsed since the given start time.
	*/
	double secondsSince(std::chrono::steady_clock::time_point start)
	{
		std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
		return elapsed.count();
	}

	/*
	* @brief Replaces commas and newlines with semicolons so the text stays in one CSV column.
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
	*/
	void testColorMap(const CostMap& costMap, const string& outputFolder)
	{
		Mat colorMap = costMap.getColorMap();
		imwrite(outputFolder + "color_map.png", colorMap);
		imshow("Color map", colorMap);
	}

	/*
	* @brief Displays the edge map and saves it as edge_map.png.
	*/
	void testEdgeMap(const CostMap& costMap, const string& outputFolder)
	{
		Mat edgeMap = costMap.getEdgeMap();
		imwrite(outputFolder + "edge_map.png", edgeMap);
		imshow("Edge map", edgeMap);
	}

	/*
	* @brief Displays the texture map and saves it as texture_map.png.
	*/
	void testTextureMap(const CostMap& costMap, const string& outputFolder)
	{
		Mat textureMap = costMap.getTextureMap();
		imwrite(outputFolder + "texture_map.png", textureMap);
		imshow("Texture map", textureMap);
	}

	/*
	* @brief Displays the saliency map and saves it as saliency_map.png.
	*/
	void testSaliencyMap(const CostMap& costMap, const string& outputFolder)
	{
		Mat saliencyMap = costMap.getSaliencyMap();
		imwrite(outputFolder + "saliency_map.png", saliencyMap);
		imshow("Saliency map", saliencyMap);
	}

	/*
	* @brief Displays the cost map and saves it as cost_map.png.
	* Values are scaled to 0 to 255 within the overlap mask.
	*/
	void testCostMap(const CostMap& costMap, const Mat& imageMask, const string& outputFolder)
	{
		Mat costView;
		normalize(costMap.getCostMap(), costView, 0, 255, NORM_MINMAX, CV_8U, imageMask);
		imwrite(outputFolder + "cost_map.png", costView);
		imshow("Cost map", costView);
	}

	/*
	* @brief Builds the potential field from the seam start, then displays it and saves it as potential_field.png.
	* Arrival times are shown with a JET color map, pixels outside the overlap are black,
	* and the seam start is circled in white.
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
	* @brief Finds, evaluates and optimizes the seam, printing its results before and after optimization.
	* The first seam is drawn in red and the optimized seam in cyan, then the image is displayed
	* and saved as seam.png.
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
	* @brief Blends the images, saves the blend mask and blended image, and displays the blended image.
	*/
	void testBlend(Blend& blend, const string& outputFolder)
	{
		blend.blendImages();

		imwrite(outputFolder + "blend_mask.png", blend.getBlendMask());
		//imshow("Blend mask", blend.getBlendMask());

		imwrite(outputFolder + "blended_image.png", blend.getBlendedImage());
		//namedWindow("Blended image", WINDOW_NORMAL);
		imshow("Blended image", blend.getBlendedImage());
	}

	/*
	* @brief Aligns an image pair and saves the overlaps, the four feature maps, the cost map and the potential field.
	* Each image is also displayed. Alignment and OpenCV errors are caught and printed.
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
	* @brief Draws the optimized seam over an even mix of both overlaps and saves it as overlay.png.
	* Misaligned areas appear doubled. The seam start and end are circled in yellow.
	* Alignment and OpenCV errors are caught and printed.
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
	* @brief Aligns an image pair, then runs the seam and blend tests on it.
	* Alignment and OpenCV errors are caught and printed.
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
	* @brief Runs the full pipeline on each image pair and writes one CSV row per pair.
	* Records image size, overlap percentage, seam quality before and after optimization,
	* truncation details and the time for each stage. Each stitched image is saved to
	* OutputImages/<pair>/stitched.png. A failed pair has its error written to the status column.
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