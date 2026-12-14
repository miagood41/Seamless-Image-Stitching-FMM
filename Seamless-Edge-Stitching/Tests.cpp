#include "ImageAligner.h"
#include "CostMap.h"
#include "PotentialField.h"
#include "Seam.h"
#include "Blend.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <filesystem>
#include <fstream>
using std::cout;
using std::endl;
using std::string;
using std::vector;
using std::runtime_error;

namespace tests
{
	// Draws each seam point on a copy of the image
	Mat drawSeam(const Mat& image, const vector<Point>& seam, Scalar color)
	{
		Mat view = image.clone();
		for (int i = 0; i < seam.size(); i++)
		{
			circle(view, seam[i], 1, color, -1);
		}
		return view;
	}

	// Prints the seam size and its mean SDSIM and MAE
	void printSeam(const Seam& seam)
	{
		cout << "Seam points: " << seam.getSeam().size() << endl;
		cout << "Mean SDSIM:  " << seam.getMeanSDSIM() << endl;
		cout << "Mean MAE:    " << seam.getMeanMAE() << endl;
	}

	// Builds the color map, then shows and saves it
	void testColorMap(CostMap& costMap)
	{
		Mat colorMap = costMap.getColorMap();
		imwrite("OutputImages/color_map.png", colorMap);
		imshow("Color map", colorMap);
	}

	// Builds the edge map, then shows and saves it
	void testEdgeMap(CostMap& costMap)
	{
		Mat edgeMap = costMap.getEdgeMap();
		imwrite("OutputImages/edge_map.png", edgeMap);
		imshow("Edge map", edgeMap);
	}

	// Builds the texture map, then shows and saves it
	void testTextureMap(CostMap& costMap)
	{
		Mat textureMap = costMap.getTextureMap();
		imwrite("OutputImages/texture_map.png", textureMap);
		imshow("Texture map", textureMap);
	}

	// Builds the saliency map, then shows and saves it
	void testSaliencyMap(CostMap& costMap)
	{
		Mat saliencyMap = costMap.getSaliencyMap();
		imwrite("OutputImages/saliency_map.png", saliencyMap);
		imshow("Saliency map", saliencyMap);
	}

	// Prints the threshold and weights, then shows and saves the cost map
	void testCostMap(CostMap& costMap, const Mat& imageMask)
	{
		Mat costView;
		normalize(costMap.getCostMap(), costView, 0, 255, NORM_MINMAX, CV_8U, imageMask);
		imwrite("OutputImages/cost_map.png", costView);
		imshow("Cost map", costView);
		waitKey(0);
	}

	// Builds the potential field from the seam start, then shows and saves it
	void testPotentialField(CostMap& costMap, const Mat& imageMask, Point start)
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

		imwrite("OutputImages/potential_field.png", colorView);
		imshow("Potential field", colorView);
		waitKey(0);
	}

	// Finds and evaluates the seam, then optimizes it.
	// The first seam is drawn in red and the optimized seam in green.
	void testSeam(Seam& seam, const Mat& leftOverlap, int range)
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
		view = drawSeam(view, optimizedSeam, Scalar(0, 255, 0));
		imwrite("OutputImages/seam.png", view);
		imshow("Seam", view);
		waitKey(0);
	}

	// Blends the images, then shows and saves the blend mask and result
	void testBlend(Blend& blend)
	{
		blend.blendImages();

		imwrite("OutputImages/blend_mask.png", blend.getBlendMask());
		imshow("Blend mask", blend.getBlendMask());

		imwrite("OutputImages/blended_image.png", blend.getBlendedImage());
		namedWindow("Blended image", WINDOW_NORMAL);
		imshow("Blended image", blend.getBlendedImage());
	}

	void testFeatures(const string& leftPath, const string& rightPath)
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
			ImageAligner aligner(leftImage, rightImage);
			aligner.alignImages();

			imwrite("OutputImages/left_overlap.png", aligner.getLeftOverlap());
			imwrite("OutputImages/right_overlap.png", aligner.getRightOverlap());
			imshow("Left overlap", aligner.getLeftOverlap());
			imshow("Right overlap", aligner.getRightOverlap());

			CostMap costMap(aligner.getLeftOverlap(), aligner.getRightOverlap(), aligner.getMask());
			costMap.buildCostMap();

			testColorMap(costMap);
			testEdgeMap(costMap);
			testTextureMap(costMap);
			testSaliencyMap(costMap);
			testCostMap(costMap, aligner.getMask());
			testPotentialField(costMap, aligner.getMask(), aligner.getSeamStart());
			waitKey(0);
		}
		catch (const runtime_error& e)
		{
			cout << "Stopped: " << e.what() << endl;
		}
	}

	// Shows both overlaps at half strength, with the seam drawn on top.
	// Misaligned areas appear doubled.
	void testOverlay(const string& leftPath, const string& rightPath, int range)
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
			imwrite("OutputImages/overlay.png", view);
			namedWindow("Overlay", WINDOW_NORMAL);
			imshow("Overlay", view);
			waitKey(0);
		}
		catch (const runtime_error& e)
		{
			cout << "Stopped: " << e.what() << endl;
		}
	}
	
	// Runs the seam and blend steps on aligned images
	void testStitch(const string& leftPath, const string& rightPath, int range)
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
			ImageAligner aligner(leftImage, rightImage);
			aligner.alignImages();

			Seam seam(aligner.getLeftOverlap(), aligner.getRightOverlap(), aligner.getMask(),
				aligner.getSeamStart(), aligner.getSeamEnd());
			testSeam(seam, aligner.getLeftOverlap(), range);

			Blend blend(aligner.getLeftCanvas(), aligner.getRightCanvas(), aligner.getLeftImageMask(),
				aligner.getMask(), aligner.getROI(), aligner.getLeftCorners(), aligner.getRightCorners(),
				aligner.getOverlapCorners(), seam.getSeam());
			testBlend(blend);
			waitKey(0);
		}
		catch (const runtime_error& e)
		{
			cout << "Stopped: " << e.what() << endl;
		}
	}

	// Seconds passed since the given start time
	double secondsSince(std::chrono::steady_clock::time_point start)
	{
		std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
		return elapsed.count();
	}

	// Replaces commas so text stays in one CSV column
	string cleanForCsv(string text)
	{
		for (int i = 0; i < text.size(); i++)
		{
			if (text[i] == ',' || text[i] == '\n') { text[i] = ';'; }
		}
		return text;
	}

	// Runs the full pipeline on each image pair and writes one CSV row per pair.
// Records seam quality before and after optimization, and the time for each stage.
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

		for (int p = 0; p < pairNames.size(); p++)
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

				// Optimize the seam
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

				imwrite("OutputImages/" + pairNames[p] + "_stitched.png", blend.getBlendedImage());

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