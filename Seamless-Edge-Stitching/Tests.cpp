#include "ImageAligner.h"
#include "CostMap.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/photo.hpp>
#include <opencv2/saliency.hpp>
#include <iostream>
#include <stdexcept>
#include <string>
using std::cout;
using std::endl;
using std::string;
using std::runtime_error;

namespace tests
{
	void testAlign(const string& leftPath, const string& rightPath)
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

			cout << "ROI: " << aligner.getROI() << endl;
			cout << "Seam start: " << aligner.getSeamStart() << endl;
			cout << "Seam end:   " << aligner.getSeamEnd() << endl;

			Mat view = aligner.getLeftOverlap().clone();
			circle(view, aligner.getSeamStart(), 6, Scalar(0, 255, 255), 2);
			circle(view, aligner.getSeamEnd(), 6, Scalar(0, 255, 255), 2);
			imshow("Left overlap", view);
			imshow("Right overlap", aligner.getRightOverlap());
			imshow("Mask", aligner.getMask());
			waitKey(0);
		}
		catch (const runtime_error& e)
		{
			cout << "Stopped: " << e.what() << endl;
		}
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
	}

	// Builds the saliency map, then shows and saves it
	void testSaliencyMap(CostMap& costMap)
	{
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
			waitKey(0);
		}
		catch (const runtime_error& e)
		{
			cout << "Stopped: " << e.what() << endl;
		}
	}

}
