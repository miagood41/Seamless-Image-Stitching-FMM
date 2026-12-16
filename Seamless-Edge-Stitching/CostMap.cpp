/*
* File:   CostMap.cpp
* Author: Mia Good
* 
* Description:  Builds a cost map over the overlap from four feature maps: color difference,
*               edges, texture difference and saliency. Each map is weighted by its share of
*               pixels below a combined histogram threshold (Eq. 7 and 8). Low cost marks 
*               areas where a seam is less visible.
* 
* Assumptions:  Both overlaps are 3-channel BGR and the same size as the mask. The mask is 
*               8-bit and nonzero inside the overlap. Requires the OpenCV saliency (contrib)
*               and photo modules.
* 
* Code Use:     Construct with the two overlaps and the mask, call buildCostMap(), then call
*               getCostMap(). Each feature map has its own getter for testing.
*/

#include "CostMap.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/saliency.hpp>
#include <opencv2/photo.hpp>

/*
* @brief Stores the left and right overlaps and the overlap mask used to build the cost map.
*/
CostMap::CostMap(const Mat& leftOverlap, const Mat& rightOverlap, const Mat& imageMask)
	: leftOverlap(leftOverlap), rightOverlap(rightOverlap), imageMask(imageMask)
{
}

/*
* @brief Returns the Otsu threshold of the image within the overlap mask.
* Only grey levels from 0 to maxLevel are searched.
*/
int CostMap::otsuThreshold(const Mat& image, int maxLevel) const
{
	int histSize = 256;
	float lvlRange[] = { 0.0f, 256.0f };
	const float* ranges = { lvlRange };
	Mat histogram;
	calcHist(&image, 1, 0, imageMask, histogram, 1, &histSize, &ranges);

	double totalPixels = 0;
	double totalIntensity = 0;
	for (int level = 0; level <= maxLevel; level++)
	{
		double count = histogram.at<float>(level);
		totalPixels += count;
		totalIntensity += level * count;
	}

	// Background
	double bgPixels = 0;
	double bgIntensity = 0;
	double bestVariance = -1;
	int threshold = 0;

	for (int level = 0; level <= maxLevel; level++)
	{
		double count = histogram.at<float>(level);

		bgPixels += count;
		if (bgPixels == 0) { continue; } // background empty

		double fgPixels = totalPixels - bgPixels;
		if (fgPixels == 0) { break; } // foreground empty

		bgIntensity += level * count;

		double bgMean = bgIntensity / bgPixels;
		double fgMean = (totalIntensity - bgIntensity) / fgPixels;
		double diff   = bgMean - fgMean;

		double betweenVariance = bgPixels * fgPixels * diff * diff;

		if (betweenVariance > bestVariance)
		{
			bestVariance = betweenVariance;
			threshold = level + 1;
		}
	}
	return threshold;
}

/*
* @brief Builds the color map from the color distance between the left and right overlaps.
* The distance is taken between 5x5 local mean colors and scaled to 0 to 255 within the overlap mask.
*/
void CostMap::calculateColorMap()
{
	// Compute the local mean color, using a 5x5 neighborhood, for each channel.
	// Convert the left and right images to 32 bit floating point values
	Mat leftMean, rightMean;
	boxFilter(leftOverlap,  leftMean,  CV_32F, Size(5, 5));
	boxFilter(rightOverlap, rightMean, CV_32F, Size(5, 5));

	Mat channelDiff;
	absdiff(leftMean, rightMean, channelDiff);

	Mat sqrdDiff;
	multiply(channelDiff, channelDiff, sqrdDiff);

	vector<Mat> sqrdChannels;
	split(sqrdDiff, sqrdChannels);

	Mat sumOfSquares = sqrdChannels[0] + sqrdChannels[1] + sqrdChannels[2];

	Mat colorDist;
	sqrt(sumOfSquares, colorDist);

	// Scale pixels in the mask area to 0-255
	normalize(colorDist, colorMap, 0, 255, NORM_MINMAX, CV_8U, imageMask);
}

/*
* @brief Builds the edge map by detecting Canny edges in both overlaps and keeping the maximum per pixel.
* Each grayscale overlap is enhanced with lateral inhibition and Gaussian smoothed first.
* The high Canny threshold is the Otsu threshold of the full range and the low threshold
* is the Otsu threshold below the high one.
*/
void CostMap::calculateEdgeMap()
{
	// Convert to grayscale
	Mat leftGray, rightGray;
	cvtColor(leftOverlap,  leftGray,  COLOR_BGR2GRAY);
	cvtColor(rightOverlap, rightGray, COLOR_BGR2GRAY);

	// Acyclic lateral inhibition: R = I - k * sum(w_ij * I_neighbors)
	const int radius = 3;          // radius from neighbor pixels
	const double spread = 1.5;     // distribution spread
	const double strength = 0.8;   // total strength

	Mat gaussian = getGaussianKernel(2 * radius + 1, spread, CV_64F);
	Mat weights = gaussian * gaussian.t();
	weights.at<double>(radius, radius) = 0.0;
	weights *= strength / sum(weights)[0];

	Mat kernel = -weights;
	kernel.at<double>(radius, radius) = 1.0;

	Mat leftEnhanced, rightEnhanced;
	filter2D(leftGray,  leftEnhanced,  CV_8U, kernel, Point(-1, -1), 0, BORDER_REFLECT);
	filter2D(rightGray, rightEnhanced, CV_8U, kernel, Point(-1, -1), 0, BORDER_REFLECT);

	// Gaussian smoothing
	Mat leftSmoothed, rightSmoothed;
	GaussianBlur(leftEnhanced,  leftSmoothed,  Size(3, 3), 1);
	GaussianBlur(rightEnhanced, rightSmoothed, Size(3, 3), 1);

	int leftHighThreshold  = otsuThreshold(leftSmoothed,  255);
	int rightHighThreshold = otsuThreshold(rightSmoothed, 255);
	int leftLowThreshold   = otsuThreshold(leftSmoothed,  leftHighThreshold);
	int rightLowThreshold  = otsuThreshold(rightSmoothed, rightHighThreshold);

	Mat leftEdges, rightEdges;
	Canny(leftSmoothed,  leftEdges,  leftLowThreshold,  leftHighThreshold,  3, true);
	Canny(rightSmoothed, rightEdges, rightLowThreshold, rightHighThreshold, 3, true);

	// Merge the left and right edge maps per pixel by taking the maximum
	max(leftEdges, rightEdges, edgeMap);
}

/*
* @brief Builds the texture map from the absolute difference between the texture layers of both overlaps.
* Each texture layer is the grayscale overlap minus its TV-L1 denoised cartoon layer.
* The result is scaled to 0 to 255 within the overlap mask.
*/
void CostMap::calculateTextureMap()
{
	// Convert to grayscale
	Mat leftGray, rightGray;
	cvtColor(leftOverlap, leftGray, COLOR_BGR2GRAY);
	cvtColor(rightOverlap, rightGray, COLOR_BGR2GRAY);

	// Cartoon layer
	Mat leftCartoon, rightCartoon;
	denoise_TVL1(vector<Mat>{ leftGray }, leftCartoon, 0.5, 30);
	denoise_TVL1(vector<Mat>{ rightGray }, rightCartoon, 0.5, 30);

	// Texture layer (original - cartoon = texture)
	Mat leftTexture, rightTexture;
	subtract(leftGray, leftCartoon, leftTexture, noArray(), CV_32F);
	subtract(rightGray, rightCartoon, rightTexture, noArray(), CV_32F);

	Mat textureDiff;
	absdiff(leftTexture, rightTexture, textureDiff);
	normalize(textureDiff, textureMap, 0, 255, NORM_MINMAX, CV_8U, imageMask);
}

/*
* @brief Builds the saliency map from the fine grained static saliency of both overlaps.
* The two maps are merged by taking the maximum per pixel and scaled to 0 to 255 within the overlap mask.
*/
void CostMap::calculateSaliencyMap()
{
	Ptr<saliency::StaticSaliencyFineGrained> detector;
	detector = saliency::StaticSaliencyFineGrained::create();

	Mat leftSaliency, rightSaliency;
	detector->computeSaliency(leftOverlap, leftSaliency);
	detector->computeSaliency(rightOverlap, rightSaliency);

	// Merge the left and right saliency maps by taking the maximum
	Mat saliencyMax;
	max(leftSaliency, rightSaliency, saliencyMax);

	normalize(saliencyMax, saliencyMap, 0, 255, NORM_MINMAX, CV_8U, imageMask);
}

/*
* @brief Calculates the weight of each feature map from the combined histogram of all four maps.
* The threshold is the first grey level where L(t) / G(t) reaches ALPHA (Eq. 8). Each weight is
* that map's share of the pixels below the threshold.
*/
void CostMap::calculateWeights()
{
	weights.clear();

	// Create 4 histograms, one for each feature map
	// and combine them into a single histogram
	int histSize = 256;
	float rangeLvl[] = { 0.0f, 256.0f };
	const float* range = { rangeLvl };

	vector<Mat> featureMaps = { colorMap, edgeMap, textureMap, saliencyMap };
	vector<Mat> histograms(featureMaps.size());
	Mat combinedHist = Mat::zeros(histSize, 1, CV_32F);

	for (int i = 0; i < (int)featureMaps.size(); i++)
	{
		calcHist(&featureMaps[i], 1, 0, imageMask, histograms[i], 1, &histSize, &range);
		combinedHist += histograms[i];
	}

	int    grayLevel   = 0; // i
	double totalPixels = sum(combinedHist)[0]; // 4 x M x N
	double countBelow  = 0; // L(i)
	double countAbove  = totalPixels - countBelow; // G(i)
	
	while ( (countBelow / countAbove < ALPHA) && grayLevel < 256 )
	{
		countBelow += combinedHist.at<float>(grayLevel);
		countAbove =  totalPixels - countBelow;
		grayLevel++;
	}

	threshold = grayLevel;

	for (int i = 0; i < (int)histograms.size(); i++)
	{
		double mapPixelsBelowT = 0;
		for (int lvl = 0; lvl < threshold; lvl++)
		{
			mapPixelsBelowT += histograms[i].at<float>(lvl);
		}
		weights.push_back(mapPixelsBelowT / countBelow);
	}
}

/*
* @brief Builds the cost map as the weighted sum of the color, edge, texture and saliency maps.
* Values are clamped to a minimum of 0.001 so 1 / cost is never infinite.
*/
void CostMap::buildCostMap()
{
	costMap = Mat::zeros(imageMask.size(), CV_32F);

	calculateColorMap();
	calculateEdgeMap();
	calculateTextureMap();
	calculateSaliencyMap();

	calculateWeights();

	vector<Mat> featureMaps = { colorMap, edgeMap, textureMap, saliencyMap };
	for (int i = 0; i < (int)featureMaps.size(); i++) 
	{
		featureMaps[i].convertTo(featureMaps[i], CV_32F);
		featureMaps[i] *= weights[i];
		costMap += featureMaps[i];
	}

	// Clamp values in costMap to a minimum value of 0.001
	// this is to avoid a 1/cost being infinite
	max(costMap, 0.001, costMap);
}

/*
* @brief Returns the cost map.
*/
Mat CostMap::getCostMap() const
{
	return costMap.clone();
}

/*
* @brief Returns the color map.
*/
Mat CostMap::getColorMap() const
{
	return colorMap.clone();
}

/*
* @brief Returns the edge map.
*/
Mat CostMap::getEdgeMap() const
{
	return edgeMap.clone();
}

/*
* @brief Returns the texture map.
*/
Mat CostMap::getTextureMap() const
{
	return textureMap.clone();
}

/*
* @brief Returns the saliency map.
*/
Mat CostMap::getSaliencyMap() const
{
	return saliencyMap.clone();
}