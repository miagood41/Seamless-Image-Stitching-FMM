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
*
* @pre   None.
* @post  Each input is copied into its member.
*/
CostMap::CostMap(const Mat& leftOverlap, const Mat& rightOverlap, const Mat& imageMask)
	: leftOverlap(leftOverlap), rightOverlap(rightOverlap), imageMask(imageMask)
{
}

/*
* @brief Builds the masked histogram of the image, then tests each grey level from 0 to
*        maxLevel as a split. Returns the split with the largest between-class variance.
*
* @pre   image is 8-bit single channel and the same size as the mask.
* @post  Returns 0 if every pixel falls in one class.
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
* @brief Takes the 5x5 local mean color of each overlap, then the Euclidean distance between
*        the two means across the three channels. The distance is scaled to 0 to 255 within
*        the overlap mask.
*
* @pre   Both overlaps are 3-channel BGR.
* @post  colorMap is set.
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
* @brief Enhances each grayscale overlap with lateral inhibition, smooths it with a 3x3
*        Gaussian, and detects edges with Canny. The high Canny threshold is the Otsu
*        threshold of the full range and the low threshold is the Otsu threshold below the
*        high one. The two edge maps are merged by taking the maximum per pixel.
*
* @pre   Both overlaps are 3-channel BGR.
* @post  edgeMap is set.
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
* @brief Splits each grayscale overlap into a cartoon layer with TV-L1 denoising and a
*        texture layer, the overlap minus its cartoon layer. The absolute difference between
*        the two texture layers is scaled to 0 to 255 within the overlap mask.
*
* @pre   Both overlaps are 3-channel BGR.
* @post  textureMap is set.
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
* @brief Computes the fine grained static saliency of each overlap. The two maps are merged
*        by taking the maximum per pixel and scaled to 0 to 255 within the overlap mask.
*
* @pre   Both overlaps are 3-channel BGR.
* @post  saliencyMap is set.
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
* @brief Adds the masked histograms of the four feature maps into one histogram. The
*        threshold is the first grey level where L(t) / G(t) reaches ALPHA (Eq. 8). Each
*        weight is that map's share of the pixels below the threshold.
*
* @pre   All four feature maps are set.
* @post  weights and threshold are set. Any earlier weights are cleared first.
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
* @brief Builds the four feature maps and their weights, then sums the weighted maps.
*        Values are clamped to a minimum of 0.001 so 1 / cost is never infinite.
*
* @pre   The inputs are stored.
* @post  costMap, the four feature maps, weights and threshold are set.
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
* @brief Returns a clone of costMap so the caller cannot change the member.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat CostMap::getCostMap() const
{
	return costMap.clone();
}

/*
* @brief Returns a clone of colorMap so the caller cannot change the member.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat CostMap::getColorMap() const
{
	return colorMap.clone();
}

/*
* @brief Returns a clone of edgeMap so the caller cannot change the member.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat CostMap::getEdgeMap() const
{
	return edgeMap.clone();
}

/*
* @brief Returns a clone of textureMap so the caller cannot change the member.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat CostMap::getTextureMap() const
{
	return textureMap.clone();
}

/*
* @brief Returns a clone of saliencyMap so the caller cannot change the member.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat CostMap::getSaliencyMap() const
{
	return saliencyMap.clone();
}