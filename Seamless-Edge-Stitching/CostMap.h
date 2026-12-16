/*
* File:   CostMap.h
* Author: Mia Good
*
* Description:  Declares the CostMap class, which builds a cost map over the overlap from four
*               feature maps: color difference, edges, texture difference and saliency. Each
*               map is weighted by its share of pixels below a combined histogram threshold.
*
* Assumptions:  Both overlaps are 3-channel BGR and the same size as the mask. The mask is
*               8-bit and nonzero inside the overlap.
*
* Code Use:     Construct with the two overlaps and the mask, call buildCostMap(), then call
*               getCostMap(). Each feature map has its own getter for testing.
*/

#pragma once
#include <opencv2/core.hpp>
#include <vector>
using namespace cv;
using std::vector;
 
class CostMap
{
public:
	CostMap(const Mat& leftOverlap, const Mat& rightOverlap, const Mat& imageMask);
	void buildCostMap();

	Mat getCostMap() const;
	Mat getColorMap() const;
	Mat getEdgeMap() const;
	Mat getTextureMap() const;
	Mat getSaliencyMap() const;

private:
	// Inputs
	Mat leftOverlap;
	Mat rightOverlap;
	Mat imageMask;

	// Feature Maps
	Mat colorMap;
	Mat edgeMap;
	Mat textureMap;
	Mat saliencyMap;

	// Cost Map
	Mat costMap;

	// Weights & Thresholds
	vector<double> weights;
	int threshold;
	const double ALPHA = 0.3;

	void calculateWeights();
	int otsuThreshold(const Mat& image, int maxLevel) const;

	void calculateColorMap();
	void calculateEdgeMap();
	void calculateTextureMap();
	void calculateSaliencyMap();
};