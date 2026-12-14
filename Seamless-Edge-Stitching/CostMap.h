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