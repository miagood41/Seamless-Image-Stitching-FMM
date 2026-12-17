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
	/*
	* @brief Creates a CostMap object for the overlap of two aligned images.
	*
	* @param leftOverlap   The left image cropped to the overlap.
	* @param rightOverlap  The right image cropped to the overlap.
	* @param imageMask     The overlap mask, 255 inside the overlap and 0 outside.
	* @pre                 Both overlaps are 3-channel BGR and the same size as the mask.
	* @post                The inputs are stored. No maps are built until buildCostMap() is called.
	*/
	CostMap(const Mat& leftOverlap, const Mat& rightOverlap, const Mat& imageMask);
	
	/*
	* @brief Builds the four feature maps, calculates their weights, and combines them
	*        into the cost map.
	*
	* @pre   The inputs are stored.
	* @post  The cost map and all four feature maps can be read through the getters.
	*/
	void buildCostMap();

	/*
	* @brief Returns the cost map.
	*
	* @return  A copy of the cost map, CV_32F and the size of the mask. Every value is
	*          at least 0.001.
	* @pre     buildCostMap() has been called. Otherwise the returned Mat is all zeros or empty.
	* @post    The object is unchanged.
	*/
	Mat getCostMap() const;

	/*
	* @brief Returns the color map.
	*
	* @return  A copy of the color map, CV_8U and scaled to 0 to 255 within the overlap.
	* @pre     buildCostMap() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
	Mat getColorMap() const;

	/*
	* @brief Returns the edge map.
	*
	* @return  A copy of the edge map, CV_8U with 255 on edges and 0 elsewhere.
	* @pre     buildCostMap() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
	Mat getEdgeMap() const;

	/*
	* @brief Returns the texture map.
	*
	* @return  A copy of the texture map, CV_8U and scaled to 0 to 255 within the overlap.
	* @pre     buildCostMap() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
	Mat getTextureMap() const;

	/*
	* @brief Returns the saliency map.
	*
	* @return  A copy of the saliency map, CV_8U and scaled to 0 to 255 within the overlap.
	* @pre     buildCostMap() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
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

	/*
	* @brief Calculates the weight of each feature map from the combined histogram of
	*        all four maps (Eq. 7 and 8).
	*
	* @pre   All four feature maps are built.
	* @post  weights holds one weight per feature map, in the order color, edge, texture,
	*        saliency. The weights add up to 1. threshold holds the grey level threshold.
	*/
	void calculateWeights();

	/*
	* @brief Finds the Otsu threshold of an image within the overlap mask.
	*
	* @param image     An 8-bit single channel image the size of the mask.
	* @param maxLevel  The highest grey level searched, from 0 to 255.
	* @return          The threshold grey level. Levels below it form the lower class.
	*                  Returns 0 if no split is found.
	* @pre             The mask is set.
	* @post            The object is unchanged.
	*/
	int otsuThreshold(const Mat& image, int maxLevel) const;

	/*
	* @brief Builds the color map from the color distance between the two overlaps.
	*
	* @pre   The inputs are stored.
	* @post  colorMap is CV_8U and scaled to 0 to 255 within the overlap.
	*/
	void calculateColorMap();

	/*
	* @brief Builds the edge map from the edges found in either overlap.
	*
	* @pre   The inputs are stored.
	* @post  edgeMap is CV_8U with 255 on edges and 0 elsewhere.
	*/
	void calculateEdgeMap();

	/*
	* @brief Builds the texture map from the texture difference between the two overlaps.
	*
	* @pre   The inputs are stored.
	* @post  textureMap is CV_8U and scaled to 0 to 255 within the overlap.
	*/
	void calculateTextureMap();

	/*
	* @brief Builds the saliency map from the visual saliency of either overlap.
	*
	* @pre   The inputs are stored.
	* @post  saliencyMap is CV_8U and scaled to 0 to 255 within the overlap.
	*/
	void calculateSaliencyMap();
};