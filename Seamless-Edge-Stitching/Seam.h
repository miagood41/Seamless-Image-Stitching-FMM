/*
* File:   Seam.h
* Author: Mia Good
*
* Description:  Declares the Seam class, which finds a seam between the seam start and end
*               from the potential field's arrival times, evaluates it with SDSIM and MAE,
*               and optimizes it by finding a new seam past a truncation point.
*
* Assumptions:  Both overlaps are 3-channel BGR and the same size as the mask. The seam start
*               and end lie inside the overlap and are connected through it.
*
* Code Use:     Construct, then call findSeam(), evaluateSeam() and optimizeSeam(range) in
*               order. Read the seam and its metrics through the getters.
*/

#pragma once
#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <limits>
#include <cmath>
#include <stdexcept>
#include <vector>
using namespace cv;
using std::vector;

class Seam 
{
public:
	/*
	* @brief Creates a Seam object for the overlap of two aligned images.
	*
	* @param leftImage   The left image cropped to the overlap.
	* @param rightImage  The right image cropped to the overlap.
	* @param imageMask   The overlap mask, 255 inside the overlap and 0 outside.
	* @param start       The seam start point, in overlap space.
	* @param end         The seam end point, in overlap space.
	* @pre               Both overlaps are 3-channel BGR and the same size as the mask. The start
	*                    and end lie inside the overlap and are connected through it.
	* @post              The inputs are stored. No seam is found until findSeam() is called.
	*/
	Seam(const Mat& leftImage, const Mat& rightImage, const Mat& imageMask, Point start, Point end);

	/*
	* @brief Finds the seam across the full overlap from the seam start to the seam end.
	*
	* @pre   The inputs are stored.
	* @post  The seam can be read through getSeam(). Throws std::runtime_error if the seam
	*        cannot be extracted.
	*/
	void findSeam();

	/*
	* @brief Evaluates the seam with SDSIM and MAE at each seam point.
	*
	* @pre   findSeam() has been called.
	* @post  The SDSIM and MAE at each point and their means can be read through the getters.
	*/
	void evaluateSeam();

	/*
	* @brief Optimizes the seam by finding a new seam past the first point where the local
	*        error reaches the seam's mean error.
	*
	* @param range  The number of seam points in the window averaged at each point.
	* @pre          evaluateSeam() has been called.
	* @post         If a truncation point is found, the seam is kept up to that point, the rest
	*               is replaced by a new seam, and the full seam is evaluated again. Otherwise
	*               the seam is unchanged. Throws std::runtime_error if the new seam cannot be
	*               extracted.
	*/
	void optimizeSeam(int range);

	/*
	* @brief Returns the seam.
	*
	* @return  The seam points in overlap space, from seam start to seam end.
	* @pre     findSeam() has been called. Otherwise the returned vector is empty.
	* @post    The object is unchanged.
	*/
	vector<Point> getSeam() const;

	/*
	* @brief Returns the SDSIM at each seam point.
	*
	* @return  The SDSIM values, in the same order as the seam points.
	* @pre     evaluateSeam() has been called. Otherwise the returned vector is empty.
	* @post    The object is unchanged.
	*/
	vector<float> getSDSIM() const;

	/*
	* @brief Returns the MAE at each seam point.
	*
	* @return  The MAE values from 0 to 1, in the same order as the seam points.
	* @pre     evaluateSeam() has been called. Otherwise the returned vector is empty.
	* @post    The object is unchanged.
	*/
	vector<float> getMAE() const;

	/*
	* @brief Returns the mean SDSIM of the seam.
	*
	* @return  The mean SDSIM.
	* @pre     evaluateSeam() has been called. Otherwise the value is 0.
	* @post    The object is unchanged.
	*/
	float getMeanSDSIM() const;

	/*
	* @brief Returns the mean MAE of the seam.
	*
	* @return  The mean MAE.
	* @pre     evaluateSeam() has been called. Otherwise the value is 0.
	* @post    The object is unchanged.
	*/
	float getMeanMAE() const;

private:
	// Inputs
	Mat leftImage;
	Mat rightImage;
	Mat imageMask;
	Point seamStart;
	Point seamEnd;

	// findSeam
	vector<Point> seam;

	// evaluateSeam
	vector<float> sdsim;
	vector<float> mae;
	float meanSDSIM = 0.0f;
	float meanMAE = 0.0f;

	/*
	* @brief Returns the mean of a list of values.
	*
	* @param values  The values to average.
	* @return        The mean of the values.
	* @pre           values is not empty.
	* @post          The object is unchanged.
	*/
	float calculateMean(const vector<float>& values) const;

	/*
	* @brief Returns the SDSIM at each seam point.
	*
	* @param leftGray   The left overlap in grayscale, CV_32F.
	* @param rightGray  The right overlap in grayscale, CV_32F.
	* @return           The SDSIM values, in the same order as the seam points.
	* @pre              The seam is set.
	* @post             The object is unchanged.
	*/
	vector<float> calculateSDSIM(const Mat& leftGray, const Mat& rightGray) const;

	/*
	* @brief Returns the MAE at each seam point.
	*
	* @param leftGray   The left overlap in grayscale, CV_32F.
	* @param rightGray  The right overlap in grayscale, CV_32F.
	* @return           The MAE values from 0 to 1, in the same order as the seam points.
	* @pre              The seam is set.
	* @post             The object is unchanged.
	*/
	vector<float> calculateMAE(const Mat& leftGray, const Mat& rightGray) const;

	/*
	* @brief Finds a seam from start to end within a masked region.
	*
	* @param regionMask  The region the seam can pass through, 255 inside and 0 outside.
	* @param start       The seam start point, in overlap space.
	* @param end         The seam end point, in overlap space.
	* @return            The seam points, from start to end.
	* @pre               The start and end lie inside the region and are connected through it.
	* @post              The object is unchanged. Throws std::runtime_error if the seam cannot
	*                    be extracted.
	*/
	vector<Point> findSeam(const Mat& regionMask, Point start, Point end) const;

	/*
	* @brief Extracts a seam by greedy descent on the arrival times. Kept for comparison
	*        and not called.
	*
	* @param arrivalTime  The arrival time map from the potential field.
	* @param start        The seam start point, where the arrival time is 0.
	* @param end          The seam end point.
	* @return             The seam points, from start to end.
	* @pre                start and end are inside the arrival time map.
	* @post               The object is unchanged. Throws std::runtime_error if a pixel has
	*                     no lower neighbor.
	*/
	vector<Point> extractGreedySeam(const Mat& arrivalTime, Point start, Point end) const;

	/*
	* @brief Extracts a seam by sub-pixel gradient descent on the arrival times.
	*
	* @param arrivalTime  The arrival time map from the potential field.
	* @param start        The seam start point, where the arrival time is 0.
	* @param end          The seam end point.
	* @return             The seam points, from start to end.
	* @pre                start and end are inside the arrival time map.
	* @post               The object is unchanged. Throws std::runtime_error if no lower
	*                     neighbor exists or the start is not reached.
	*/
	vector<Point> extractSeam(const Mat& arrivalTime, Point start, Point end) const;

	/*
	* @brief Calculates the x and y gradients of the arrival time map.
	*
	* @param arrivalTime  The arrival time map.
	* @param gradX        Output. The x gradient, CV_32F and the size of the map.
	* @param gradY        Output. The y gradient, CV_32F and the size of the map.
	* @pre                None.
	* @post               Infinite pixels have a gradient of 0. The object is unchanged.
	*/
	void calculateGradients(const Mat& arrivalTime, Mat& gradX, Mat& gradY) const;

	/*
	* @brief Returns the finite difference of the arrival time at a pixel in one direction.
	*
	* @param arrivalTime  The arrival time map.
	* @param pixel        The pixel to calculate.
	* @param direction    The direction, (1, 0) for x or (0, 1) for y.
	* @return             The difference, or 0 if neither neighbor in that direction is valid.
	* @pre                The pixel is inside the map.
	* @post               The object is unchanged.
	*/
	float calculateDifference(const Mat& arrivalTime, Point pixel, Point direction) const;

	/*
	* @brief Returns the gradient at a sub-pixel position.
	*
	* @param gradX     The x gradient map.
	* @param gradY     The y gradient map.
	* @param position  The sub-pixel position.
	* @return          The interpolated gradient.
	* @pre             gradX and gradY are the same size.
	* @post            The object is unchanged.
	*/
	Point2f interpolateGradient(const Mat& gradX, const Mat& gradY, Point2f position) const;

	/*
	* @brief Returns the 8-connected neighbor with the lowest arrival time.
	*
	* @param arrivalTime  The arrival time map.
	* @param pixel        The pixel whose neighbors are checked.
	* @return             The lowest neighbor, or the pixel itself if no neighbor is lower.
	* @pre                The pixel is inside the map.
	* @post               The object is unchanged.
	*/
	Point findLowestNeighbor(const Mat& arrivalTime, Point pixel) const;

	/*
	* @brief Returns the arrival time at a sub-pixel position.
	*
	* @param arrivalTime  The arrival time map.
	* @param position     The sub-pixel position.
	* @return             The interpolated arrival time, or infinity if any of the four
	*                     surrounding pixels is infinite.
	* @pre                None.
	* @post               The object is unchanged.
	*/
	float interpolateTime(const Mat& arrivalTime, Point2f position) const;

	/*
	* @brief Finds the truncation point of the seam.
	*
	* @param range  The number of seam points in the window averaged at each point.
	* @return       The index of the truncation point, or the seam size if there is none.
	* @pre          evaluateSeam() has run.
	* @post         The object is unchanged.
	*/
	int truncateSeam(int range) const;

	/*
	* @brief Returns the part of the overlap at or past the truncation point.
	*
	* @param truncation  The truncation point, in overlap space.
	* @return            A mask the size of the overlap mask, 255 for overlap pixels at or past
	*                    the truncation point and 0 elsewhere.
	* @pre               seamStart and seamEnd are different points.
	* @post              The object is unchanged.
	*/
	Mat findRemainingImage(Point truncation) const;
};