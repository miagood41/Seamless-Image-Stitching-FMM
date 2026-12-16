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
	Seam(const Mat& leftImage, const Mat& rightImage, const Mat& imageMask, Point start, Point end);

	void findSeam();
	void evaluateSeam();
	void optimizeSeam(int range);

	vector<Point> getSeam() const;
	vector<float> getSDSIM() const;
	vector<float> getMAE() const;
	float getMeanSDSIM() const;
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
	float meanSDSIM;
	float meanMAE;

	float calculateMean(const vector<float>& values) const;
	vector<float> calculateSDSIM(const Mat& leftGray, const Mat& rightGray) const;
	vector<float> calculateMAE(const Mat& leftGray, const Mat& rightGray) const;

	vector<Point> findSeam(const Mat& imageMask, Point start, Point end) const;
	vector<Point> extractGreedySeam(const Mat& arrivalTime, Point start, Point end) const;
	vector<Point> extractSeam(const Mat& arrivalTime, Point start, Point end) const;
	void calculateGradients(const Mat& arrivalTime, Mat& gradX, Mat& gradY) const;
	float calculateDifference(const Mat& arrivalTime, Point pixel, Point direction) const;
	Point2f interpolateGradient(const Mat& gradX, const Mat& gradY, Point2f position) const;
	Point findLowestNeighbor(const Mat& arrivalTime, Point pixel) const;
	float interpolateTime(const Mat& arrivalTime, Point2f position) const;
	
	int truncateSeam(int range) const;
	Mat findRemainingImage(Point truncation) const;
};