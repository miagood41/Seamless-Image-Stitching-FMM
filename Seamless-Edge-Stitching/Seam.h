#pragma once
#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>
#include <algorithm>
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

	vector<Point> findSeam(const Mat& imageMask, Point start, Point end);
	vector<Point> extractSeam(const Mat& arrivalTime, Point start, Point end);
	
	int truncateSeam(int range);
	Mat findRemainingImage(Point truncation);
};


