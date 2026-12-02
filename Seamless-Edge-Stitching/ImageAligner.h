#pragma once
#include <opencv2/core.hpp>
#include <vector>
using namespace cv;
using std::vector;

class ImageAligner
{
public:
	ImageAligner(const Mat& leftImage, const Mat& rightImage);
	void alignImages();

	Mat getLeftOverlap() const;
	Mat getRightOverlap() const;
	Mat getMask() const;

	Rect  getROI() const;
	Point getSeamStart() const;
	Point getSeamEnd() const;

private:
	// Image Input
	Mat leftImage;
	Mat rightImage;

	// detectFeatures
	vector<DMatch> matches;
	vector<KeyPoint> keypoints1;
	vector<KeyPoint> keypoints2;

	// estimateHomography
	Mat homography;

	// warpImages
	Mat leftCanvas;
	Mat rightCanvas;
	Mat translation;
	vector<Point2f> leftCorners;
	vector<Point2f> rightCorners;

	// findOverlap
	Mat imageMask;
	Mat leftOverlap;
	Mat rightOverlap;
	Rect  ROI;
	Point seamStart;
	Point seamEnd;

	void detectFeatures();
	void estimateHomography();
	void warpImage();
	void findOverlap();

	vector<Point2f> findCorners(const Mat& img) const;
	vector<Point2f> findCrossPoints(vector<Point2f> overlap);
};