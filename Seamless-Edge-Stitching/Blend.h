#pragma once
#include <opencv2/core.hpp>
#include <vector>
using namespace cv;
using std::vector;

class Blend
{
public:
	Blend(const Mat& leftCanvas, const Mat& rightCanvas, const Mat& imageMask,
		  Rect ROI, const vector<Point2f>& leftCorners, const vector<Point2f>& rightCorners,
		  const vector<Point2f>& overlapCorners, const vector<Point>& seam); 
	void blendImages();

	Mat getBlendedImage() const;
	Mat getBlendMask() const;

private:
	// Inputs
	Mat leftCanvas;
	Mat rightCanvas;
	Mat imageMask;
	Rect ROI;
	vector<Point2f> leftCorners;
	vector<Point2f> rightCorners;
	vector<Point2f> overlapCorners;
	vector<Point> seam;

	Mat blendMask;
	Mat blendedImage;

	void buildMask();
	void composeImage();
	void blendPoisson();

	bool isCorner(Point2f point, const vector<Point2f>& corners) const;
	int  closestCorner(Point point) const;
};