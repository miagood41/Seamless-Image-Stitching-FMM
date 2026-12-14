#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>
#include <vector>
using namespace cv;
using std::vector;

class Blend
{
public:
	Blend(const Mat& leftCanvas, const Mat& rightCanvas, const Mat& leftImageMask, 
		const Mat& imageMask, Rect ROI, const vector<Point2f>& leftCorners, 
		const vector<Point2f>& rightCorners, const vector<Point2f>& overlapCorners,
		const vector<Point>& seam); 
	
	void blendImages();
	Mat getBlendedImage() const;
	Mat getBlendMask() const;

private:
	// Inputs
	Mat leftCanvas;
	Mat rightCanvas;
	Mat leftImageMask;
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

	int  findCornerIndex(Point point) const;
	bool isCorner(Point2f point, const vector<Point2f>& corners) const;
};