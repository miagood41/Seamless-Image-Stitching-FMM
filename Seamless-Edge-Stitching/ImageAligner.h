/*
* File:   ImageAligner.h
* Author: Mia Good
*
* Description:  Declares the ImageAligner class, which aligns two images with SIFT feature
*               matches and a RANSAC homography, places both on a shared canvas, and finds
*               their overlap, masks, corners and seam end points.
*
* Assumptions:  Images are 3-channel BGR with enough matching features to estimate a
*               homography. The image outlines are convex, overlap, and cross each other
*               at exactly 2 points.
*
* Code Use:     Construct with the left and right images, call alignImages(), then read
*               the results through the getters.
*/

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

	Mat getLeftCanvas() const;
	Mat getRightCanvas() const;
	Mat getLeftOverlap() const;
	Mat getRightOverlap() const;
	Mat getLeftImageMask() const;
	Mat getMask() const;

	vector<Point2f> getLeftCorners() const;
	vector<Point2f> getRightCorners() const;
	vector<Point2f> getOverlapCorners() const;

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

	// warpImage
	Mat leftCanvas;
	Mat rightCanvas;
	Mat translation;
	Mat leftImageMask;
	vector<Point2f> leftCorners;
	vector<Point2f> rightCorners;

	// findOverlap
	Mat imageMask;
	Mat leftOverlap;
	Mat rightOverlap;
	Rect  ROI;
	Point seamStart;
	Point seamEnd;
	vector<Point2f> overlapCorners;

	void detectFeatures();
	void estimateHomography();
	void warpImage();
	void findOverlap();

	vector<Point2f> findCorners(const Mat& img) const;
	vector<Point2f> findCrossPoints(const vector<Point2f> overlap) const;
};