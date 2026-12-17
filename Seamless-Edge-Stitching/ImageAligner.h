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
	/*
	* @brief Creates an ImageAligner object for a pair of overlapping images.
	*
	* @param leftImage   The left image, which is warped onto the right image's frame.
	* @param rightImage  The right image, which stays in its own frame.
	* @pre               Both images are 3-channel BGR and overlap.
	* @post              The images are stored. Nothing is aligned until alignImages() is called.
	*/
	ImageAligner(const Mat& leftImage, const Mat& rightImage);

	/*
	* @brief Aligns the two images, places both on a shared canvas, and finds their overlap.
	*
	* @pre   The images have enough matching features to estimate a homography. Their
	*        outlines are convex, overlap, and cross each other at exactly 2 points.
	* @post  The canvases, masks, corners, overlap crops and seam end points can be read
	*        through the getters. Throws std::runtime_error if the homography cannot be
	*        estimated, the images do not overlap, an outline is not convex, or there are
	*        not exactly 2 cross points.
	*/
	void alignImages();

	/*
	* @brief Returns the warped left image on the canvas.
	*
	* @return  A copy of the left canvas. Pixels outside the warped left image are black.
	* @pre     alignImages() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
	Mat getLeftCanvas() const;

	/*
	* @brief Returns the right image on the canvas.
	*
	* @return  A copy of the right canvas. Pixels outside the right image are black.
	* @pre     alignImages() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
	Mat getRightCanvas() const;

	/*
	* @brief Returns the left image cropped to the overlap.
	*
	* @return  A copy of the left overlap, the size of the ROI. Pixels outside the overlap
	*          are black.
	* @pre     alignImages() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
	Mat getLeftOverlap() const;

	/*
	* @brief Returns the right image cropped to the overlap.
	*
	* @return  A copy of the right overlap, the size of the ROI. Pixels outside the overlap
	*          are black.
	* @pre     alignImages() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
	Mat getRightOverlap() const;

	/*
	* @brief Returns the mask of the warped left image on the canvas.
	*
	* @return  A copy of the mask, CV_8U and the size of the canvas. Pixels fully covered by
	*          the warped left image are 255 and all others are 0.
	* @pre     alignImages() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
	Mat getLeftImageMask() const;

	/*
	* @brief Returns the overlap mask.
	*
	* @return  A copy of the overlap mask, CV_8U and the size of the ROI. Pixels inside the
	*          overlap are 255 and all others are 0.
	* @pre     alignImages() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
	Mat getMask() const;

	/*
	* @brief Returns the warped left image's corners.
	*
	* @return  The four corners in canvas space, clockwise from the top left.
	* @pre     alignImages() has been called. Otherwise the returned vector is empty.
	* @post    The object is unchanged.
	*/
	vector<Point2f> getLeftCorners() const;

	/*
	* @brief Returns the right image's corners.
	*
	* @return  The four corners in canvas space, clockwise from the top left.
	* @pre     alignImages() has been called. Otherwise the returned vector is empty.
	* @post    The object is unchanged.
	*/
	vector<Point2f> getRightCorners() const;

	/*
	* @brief Returns the overlap polygon's corners.
	*
	* @return  The overlap polygon's vertices in canvas space.
	* @pre     alignImages() has been called. Otherwise the returned vector is empty.
	* @post    The object is unchanged.
	*/
	vector<Point2f> getOverlapCorners() const;

	/*
	* @brief Returns the overlap's bounding rectangle.
	*
	* @return  The bounding rectangle of the overlap on the canvas.
	* @pre     alignImages() has been called. Otherwise the rectangle is all zeros.
	* @post    The object is unchanged.
	*/
	Rect  getROI() const;

	/*
	* @brief Returns the seam start point.
	*
	* @return  The first cross point, in overlap space.
	* @pre     alignImages() has been called. Otherwise the point is (0, 0).
	* @post    The object is unchanged.
	*/
	Point getSeamStart() const;

	/*
	* @brief Returns the seam end point.
	*
	* @return  The second cross point, in overlap space.
	* @pre     alignImages() has been called. Otherwise the point is (0, 0).
	* @post    The object is unchanged.
	*/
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

	/*
	* @brief Detects features in both images and matches them.
	*
	* @pre   The images are stored.
	* @post  keypoints1, keypoints2 and matches are set.
	*/
	void detectFeatures();

	/*
	* @brief Estimates the homography that maps the left image onto the right image's frame.
	*
	* @pre   detectFeatures() has run.
	* @post  homography is a 3x3 matrix. Throws std::runtime_error if it cannot be estimated.
	*/
	void estimateHomography();

	/*
	* @brief Places the warped left image and the right image on a shared canvas.
	*
	* @pre   estimateHomography() has run.
	* @post  leftCanvas, rightCanvas, leftImageMask and translation are set. leftCorners and
	*        rightCorners are in canvas space.
	*/
	void warpImage();

	/*
	* @brief Finds the overlap of the two images, its crops and mask, and the seam end points.
	*
	* @pre   warpImage() has run.
	* @post  overlapCorners, ROI, imageMask, leftOverlap, rightOverlap, seamStart and seamEnd
	*        are set. Throws std::runtime_error if the images do not overlap, an outline is
	*        not convex, or there are not exactly 2 cross points.
	*/
	void findOverlap();

	/*
	* @brief Returns the corners of an image.
	*
	* @param img  The image.
	* @return     The four corners, clockwise from the top left, at the outer edges of the image.
	* @pre        None.
	* @post       The object is unchanged.
	*/
	vector<Point2f> findCorners(const Mat& img) const;

	/*
	* @brief Returns the overlap vertices where the two image outlines cross.
	*
	* @param overlap  The overlap polygon's vertices in canvas space.
	* @return         The vertices that are not image corners.
	* @pre            leftCorners and rightCorners are in canvas space.
	* @post           The object is unchanged.
	*/
	vector<Point2f> findCrossPoints(const vector<Point2f>& overlap) const;
};