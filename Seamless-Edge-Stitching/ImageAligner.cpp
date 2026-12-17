/*
* File:   ImageAligner.cpp
* Author: Mia Good
* 
* Description:  Aligns two images using SIFT feature matches and a RANSAC homography,  
*               warps both onto a shared canvas, and finds their overlap. Provides the  
*               overlap crops, masks, corners and seam end points used by Seam and Blend.
*
* Assumptions:  Images are 3-channel BGR with enough matching features to estimate a 
*               homography. The image outlines are convex, overlap, and cross each other 
*               at exactly 2 points.
* 
* Code Use:     Construct with the left and right images, call alignImages(), then read 
*               the results through the getters.
*/

#include "ImageAligner.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <stdexcept>
#include <string>

/*
* @brief Stores the left and right images to be aligned.
*
* @pre   None.
* @post  Each input is copied into its member.
*/
ImageAligner::ImageAligner(const Mat& leftImage, const Mat& rightImage)
	: leftImage(leftImage), rightImage(rightImage)
{
}

/*
* @brief Detects SIFT keypoints and descriptors in both images, then matches the descriptors
*        by brute force with cross-check.
*
* @pre   The images are stored.
* @post  Any earlier matches are cleared before the new matches are stored.
*/
void ImageAligner::detectFeatures()
{
	Mat descriptor1, descriptor2;

	Ptr<Feature2D> detector = SIFT::create();
	detector->detectAndCompute(leftImage, noArray(), keypoints1, descriptor1);
	detector->detectAndCompute(rightImage, noArray(), keypoints2, descriptor2);

	// Brute force matching with cross-check
	Ptr<BFMatcher> matcher = BFMatcher::create(detector->defaultNorm(), true);
	matches.clear();
	matcher->match(descriptor1, descriptor2, matches);
}

/*
* @brief Collects the positions of each matched keypoint pair and estimates the homography
*        with RANSAC.
*
* @pre   keypoints1, keypoints2 and matches are set.
* @post  homography is set. Throws std::runtime_error if RANSAC returns an empty matrix.
*/
void ImageAligner::estimateHomography()
{
	vector<Point2f> leftPoints;
	vector<Point2f> rightPoints;
	
	// Check all the matches, add the keypoint1 position to the leftPoint list
	// and the position of the keypoint2 match to the rightPoint list.
	for (int i = 0; i < (int)matches.size(); i++)
	{
		DMatch match = matches[i];
		leftPoints.push_back(keypoints1[match.queryIdx].pt);
		rightPoints.push_back(keypoints2[match.trainIdx].pt);
	}

	homography = findHomography(leftPoints, rightPoints, RANSAC);

	if (homography.empty())
	{
		throw std::runtime_error("Homography could not be estimated.");
	}
}

/*
* @brief Builds the four corners of the image from its width and height, clockwise from
*        the top left.
*
* @pre   None.
* @post  The object is unchanged.
*/
vector<Point2f> ImageAligner::findCorners(const Mat& img) const
{
	vector<Point2f> corners = {
		Point2f(0.0f, 0.0f),
		Point2f((float)img.cols, 0.0f),
		Point2f((float)img.cols, (float)img.rows),
		Point2f(0.0f, (float)img.rows)
	};
	return corners;
}

/*
* @brief Warps the left image's corners into the right image's frame and takes the bounding
*        rectangle of all eight corners as the canvas. A translation shifts the canvas into
*        positive space. Both images and a white mask of the left image are warped onto the
*        canvas, and both sets of corners are moved into canvas space.
*
* @pre   homography is set.
* @post  leftCanvas, rightCanvas, leftImageMask, translation, leftCorners and rightCorners
*        are set.
*/
void ImageAligner::warpImage()
{
	leftCorners = findCorners(leftImage);
	rightCorners  = findCorners(rightImage);

	// Warp the left image's corners into the right image's frame
	perspectiveTransform(leftCorners, leftCorners, homography);

	vector<Point2f> combinedCorners;
	combinedCorners.reserve(leftCorners.size() + rightCorners.size() );
	combinedCorners.insert( combinedCorners.end(), leftCorners.begin(), leftCorners.end() );
	combinedCorners.insert( combinedCorners.end(), rightCorners.begin(), rightCorners.end() );

	// Calculates the smallest rectangle that contains all 8 corner points
	Rect canvasBoundary = boundingRect(combinedCorners);
	Size canvasSize = canvasBoundary.size();

	// Determine the Translation matrix to shift images into canvas space
	translation = Mat::eye(3, 3, CV_64F);
	translation.at<double>(0, 2) = -canvasBoundary.x;
	translation.at<double>(1, 2) = -canvasBoundary.y;

	// Warp and/or shift both images into positive canvas space to be canvas size images
	warpPerspective(leftImage, leftCanvas, translation * homography, canvasSize);
	warpPerspective(rightImage, rightCanvas, translation, canvasSize);

	Mat whiteImage(leftImage.size(), CV_8U, Scalar(255));
	warpPerspective(whiteImage, leftImageMask, translation * homography, canvasSize);
	leftImageMask = (leftImageMask == 255);

	// Update warped and right image's corners
	perspectiveTransform(leftCorners, leftCorners, translation);
	perspectiveTransform(rightCorners, rightCorners, translation);
}

/*
* @brief Compares each overlap vertex against all eight image corners. A vertex within half
*        a pixel of an image corner counts as a corner, not a cross point.
*
* @pre   leftCorners and rightCorners are in canvas space.
* @post  The object is unchanged.
*/
vector<Point2f> ImageAligner::findCrossPoints(const vector<Point2f>& overlap) const
{
	vector<Point2f> crossPoints;

	// Check each vertex of the overlap
	for (int i = 0; i < (int)overlap.size(); i++)
	{
		bool isCorner = false;

		// Compare this vertex against all 8 corners of the images
		// If its less than half a pixel away from a corner then its a corner, not a crosspoint.
		for (int j = 0; j < (int)leftCorners.size(); j++)
		{
			if (norm(overlap[i] - leftCorners[j]) < 0.5 || norm(overlap[i] - rightCorners[j]) < 0.5)
			{
				isCorner = true;
				break;
			}
		}

		// Add the vertices that aren't corners
		if (!isCorner) {
			crossPoints.push_back(overlap[i]);
		}
	}
	return crossPoints;
}

/*
* @brief Intersects the two image outlines to get the overlap polygon, fills it into a
*        canvas sized mask, and crops both canvases and the mask to its bounding rectangle.
*        The two cross points become the seam start and end in overlap space.
*
* @pre   leftCanvas, rightCanvas, leftCorners and rightCorners are set.
* @post  overlapCorners, ROI, imageMask, leftOverlap, rightOverlap, seamStart and seamEnd
*        are set. Throws std::runtime_error if the images do not overlap, an outline is not
*        convex, or there are not exactly 2 cross points.
*/
void ImageAligner::findOverlap()
{
	// Finds the shape created by the two overlapping sets of corner points
	if (isContourConvex(leftCorners) && isContourConvex(rightCorners))
	{
		float overlapArea = intersectConvexConvex(leftCorners, rightCorners, overlapCorners);
		if (overlapArea <= 0)
		{
			throw std::runtime_error("Images do not overlap.");
		}
		//std::cout << "Overlap coordinates: " << Mat(overlapCorners) << std::endl;
	} 
	else
	{
		throw std::runtime_error("Input images must be convex.");
	}
		
	// The overlap points are pixels, which require integer values so
	// round to the nearest integer.
	vector<Point> pixelVertices;
	for (int i = 0; i < (int)overlapCorners.size(); i++)
	{
		int x = cvRound(overlapCorners[i].x);
		int y = cvRound(overlapCorners[i].y);
		pixelVertices.push_back(Point(x, y));
	}

	vector<Point2f> crossPoints;
	crossPoints = findCrossPoints(overlapCorners);
	if (crossPoints.size() != 2)
	{
		throw std::runtime_error("Exactly 2 cross points are allowed, " + 
			std::to_string(crossPoints.size()) + " were found.");
	}

	// Draws a white shape where the boundaries overlap, on a new canvas sized Mat 
	Mat regionMask = Mat::zeros(leftCanvas.size(), CV_8UC1);
	fillConvexPoly(regionMask, pixelVertices, Scalar(255));
	ROI = boundingRect(regionMask);

	// Copy the overlap region of each image to a new canvas size Mat
	Mat leftImageCrop, rightImageCrop;
	leftCanvas.copyTo(leftImageCrop, regionMask);
	rightCanvas.copyTo(rightImageCrop, regionMask);

	// Crop to just the region of interest
	leftImageCrop  = leftImageCrop(ROI).clone();
	rightImageCrop = rightImageCrop(ROI).clone();
	regionMask = regionMask(ROI).clone();

	imageMask    = regionMask;
	leftOverlap  = leftImageCrop;
	rightOverlap = rightImageCrop;

	Point2f origin = Point2f(ROI.tl());
	seamStart   = crossPoints[0] - origin;
	seamEnd     = crossPoints[1] - origin;
}

/*
* @brief Runs the alignment steps in order: detect features, estimate the homography, warp,
*        then find the overlap.
*
* @pre   The images are stored.
* @post  All members are set. Exceptions from the steps are passed to the caller.
*/
void ImageAligner::alignImages()
{
	detectFeatures();
	estimateHomography();
	warpImage();
	findOverlap();
}

/*
* @brief Returns a clone of leftCanvas.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat ImageAligner::getLeftCanvas() const
{
	return leftCanvas.clone();
}

/*
* @brief Returns a clone of rightCanvas.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat ImageAligner::getRightCanvas() const
{
	return rightCanvas.clone();
}

/*
* @brief Returns a clone of leftImageMask.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat ImageAligner::getLeftImageMask() const
{
	return leftImageMask.clone();
}

/*
* @brief Returns a clone of leftOverlap.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat ImageAligner::getLeftOverlap() const
{
	return leftOverlap.clone();
}

/*
* @brief Returns a clone of rightOverlap.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat ImageAligner::getRightOverlap() const
{
	return rightOverlap.clone();
}

/*
* @brief Returns a clone of imageMask.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat ImageAligner::getMask() const
{
	return imageMask.clone();
}

/*
* @brief Returns leftCorners by value.
*
* @pre   None.
* @post  The object is unchanged.
*/
vector<Point2f> ImageAligner::getLeftCorners() const
{
	return leftCorners;
}

/*
* @brief Returns rightCorners by value.
*
* @pre   None.
* @post  The object is unchanged.
*/
vector<Point2f> ImageAligner::getRightCorners() const
{
	return rightCorners;
}

/*
* @brief Returns overlapCorners by value.
*
* @pre   None.
* @post  The object is unchanged.
*/
vector<Point2f> ImageAligner::getOverlapCorners() const
{
	return overlapCorners;
}

/*
* @brief Returns ROI by value.
*
* @pre   None.
* @post  The object is unchanged.
*/
Rect ImageAligner::getROI() const
{
	return ROI;
}

/*
* @brief Returns seamStart by value.
*
* @pre   None.
* @post  The object is unchanged.
*/
Point ImageAligner::getSeamStart() const
{
	return seamStart;
}

/*
* @brief Returns seamEnd by value.
*
* @pre   None.
* @post  The object is unchanged.
*/
Point ImageAligner::getSeamEnd() const
{
	return seamEnd;
}