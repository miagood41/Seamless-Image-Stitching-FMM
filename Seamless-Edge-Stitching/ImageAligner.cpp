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
*/
ImageAligner::ImageAligner(const Mat& leftImage, const Mat& rightImage)
	: leftImage(leftImage), rightImage(rightImage)
{
}

/*
* @brief Detects SIFT keypoints and descriptors in both images and matches them.
* Matching uses brute force with cross-check.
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
* @brief Estimates the homography that maps the left image onto the right image's frame.
* Uses the matched keypoint positions with RANSAC.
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
* @brief Returns the four corners of the image, clockwise from the top left.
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
* @brief Warps the left image into the right image's frame and places both images on a shared canvas.
* The canvas is the bounding rectangle of all eight corners, shifted into positive space.
* Also builds the left image mask and moves both sets of corners into canvas space.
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
* @brief Returns the overlap vertices where the two image boundaries cross.
* A vertex within half a pixel of an image corner counts as a corner, not a cross point.
*/
vector<Point2f> ImageAligner::findCrossPoints(const vector<Point2f> overlap) const
{
	vector<Point2f> crossPoints;

	// Check each vertex of the overlap
	for (int i = 0; i < (int)overlap.size(); i++)
	{
		bool isCorner = false;

		// Compare this vertex against all 8 corners of the images
		// If its less than half a pixel away from a corner then its a corner, not a crosspoint.
		for (int j = 0; j < leftCorners.size(); j++)
		{
			if (norm(overlap[i] - leftCorners[j]) < 0.5 || norm(overlap[i] - rightCorners[j]) < 0.5)
			{
				isCorner = true;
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
* @brief Finds the overlap of the two images and crops both canvases and the overlap mask to its bounding rectangle.
* The two cross points become the seam start and end in overlap space.
* Throws if the images do not overlap, are not convex, or do not have exactly 2 cross points.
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
* @brief Runs the alignment steps in order: detect features, estimate the homography, warp, then find the overlap.
*/
void ImageAligner::alignImages()
{
	detectFeatures();
	estimateHomography();
	warpImage();
	findOverlap();
}

/*
* @brief Returns the warped left image on the canvas.
*/
Mat ImageAligner::getLeftCanvas() const
{
	return leftCanvas.clone();
}

/*
* @brief Returns the shifted right image on the canvas.
*/
Mat ImageAligner::getRightCanvas() const
{
	return rightCanvas.clone();
}

/*
* @brief Returns the mask of the warped left image on the canvas.
*/
Mat ImageAligner::getLeftImageMask() const
{
	return leftImageMask.clone();
}

/*
* @brief Returns the left image cropped to the overlap.
*/
Mat ImageAligner::getLeftOverlap() const
{
	return leftOverlap.clone();
}

/*
* @brief Returns the right image cropped to the overlap.
*/
Mat ImageAligner::getRightOverlap() const
{
	return rightOverlap.clone();
}

/*
* @brief Returns the overlap mask, cropped to the overlap's bounding rectangle.
*/
Mat ImageAligner::getMask() const
{
	return imageMask.clone();
}

/*
* @brief Returns the warped left image's corners in canvas space.
*/
vector<Point2f> ImageAligner::getLeftCorners() const
{
	return leftCorners;
}

/*
* @brief Returns the right image's corners in canvas space.
*/
vector<Point2f> ImageAligner::getRightCorners() const
{
	return rightCorners;
}

/*
* @brief Returns the overlap polygon's corners in canvas space.
*/
vector<Point2f> ImageAligner::getOverlapCorners() const
{
	return overlapCorners;
}

/*
* @brief Returns the overlap's bounding rectangle on the canvas.
*/
Rect ImageAligner::getROI() const
{
	return ROI;
}

/*
* @brief Returns the seam start point in overlap space.
*/
Point ImageAligner::getSeamStart() const
{
	return seamStart;
}

/*
* @brief Returns the seam end point in overlap space.
*/
Point ImageAligner::getSeamEnd() const
{
	return seamEnd;
}