#include "ImageAligner.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <stdexcept>
#include <string>

ImageAligner::ImageAligner(const Mat& leftImage, const Mat& rightImage)
	: leftImage(leftImage), rightImage(rightImage)
{
}

// Matching and feature detection using SIFT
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

void ImageAligner::estimateHomography()
{
	vector<Point2f> leftPoints;
	vector<Point2f> rightPoints;
	
	// Check all the matches, add the keypoint1 position to the leftPoint list
	// and the position of the keypoint2 match to the rightPoint list.
	for (int i = 0; i < matches.size(); i++)
	{
		DMatch match = matches[i];
		leftPoints.push_back(keypoints1[match.queryIdx].pt);
		rightPoints.push_back(keypoints2[match.trainIdx].pt);
	}

	homography = findHomography(leftPoints, rightPoints, RANSAC);
}

vector<Point2f> ImageAligner::findCorners(const Mat& img) const
{
	vector<Point2f> corners = {
		Point2f(0.0, 0.0),
		Point2f(img.cols, 0.0),
		Point2f(img.cols, img.rows),
		Point2f(0.0, img.rows)
	};
	return corners;
}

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

	// Warp and/or shift both images into postive canvas space to be canvas size images
	warpPerspective(leftImage, leftCanvas, translation * homography, canvasSize);
	warpPerspective(rightImage, rightCanvas, translation, canvasSize);

	Mat whiteImage(leftImage.size(), CV_8U, Scalar(255));
	warpPerspective(whiteImage, leftImageMask, translation * homography, canvasSize);
	leftImageMask = (leftImageMask == 255);

	// Update warped and right image's corners
	perspectiveTransform(leftCorners, leftCorners, translation);
	perspectiveTransform(rightCorners, rightCorners, translation);
}

// Returns the points where the overlap's verticies cross the two image's boundaries.
vector<Point2f> ImageAligner::findCrossPoints(vector<Point2f> overlap)
{
	vector<Point2f> crossPoints;

	// Check each vertex of the overlap quad
	for (int i = 0; i < overlap.size(); i++)
	{
		bool isCorner = false;

		// Compare this vertex against all 8 corners of the images
		// If its less than half a pixel away from a corner then its a corner, not a crosspoint.
		for (int j = 0; j < 4; j++)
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

// overlapCorners are the corners of the overlap shape as decimals
// pixelVertices are the corners of the overlap shape as pixels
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
	for (int i = 0; i < overlapCorners.size(); i++)
	{
		int x = cvRound(overlapCorners[i].x);
		int y = cvRound(overlapCorners[i].y);
		pixelVertices.push_back(Point(x, y));
	}

	vector<Point2f> crossPoints;
	crossPoints = findCrossPoints(overlapCorners);
	if (crossPoints.size() != 2)
	{
		throw std::runtime_error("Exactly 2 cross points are allowed, " + std::to_string(crossPoints.size()) + " were found.");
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

// Coordinator
void ImageAligner::alignImages()
{
	detectFeatures();
	estimateHomography();
	warpImage();
	findOverlap();
}

Mat ImageAligner::getLeftCanvas() const
{
	return leftCanvas;
}

Mat ImageAligner::getRightCanvas() const
{
	return rightCanvas;
}

Mat ImageAligner::getLeftImageMask() const
{
	return leftImageMask;
}

Mat ImageAligner::getLeftOverlap() const
{
	return leftOverlap;
}

Mat ImageAligner::getRightOverlap() const
{
	return rightOverlap;
}

Mat ImageAligner::getMask() const
{
	return imageMask;
}

vector<Point2f> ImageAligner::getLeftCorners() const
{
	return leftCorners;
}

vector<Point2f> ImageAligner::getRightCorners() const
{
	return rightCorners;
}

vector<Point2f> ImageAligner::getOverlapCorners() const
{
	return overlapCorners;
}

Rect ImageAligner::getROI() const
{
	return ROI;
}

Point ImageAligner::getSeamStart() const
{
	return seamStart;
}

Point ImageAligner::getSeamEnd() const
{
	return seamEnd;
}