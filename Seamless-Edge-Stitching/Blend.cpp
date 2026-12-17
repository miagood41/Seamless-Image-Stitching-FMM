/*
* File:   Blend.cpp
* Author: Mia Good
* 
* Description:  Joins the aligned images along the seam. Builds a mask for the left image's 
*               side of the seam, composes the stitched canvas, then applies Poisson blending 
*               to hide the seam.
* 
* Assumptions:  The seam is in overlap space and both of its ends lie within 1 pixel of an 
*               overlap corner. Both canvases are the same size and the ROI matches the 
*               overlap mask.
* 
* Code Use:     Construct with the ImageAligner results and the final seam, call blendImages(), 
*               then call getBlendedImage().
*/

#include "Blend.h"
#include <stdexcept>

/*
* @brief Stores the canvases, masks, overlap ROI, corner sets and seam used for blending.
*
* @pre   The inputs come from one ImageAligner and the final seam.
* @post  Each input is copied into its member.
*/
Blend::Blend(const Mat& leftCanvas, const Mat& rightCanvas, const Mat& leftImageMask,
	const Mat& imageMask, Rect ROI, const vector<Point2f>& leftCorners,
	const vector<Point2f>& rightCorners, const vector<Point2f>& overlapCorners,
	const vector<Point>& seam)
	: leftCanvas(leftCanvas), rightCanvas(rightCanvas), leftImageMask(leftImageMask),
	imageMask(imageMask), ROI(ROI), leftCorners(leftCorners), rightCorners(rightCorners),
	overlapCorners(overlapCorners), seam(seam)
{
}

/*
* @brief Converts the point from overlap space to canvas space by adding the ROI origin,
*        then returns the first overlap corner within 1 pixel of it.
*
* @pre   overlapCorners and ROI are set.
* @post  Returns -1 if no corner is within 1 pixel.
*/
int Blend::findCornerIndex(Point point) const
{
	// Convert the point to canvas space to match overlapCorners
	Point2f origin = Point2f(ROI.tl());
	Point2f canvasPoint = Point2f(point) + origin;

	// Find the index of the corner that's within 1 pixel of the point
	for (int i = 0; i < (int)overlapCorners.size(); i++)
	{
		if (norm(overlapCorners[i] - canvasPoint) < 1.0)
		{
			return i;
		}
	}
	return -1;
}

/*
* @brief Compares the distance from the point to each corner against half a pixel.
*
* @pre   The point and corners are in the same space.
* @post  Returns true at the first corner within half a pixel.
*/
bool Blend::isCorner(Point2f point, const vector<Point2f>& corners) const
{
	for (int i = 0; i < (int)corners.size(); i++)
	{
		if (norm(point - corners[i]) < 0.5) { return true; }
	}
	return false;
}

/*
* @brief Forms a polygon from the seam and the overlap corners between the seam end and
*        seam start, then fills it within the overlap mask.
* The mask is inverted if the filled side belongs to the right image, judged by which
* image's corners it holds.
*
* @pre   Both seam ends lie within 1 pixel of an overlap corner.
* @post  blendMask is 255 on the left image's side of the seam and 0 elsewhere.
*/
void Blend::buildMask()
{
	// Index of the overlap corners at the seam start and seam end
	int seamStartIndex = findCornerIndex(seam.front());
	int seamEndIndex   = findCornerIndex(seam.back());

	// Both seam ends must match an overlap corner
	if (seamStartIndex == -1 || seamEndIndex == -1)
	{
		throw std::runtime_error("Overlap corners do not match the seam start or seam end.");
	}

	int count = (int)overlapCorners.size();

	bool hasLeftCorner = false;
	bool hasRightCorner = false;

	// Create a boundary on one side of the seam with the seam points and remaining
	// overlap corners. Track if visited corners are left or right corner.
	vector<Point> maskPoly = seam;
	for (int i = (seamEndIndex + 1) % count; i != seamStartIndex; i = (i + 1) % count)
	{
		Point corner(cvRound(overlapCorners[i].x), cvRound(overlapCorners[i].y));
		maskPoly.push_back(corner - ROI.tl());

		if (isCorner(overlapCorners[i], leftCorners)) { hasLeftCorner = true; }
		if (isCorner(overlapCorners[i], rightCorners)) { hasRightCorner = true; }
	}

	// Set only pixels inside both maskPoly and overlap to white
	blendMask = Mat::zeros(imageMask.size(), CV_8U);
	vector<vector<Point>> polygons = { maskPoly };
	fillPoly(blendMask, polygons, Scalar(255));
	bitwise_and(blendMask, imageMask, blendMask);

	// Check if the filled side belongs to the left or right image.
	// Its a left image if:
	// - it has a right image corner 
	// - it has no corners and the other side has a left image corner
	int prevCornerIndex = (seamEndIndex - 1 + count) % count;
	bool prevIsLeftCorner = isCorner(overlapCorners[prevCornerIndex], leftCorners);
	bool keepFilledSide = hasRightCorner || (!hasLeftCorner && prevIsLeftCorner);

	// Invert the blend mask if the fill was incorrect
	if (!keepFilledSide)
	{
		blendMask = imageMask - blendMask;
	}
}

/*
* @brief Places the left canvas over the right canvas within the left image mask, then
*        restores the right image on its side of the seam within the overlap.
*
* @pre   blendMask is set.
* @post  blendedImage holds the composed image without blending.
*/
void Blend::composeImage()
{
	// Place the left image over the right image, only within its mask
	blendedImage = rightCanvas.clone();
	leftCanvas.copyTo(blendedImage, leftImageMask);

	// Place the right side back into the overlap
	Mat rightSideMask = imageMask - blendMask;
	rightCanvas(ROI).copyTo(blendedImage(ROI), rightSideMask);
}

/*
* @brief Clones the left side of the seam into the composed image with seamlessClone().
* The right side mask is extended 5 pixels past the seam so the destination holds
* right image values along the seam.
*
* @pre   blendedImage holds the composed image and blendMask is set.
* @post  blendedImage holds the Poisson blended image.
*/
void Blend::blendPoisson()
{
	Mat canvasMask = Mat::zeros(blendedImage.size(), CV_8U);
	blendMask.copyTo(canvasMask(ROI));

	Rect maskBounds = boundingRect(canvasMask);
	int centerX = maskBounds.x + maskBounds.width / 2;
	int centerY = maskBounds.y + maskBounds.height / 2;
	Point center(centerX, centerY);

	// seamlessClone() uses the gradients within 3 pixels of the mask edge. 
	// Extend the right side 5 pixels past the seam to give the destination
	// the right image values along the seam.
	Mat rightSideMask = imageMask - blendMask;
	Mat extendedRightSideMask;
	dilate(rightSideMask, extendedRightSideMask, Mat(), Point(-1, -1), 5);
	bitwise_and(extendedRightSideMask, imageMask, extendedRightSideMask);

	Mat destination = blendedImage.clone();
	rightCanvas(ROI).copyTo(destination(ROI), extendedRightSideMask);

	Mat poissonImage;
	seamlessClone(leftCanvas, destination, canvasMask, center, poissonImage, NORMAL_CLONE);
	blendedImage = poissonImage;
}

/*
* @brief Runs the blend steps in order: build the mask, compose the image, then Poisson blend.
*
* @pre   The inputs are stored.
* @post  blendMask and blendedImage are set.
*/
void Blend::blendImages()
{
	buildMask();
	composeImage();
	blendPoisson();
}

/*
* @brief Returns a clone of blendedImage so the caller cannot change the member.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat Blend::getBlendedImage() const
{
	return blendedImage.clone();
}

/*
* @brief Returns a clone of blendMask so the caller cannot change the member.
*
* @pre   None.
* @post  The object is unchanged.
*/
Mat Blend::getBlendMask() const
{
	return blendMask.clone();
}