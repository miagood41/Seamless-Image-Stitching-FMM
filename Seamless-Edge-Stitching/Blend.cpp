#include "Blend.h"

Blend::Blend(const Mat& leftCanvas, const Mat& rightCanvas, const Mat& leftImageMask,
	const Mat& imageMask, Rect ROI, const vector<Point2f>& leftCorners,
	const vector<Point2f>& rightCorners, const vector<Point2f>& overlapCorners,
	const vector<Point>& seam)
	: leftCanvas(leftCanvas), rightCanvas(rightCanvas), leftImageMask(leftImageMask),
	imageMask(imageMask), ROI(ROI), leftCorners(leftCorners), rightCorners(rightCorners),
	overlapCorners(overlapCorners), seam(seam)
{
}

int Blend::findCornerIndex(Point point) const
{
	// Convert the point to canvas space to match overlapCorners
	Point2f origin = Point2f(ROI.tl());
	Point2f canvasPoint = Point2f(point) + origin;

	// Find the index of the corner that's within 1 pixel of the point
	for (int i = 0; i < overlapCorners.size(); i++)
	{
		if ( norm(overlapCorners[i] - canvasPoint) < 1.0 )
		{
			return i;
		}
	}
	return -1;
}

bool Blend::isCorner(Point2f point, const vector<Point2f>& corners) const
{
	for (int i = 0; i < corners.size(); i++)
	{
		if (norm(point - corners[i]) < 0.5) { return true; }
	}
	return false;
}

// Builds the blend mask, which marks the side of the seam
// taken from the left image.
void Blend::buildMask()
{
	// Index of the overlap corners at the seam start and seam end
	int seamStartIndex = findCornerIndex(seam.front());
	int seamEndIndex   = findCornerIndex(seam.back());
	int count = overlapCorners.size();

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

void Blend::composeImage()
{
	// Place the left image over the right image, only within its mask
	blendedImage = rightCanvas.clone();
	leftCanvas.copyTo(blendedImage, leftImageMask);

	// Place the right side back into the overlap
	Mat rightSideMask = imageMask - blendMask;
	rightCanvas(ROI).copyTo(blendedImage(ROI), rightSideMask);
}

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

void Blend::blendImages()
{
	buildMask();
	composeImage();
	blendPoisson();
}

Mat Blend::getBlendedImage() const
{
	return blendedImage;
}

Mat Blend::getBlendMask() const
{
	return blendMask;
}