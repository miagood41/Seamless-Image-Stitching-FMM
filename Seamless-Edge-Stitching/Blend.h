/*
* File:   Blend.h
* Author: Mia Good
*
* Description:  Declares the Blend class, which joins two aligned images along a seam.
*               Blend builds a mask for the left image's side of the seam, composes the
*               stitched canvas, and applies Poisson blending to hide the seam.
*
* Assumptions:  The seam is in overlap space and both of its ends lie within 1 pixel of an
*               overlap corner. Both canvases are the same size and the ROI matches the
*               overlap mask.
*
* Code Use:     Construct with the ImageAligner results and the final seam, call blendImages(),
*               then call getBlendedImage().
*/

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
	/*
	* @brief Creates a Blend object from the aligned canvases, masks, corners and seam.
	*
	* @param leftCanvas      The warped left image on the shared canvas.
	* @param rightCanvas     The right image on the shared canvas.
	* @param leftImageMask   The mask of the warped left image on the canvas.
	* @param imageMask       The overlap mask, cropped to the ROI.
	* @param ROI             The overlap's bounding rectangle on the canvas.
	* @param leftCorners     The warped left image's corners in canvas space.
	* @param rightCorners    The right image's corners in canvas space.
	* @param overlapCorners  The overlap polygon's corners in canvas space.
	* @param seam            The seam points in overlap space, from seam start to seam end.
	* @pre                   All inputs except the seam come from the same ImageAligner after
	*                        alignImages(). The seam is not empty.
	* @post                  The inputs are stored. Nothing is blended until blendImages() is called.
	*/
	Blend(const Mat& leftCanvas, const Mat& rightCanvas, const Mat& leftImageMask, 
		const Mat& imageMask, Rect ROI, const vector<Point2f>& leftCorners, 
		const vector<Point2f>& rightCorners, const vector<Point2f>& overlapCorners,
		const vector<Point>& seam); 
	
	/*
	* @brief Blends the two canvases along the seam into one stitched image.
	*
	* @pre   Both ends of the seam lie within 1 pixel of an overlap corner.
	* @post  The stitched image and blend mask can be read through the getters.
	*        Throws std::runtime_error if a seam end does not match an overlap corner.
	*/
	void blendImages();

	/*
	* @brief Returns the stitched image.
	*
	* @return  A copy of the stitched image, the size of the canvas.
	* @pre     blendImages() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
	Mat getBlendedImage() const;

	/*
	* @brief Returns the blend mask.
	*
	* @return  A copy of the blend mask in overlap space. Pixels taken from the left image
	*          are 255 and all others are 0.
	* @pre     blendImages() has been called. Otherwise the returned Mat is empty.
	* @post    The object is unchanged.
	*/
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

	/*
	* @brief Builds the blend mask, which marks the overlap pixels on the left image's
	*        side of the seam.
	*
	* @pre   The inputs are stored.
	* @post  blendMask is set in overlap space. Throws std::runtime_error if a seam end
	*        does not match an overlap corner.
	*/
	void buildMask();

	/*
	* @brief Composes the stitched image without blending, using the left image on its
	*        side of the seam and the right image on the other.
	*
	* @pre   buildMask() has run.
	* @post  blendedImage holds the composed image.
	*/
	void composeImage();

	/*
	* @brief Hides the seam in the composed image with Poisson blending.
	*
	* @pre   composeImage() has run.
	* @post  blendedImage holds the blended image.
	*/
	void blendPoisson();

	/*
	* @brief Finds the overlap corner at a seam end.
	*
	* @param point  A point in overlap space.
	* @return       The index in overlapCorners of the corner within 1 pixel of the point,
	*               or -1 if no corner matches.
	* @pre          overlapCorners and ROI are set.
	* @post         The object is unchanged.
	*/
	int  findCornerIndex(Point point) const;

	/*
	* @brief Checks if a point is one of the given corners.
	*
	* @param point    A point in canvas space.
	* @param corners  A set of corners in canvas space.
	* @return         True if the point is within half a pixel of any corner, false otherwise.
	* @pre            The point and corners are in the same space.
	* @post           The object is unchanged.
	*/
	bool isCorner(Point2f point, const vector<Point2f>& corners) const;
};