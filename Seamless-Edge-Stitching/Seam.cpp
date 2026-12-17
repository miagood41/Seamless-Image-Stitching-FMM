/*
* File:   Seam.cpp
* Author: Mia Good
* 
* Description:  Finds the seam from the seam start to the seam end by gradient descent on 
*               the potential field's arrival times. Evaluates the seam with SDSIM and MAE  
*               at each point, and optimizes it by finding a new seam after the first point 
*               where the local error reaches the seam's mean error.
* 
* Assumptions:  Both overlaps are 3-channel BGR and the same size as the mask. The seam start
*               and end lie inside the overlap and are connected through it.
* 
* Code Use:     Construct, then call findSeam(), evaluateSeam() and optimizeSeam(range) in 
*               order. Read the seam and its metrics through the getters. extractGreedySeam()
*               is an alternative extraction method and is not called.
*/

#include "Seam.h"
#include "CostMap.h"
#include "PotentialField.h"
using std::max;
using std::min;

/*
* @brief Stores the left and right overlaps, the overlap mask, and the seam start and end points.
*
* @pre   None.
* @post  Each input is copied into its member.
*/
Seam::Seam(const Mat& leftImage, const Mat& rightImage, const Mat& imageMask, Point start, Point end)
	: leftImage(leftImage), rightImage(rightImage), imageMask(imageMask), seamStart(start), seamEnd(end)
{
}

/*
* @brief Finds the seam across the full overlap mask from seamStart to seamEnd and stores it.
*
* @pre   The inputs are stored.
* @post  seam is set.
*/
void Seam::findSeam()
{
	seam = findSeam(imageMask, seamStart, seamEnd);
}

/*
* @brief Builds a cost map and potential field for the masked region, then extracts the
*        seam from the arrival times by gradient descent.
*
* @pre   The start and end lie inside the region.
* @post  Exceptions from the extraction are passed to the caller.
*/
vector<Point> Seam::findSeam(const Mat& regionMask, Point start, Point end) const
{
	// Create cost map for the masked area
	CostMap costMap(leftImage, rightImage, regionMask);
	costMap.buildCostMap();

	PotentialField field(costMap.getCostMap(), regionMask);
	Mat arrival = field.buildPotentialField(start);

	return extractSeam(arrival, start, end);
}

/*
* @brief Starts at the end and moves to the lowest of the 8 neighbors until the start is
*        reached, then reverses the path.
*
* @pre   The arrival time is 0 at the start.
* @post  Throws std::runtime_error if no neighbor is lower than the current pixel.
*/
vector<Point> Seam::extractGreedySeam(const Mat& arrivalTime, Point start, Point end) const
{
	Rect boundary(0, 0, arrivalTime.cols, arrivalTime.rows);

	vector<Point> path;  // descent path
	Point current = end; // start at end
	path.push_back(current);

	// Pixel neighbors
	const Point offset[8] = {
		Point(-1, -1),  Point(0, -1),  Point(1, -1),
		Point(-1,  0),  /* origin */   Point(1,  0),
		Point(-1,  1),  Point(0,  1),  Point(1,  1)
	};

	while (current != start)
	{
		Point next = current;
		float lowest = arrivalTime.at<float>(current);

		// Check 8 neighbors
		for (int i = 0; i < 8; i++)
		{
			Point neighbor = current + offset[i];
			if (!boundary.contains(neighbor)) 
			{ 
				continue; 
			}

			float time = arrivalTime.at<float>(neighbor);
			if (time < lowest)
			{
				lowest = time;
				next = neighbor;
			}
		}

		// No neighbor is lower
		if (next == current)
		{ throw std::runtime_error("No lower neighbor found, unable to extract seam."); }

		current = next;
		path.push_back(current);
	}

	std::reverse(path.begin(), path.end());
	return path;
}

/*
* @brief Starts at the end and steps half a pixel against the interpolated gradient. A step
*        is taken only if it lowers the interpolated arrival time. Otherwise the path moves to
*        the lowest 8-connected neighbor. Each new pixel is added to the path, and the path
*        is reversed once it is within 1 pixel of the start.
*
* @pre   The arrival time is 0 at the start.
* @post  Throws std::runtime_error if no neighbor is lower, or if the start is not reached
*        within the step limit.
*/
vector<Point> Seam::extractSeam(const Mat& arrivalTime, Point start, Point end) const
{
	const float STEP = 0.5f;
	const int MAX_STEPS = 10 * (arrivalTime.rows + arrivalTime.cols);
	Rect boundary(0, 0, arrivalTime.cols, arrivalTime.rows);

	Mat gradX, gradY;
	calculateGradients(arrivalTime, gradX, gradY);

	vector<Point> path;
	Point2f target(start);
	Point2f position(end);
	path.push_back(end);

	for (int i = 0; i < MAX_STEPS; i++)
	{
		// Stop when the path is one pixel or less from the start
		if (norm(position - target) <= 1.0) { break; }

		Point2f gradient = interpolateGradient(gradX, gradY, position);
		float length = (float)norm(gradient);
		Point pixel(cvRound(position.x), cvRound(position.y));

		bool stepCompleted = false;
		if (length > 1e-6f)
		{
			Point2f next = position - gradient * (STEP / length);
			Point nextPixel(cvRound(next.x), cvRound(next.y));

			if (boundary.contains(nextPixel) && !std::isinf(arrivalTime.at<float>(nextPixel)))
			{
				float currentTime = interpolateTime(arrivalTime, position);
				float nextTime = interpolateTime(arrivalTime, next);
				if (nextTime < currentTime)
				{
					position = next;
					stepCompleted = true;
				}
			}
		}

		if (!stepCompleted)
		{
			Point next = findLowestNeighbor(arrivalTime, pixel);
			if (next == pixel)
			{ throw std::runtime_error("No lower neighbor found, unable to extract seam."); }

			position = Point2f(next);
		}

		Point current(cvRound(position.x), cvRound(position.y));
		if (current != path.back())
		{
			path.push_back(current);
		}
	}

	if (norm(position - target) > 1.0)
	{ throw std::runtime_error("Seam did not reach the start"); }

	if (path.back() != start)
	{
		path.push_back(start);
	}

	std::reverse(path.begin(), path.end());
	return path;
}

/*
* @brief Calculates the finite difference in x and y at every finite pixel.
*
* @pre   None.
* @post  gradX and gradY are set. Infinite pixels keep a gradient of 0.
*/
void Seam::calculateGradients(const Mat& arrivalTime, Mat& gradX, Mat& gradY) const
{
	gradX = Mat::zeros(arrivalTime.size(), CV_32F);
	gradY = Mat::zeros(arrivalTime.size(), CV_32F);

	for (int y = 0; y < arrivalTime.rows; y++)
	{
		for (int x = 0; x < arrivalTime.cols; x++)
		{
			if (std::isinf(arrivalTime.at<float>(y, x))) { continue; }

			Point pixel(x, y);
			gradX.at<float>(y, x) = calculateDifference(arrivalTime, pixel, Point(1, 0));
			gradY.at<float>(y, x) = calculateDifference(arrivalTime, pixel, Point(0, 1));
		}
	}
}

/*
* @brief Uses a central difference when both neighbors are in bounds and finite, a one-sided
*        difference when only one is, and 0 when neither is.
*
* @pre   The pixel is inside the map.
* @post  The object is unchanged.
*/
float Seam::calculateDifference(const Mat& arrivalTime, Point pixel, Point direction) const
{
	Rect boundary(0, 0, arrivalTime.cols, arrivalTime.rows);
	Point before = pixel - direction;
	Point after  = pixel + direction;
	float center = arrivalTime.at<float>(pixel);

	bool hasBefore = boundary.contains(before) && !std::isinf(arrivalTime.at<float>(before));
	bool hasAfter  = boundary.contains(after)  && !std::isinf(arrivalTime.at<float>(after));

	if (hasBefore && hasAfter)
	{
		return (arrivalTime.at<float>(after) - arrivalTime.at<float>(before)) / 2.0f;
	}

	if (hasAfter)
	{
		return arrivalTime.at<float>(after) - center;
	}

	if (hasBefore)
	{
		return center - arrivalTime.at<float>(before);
	}

	return 0.0f;
}

/*
* @brief Clamps the position to the map, then weights the four surrounding arrival times by
*        their distance from the position (bilinear interpolation).
*
* @pre   None.
* @post  Returns infinity if any of the four surrounding pixels is infinite.
*/
float Seam::interpolateTime(const Mat& arrivalTime, Point2f position) const
{
	int x0 = min(max((int)std::floor(position.x), 0), arrivalTime.cols - 1);
	int y0 = min(max((int)std::floor(position.y), 0), arrivalTime.rows - 1);
	int x1 = min(x0 + 1, arrivalTime.cols - 1);
	int y1 = min(y0 + 1, arrivalTime.rows - 1);

	float t00 = arrivalTime.at<float>(y0, x0);
	float t10 = arrivalTime.at<float>(y0, x1);
	float t01 = arrivalTime.at<float>(y1, x0);
	float t11 = arrivalTime.at<float>(y1, x1);

	if (std::isinf(t00) || std::isinf(t10) || std::isinf(t01) || std::isinf(t11))
	{
		return std::numeric_limits<float>::infinity();
	}

	float dx = min(max(position.x - x0, 0.0f), 1.0f);
	float dy = min(max(position.y - y0, 0.0f), 1.0f);

	return (1 - dx) * (1 - dy) * t00 + dx * (1 - dy) * t10
		+ (1 - dx) * dy * t01 + dx * dy * t11;
}

/*
* @brief Clamps the position to the map, then weights the four surrounding gradients by
*        their distance from the position (bilinear interpolation).
*
* @pre   gradX and gradY are the same size.
* @post  The object is unchanged.
*/
Point2f Seam::interpolateGradient(const Mat& gradX, const Mat& gradY, Point2f position) const
{
	int x0 = min(max((int)std::floor(position.x), 0), gradX.cols - 1);
	int y0 = min(max((int)std::floor(position.y), 0), gradX.rows - 1);
	int x1 = min(x0 + 1, gradX.cols - 1);
	int y1 = min(y0 + 1, gradX.rows - 1);

	float dx = min(max(position.x - x0, 0.0f), 1.0f);
	float dy = min(max(position.y - y0, 0.0f), 1.0f);

	float w00 = (1 - dx) * (1 - dy);
	float w10 = dx * (1 - dy);
	float w01 = (1 - dx) * dy;
	float w11 = dx * dy;

	float gx = w00 * gradX.at<float>(y0, x0) + w10 * gradX.at<float>(y0, x1)
		+ w01 * gradX.at<float>(y1, x0) + w11 * gradX.at<float>(y1, x1);
	float gy = w00 * gradY.at<float>(y0, x0) + w10 * gradY.at<float>(y0, x1)
		+ w01 * gradY.at<float>(y1, x0) + w11 * gradY.at<float>(y1, x1);

	return Point2f(gx, gy);
}

/*
* @brief Checks each of the 8 neighbors inside the map and keeps the one with the lowest
*        arrival time.
*
* @pre   The pixel is inside the map.
* @post  Returns the pixel itself if no neighbor is lower.
*/
Point Seam::findLowestNeighbor(const Mat& arrivalTime, Point pixel) const
{
	Rect boundary(0, 0, arrivalTime.cols, arrivalTime.rows);
	const Point offset[8] = {
		Point(-1, -1),  Point(0, -1),  Point(1, -1),
		Point(-1,  0),  /* origin */   Point(1,  0),
		Point(-1,  1),  Point(0,  1),  Point(1,  1)
	};

	Point next = pixel;
	float lowest = arrivalTime.at<float>(pixel);

	for (int i = 0; i < 8; i++)
	{
		Point neighbor = pixel + offset[i];
		if (!boundary.contains(neighbor)) { continue; }

		float time = arrivalTime.at<float>(neighbor);
		if (time < lowest)
		{
			lowest = time;
			next = neighbor;
		}
	}
	return next;
}

/*
* @brief Sums the values and divides by their count.
*
* @pre   values is not empty.
* @post  The object is unchanged.
*/
float Seam::calculateMean(const vector<float>& values) const
{
	float total = 0.0f;
	for (int i = 0; i < (int)values.size(); i++)
	{
		total += values[i];
	}
	return total / (float)values.size();
}

/*
* @brief Calculates the SSIM map of the two grayscale overlaps with a 35x35 window, then
*        converts the SSIM at each seam point to SDSIM, (1 - SSIM) / 2.
*
* @pre   seam is set.
* @post  The object is unchanged.
*/
vector<float> Seam::calculateSDSIM(const Mat& leftGray, const Mat& rightGray) const
{
	// Pan uses a 35 x 35 window, Wang uses a 11 x 11 window for SSIM
	Size window(35, 35);

	// Find the means
	Mat leftMean, rightMean;
	boxFilter(leftGray, leftMean, CV_32F, window);
	boxFilter(rightGray, rightMean, CV_32F, window);

	// Square each pixel, then average over the window: mean(x^2), mean(y^2), mean(x*y)
	Mat leftSqrdMean, rightSqrdMean, productMean;
	boxFilter(leftGray.mul(leftGray), leftSqrdMean, CV_32F, window);
	boxFilter(rightGray.mul(rightGray), rightSqrdMean, CV_32F, window);
	boxFilter(leftGray.mul(rightGray), productMean, CV_32F, window);

	// Average over the window, then square: mean(x)^2, mean(y)^2, mean(x) * mean(y)
	Mat leftMeanSqrd  = leftMean.mul(leftMean);
	Mat rightMeanSqrd = rightMean.mul(rightMean);
	Mat meanProduct   = leftMean.mul(rightMean);

	// Find the variances & covariance
	Mat leftVariance  = leftSqrdMean - leftMeanSqrd;
	Mat rightVariance = rightSqrdMean - rightMeanSqrd;
	Mat covariance    = productMean - meanProduct;

	// SSIM constants
	const float C1 = (0.01f * 255) * (0.01f * 255);
	const float C2 = (0.03f * 255) * (0.03f * 255);

	Mat meanTerm     = 2 * meanProduct + C1;
	Mat varianceTerm = 2 * covariance + C2;
	Mat meanSqrdTerm = leftMeanSqrd + rightMeanSqrd + C1;
	Mat varianceSum  = leftVariance + rightVariance + C2;

	Mat numerator   = meanTerm.mul(varianceTerm);
	Mat denominator = meanSqrdTerm.mul(varianceSum);

	Mat mapSSIM;
	divide(numerator, denominator, mapSSIM);

	vector<float> result;
	for (int i = 0; i < (int)seam.size(); i++)
	{
		float ssim = mapSSIM.at<float>(seam[i]);
		result.push_back((1.0f - ssim) / 2.0f);   // converts ssims to sdsim
	}
	return result;
}

/*
* @brief Takes the absolute grey level difference at each seam point and divides it by 255.
*
* @pre   seam is set.
* @post  The object is unchanged.
*/
vector<float> Seam::calculateMAE(const Mat& leftGray, const Mat& rightGray) const
{
	vector<float> result;
	for (int i = 0; i < (int)seam.size(); i++)
	{
		float left = leftGray.at<float>(seam[i]);
		float right = rightGray.at<float>(seam[i]);
		result.push_back( std::abs(left - right) / 255.0f ); // scale 0 to 1
	}
	return result;
}

/*
* @brief Converts both overlaps to CV_32F grayscale, then calculates the SDSIM and MAE at
*        each seam point and their means.
*
* @pre   seam is set.
* @post  sdsim, mae, meanSDSIM and meanMAE are set.
*/
void Seam::evaluateSeam()
{
	Mat leftGray, rightGray;
	cvtColor(leftImage, leftGray, COLOR_BGR2GRAY);
	cvtColor(rightImage, rightGray, COLOR_BGR2GRAY);
	leftGray.convertTo(leftGray, CV_32F);
	rightGray.convertTo(rightGray, CV_32F);

	sdsim = calculateSDSIM(leftGray, rightGray);
	mae   = calculateMAE(leftGray, rightGray);

	meanSDSIM = calculateMean(sdsim);
	meanMAE   = calculateMean(mae);
}

/*
* @brief Averages SDSIM * MAE over a window of range points centered on each seam point,
*        cut short at the seam ends. The threshold is mean SDSIM * mean MAE. Returns the
*        first point where the average reaches the threshold.
*
* @pre   sdsim, mae, meanSDSIM and meanMAE are set.
* @post  Returns the seam size if no point reaches the threshold.
*/
int Seam::truncateSeam(int range) const
{
	float threshold = meanSDSIM * meanMAE;
	float average = 0;
	int index = 0;
	int size = (int)seam.size() - 1;

	while (index < (int)seam.size())
	{
		// First and last elements in the range around the given point
		int first = max(0, index - range / 2);
		int last = min(size, index + range / 2);

		float total = 0.0f;
		for (int i = first; i <= last; i++)
		{
			total += sdsim[i] * mae[i];
		}
		average = total / (last - first + 1);

		// First point averaged value reaches the threshold
		if (average >= threshold)
		{
			return index;
		}
		index++;
	}

	// If no point reaches the threshold
	return (int)seam.size();
}

/*
* @brief Keeps each overlap pixel whose offset from the truncation point has a zero or
*        positive dot product with the direction from seam start to seam end. The dividing
*        line passes through the truncation point, perpendicular to that direction.
*
* @pre   imageMask, seamStart and seamEnd are set.
* @post  The object is unchanged.
*/
Mat Seam::findRemainingImage(Point truncation) const
{
	Point2f dir(seamEnd - seamStart);
	Mat remainingImage = Mat::zeros(imageMask.size(), CV_8U);

	for (int y = 0; y < imageMask.rows; y++)
	{
		for (int x = 0; x < imageMask.cols; x++)
		{
			// Ignore pixels outside the mask
			if (imageMask.at<uchar>(y, x) == 0) { continue; }

			// Positive dot product will be past the truncation point.
			Point2f offset(x - truncation.x, y - truncation.y);
			if (offset.dot(dir) >= 0)
			{
				remainingImage.at<uchar>(y, x) = 255;
			}
		}
	}
	return remainingImage;
}

/*
* @brief Keeps the seam up to the truncation point, finds a new seam from the truncation
*        point to the seam end within the remaining region, and joins the two. The full seam
*        is then evaluated again.
*
* @pre   sdsim, mae, meanSDSIM and meanMAE are set.
* @post  seam and its metrics are updated. The seam is unchanged if no truncation point
*        is found.
*/
void Seam::optimizeSeam(int range)
{
	// Find the index for the truncation point
	int truncIndex = truncateSeam(range);

	// No truncation or optimization needed
	if (truncIndex == (int)seam.size()) { return; }

	Point truncPoint = seam[truncIndex];
	vector<Point> keptSeam;

	for (int i = 0; i < truncIndex; i++)
	{
		keptSeam.push_back(seam[i]);
	}

	Mat remainingImage = findRemainingImage(truncPoint);

	vector<Point> newSeam = findSeam(remainingImage, truncPoint, seamEnd);
	keptSeam.insert(keptSeam.end(), newSeam.begin(), newSeam.end());
	seam = keptSeam;

	evaluateSeam();
}

/*
* @brief Returns seam by value.
* @pre   None.
* @post  The object is unchanged.
*/
vector<Point> Seam::getSeam() const
{
	return seam;
}

/*
* @brief Returns sdsim by value.
* @pre   None.
* @post  The object is unchanged.
*/
vector<float> Seam::getSDSIM() const
{
	return sdsim;
}

/*
* @brief Returns mae by value.
* @pre   None.
* @post  The object is unchanged.
*/
vector<float> Seam::getMAE() const
{
	return mae;
}

/*
* @brief Returns meanSDSIM by value.
* @pre   None.
* @post  The object is unchanged.
*/
float Seam::getMeanSDSIM() const
{
	return meanSDSIM;
}

/*
* @brief Returns meanMAE by value.
* @pre   None.
* @post  The object is unchanged.
*/
float Seam::getMeanMAE() const
{
	return meanMAE;
}