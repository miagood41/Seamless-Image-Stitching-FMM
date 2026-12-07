#include "Seam.h"
#include "CostMap.h"
#include "PotentialField.h"
using std::max;
using std::min;


Seam::Seam(const Mat& leftImage, const Mat& rightImage, const Mat& imageMask, Point start, Point end)
	: leftImage(leftImage), rightImage(rightImage), imageMask(imageMask), seamStart(start), seamEnd(end)
{
}

void Seam::findSeam()
{
	findSeam(imageMask, seamStart, seamEnd);
}

vector<Point> Seam::findSeam(const Mat& imageMask, Point start, Point end)
{
	// Create cost map for the masked area
	CostMap costMap(leftImage, rightImage, imageMask);
	costMap.buildCostMap();

	PotentialField field(costMap.getCostMap(), imageMask);
	Mat arrival = field.buildPotentialField(start);

	return extractSeam(arrival, start, end);
}

// Starting with a 8-connector greedy descent
// Future: sub-pixel gradient descent
vector<Point> Seam::extractSeam(const Mat& arrivalTime, Point start, Point end)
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

		// Check 8 neightbors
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

	reverse(path.begin(), path.end());
	return path;
}

float Seam::calculateMean(const vector<float>& values) const
{
	float total = 0.0f;
	for (int i = 0; i < values.size(); i++)
	{
		total += values[i];
	}
	return total / values.size();
}

// Calculate SSIM
//   SSIM = ((2·μx·μy + C1)(2·σxy + C2)) / ((μx² + μy² + C1)(σx² + σy² + C2))
//   Mu: window mean, Sigma^2: variance, SigmaXY: covariance
//   Constants: C1 = (0.01 * 255)^2  C2 = (0.03 * 255)^2
//   variance: σx² = mean(x²) − mean(x)²
//   covariance: σxy = mean(x·y) − mean(x)·mean(y)
vector<float> Seam::calculateSDSIM(const Mat& leftGray, const Mat& rightGray) const
{
	// Pan uses a 35 x 35 window, Wang uses a 11 x 11 window for SSIM
	Size window(35, 35);

	// Find the means
	Mat leftMean, rightMean;
	boxFilter(leftGray, leftMean, CV_32F, window);
	boxFilter(rightGray, rightMean, CV_32F, window);

	// Square each pixel, then average over the window: mean(x²), mean(y²), mean(x·y)
	Mat leftSqrdMean, rightSqrdMean, productMean;
	boxFilter(leftGray.mul(leftGray), leftSqrdMean, CV_32F, window);
	boxFilter(rightGray.mul(rightGray), rightSqrdMean, CV_32F, window);
	boxFilter(leftGray.mul(rightGray), productMean, CV_32F, window);

	// Average over the window, then square: mean(x)², mean(y)², mean(x)·mean(y)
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
	for (int i = 0; i < seam.size(); i++)
	{
		float ssim = mapSSIM.at<float>(seam[i]);
		result.push_back((1.0f - ssim) / 2.0f);   // converts ssims to sdsim
	}
	return result;
}

vector<float> Seam::calculateMAE(const Mat& leftGray, const Mat& rightGray) const
{
	vector<float> result;
	for (int i = 0; i < seam.size(); i++)
	{
		float left = leftGray.at<float>(seam[i]);
		float right = rightGray.at<float>(seam[i]);
		result.push_back( std::abs(left - right) / 255.0f ); // scale 0 to 1
	}
	return result;
}

// Convert SSIM to SDSIM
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
	
int Seam::truncateSeam(int range)
{
	float threshold = meanSDSIM * meanMAE;
	float average = 0;
	int index = 0;
	int size = (int)seam.size() - 1;

	while (index < seam.size())
	{
		// First and last elements in the range around the given point
		int first = max(0, index - range / 2);
		int last = min(size, index + range / 2);

		float total = 0.0f;
		for (int i = first; i < last; i++)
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
	return seam.size();
}
	
// Rebuild the image overlap using the line perpendicular 
// to the line created by seamStart, seamEnd. 
Mat Seam::findRemainingImage(Point truncation)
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
				remainingImage.at<uchar>(x, y) = 255;
			}
		}
	}
	return remainingImage;
}

void Seam::optimizeSeam(int range)
{
	// Find the index for the truncation point
	int truncIndex = truncateSeam(range);

	// No truncation or optimization needed
	if (truncIndex == seam.size()) { return; }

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

vector<Point> Seam::getSeam() const
{
	return seam;
}

vector<float> Seam::getSDSIM() const
{
	return sdsim;
}
vector<float> Seam::getMAE() const
{
	return mae;
}

float Seam::getMeanSDSIM() const
{
	return meanSDSIM;
}

float Seam::getMeanMAE() const
{
	return meanMAE;
}