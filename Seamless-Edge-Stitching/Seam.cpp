#include "Seam.h"

Seam::Seam(const Mat& leftImage, const Mat& rightImage, const Mat& imageMask, Point start, Point end)
	: leftImage(leftImage), rightImage(rightImage), imageMask(imageMask), seamStart(start), seamEnd(end)
{
}

void Seam::findSeam()
{
}

vector<Point> Seam::findSeam(const Mat& imageMask, Point start, Point end)
{
	return vector<Point> { (0, 0) };
}

// Starting with a 8-connector greedy descent
// Future: sub-pixel gradient descent
vector<Point> Seam::extractSeam(const Mat& arrivalTime, Point start, Point end)
{
	Rect boundary(0, 0, arrivalTime.cols, arrivalTime.rows);

	vector<Point> path;  // descent path
	Point current = end; // start at end
	path.push_back(current);

	while (current != start)
	{
		Point next = current;
		float lowest = arrivalTime.at<float>(current);

		// Check 8 neightbors


	}
}
	
void Seam::evaluateSeam()
{

}
	
Point Seam::truncateSeam(int window)
{
	Point seam;
	return seam;
}
	
Mat Seam::findRemainingImage(Point truncation)
{
	Mat img;
	return img;
}

vector<Point> Seam::optimizeSeam()
{
	return vector<Point> { (0, 0) };
}

vector<Point> Seam::getSeam() const
{
	return vector<Point> { (0, 0) };
}

vector<float> Seam::getSDSIM() const
{
	return vector<float> { 0.0 };
}
vector<float> Seam::getMAE() const
{
	return vector<float> { 0.0 };
}

float Seam::getMeanSDSIM() const
{
	return 0.0;
}

float Seam::getMeanMAE() const
{
	return 0.0;
}