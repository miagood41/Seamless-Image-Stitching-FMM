/*
* File:   PotentialField.h
* Author: Mia Good
*
* Description:  Declares the PotentialField class, which calculates the arrival time of a
*               wave spreading across the overlap from the seam start, using the fast
*               marching method with the cost map as 1 / speed.
*
* Assumptions:  The cost map is CV_32F with every value above 0 and is the same size as
*               the mask. The seam start lies inside the mask.
*
* Code Use:     Construct with a cost map and mask, then call buildPotentialField() with
*               the start point. Each object builds one field.
*/

#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <limits>
#include <queue>
#include <functional>
using namespace cv;
using std::vector;
using std::priority_queue;
using std::greater;



class PotentialField
{
public:
	PotentialField(const Mat& costMap, const Mat& imageMask);
	Mat buildPotentialField(Point start);

private:
	enum PixelStatus 
	{
		Far = 0,
		Narrow = 1,
		Alive = 2,
		Blocked = 3
	};

	struct QueuePixel
	{
		float time;
		Point pixel;

		bool operator>(const QueuePixel& other) const
		{
			return time > other.time;
		}
	};

	Mat costMap;
	Mat arrivalTime;
	Mat statusMap;

	priority_queue< QueuePixel, vector<QueuePixel>, greater<QueuePixel> > narrowBand;

	float getKnownTime(Point pixel) const;
	float calculateArrivalTime(Point pixel) const;
	const float INF = std::numeric_limits<float>::infinity();
};