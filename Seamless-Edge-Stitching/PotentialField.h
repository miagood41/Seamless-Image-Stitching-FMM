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