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

constexpr float INF = std::numeric_limits<float>::infinity();

class PotentialField
{
public:
	PotentialField(Mat& costMap, Mat& imageMask);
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

	float getKnownTime(int x, int y) const;
	float calculateArrivalTime(Point pixel) const;
};