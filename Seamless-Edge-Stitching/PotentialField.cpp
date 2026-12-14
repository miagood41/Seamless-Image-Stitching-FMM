#include "PotentialField.h"
#include <algorithm>
#include <cmath>

PotentialField::PotentialField(const Mat& costMap, const Mat& imageMask)
	: costMap(costMap)
{
	arrivalTime = Mat(costMap.size(), CV_32F, Scalar(INF));
	statusMap = Mat(costMap.size(), CV_8U, Scalar(Far));
	statusMap.setTo(Blocked, imageMask == 0);
}

// Take the pixel with the smallest arrival time out of the queue. 
// If it’s already Alive, skip it
// Mark it Alive.
// For each of its neighbours that isn’t Alive or Blocked
//	T1 = the smaller arrival time of that neighbor’s left and right neighbours, 
//	T2 = the smaller of its up and down neighbors.
//	Calculate its arrival time (Eq. 14), use the cost map value 
//	as 1 / V. If either T1 or T2 is still infinity, the formula becomes the  
//	one not infinity plus the cost map value.
//	If the result of that is smaller than the neighbor’s current
//  arrival time, hold that result, mark the neighbor as Narrow,
//  and add it to the queue.
//  Repeat until the queue is empty
Mat PotentialField::buildPotentialField(Point seamStart)
{
	// Wave starts at the seam start at Time 0
	arrivalTime.at<float>(seamStart) = 0.0f;
	statusMap.at<uchar>(seamStart) = Narrow;
	narrowBand.push({ 0.0, seamStart });

	int dx[4] = { 1, -1, 0, 0 }; // right, left neighbors
	int dy[4] = { 0, 0, 1, -1 }; // top, bottom neighbors

	while (!narrowBand.empty())
	{
		QueuePixel smallest = narrowBand.top();
		narrowBand.pop();
		Point p = smallest.pixel;

		if (statusMap.at<uchar>(p) == Alive) { continue; }

		statusMap.at<uchar>(p) = Alive;

		for (int i = 0; i < 4; i++)
		{
			Point neighbor(p.x + dx[i], p.y + dy[i]);

			if (!Rect(0, 0, costMap.cols, costMap.rows).contains(neighbor))
			{
				continue;
			}

			uchar status = statusMap.at<uchar>(neighbor);
			if (status == Alive || status == Blocked) { continue; }

			float newTime = calculateArrivalTime(neighbor);
			if (newTime < arrivalTime.at<float>(neighbor))
			{
				arrivalTime.at<float>(neighbor) = newTime;
				statusMap.at<uchar>(neighbor) = Narrow;
				narrowBand.push({ newTime, neighbor });
			}
		}
	}
	return arrivalTime;
}

float PotentialField::getKnownTime(Point pixel) const
{
	// Not in the costMap bounds
	if (!Rect(0, 0, costMap.cols, costMap.rows).contains(pixel))
	{
		return INF;
	}

	// Not finalized
	if (statusMap.at<uchar>(pixel) != Alive)
	{
		return INF;
	}

	return arrivalTime.at<float>(pixel);
}

// T1 = min(T(x - deltaX, y), T(x + deltaX, y))
// T2 = min(T(x, y - deltaY), T(x, y + deltaY))
// T = T1 + T2 + sqrt(2 * (1 / V)^2 - (T1 - T2)^2
// or T = 1 / V + min(T1, T2)
float PotentialField::calculateArrivalTime(Point pixel) const
{
	float left  = getKnownTime(pixel + Point(-1, 0));
	float right = getKnownTime(pixel + Point(1, 0));
	float up    = getKnownTime(pixel + Point(0, -1));
	float down  = getKnownTime(pixel + Point(0, 1));

	float T1 = std::min(left, right);
	float T2 = std::min(up, down);

	float cost = costMap.at<float>(pixel); // 1 / V
	float diff = std::abs(T1 - T2);

	if (cost > diff)
	{
		return (T1 + T2 + std::sqrt(2 * cost * cost - diff * diff)) / 2;
	}
	
	return cost + std::min(T1, T2);
}