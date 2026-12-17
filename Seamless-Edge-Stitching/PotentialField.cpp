/*
* File:   PotentialField.cpp
* Author: Mia Good
* 
* Description:  Calculates the arrival time of a wave spreading across the overlap from the 
*               seam start, using the fast marching method. The cost map acts as 1 / speed, 
*               so arrival time rises faster through high cost areas.
* Assumptions:  The cost map is CV_32F with every value above 0 and is the same size as 
*               the mask. The seam start lies inside the mask.
* Code Use:     Construct with a cost map and mask, then call buildPotentialField() with 
*               the start point. Each object builds one field.
*/

#include "PotentialField.h"
#include <algorithm>
#include <cmath>

/*
* @brief Stores the cost map, sets every arrival time to infinity and marks every pixel Far.
*        Pixels outside the overlap mask are then marked Blocked.
*
* @pre   The mask is the same size as the cost map.
* @post  costMap, arrivalTime and statusMap are set.
*/
PotentialField::PotentialField(const Mat& costMap, const Mat& imageMask)
	: costMap(costMap)
{
	arrivalTime = Mat(costMap.size(), CV_32F, Scalar(INF));
	statusMap = Mat(costMap.size(), CV_8U, Scalar(Far));
	statusMap.setTo(Blocked, imageMask == 0);
}

/*
* @brief Sets the start to time 0 and adds it to the narrow band. Each loop takes the pixel
*        with the smallest time from the queue and marks it Alive, skipping pixels that are
*        already Alive. Each of its 4-connected neighbors that is not Alive or Blocked gets a
*        new arrival time, and is added to the queue if the time is lower than its current one.
*        Runs until the queue is empty.
*
* @pre   start lies inside the mask.
* @post  Returns a clone of arrivalTime so the caller cannot change the member.
*/
Mat PotentialField::buildPotentialField(Point seamStart)
{
	// Wave starts at the seam start at Time 0
	arrivalTime.at<float>(seamStart) = 0.0f;
	statusMap.at<uchar>(seamStart) = Narrow;
	narrowBand.push({ 0.0f, seamStart });

	const int dx[4] = { 1, -1, 0, 0 }; // right, left neighbors
	const int dy[4] = { 0, 0, 1, -1 }; // bottom, top neighbors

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
	return arrivalTime.clone();
}

/*
* @brief Returns infinity for a pixel outside the cost map or not yet Alive, so only
*        final times are used in the arrival time calculation.
*
* @pre   None.
* @post  The object is unchanged.
*/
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

/*
* @brief Takes T1 as the smaller left or right neighbor time and T2 as the smaller up or
*        down neighbor time, using the cost map value as 1 / V. When the cost is greater
*        than the difference between T1 and T2, the time is
*        (T1 + T2 + sqrt(2 * cost^2 - (T1 - T2)^2)) / 2. Otherwise it falls back to the cost
*        plus the smaller of T1 and T2.
*
* @pre   The pixel is inside the cost map.
* @post  Returns infinity if both T1 and T2 are infinite.
*/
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