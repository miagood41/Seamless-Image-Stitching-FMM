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
	/*
	* @brief Creates a PotentialField object for the overlap.
	*
	* @param costMap    The cost map, CV_32F, used as 1 / speed at each pixel.
	* @param imageMask  The overlap mask, 255 inside the overlap and 0 outside.
	* @pre              The cost map has every value above 0 and is the same size as the mask.
	* @post             Every arrival time is infinite. Pixels inside the mask are Far and
	*                   pixels outside it are Blocked.
	*/
	PotentialField(const Mat& costMap, const Mat& imageMask);

	/*
	* @brief Builds the potential field by spreading a wave from the start point with the
	*        fast marching method.
	*
	* @param start  The point the wave starts from, in overlap space.
	* @return       A copy of the arrival time map, CV_32F and the size of the cost map. The start
	*               is 0, and Blocked and unreached pixels are infinite.
	* @pre          start lies inside the mask. The method has not been called on this object
	*               before.
	* @post         Every pixel the wave reaches is Alive and holds its arrival time.
	*/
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

		/*
		* @brief Compares two queue pixels by arrival time.
		*
		* @param other  The queue pixel to compare against.
		* @return       True if this pixel's time is greater than the other's, false otherwise.
		* @pre          None.
		* @post         Neither pixel is changed. Used with greater<> so the queue returns the
		*               smallest time first.
		*/
		bool operator>(const QueuePixel& other) const
		{
			return time > other.time;
		}
	};

	Mat costMap;
	Mat arrivalTime;
	Mat statusMap;

	priority_queue< QueuePixel, vector<QueuePixel>, greater<QueuePixel> > narrowBand;

	/*
	* @brief Returns the arrival time of a pixel if it is final.
	*
	* @param pixel  The pixel to read.
	* @return       The pixel's arrival time if it is Alive, otherwise infinity.
	* @pre          None.
	* @post         The object is unchanged.
	*/
	float getKnownTime(Point pixel) const;

	/*
	* @brief Calculates a pixel's arrival time from its Alive neighbors (Eq. 14).
	*
	* @param pixel  The pixel to calculate.
	* @return       The new arrival time, or infinity if no 4-connected neighbor is Alive.
	* @pre          The pixel is inside the cost map.
	* @post         The object is unchanged.
	*/
	float calculateArrivalTime(Point pixel) const;

	const float INF = std::numeric_limits<float>::infinity();
};