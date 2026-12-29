#pragma once
#include <rclcpp/rclcpp.hpp>
#include <opencv2/highgui/highgui.hpp>

// Патч 13.17: CUDA-путь трекера доступен, если OpenCV собран с cudaoptflow и cudaimgproc.
// Здесь, а не в feature_tracker.h: parameters.cpp его не подключает и без макроса гасил use_gpu.
#include <opencv2/opencv_modules.hpp>
#if defined(HAVE_OPENCV_CUDAOPTFLOW) && defined(HAVE_OPENCV_CUDAIMGPROC)
#define FT_HAVE_CUDA 1
#endif

extern int ROW;
extern int COL;
extern int FOCAL_LENGTH;
const int NUM_OF_CAM = 1;


extern std::string IMAGE_TOPIC;
extern std::string IMU_TOPIC;
extern std::string FISHEYE_MASK;
extern std::vector<std::string> CAM_NAMES;
extern int MAX_CNT;
extern int MIN_DIST;
extern int WINDOW_SIZE;
extern int FREQ;
extern double F_THRESHOLD;
extern int SHOW_TRACK;
extern int STEREO_TRACK;
extern int EQUALIZE;
extern int FISHEYE;
extern int USE_GPU;
extern int PUB_FLOW;
extern bool PUB_THIS_FRAME;

void readParameters(rclcpp::Node::SharedPtr &n);
