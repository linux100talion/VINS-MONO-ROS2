#pragma once

#include <cstdio>
#include <iostream>
#include <queue>
#include <execinfo.h>
#include <csignal>
#include <rcutils/logging_macros.h>

#include <opencv2/opencv.hpp>
#include <eigen3/Eigen/Dense>

#include "camodocal/camera_models/CameraFactory.h"
#include "camodocal/camera_models/CataCamera.h"
#include "camodocal/camera_models/PinholeCamera.h"

#include "parameters.h"

// Патч 13.17: CUDA-путь трекера (use_gpu в конфиге); FT_HAVE_CUDA — в parameters.h.
#ifdef FT_HAVE_CUDA
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaoptflow.hpp>
#endif
#include "tic_toc.h"

using namespace std;
using namespace camodocal;
using namespace Eigen;

bool inBorder(const cv::Point2f &pt);

void reduceVector(vector<cv::Point2f> &v, vector<uchar> status);
void reduceVector(vector<int> &v, vector<uchar> status);

class FeatureTracker
{
  public:
    FeatureTracker();

    void readImage(const cv::Mat &_img,double _cur_time);

    void setMask();

    void addPoints();

    bool updateID(unsigned int i);

    void readIntrinsicParameter(const string &calib_file);

    void showUndistortion(const string &name);

    void rejectWithF();

    void undistortedPoints();

    cv::Mat mask;
    cv::Mat fisheye_mask;
    cv::Mat prev_img, cur_img, forw_img;
    vector<cv::Point2f> n_pts;
    vector<cv::Point2f> prev_pts, cur_pts, forw_pts;
    vector<cv::Point2f> prev_un_pts, cur_un_pts;
    vector<cv::Point2f> pts_velocity;
    vector<int> ids;
    vector<int> track_cnt;
    map<int, cv::Point2f> cur_un_pts_map;
    map<int, cv::Point2f> prev_un_pts_map;
    camodocal::CameraPtr m_camera;
    double cur_time;
    double prev_time;

    static int n_id;

  private:
    // CPU-путь: CLAHE создаётся один раз (раньше — на каждом кадре)
    cv::Ptr<cv::CLAHE> clahe_;
#ifdef FT_HAVE_CUDA
    // GPU-путь: кадры живут на GPU, на CPU только точки. g_cur_ — прошлый кадр (после CLAHE),
    // g_forw_ — текущий; в конце readImage меняются местами (без аллокаций на кадре)
    void uploadGpu(const cv::Mat &_img);
    void trackGpu(vector<uchar> &status);
    void detectGpu(int n_max_cnt);
    cv::cuda::GpuMat g_raw_, g_cur_, g_forw_, g_mask_, g_prev_pts_, g_next_pts_, g_status_, g_corners_;
    cv::Ptr<cv::cuda::CLAHE> g_clahe_;
    cv::Ptr<cv::cuda::SparsePyrLKOpticalFlow> g_lk_;
    cv::Ptr<cv::cuda::CornersDetector> g_gftt_;
#endif
};
