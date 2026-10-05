#include "feature_tracker.h"

int FeatureTracker::n_id = 0;

bool inBorder(const cv::Point2f &pt)
{
    const int BORDER_SIZE = 1;
    int img_x = cvRound(pt.x);
    int img_y = cvRound(pt.y);
    return BORDER_SIZE <= img_x && img_x < COL - BORDER_SIZE && BORDER_SIZE <= img_y && img_y < ROW - BORDER_SIZE;
}

void reduceVector(vector<cv::Point2f> &v, vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}

void reduceVector(vector<int> &v, vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}


FeatureTracker::FeatureTracker()
{
}

void FeatureTracker::setMask()
{
    if(FISHEYE)
        mask = fisheye_mask.clone();
    else
        mask = cv::Mat(ROW, COL, CV_8UC1, cv::Scalar(255));
    

    // prefer to keep features that are tracked for long time
    vector<pair<int, pair<cv::Point2f, int>>> cnt_pts_id;

    for (unsigned int i = 0; i < forw_pts.size(); i++)
        cnt_pts_id.push_back(make_pair(track_cnt[i], make_pair(forw_pts[i], ids[i])));

    sort(cnt_pts_id.begin(), cnt_pts_id.end(), [](const pair<int, pair<cv::Point2f, int>> &a, const pair<int, pair<cv::Point2f, int>> &b)
         {
            return a.first > b.first;
         });

    forw_pts.clear();
    ids.clear();
    track_cnt.clear();

    for (auto &it : cnt_pts_id)
    {
        if (mask.at<uchar>(it.second.first) == 255)
        {
            forw_pts.push_back(it.second.first);
            ids.push_back(it.second.second);
            track_cnt.push_back(it.first);
            cv::circle(mask, it.second.first, MIN_DIST, 0, -1);
        }
    }
}

void FeatureTracker::addPoints()
{
    for (auto &p : n_pts)
    {
        forw_pts.push_back(p);
        ids.push_back(-1);
        track_cnt.push_back(1);
    }
}

#ifdef FT_HAVE_CUDA
// Патч 13.17 (2026-10-05): CUDA-путь. На борту (Orin, 30 кадров 1280×720) CPU-трекер упирался
// в одно ядро (~18 кадров/с из 30), очередь кадров стояла полной — /feature отставал на 3.3 с.
// Кадр загружается на GPU один раз; CLAHE, LK и goodFeatures — там же; на CPU — только точки.
void FeatureTracker::uploadGpu(const cv::Mat &_img)
{
    if (!g_lk_)
    {
        g_clahe_ = cv::cuda::createCLAHE(3.0, cv::Size(8, 8));
        g_lk_ = cv::cuda::SparsePyrLKOpticalFlow::create(cv::Size(21, 21), 3, 30);
        // maxCorners = MAX_CNT, берём первые n: отбор жадный по убыванию качества, префикс
        // списка для MAX_CNT совпадает со списком для n (как maxCorners у CPU-версии)
        g_gftt_ = cv::cuda::createGoodFeaturesToTrackDetector(CV_8UC1, MAX_CNT, 0.01, MIN_DIST);
    }
    if (EQUALIZE)
    {
        g_raw_.upload(_img);
        g_clahe_->apply(g_raw_, g_forw_);
    }
    else
        g_forw_.upload(_img);
}

void FeatureTracker::trackGpu(vector<uchar> &status)
{
    const int n = cur_pts.size();
    g_prev_pts_.upload(cv::Mat(1, n, CV_32FC2, cur_pts.data()));
    g_lk_->calc(g_cur_, g_forw_, g_prev_pts_, g_next_pts_, g_status_);
    cv::Mat next, st;
    g_next_pts_.download(next);
    g_status_.download(st);
    forw_pts.assign(next.ptr<cv::Point2f>(), next.ptr<cv::Point2f>() + n);
    status.assign(st.ptr<uchar>(), st.ptr<uchar>() + n);
}

void FeatureTracker::detectGpu(int n_max_cnt)
{
    g_mask_.upload(mask);
    g_gftt_->detect(g_forw_, g_corners_, g_mask_);
    n_pts.clear();
    if (g_corners_.empty())
        return;
    cv::Mat c;
    g_corners_.download(c);
    const int k = std::min(n_max_cnt, c.cols);
    n_pts.assign(c.ptr<cv::Point2f>(), c.ptr<cv::Point2f>() + k);
}
#endif

void FeatureTracker::readImage(const cv::Mat &_img, double _cur_time)
{
    cv::Mat img;
    TicToc t_r;
    cur_time = _cur_time;
#ifdef FT_HAVE_CUDA
    const bool gpu = USE_GPU;
#else
    const bool gpu = false;
#endif

    if (gpu)
    {
#ifdef FT_HAVE_CUDA
        uploadGpu(_img);
#endif
        img = _img;   // CPU-копия кадра — только размеры/отладка; трекинг идёт по GPU-кадрам
    }
    else if (EQUALIZE)
    {
        if (!clahe_)
            clahe_ = cv::createCLAHE(3.0, cv::Size(8, 8));
        TicToc t_c;
        clahe_->apply(_img, img);
        RCUTILS_LOG_DEBUG("CLAHE costs: %fms", t_c.toc());
    }
    else
        img = _img;

    if (forw_img.empty())
    {
        prev_img = cur_img = forw_img = img;
    }
    else
    {
        forw_img = img;
    }

    forw_pts.clear();

    if (cur_pts.size() > 0)
    {
        TicToc t_o;
        vector<uchar> status;
        vector<float> err;
#ifdef FT_HAVE_CUDA
        if (gpu)
            trackGpu(status);
        else
#endif
        cv::calcOpticalFlowPyrLK(cur_img, forw_img, cur_pts, forw_pts, status, err, cv::Size(21, 21), 3);

        for (int i = 0; i < int(forw_pts.size()); i++)
            if (status[i] && !inBorder(forw_pts[i]))
                status[i] = 0;
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(forw_pts, status);
        reduceVector(ids, status);
        reduceVector(cur_un_pts, status);
        reduceVector(track_cnt, status);
        RCUTILS_LOG_DEBUG("temporal optical flow costs: %fms", t_o.toc());
    }

    for (auto &n : track_cnt)
        n++;

    if (PUB_THIS_FRAME)
    {
        rejectWithF();
        RCUTILS_LOG_DEBUG("set mask begins");
        TicToc t_m;
        setMask();
        RCUTILS_LOG_DEBUG("set mask costs %fms", t_m.toc());

        RCUTILS_LOG_DEBUG("detect feature begins");
        TicToc t_t;
        int n_max_cnt = MAX_CNT - static_cast<int>(forw_pts.size());
        if (n_max_cnt > 0)
        {
            if(mask.empty())
                RCUTILS_LOG_INFO("mask is empty ");
            if (mask.type() != CV_8UC1)
                RCUTILS_LOG_INFO("mask type wrong ");
            if (mask.size() != forw_img.size())
                RCUTILS_LOG_INFO("wrong size ");
#ifdef FT_HAVE_CUDA
            if (gpu)
                detectGpu(n_max_cnt);
            else
#endif
            cv::goodFeaturesToTrack(forw_img, n_pts, MAX_CNT - forw_pts.size(), 0.01, MIN_DIST, mask);
        }
        else
            n_pts.clear();
        RCUTILS_LOG_DEBUG("detect feature costs: %fms", t_t.toc());

        RCUTILS_LOG_DEBUG("add feature begins");
        TicToc t_a;
        addPoints();

        RCUTILS_LOG_DEBUG("selectFeature costs: %fms", t_a.toc());
    }
    prev_img = cur_img;
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts;
    cur_img = forw_img;
    cur_pts = forw_pts;
#ifdef FT_HAVE_CUDA
    if (gpu)
        g_cur_.swap(g_forw_);   // текущий кадр (GPU) становится прошлым, без копирования
#endif
    undistortedPoints();
    prev_time = cur_time;
}

void FeatureTracker::rejectWithF()
{
    if (forw_pts.size() >= 8)
    {
        RCUTILS_LOG_DEBUG("FM ransac begins");
        TicToc t_f;
        vector<cv::Point2f> un_cur_pts(cur_pts.size()), un_forw_pts(forw_pts.size());
        for (unsigned int i = 0; i < cur_pts.size(); i++)
        {
            Eigen::Vector3d tmp_p;
            m_camera->liftProjective(Eigen::Vector2d(cur_pts[i].x, cur_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + COL / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + ROW / 2.0;
            un_cur_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());

            m_camera->liftProjective(Eigen::Vector2d(forw_pts[i].x, forw_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + COL / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + ROW / 2.0;
            un_forw_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());
        }

        // Патч 13.17 (2026-08-28): на НЕПОДВИЖНОМ борту кадры бит-в-бит одинаковы,
        // LK даёт сдвиг ровно 0, и findFundamentalMat получает два ИДЕНТИЧНЫХ набора
        // точек. Для ~0.3% таких наборов OpenCV 4.10 бросает cv::Exception
        // (run7Point → solveCubic=-1 → rowRange(0,-3), matrix.cpp:766); набор точек
        // на земле заморожен, seed RANSAC постоянный → исключение на КАЖДОМ кадре по
        // 20-150 с (шторм), пока сцена не изменится. try/catch в img_callback его
        // глотал ПОСЛЕ last_image_time=t и ДО pub_count++ → /feature молчал 7-48 с без
        // discontinuity-сброса, потом выплата долга freq-контроля на 30 Гц.
        // Эпиполярный тест без сдвига бессмыслен (F вырождена, выбросы по геометрии
        // не отличить) — пропускаем его, оставляя все точки; исключение на всякий
        // случай ловим и здесь: кадр обязан дойти до публикации.
        double max_shift = 0.0;
        for (unsigned int i = 0; i < cur_pts.size(); i++)
            max_shift = std::max(max_shift, (double)cv::norm(forw_pts[i] - cur_pts[i]));
        if (max_shift < 1e-3)
            return;
        vector<uchar> status;
        try
        {
            cv::findFundamentalMat(un_cur_pts, un_forw_pts, cv::FM_RANSAC, F_THRESHOLD, 0.99, status);
        }
        catch (const cv::Exception &e)
        {
            RCUTILS_LOG_WARN_THROTTLE(RCUTILS_STEADY_TIME, 5000,
                                      "findFundamentalMat: %s — кадр без эпиполярного отбора", e.what());
            return;
        }
        if (status.size() != cur_pts.size())
            return;   // маски нет (вырожденный набор) — точки не трогаем
        int size_a = cur_pts.size();
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(forw_pts, status);
        reduceVector(cur_un_pts, status);
        reduceVector(ids, status);
        reduceVector(track_cnt, status);
        // RCUTILS_LOG_INFO("FM ransac: %d -> %lu: %f", size_a, forw_pts.size(), 1.0 * forw_pts.size() / size_a);
        // RCUTILS_LOG_INFO("FM ransac costs: %fms", t_f.toc());
    }
}

bool FeatureTracker::updateID(unsigned int i)
{
    if (i < ids.size())
    {
        if (ids[i] == -1)
            ids[i] = n_id++;
        return true;
    }
    else
        return false;
}

void FeatureTracker::readIntrinsicParameter(const string &calib_file)
{
    RCUTILS_LOG_INFO("reading paramerter of camera %s", calib_file.c_str());
    m_camera = CameraFactory::instance()->generateCameraFromYamlFile(calib_file);
}

void FeatureTracker::showUndistortion(const string &name)
{
    cv::Mat undistortedImg(ROW + 600, COL + 600, CV_8UC1, cv::Scalar(0));
    vector<Eigen::Vector2d> distortedp, undistortedp;
    for (int i = 0; i < COL; i++)
        for (int j = 0; j < ROW; j++)
        {
            Eigen::Vector2d a(i, j);
            Eigen::Vector3d b;
            m_camera->liftProjective(a, b);
            distortedp.push_back(a);
            undistortedp.push_back(Eigen::Vector2d(b.x() / b.z(), b.y() / b.z()));
            //printf("%f,%f->%f,%f,%f\n)\n", a.x(), a.y(), b.x(), b.y(), b.z());
        }
    for (int i = 0; i < int(undistortedp.size()); i++)
    {
        cv::Mat pp(3, 1, CV_32FC1);
        pp.at<float>(0, 0) = undistortedp[i].x() * FOCAL_LENGTH + COL / 2;
        pp.at<float>(1, 0) = undistortedp[i].y() * FOCAL_LENGTH + ROW / 2;
        pp.at<float>(2, 0) = 1.0;
        //cout << trackerData[0].K << endl;
        //printf("%lf %lf\n", p.at<float>(1, 0), p.at<float>(0, 0));
        //printf("%lf %lf\n", pp.at<float>(1, 0), pp.at<float>(0, 0));
        if (pp.at<float>(1, 0) + 300 >= 0 && pp.at<float>(1, 0) + 300 < ROW + 600 && pp.at<float>(0, 0) + 300 >= 0 && pp.at<float>(0, 0) + 300 < COL + 600)
        {
            undistortedImg.at<uchar>(pp.at<float>(1, 0) + 300, pp.at<float>(0, 0) + 300) = cur_img.at<uchar>(distortedp[i].y(), distortedp[i].x());
        }
        else
        {
            //ROS_ERROR("(%f %f) -> (%f %f)", distortedp[i].y, distortedp[i].x, pp.at<float>(1, 0), pp.at<float>(0, 0));
        }
    }
    cv::imshow(name, undistortedImg);
    cv::waitKey(0);
}

void FeatureTracker::undistortedPoints()
{
    cur_un_pts.clear();
    cur_un_pts_map.clear();

    //cv::undistortPoints(cur_pts, un_pts, K, cv::Mat());
    for (unsigned int i = 0; i < cur_pts.size(); i++)
    {
        Eigen::Vector2d a(cur_pts[i].x, cur_pts[i].y);
        Eigen::Vector3d b;
        m_camera->liftProjective(a, b);
        cur_un_pts.push_back(cv::Point2f(b.x() / b.z(), b.y() / b.z()));
        cur_un_pts_map.insert(make_pair(ids[i], cv::Point2f(b.x() / b.z(), b.y() / b.z())));
        //printf("cur pts id %d %f %f", ids[i], cur_un_pts[i].x, cur_un_pts[i].y);
    }
    // caculate points velocity
    if (!prev_un_pts_map.empty())
    {
        double dt = cur_time - prev_time;
        pts_velocity.clear();
        for (unsigned int i = 0; i < cur_un_pts.size(); i++)
        {
            if (ids[i] != -1)
            {
                std::map<int, cv::Point2f>::iterator it;
                it = prev_un_pts_map.find(ids[i]);
                if (it != prev_un_pts_map.end())
                {
                    double v_x = (cur_un_pts[i].x - it->second.x) / dt;
                    double v_y = (cur_un_pts[i].y - it->second.y) / dt;
                    pts_velocity.push_back(cv::Point2f(v_x, v_y));
                }
                else
                    pts_velocity.push_back(cv::Point2f(0, 0));
            }
            else
            {
                pts_velocity.push_back(cv::Point2f(0, 0));
            }
        }
    }
    else
    {
        for (unsigned int i = 0; i < cur_pts.size(); i++)
        {
            pts_velocity.push_back(cv::Point2f(0, 0));
        }
    }
    prev_un_pts_map = cur_un_pts_map;
}
