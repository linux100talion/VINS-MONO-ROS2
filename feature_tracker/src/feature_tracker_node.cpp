#include <rclcpp/rclcpp.hpp>
#include <rcutils/logging_macros.h>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/point_cloud.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/bool.hpp>
#include <cv_bridge/cv_bridge.h>

#include "feature_tracker.h"

#define SHOW_UNDISTORTION 0

vector<uchar> r_status;
vector<float> r_err;
queue<sensor_msgs::msg::Image::ConstPtr> img_buf;

rclcpp::Publisher<sensor_msgs::msg::PointCloud>::SharedPtr pub_img;
rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_match;
rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr pub_restart;
rclcpp::Publisher<sensor_msgs::msg::PointCloud>::SharedPtr pub_flow;

FeatureTracker trackerData[NUM_OF_CAM];
double first_image_time;
int pub_count = 1;
bool first_image_flag = true;
double last_image_time = 0;
bool init_pub = 0;

// Патч 13.17 (2026-12-29): ОБЩИЙ ТРЕКЕР. Трекер ведёт точки на КАЖДОМ кадре (LK), а в feature отдаёт их только с
// частотой freq — для оценщика. Сдвиги точек между соседними кадрами нужны и другим процессам (полнокадровый канал
// перцепции 13.17 считал их сам вторым поиском точек и вторым LK по тому же кадру). С pub_flow: 1 на каждом
// обработанном кадре в топик feature_flow идут пары «точка на прошлом кадре — на текущем»:
//   header.stamp        штамп текущего кадра
//   points[i].x, .y     пиксель точки на текущем кадре (сырой кадр, без снятия дисторсии)
//   points[i].z         шаг от прошлого обработанного кадра, с (одинаков у всех точек)
//   channels[0]         id точки (как в feature)
//   channels[1], [2]    пиксель той же точки на прошлом кадре: u, v
// Только точки, прожившие LK с прошлого кадра; новые (только что найденные) пары не имеют. На кадрах между
// публикациями feature отбраковки по фундаментальной матрице нет — выбросы LK в парах возможны.
// Очередь 1 и лучшее-из-возможного: получателю нужна последняя пара, а не все.
static double flow_prev_time = -1.0;   // штамп прошлого кадра, прошедшего readImage; < 0 — пары не с чем считать
// Пиксели точек прошлого кадра по id. Пара собирается ПО ID, а не по месту в векторах: на кадрах публикации feature
// setMask пересортировывает forw_pts по возрасту точек, и prev_pts с cur_pts после этого идут в разном порядке
// (первая версия брала по месту — на каждом третьем кадре пары склеивались из разных точек; вылет
// runs/2026-12-29/turn_shared_tracker/pilot_like_turn_17_04_novice_test: шум курса канала в десятки раз выше штатного).
static std::map<int, cv::Point2f> flow_prev_pts;

static void publish_flow(const sensor_msgs::msg::Image::SharedPtr &img_msg, double cur_time)
{
    const double dt = flow_prev_time > 0.0 ? cur_time - flow_prev_time : -1.0;
    flow_prev_time = cur_time;
    const auto &cur = trackerData[0].cur_pts;
    const auto &ids = trackerData[0].ids;
    const size_t n = std::min(cur.size(), ids.size());
    sensor_msgs::msg::PointCloud flow;
    flow.header = img_msg->header;
    flow.header.frame_id = "world";
    sensor_msgs::msg::ChannelFloat32 id_of_point, u_prev, v_prev;
    id_of_point.name = "id";
    u_prev.name = "u_prev";
    v_prev.name = "v_prev";
    std::map<int, cv::Point2f> now;
    for (size_t j = 0; j < n; j++)
    {
        if (ids[j] < 0)
            continue;
        now[ids[j]] = cur[j];
        const auto it = flow_prev_pts.find(ids[j]);
        if (dt <= 0.0 || it == flow_prev_pts.end())
            continue;
        geometry_msgs::msg::Point32 p;
        p.x = cur[j].x;
        p.y = cur[j].y;
        p.z = static_cast<float>(dt);
        flow.points.push_back(p);
        id_of_point.values.push_back(ids[j]);
        u_prev.values.push_back(it->second.x);
        v_prev.values.push_back(it->second.y);
    }
    flow_prev_pts.swap(now);
    if (flow.points.empty())
        return;
    flow.channels.push_back(id_of_point);
    flow.channels.push_back(u_prev);
    flow.channels.push_back(v_prev);
    pub_flow->publish(flow);
}

void img_callback_impl(const sensor_msgs::msg::Image::SharedPtr img_msg)
{
    if(first_image_flag)
    {
        first_image_flag = false;
        first_image_time = img_msg->header.stamp.sec+img_msg->header.stamp.nanosec*(1e-9);
        last_image_time = img_msg->header.stamp.sec+img_msg->header.stamp.nanosec*(1e-9);
        return;
    }

    // detect unstable camera stream
    if (img_msg->header.stamp.sec+img_msg->header.stamp.nanosec*(1e-9) - last_image_time > 1.0 || img_msg->header.stamp.sec+img_msg->header.stamp.nanosec*(1e-9) < last_image_time)
    {
        RCUTILS_LOG_WARN("image discontinue! reset the feature tracker!");
        first_image_flag = true; 
        last_image_time = 0;
        pub_count = 1;
        flow_prev_time = -1.0;
        flow_prev_pts.clear();
        std_msgs::msg::Bool restart_flag;
        restart_flag.data = true;
        pub_restart->publish(restart_flag);
        return;
    }

    last_image_time = img_msg->header.stamp.sec+img_msg->header.stamp.nanosec*(1e-9);
    // frequency control
    if (round(1.0 * pub_count / (img_msg->header.stamp.sec+img_msg->header.stamp.nanosec*(1e-9) - first_image_time)) <= FREQ)
    {
        PUB_THIS_FRAME = true;
        // reset the frequency control
        if (abs(1.0 * pub_count / (img_msg->header.stamp.sec+img_msg->header.stamp.nanosec*(1e-9) - first_image_time) - FREQ) < 0.01 * FREQ)
        {
            first_image_time = img_msg->header.stamp.sec+img_msg->header.stamp.nanosec*(1e-9);
            pub_count = 0;
        }
    }
    else
        PUB_THIS_FRAME = false;

    cv_bridge::CvImageConstPtr ptr;
    if (img_msg->encoding == "8UC1")
    {
        sensor_msgs::msg::Image img;
        img.header = img_msg->header;
        img.height = img_msg->height;
        img.width = img_msg->width;
        img.is_bigendian = img_msg->is_bigendian;
        img.step = img_msg->step;
        img.data = img_msg->data;
        img.encoding = "mono8";
        ptr = cv_bridge::toCvCopy(img, sensor_msgs::image_encodings::MONO8);
    }
    else
        ptr = cv_bridge::toCvCopy(img_msg, sensor_msgs::image_encodings::MONO8);

    // Защита 13.17: кадр неожиданного размера (гонка на старте v4l2-пайплайна
    // симуляции) раньше валил ноду cv::Exception'ом в rowRange — а launch её не
    // перезапускает, VINS оставался без фич до конца полёта. Пропускаем кадр.
    if (ptr->image.rows < ROW * NUM_OF_CAM || ptr->image.cols < COL)
    {
        RCUTILS_LOG_WARN("img %dx%d меньше ожидаемого %dx%d — кадр пропущен",
                         ptr->image.cols, ptr->image.rows, (int)COL, (int)ROW);
        return;
    }

    cv::Mat show_img = ptr->image;
    // cv::imshow("img", show_img);
    // cv::waitKey(0);
    TicToc t_r;
    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        RCUTILS_LOG_DEBUG("processing camera %d", i);
        if (i != 1 || !STEREO_TRACK)
            trackerData[i].readImage(ptr->image.rowRange(ROW * i, ROW * (i + 1)), img_msg->header.stamp.sec+img_msg->header.stamp.nanosec * (1e-9));
        else
        {
            if (EQUALIZE)
            {
                cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE();
                clahe->apply(ptr->image.rowRange(ROW * i, ROW * (i + 1)), trackerData[i].cur_img);
            }
            else
                trackerData[i].cur_img = ptr->image.rowRange(ROW * i, ROW * (i + 1));
        }

#if SHOW_UNDISTORTION
        trackerData[i].showUndistortion("undistrotion_" + std::to_string(i));
#endif
    }

    for (unsigned int i = 0;; i++)
    {
        bool completed = false;
        for (int j = 0; j < NUM_OF_CAM; j++)
            if (j != 1 || !STEREO_TRACK)
                completed |= trackerData[j].updateID(i);
        if (!completed)
            break;
    }

    if (PUB_FLOW)
        publish_flow(img_msg, img_msg->header.stamp.sec + img_msg->header.stamp.nanosec * (1e-9));

   if (PUB_THIS_FRAME)
   {
        pub_count++;
        sensor_msgs::msg::PointCloud::SharedPtr feature_points(new sensor_msgs::msg::PointCloud);
        sensor_msgs::msg::ChannelFloat32 id_of_point;
        sensor_msgs::msg::ChannelFloat32 u_of_point;
        sensor_msgs::msg::ChannelFloat32 v_of_point;
        sensor_msgs::msg::ChannelFloat32 velocity_x_of_point;
        sensor_msgs::msg::ChannelFloat32 velocity_y_of_point;

        feature_points->header = img_msg->header;
        feature_points->header.frame_id = "world";

        vector<set<int>> hash_ids(NUM_OF_CAM);
        for (int i = 0; i < NUM_OF_CAM; i++)
        {
            auto &un_pts = trackerData[i].cur_un_pts;
            auto &cur_pts = trackerData[i].cur_pts;
            auto &ids = trackerData[i].ids;
            auto &pts_velocity = trackerData[i].pts_velocity;
            for (unsigned int j = 0; j < ids.size(); j++)
            {
                if (trackerData[i].track_cnt[j] > 1)
                {
                    int p_id = ids[j];
                    hash_ids[i].insert(p_id);
                    geometry_msgs::msg::Point32 p;
                    p.x = un_pts[j].x;
                    p.y = un_pts[j].y;
                    p.z = 1;

                    feature_points->points.push_back(p);
                    id_of_point.values.push_back(p_id * NUM_OF_CAM + i);
                    u_of_point.values.push_back(cur_pts[j].x);
                    v_of_point.values.push_back(cur_pts[j].y);
                    velocity_x_of_point.values.push_back(pts_velocity[j].x);
                    velocity_y_of_point.values.push_back(pts_velocity[j].y);
                }
            }
        }

        feature_points->channels.push_back(id_of_point);
        feature_points->channels.push_back(u_of_point);
        feature_points->channels.push_back(v_of_point);
        feature_points->channels.push_back(velocity_x_of_point);
        feature_points->channels.push_back(velocity_y_of_point);

        RCUTILS_LOG_DEBUG("publish %f, at %f", feature_points->header.stamp.sec+feature_points->header.stamp.nanosec * (1e-9), rclcpp::Clock().now().nanoseconds()*(1e-9));
        // skip the first image; since no optical speed on frist image
        if (!init_pub)
        {
            init_pub = 1;
        }
        else
            pub_img->publish(*feature_points);

        if (SHOW_TRACK)
        {
            ptr = cv_bridge::cvtColor(ptr, sensor_msgs::image_encodings::BGR8);
            //cv::Mat stereo_img(ROW * NUM_OF_CAM, COL, CV_8UC3);
            cv::Mat stereo_img = ptr->image;

            for (int i = 0; i < NUM_OF_CAM; i++)
            {
                cv::Mat tmp_img = stereo_img.rowRange(i * ROW, (i + 1) * ROW);
                cv::cvtColor(show_img, tmp_img, CV_GRAY2RGB);

                for (unsigned int j = 0; j < trackerData[i].cur_pts.size(); j++)
                {
                    double len = std::min(1.0, 1.0 * trackerData[i].track_cnt[j] / WINDOW_SIZE);
                    cv::circle(tmp_img, trackerData[i].cur_pts[j], 2, cv::Scalar(255 * (1 - len), 0, 255 * len), 2);
                    //draw speed line
                    /*
                    Vector2d tmp_cur_un_pts (trackerData[i].cur_un_pts[j].x, trackerData[i].cur_un_pts[j].y);
                    Vector2d tmp_pts_velocity (trackerData[i].pts_velocity[j].x, trackerData[i].pts_velocity[j].y);
                    Vector3d tmp_prev_un_pts;
                    tmp_prev_un_pts.head(2) = tmp_cur_un_pts - 0.10 * tmp_pts_velocity;
                    tmp_prev_un_pts.z() = 1;
                    Vector2d tmp_prev_uv;
                    trackerData[i].m_camera->spaceToPlane(tmp_prev_un_pts, tmp_prev_uv);
                    cv::line(tmp_img, trackerData[i].cur_pts[j], cv::Point2f(tmp_prev_uv.x(), tmp_prev_uv.y()), cv::Scalar(255 , 0, 0), 1 , 8, 0);
                    */
                    //char name[10];
                    //sprintf(name, "%d", trackerData[i].ids[j]);
                    //cv::putText(tmp_img, name, trackerData[i].cur_pts[j], cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));
                }
            }
            //cv::imshow("vis", stereo_img);
            //cv::waitKey(5);
            pub_match->publish(*(ptr->toImageMsg()));
        }
    }
    // RCUTILS_LOG_INFO("whole feature tracker processing costs: %fms", t_r.toc());
}

// Защита 13.17, слой 2 (2026-08-20): гвард размера в img_callback_impl не
// покрыл реальное падение (rowRange-assert при живом гварде на кадре холодного
// старта v4l2-пайплайна) — а смерть ноды = VINS без фич до конца полёта
// (launch её не перезапускает). Ошибка OpenCV на ОДНОМ кадре при 30 fps —
// мусорный кадр: логируем фактические размеры (диагноз причины) и пропускаем.
void img_callback(const sensor_msgs::msg::Image::SharedPtr img_msg)
{
    try
    {
        img_callback_impl(img_msg);
    }
    catch (const cv::Exception &e)
    {
        RCUTILS_LOG_WARN("cv::Exception на кадре %ux%u step=%u enc=%s: %s — кадр пропущен",
                         img_msg->width, img_msg->height, img_msg->step,
                         img_msg->encoding.c_str(), e.what());
    }
}

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto n = rclcpp::Node::make_shared("feature_tracker");

    readParameters(n);

    for (int i = 0; i < NUM_OF_CAM; i++)
        trackerData[i].readIntrinsicParameter(CAM_NAMES[i]);

    if(FISHEYE)
    {
        for (int i = 0; i < NUM_OF_CAM; i++)
        {
            trackerData[i].fisheye_mask = cv::imread(FISHEYE_MASK, 0);
            if(!trackerData[i].fisheye_mask.data)
            {
                RCUTILS_LOG_INFO("load mask fail");
            }
            else
                RCUTILS_LOG_INFO("load mask success");
        }
    }

    // Патч 13.17 (2026-10-05): очередь кадров 100 → 2. Трекер, не успевающий за камерой, при
    // глубине 100 работал по кадрам из полной очереди — /feature отставал на 3.3 с (борт, 30 кадров,
    // ~18 обработанных/с). С глубиной 2 лишние кадры пропускаются, отставание — не больше кадра.
    auto sub_img = n->create_subscription<sensor_msgs::msg::Image>(IMAGE_TOPIC, rclcpp::QoS(rclcpp::KeepLast(2)), img_callback);

    pub_img = n->create_publisher<sensor_msgs::msg::PointCloud>("feature", 1000);
    pub_match = n->create_publisher<sensor_msgs::msg::Image>("feature_img",1000);
    pub_restart = n->create_publisher<std_msgs::msg::Bool>("restart",1000);
    pub_flow = n->create_publisher<sensor_msgs::msg::PointCloud>("feature_flow", rclcpp::SensorDataQoS().keep_last(1));
    /*
    if (SHOW_TRACK)
        cv::namedWindow("vis", cv::WINDOW_NORMAL);
    */
    rclcpp::spin(n);
    return 0;
}


// new points velocity is 0, pub or not?
// track cnt > 1 pub?