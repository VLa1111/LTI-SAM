#include <stdio.h>
#include <queue>
#include <map>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>

#include "estimator.h"
#include "parameters.h"
#include "utility/visualization.h"

Estimator estimator;

std::condition_variable con;
double current_time = -1;
queue<sensor_msgs::ImuConstPtr> imu_buf;
queue<sensor_msgs::PointCloudConstPtr> feature_buf;
queue<sensor_msgs::PointCloudConstPtr> feature_buf_other;

// global variable saving the lidar odometry
deque<nav_msgs::Odometry> odomQueue;
odometryRegister *odomRegister;

std::mutex m_buf;
std::mutex m_state;
std::mutex m_estimator;
std::mutex m_odom;
std::mutex m_buf_other;

double latest_time;
Eigen::Vector3d tmp_P;
Eigen::Quaterniond tmp_Q;
Eigen::Vector3d tmp_V;
Eigen::Vector3d tmp_Ba;
Eigen::Vector3d tmp_Bg;
Eigen::Vector3d acc_0;
Eigen::Vector3d gyr_0;
bool init_feature = 0;
bool init_imu = 1;
double last_imu_t = 0;
bool init_feature_other = 0;

void predict(const sensor_msgs::ImuConstPtr &imu_msg)
{
    double t = imu_msg->header.stamp.toSec();
    if (init_imu)
    {
        latest_time = t;
        init_imu = 0;
        return;
    }
    double dt = t - latest_time; // 两帧IMU数据间的时间间隔
    latest_time = t;

    double dx = imu_msg->linear_acceleration.x;
    double dy = imu_msg->linear_acceleration.y;
    double dz = imu_msg->linear_acceleration.z;
    Eigen::Vector3d linear_acceleration{dx, dy, dz};

    double rx = imu_msg->angular_velocity.x;
    double ry = imu_msg->angular_velocity.y;
    double rz = imu_msg->angular_velocity.z;
    Eigen::Vector3d angular_velocity{rx, ry, rz};

    // acc_0与gyr_0都是上一时刻的，这里用的中值积分
    Eigen::Vector3d un_acc_0 = tmp_Q * (acc_0 - tmp_Ba) - estimator.g;
    Eigen::Vector3d un_gyr = 0.5 * (gyr_0 + angular_velocity) - tmp_Bg;

    tmp_Q = tmp_Q * Utility::deltaQ(un_gyr * dt);

    Eigen::Vector3d un_acc_1 = tmp_Q * (linear_acceleration - tmp_Ba) - estimator.g;

    Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);

    tmp_P = tmp_P + dt * tmp_V + 0.5 * dt * dt * un_acc;
    tmp_V = tmp_V + dt * un_acc;

    acc_0 = linear_acceleration;
    gyr_0 = angular_velocity;
}

void update()
{
    TicToc t_predict;
    latest_time = current_time;
    tmp_P = estimator.Ps[WINDOW_SIZE];
    tmp_Q = estimator.Rs[WINDOW_SIZE];
    tmp_V = estimator.Vs[WINDOW_SIZE];
    tmp_Ba = estimator.Bas[WINDOW_SIZE];
    tmp_Bg = estimator.Bgs[WINDOW_SIZE];
    acc_0 = estimator.acc_0;
    gyr_0 = estimator.gyr_0;

    queue<sensor_msgs::ImuConstPtr> tmp_imu_buf = imu_buf;
    for (sensor_msgs::ImuConstPtr tmp_imu_msg; !tmp_imu_buf.empty(); tmp_imu_buf.pop())
        predict(tmp_imu_buf.front());
}

// 匹配好的图像和IMU组
std::vector<std::pair<std::vector<sensor_msgs::ImuConstPtr>, sensor_msgs::PointCloudConstPtr>>
getMeasurements()
{
    std::vector<std::pair<std::vector<sensor_msgs::ImuConstPtr>, sensor_msgs::PointCloudConstPtr>> measurements;

    while (ros::ok())
    {

        if (imu_buf.empty() || feature_buf.empty())
            return measurements;
        // IMU还没有来
        if (!(imu_buf.back()->header.stamp.toSec() > feature_buf.front()->header.stamp.toSec() + estimator.td))
        {
            return measurements;
        }

        // 只能扔掉一些image
        if (!(imu_buf.front()->header.stamp.toSec() < feature_buf.front()->header.stamp.toSec() + estimator.td))
        {
            ROS_WARN("IMU time: %.6f, IMG time: %.6f, td: %.6f",
                     imu_buf.front()->header.stamp.toSec(),
                     feature_buf.front()->header.stamp.toSec(),
                     estimator.td);
            ROS_WARN("throw img, only should happen at the beginning");
            feature_buf.pop();
            continue;
        }
        // 此时保证了图像前有imu数据
        sensor_msgs::PointCloudConstPtr img_msg = feature_buf.front();
        feature_buf.pop(); 

        std::vector<sensor_msgs::ImuConstPtr> IMUs;
        // 将图像之前的IMU取出来
        while (imu_buf.front()->header.stamp.toSec() < img_msg->header.stamp.toSec() + estimator.td)
        {
            IMUs.emplace_back(imu_buf.front());
            imu_buf.pop();
        }
        IMUs.emplace_back(imu_buf.front());
        if (IMUs.empty())
            ROS_WARN("no imu between two image");
        // 取到了特征和其对应的IMU数据之后，构建一个pair，放入measurements中
        measurements.emplace_back(IMUs, img_msg);
    }
    return measurements;
}

void feature_other_callback(const sensor_msgs::PointCloudConstPtr &feature_other_msg)
{
    if (!init_feature_other)
    {
        //skip the first detected feature, which doesn't contain optical flow speed
        init_feature_other = 1;
        return;
    }
    m_buf_other.lock();
    feature_buf_other.push(feature_other_msg); // 图像回调核心
    // std::cout << "received from robust KLT: " << feature_buf_other.size() << std::endl;
    // ROS_INFO("received from robust KLT: \033[1;36m%d\033[0m", feature_buf_other.size());
    m_buf_other.unlock();
    // con.notify_one();
}

void imu_callback(const sensor_msgs::ImuConstPtr &imu_msg)
{
    if (imu_msg->header.stamp.toSec() <= last_imu_t)
    {
        ROS_WARN("imu message in disorder!");
        return;
    }
    last_imu_t = imu_msg->header.stamp.toSec();

    m_buf.lock();
    imu_buf.push(imu_msg); // IMU回调核心
    m_buf.unlock();
    con.notify_one();

    last_imu_t = imu_msg->header.stamp.toSec();

    {
        std::lock_guard<std::mutex> lg(m_state);
        // 此时系统初始化完成开始稳定运行，因为后端的优化是按照图像频率的，很慢，因此每接收到一个IMU数据就通过中值积分预测最新的位姿（IMU同频率）
        predict(imu_msg);
        std_msgs::Header header = imu_msg->header;
        if (estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR) // 只有在初始化完成之后才会发布IMU预测姿态
            pubLatestOdometry(tmp_P, tmp_Q, tmp_V, header, estimator.failureCount,
                estimator.tic[0], Eigen::Quaterniond(estimator.ric[0]));
        // pubLatestOdometry(tmp_P, tmp_Q, tmp_V, header, estimator.failureCount,
        //                   estimator.tic[0], Eigen::Quaterniond(estimator.ric[0]));
    }
}

void odom_callback(const nav_msgs::Odometry::ConstPtr &odom_msg)
{
    m_odom.lock();
    odomQueue.push_back(*odom_msg);
    m_odom.unlock();
}

void feature_callback(const sensor_msgs::PointCloudConstPtr &feature_msg)
{
    if (!init_feature)
    {
        //skip the first detected feature, which doesn't contain optical flow speed
        init_feature = 1;
        return;
    }
    m_buf.lock();
    feature_buf.push(feature_msg); // 图像回调核心
    m_buf.unlock();
    con.notify_one();
}

void restart_callback(const std_msgs::BoolConstPtr &restart_msg)
{
    if (restart_msg->data == true)
    {
        ROS_WARN("restart the estimator!");
        m_buf.lock();
        while (!feature_buf.empty())
            feature_buf.pop();
        while (!imu_buf.empty())
            imu_buf.pop();
        m_buf.unlock();
        m_estimator.lock();
        estimator.clearState();
        estimator.setParameter();
        m_estimator.unlock();
        current_time = -1;
        last_imu_t = 0;
    }
    return;
}

// thread: visual-inertial odometry
void process()
{
    while (ros::ok())
    {
        std::vector<std::pair<std::vector<sensor_msgs::ImuConstPtr>, sensor_msgs::PointCloudConstPtr>> measurements;
        std::unique_lock<std::mutex> lk(m_buf);
        con.wait(lk, [&]
                 { return (measurements = getMeasurements()).size() != 0; }); // 软同步，将图像特征点和对应时间的IMU打包
        lk.unlock();

        m_estimator.lock();
        for (auto &measurement : measurements)
        {
            auto img_msg = measurement.second;

            // 1. IMU pre-integration
            double dx = 0, dy = 0, dz = 0, rx = 0, ry = 0, rz = 0;
            for (auto &imu_msg : measurement.first)
            {
                double t = imu_msg->header.stamp.toSec();
                double img_t = img_msg->header.stamp.toSec() + estimator.td;
                if (t <= img_t) // 针对图像之前的IMU
                {
                    if (current_time < 0)
                        current_time = t;
                    double dt = t - current_time;
                    ROS_ASSERT(dt >= 0);
                    current_time = t;
                    dx = imu_msg->linear_acceleration.x;
                    dy = imu_msg->linear_acceleration.y;
                    dz = imu_msg->linear_acceleration.z;
                    rx = imu_msg->angular_velocity.x;
                    ry = imu_msg->angular_velocity.y;
                    rz = imu_msg->angular_velocity.z;
                    // 计算当前图像帧间的imu预积分值，即帧间平移，旋转，速度，bias
                    // IMU能够构建两帧间的运动信息，VO也能，因此可以进行紧耦合
                    estimator.processIMU(dt, Vector3d(dx, dy, dz), Vector3d(rx, ry, rz));
                    //printf("imu: dt:%f a: %f %f %f w: %f %f %f\n",dt, dx, dy, dz, rx, ry, rz);
                }
                else // 针对最后一个IMU
                {
                    double dt_1 = img_t - current_time;
                    double dt_2 = t - img_t;
                    current_time = img_t;
                    ROS_ASSERT(dt_1 >= 0);
                    ROS_ASSERT(dt_2 >= 0);
                    ROS_ASSERT(dt_1 + dt_2 > 0);
                    double w1 = dt_2 / (dt_1 + dt_2);
                    double w2 = dt_1 / (dt_1 + dt_2);
                    dx = w1 * dx + w2 * imu_msg->linear_acceleration.x; // 基于图像前后两个IMU数据，通过插值计算图像时刻的IMU数据
                    dy = w1 * dy + w2 * imu_msg->linear_acceleration.y;
                    dz = w1 * dz + w2 * imu_msg->linear_acceleration.z;
                    rx = w1 * rx + w2 * imu_msg->angular_velocity.x;
                    ry = w1 * ry + w2 * imu_msg->angular_velocity.y;
                    rz = w1 * rz + w2 * imu_msg->angular_velocity.z;
                    estimator.processIMU(dt_1, Vector3d(dx, dy, dz), Vector3d(rx, ry, rz));
                    //printf("dimu: dt:%f a: %f %f %f w: %f %f %f\n",dt_1, dx, dy, dz, rx, ry, rz);
                }
            }

            // 2. VINS Optimization
            // TicToc t_s;
            map<int, vector<pair<int, Eigen::Matrix<double, 8, 1>>>> image; // 存储各个特征点在图像上的性质
            for (unsigned int i = 0; i < img_msg->points.size(); i++) // 遍历前端光流跟踪的结果
            {
                int v = img_msg->channels[0].values[i] + 0.5; // 特征点的id
                int feature_id = v / NUM_OF_CAM; // 单目下为特征点的id
                int camera_id = v % NUM_OF_CAM; // 单目为0
                double x = img_msg->points[i].x;
                double y = img_msg->points[i].y;
                double z = img_msg->points[i].z;
                double p_u = img_msg->channels[1].values[i];
                double p_v = img_msg->channels[2].values[i];
                double velocity_x = img_msg->channels[3].values[i];
                double velocity_y = img_msg->channels[4].values[i];
                double depth = img_msg->channels[5].values[i];

                ROS_ASSERT(z == 1); // 若 z 不等于 1，程序会抛出断言错误，提示feature_tracker_node中的并不是归一化坐标
                Eigen::Matrix<double, 8, 1> xyz_uv_velocity_depth;
                xyz_uv_velocity_depth << x, y, z, p_u, p_v, velocity_x, velocity_y, depth;
                image[feature_id].emplace_back(camera_id, xyz_uv_velocity_depth); // 通过ID获取这个特征点在当前图像上的性质
            }
            map<int, vector<pair<int, Eigen::Matrix<double, 8, 1>>>> image_other;
            m_buf_other.lock();
            if (feature_buf_other.empty())
            {
                m_buf_other.unlock();
                // continue;
                image_other = image; // 如果没有其他相机的特征点信息，则直接使用当前图像的特征点信息
            }
            else
            {
                // std::cout << "feature size received from KLT: " << feature_buf_other.size() << std::endl;
                auto img_msg_other = feature_buf_other.front();
                feature_buf_other.pop();
                m_buf_other.unlock();
                for (unsigned int i = 0; i < img_msg_other->points.size(); i++)
                {
                    int v = img_msg_other->channels[0].values[i] + 0.5;
                    int feature_id = v / NUM_OF_CAM;
                    int camera_id = v % NUM_OF_CAM;
                    double x = img_msg_other->points[i].x;
                    double y = img_msg_other->points[i].y;
                    double z = img_msg_other->points[i].z;
                    double p_u = img_msg_other->channels[1].values[i];
                    double p_v = img_msg_other->channels[2].values[i];
                    double velocity_x = img_msg_other->channels[3].values[i];
                    double velocity_y = img_msg_other->channels[4].values[i];
                    double depth = img_msg_other->channels[5].values[i];

                    ROS_ASSERT(z == 1);
                    Eigen::Matrix<double, 8, 1> xyz_uv_velocity_depth;
                    xyz_uv_velocity_depth << x, y, z, p_u, p_v, velocity_x, velocity_y, depth;
                    image_other[feature_id].emplace_back(camera_id, xyz_uv_velocity_depth); // 相机完整的跟踪信息
                }
            }

            // 从LIO中给VIO拿初始信息 Get initialization info from lidar odometry
            vector<float> initialization_info;
            m_odom.lock();
            initialization_info = odomRegister->getOdometry(odomQueue, img_msg->header.stamp.toSec() + estimator.td);
            m_odom.unlock();

            // 构建重投影误差进行优化
            // estimator.processImage(image, initialization_info, img_msg->header);
            estimator.processImage(image, image_other, initialization_info, img_msg->header);
            // double whole_t = t_s.toc();
            // printStatistics(estimator, whole_t);

            // 3. Visualization
            std_msgs::Header header = img_msg->header;
            pubOdometry(estimator, header);
            pubKeyPoses(estimator, header);
            pubCameraPose(estimator, header);
            pubPointCloud(estimator, header);
            pubTF(estimator, header);
            pubKeyframe(estimator);
        }
        m_estimator.unlock();

        m_buf.lock();
        m_state.lock();
        if (estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR)
            update(); // 用更新后的VIO结果跟新IMU对应的位姿
        m_state.unlock();
        m_buf.unlock();
    }
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "vins");
    ros::NodeHandle n;
    ROS_INFO("\033[1;32m----> Visual Odometry Estimator Started.\033[0m");
    ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::Info);

    readParameters(n); // 读参数
    estimator.setParameter(); // 1、将设置的外参（IMU和相机）赋给f_manager；2、设置重投影置信度

    registerPub(n);

#if IF_OFFICIAL
    odomRegister = new odometryRegister(n);
#else
    Eigen::Vector3d t_lidar_imu = -R_imu_lidar.transpose() * t_imu_lidar;
    odomRegister = new odometryRegister(n, R_imu_lidar.transpose(), t_lidar_imu);
#endif

    ros::Subscriber sub_imu = n.subscribe(IMU_TOPIC, 5000, imu_callback, ros::TransportHints().tcpNoDelay()); // 将IMU数据存储在imu_buf中
    ros::Subscriber sub_odom = n.subscribe("odometry/imu", 5000, odom_callback); // 激光里程计
    ros::Subscriber sub_image = n.subscribe(PROJECT_NAME + "/vins/feature/feature", 1, feature_callback);   // 前端视觉光流跟踪结果
    ros::Subscriber sub_restart = n.subscribe(PROJECT_NAME + "/vins/feature/restart", 1, restart_callback); // 前端重启指令
    // ros::Subscriber sub_image_other = n.subscribe("/lvi_sam/vins/feature/feature_other", 1, feature_other_callback); // KLT传输
    ros::Subscriber sub_image_other = n.subscribe(PROJECT_NAME + "_klt/vins/feature/feature", 1, feature_other_callback); // KLT传输
    if (!USE_LIDAR)
        sub_odom.shutdown();

    std::thread measurement_process{process}; // estimator的处理线程

    ros::MultiThreadedSpinner spinner(4);
    spinner.spin();

    return 0;
}