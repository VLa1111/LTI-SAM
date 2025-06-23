#pragma once

#include <ros/ros.h>
#include <ros/package.h>
#include <opencv2/highgui/highgui.hpp>

#include <std_msgs/Header.h>
#include <std_msgs/Bool.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/image_encodings.h>
#include <nav_msgs/Odometry.h>

#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/range_image/range_image.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/common/common.h>
#include <pcl/common/transforms.h>
#include <pcl/registration/icp.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/filter.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/crop_box.h> 
#include <pcl_conversions/pcl_conversions.h>

#include <tf/LinearMath/Quaternion.h>
#include <tf/transform_listener.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
 
#include <vector>
#include <cmath>
#include <algorithm>
#include <queue>
#include <deque>
#include <iostream>
#include <fstream>
#include <ctime>
#include <cfloat>
#include <iterator>
#include <sstream>
#include <string>
#include <limits>
#include <iomanip>
#include <array>
#include <thread>
#include <mutex>
#include <cassert>
#if IF_GYRO
#include <opencv2/opencv.hpp>
#include <opencv2/core/core.hpp>
#endif
using namespace std;

typedef pcl::PointXYZI PointType;



extern int ROW;
extern int COL;
extern int FOCAL_LENGTH;
const int NUM_OF_CAM = 1;

extern std::string PROJECT_NAME;
extern std::string IMAGE_TOPIC;
extern std::string IMU_TOPIC;
extern std::string POINT_CLOUD_TOPIC;

extern int USE_LIDAR;
extern int LIDAR_SKIP;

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
extern bool PUB_THIS_FRAME;
#if IF_GYRO
extern double timeDelay;
extern int keypoint_number;
extern float threshold_of_predict_new_keypoint;
extern int half_patch_size;
extern double F_THRESHOLD;
extern double H_THRESHOLD;
extern double OpticalFlowThreshold;
class CameraParams{
public:
    CameraParams(){};
    CameraParams(std::string type_, float fx_, float fy_, float cx_, float cy_,
            float k1_, float k2_, float p1_, float p2_, float k3_,
            int width_, int height_, int fps_) {
        type = type_;

        mK = cv::Mat::eye(3,3,CV_32F);
        mK.at<float>(0,0) = fx_;
        mK.at<float>(1,1) = fy_;
        mK.at<float>(0,2) = cx_;
        mK.at<float>(1,2) = cy_;

        mDistCoef = cv::Mat::zeros(4,1,CV_32F);
        mDistCoef.at<float>(0) = k1_;
        mDistCoef.at<float>(1) = k2_;
        mDistCoef.at<float>(2) = p1_;
        mDistCoef.at<float>(3) = p2_;
        mDistCoef.at<float>(4) = k3_;

        width = width_; height = height_;
        fps = fps_;
        dt = 1.0 / fps;

        // undistort and keep the size. has black region
        cv::Size imageSize = cv::Size(width, height);
        double alpha = 0;   // Free scaling parameter between 0 (when all the pixels in the undistorted image are
                            // valid) and 1 (when all the source image pixels are retained in the undistorted image).
        cv::initUndistortRectifyMap(mK, mDistCoef, cv::Mat(),
                                    cv::getOptimalNewCameraMatrix(mK, mDistCoef, imageSize, alpha, imageSize, 0),
                                    imageSize, CV_32F, M1, M2);
    }

    void operator=(const CameraParams &s){
        type = s.type;
        mK = s.mK.clone();
        mDistCoef = s.mDistCoef.clone();
        width = s.width; height = s.height;
        fps = s.fps;
        dt = s.dt;
        M1 = s.M1.clone();
        M2 = s.M2.clone();
    }

public:
    std::string type;
    cv::Mat mK;
    cv::Mat mDistCoef;
    int width;
    int height;
    int fps;
    double dt;
    cv::Mat M1, M2;
};

namespace IMU {

//IMU measurement (gyro, accelerometer and timestamp)
    class Point
    {
    public:
        Point(){}
        Point(const float &acc_x, const float &acc_y, const float &acc_z,
              const float &ang_vel_x, const float &ang_vel_y, const float &ang_vel_z,
              const double &timestamp): a(acc_x,acc_y,acc_z), w(ang_vel_x,ang_vel_y,ang_vel_z), t(timestamp){}
        Point(const cv::Point3f Acc, const cv::Point3f Gyro, const double &timestamp):
                a(Acc.x,Acc.y,Acc.z), w(Gyro.x,Gyro.y,Gyro.z), t(timestamp){}

    public:
        cv::Point3f a;
        cv::Point3f w;
        double t;
    };

//IMU biases (gyro and accelerometer)
    class Bias
    {
    public:
        Bias():bax(0),bay(0),baz(0),bwx(0),bwy(0),bwz(0){}
        Bias(const float &b_acc_x, const float &b_acc_y, const float &b_acc_z,
             const float &b_ang_vel_x, const float &b_ang_vel_y, const float &b_ang_vel_z):
                bax(b_acc_x), bay(b_acc_y), baz(b_acc_z), bwx(b_ang_vel_x), bwy(b_ang_vel_y), bwz(b_ang_vel_z){}
        void CopyFrom(Bias &b);
        friend std::ostream& operator<< (std::ostream &out, const Bias &b);

    public:
        float bax, bay, baz;
        float bwx, bwy, bwz;
    };

//IMU calibration (Tbc, Tcb, noise)
    class Calib
    {
    public:
        Calib(const cv::Mat &Tbc_, const float &ng, const float &na, const float &ngw, const float &naw, const int &fps_)
        {
            Set(Tbc_,ng,na,ngw,naw,fps_);
        }
        Calib(const Calib &calib);
        Calib(){}

        void Set(const cv::Mat &Tbc_, const float &ng, const float &na, const float &ngw, const float &naw, const int &fps_);
    public:
        cv::Mat Tcb;
        cv::Mat Tbc;
        cv::Mat Cov, CovWalk;
        int fps;
        double dt;
    };
} // namespace IMU

extern CameraParams *pCameraParams;
extern IMU::Calib imuCalib;
#endif

#if IF_OFFICIAL
extern double L_C_TX;
extern double L_C_TY;
extern double L_C_TZ;
extern double L_C_RX;
extern double L_C_RY;
extern double L_C_RZ;
#else
extern tf::Transform Transform_imu_lidar;
#endif 

void readParameters(ros::NodeHandle &n);

float pointDistance(PointType p);

float pointDistance(PointType p1, PointType p2);

void publishCloud(ros::Publisher *thisPub, pcl::PointCloud<PointType>::Ptr thisCloud, ros::Time thisStamp, std::string thisFrame);