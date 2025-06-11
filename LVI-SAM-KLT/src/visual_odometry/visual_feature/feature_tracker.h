#pragma once

#include <cstdio>
#include <iostream>
#include <queue>
#include <execinfo.h>
#include <csignal>

#include <opencv2/opencv.hpp>
#include <eigen3/Eigen/Dense>

#include "camera_models/CameraFactory.h"
#include "camera_models/CataCamera.h"
#include "camera_models/PinholeCamera.h"

#include "parameters.h"
#include "tic_toc.h"


using namespace camodocal;
using namespace Eigen;

bool inBorder(const cv::Point2f &pt);

void reduceVector(vector<cv::Point2f> &v, vector<uchar> status);
void reduceVector(vector<int> &v, vector<uchar> status);

class FeatureTracker
{
public:
    FeatureTracker();

    void readImage(const cv::Mat &_img, double _cur_time);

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
};

class DepthRegister
{
public:
    ros::NodeHandle n;
    // publisher for visualization
    ros::Publisher pub_depth_feature;
    ros::Publisher pub_depth_image;
    ros::Publisher pub_depth_cloud;

    tf::TransformListener listener;
    tf::StampedTransform transform;

    const int num_bins = 360;
    vector<vector<PointType>> pointsArray;

    DepthRegister(ros::NodeHandle n_in) : n(n_in)
    {
        // messages for RVIZ visualization
        pub_depth_feature = n.advertise<sensor_msgs::PointCloud2>(PROJECT_NAME + "/vins/depth/depth_feature", 5);
        pub_depth_image = n.advertise<sensor_msgs::Image>(PROJECT_NAME + "/vins/depth/depth_image", 5);
        pub_depth_cloud = n.advertise<sensor_msgs::PointCloud2>(PROJECT_NAME + "/vins/depth/depth_cloud", 5);

        pointsArray.resize(num_bins);
        for (int i = 0; i < num_bins; ++i)
            pointsArray[i].resize(num_bins);
    }

    pair<sensor_msgs::ChannelFloat32, vector<float>> get_depth(const ros::Time &stamp_cur, const cv::Mat &imageCur,
                                          const pcl::PointCloud<PointType>::Ptr &depthCloud,
                                          const camodocal::CameraPtr &camera_model,
                                          const vector<geometry_msgs::Point32> &features_2d)
    {
        // 0.1 initialize depth for return
        sensor_msgs::ChannelFloat32 depth_of_point;
        vector<float> depth_values(features_2d.size(), -1); // 初始化深度值为-1，表示没有深度信息
        depth_of_point.name = "depth";
        depth_of_point.values.resize(features_2d.size(), -1);

        // 0.2  check if depthCloud available
        if (depthCloud->size() == 0) {
            pair<sensor_msgs::ChannelFloat32, vector<float>> result;
            result.first = depth_of_point;
            result.second = depth_values;
            return result; // 如果点云为空，直接返回
        }
        // 0.3 look up transform at current image time
        try
        {

#if IF_OFFICIAL
            listener.waitForTransform("vins_world", "vins_body_ros", stamp_cur, ros::Duration(0.01));
            listener.lookupTransform("vins_world", "vins_body_ros", stamp_cur, transform);
#else
            //? mod: 直接监听vins_camFLU坐标系在世界坐标系下的表示，这样就把VIO的动态外参包括进去了
            listener.waitForTransform("vins_world", "vins_cameraFLU", stamp_cur, ros::Duration(0.01));
            listener.lookupTransform("vins_world", "vins_cameraFLU", stamp_cur, transform);
#endif
        }
        catch (tf::TransformException &ex)
        {
            ROS_ERROR("image no tf");
            pair<sensor_msgs::ChannelFloat32, vector<float>> result;
            result.first = depth_of_point;
            result.second = depth_values;
            // 返回初始深度值和空的深度值列表
            return result;
        }
        double xCur, yCur, zCur, rollCur, pitchCur, yawCur;
        xCur = transform.getOrigin().x();
        yCur = transform.getOrigin().y();
        zCur = transform.getOrigin().z();
        tf::Matrix3x3 m(transform.getRotation());
        m.getRPY(rollCur, pitchCur, yawCur);
        Eigen::Affine3f transNow = pcl::getTransformation(xCur, yCur, zCur, rollCur, pitchCur, yawCur);

        // 0.4 transform cloud from global frame to camera frame
        pcl::PointCloud<PointType>::Ptr depth_cloud_local(new pcl::PointCloud<PointType>());
        //; 这里就是把vins_world坐标系下的点云，转到了camera的FLU坐标系下
        pcl::transformPointCloud(*depthCloud, *depth_cloud_local, transNow.inverse());

        // 0.5 project undistorted normalized (z) 2d features onto a unit sphere
        pcl::PointCloud<PointType>::Ptr features_3d_sphere(new pcl::PointCloud<PointType>());
        
        for (int i = 0; i < (int)features_2d.size(); ++i)
        {
            ROS_DEBUG("features_2d[%d]: x = %f, y = %f, z = %f", i, features_2d[i].x, features_2d[i].y, features_2d[i].z);
        }
        
        for (int i = 0; i < (int)features_2d.size(); ++i)
        {
            // normalize 2d feature to a unit sphere
            Eigen::Vector3f feature_cur(features_2d[i].x, features_2d[i].y, features_2d[i].z); // z always equal to 1
            feature_cur.normalize();
            // convert to ROS standard
            PointType p;
            p.x = feature_cur(2);
            p.y = -feature_cur(0);
            p.z = -feature_cur(1);
            p.intensity = -1; // intensity will be used to save depth
            features_3d_sphere->push_back(p);
        }

        // 3. project depth cloud on a range image, filter points satcked in the same region
        float bin_res = 180.0 / (float)num_bins; // currently only cover the space in front of lidar (-90 ~ 90)
        cv::Mat rangeImage = cv::Mat(num_bins, num_bins, CV_32F, cv::Scalar::all(FLT_MAX));

        for (int i = 0; i < (int)depth_cloud_local->size(); ++i)
        {
            PointType p = depth_cloud_local->points[i];
            // filter points not in camera view
            if (p.x < 0 || abs(p.y / p.x) > 10 || abs(p.z / p.x) > 10)
                continue;
            // find row id in range image
            float row_angle = atan2(p.z, sqrt(p.x * p.x + p.y * p.y)) * 180.0 / M_PI + 90.0; // degrees, bottom -> up, 0 -> 360
            int row_id = round(row_angle / bin_res);
            // find column id in range image
            float col_angle = atan2(p.x, p.y) * 180.0 / M_PI; // degrees, left -> right, 0 -> 360
            int col_id = round(col_angle / bin_res);
            // id may be out of boundary
            if (row_id < 0 || row_id >= num_bins || col_id < 0 || col_id >= num_bins)
                continue;
            // only keep points that's closer
            float dist = pointDistance(p);
            if (dist < rangeImage.at<float>(row_id, col_id))
            {
                rangeImage.at<float>(row_id, col_id) = dist;
                pointsArray[row_id][col_id] = p;
            }
        }

        // 4. extract downsampled depth cloud from range image
        pcl::PointCloud<PointType>::Ptr depth_cloud_local_filter2(new pcl::PointCloud<PointType>());
        for (int i = 0; i < num_bins; ++i)
        {
            for (int j = 0; j < num_bins; ++j)
            {
                if (rangeImage.at<float>(i, j) != FLT_MAX)
                    depth_cloud_local_filter2->push_back(pointsArray[i][j]);
            }
        }
        *depth_cloud_local = *depth_cloud_local_filter2;

#if IF_OFFICIAL
        publishCloud(&pub_depth_cloud, depth_cloud_local, stamp_cur, "vins_body_ros");
#else
        //? mod: 发布点云的坐标系
        publishCloud(&pub_depth_cloud, depth_cloud_local, stamp_cur, "vins_cameraFLU");
#endif

        // 5. project depth cloud onto a unit sphere
        pcl::PointCloud<PointType>::Ptr depth_cloud_unit_sphere(new pcl::PointCloud<PointType>());
        for (int i = 0; i < (int)depth_cloud_local->size(); ++i)
        {
            PointType p = depth_cloud_local->points[i];
            float range = pointDistance(p);
            p.x /= range;
            p.y /= range;
            p.z /= range;
            p.intensity = range;
            depth_cloud_unit_sphere->push_back(p);
        }
        if (depth_cloud_unit_sphere->size() < 10) {
            // 如果单位球面上的点云数量小于10，直接返回初始深度值和空的深度值列表
            pair<sensor_msgs::ChannelFloat32, vector<float>> result;
            result.first = depth_of_point;
            result.second = depth_values;
            return result;
        }

        // 6. create a kd-tree using the spherical depth cloud
        pcl::KdTreeFLANN<PointType>::Ptr kdtree(new pcl::KdTreeFLANN<PointType>());
        kdtree->setInputCloud(depth_cloud_unit_sphere);

        // 7. find the feature depth using kd-tree
        vector<int> pointSearchInd;
        vector<float> pointSearchSqDis;
        
        float dist_sq_threshold = pow(sin(bin_res / 180.0 * M_PI) * 5.0, 2);
        for (int i = 0; i < (int)features_3d_sphere->size(); ++i)
        {
            kdtree->nearestKSearch(features_3d_sphere->points[i], 3, pointSearchInd, pointSearchSqDis);
            if (pointSearchInd.size() == 3 && pointSearchSqDis[2] < dist_sq_threshold)
            {
                float r1 = depth_cloud_unit_sphere->points[pointSearchInd[0]].intensity;
                Eigen::Vector3f A(depth_cloud_unit_sphere->points[pointSearchInd[0]].x * r1,
                                  depth_cloud_unit_sphere->points[pointSearchInd[0]].y * r1,
                                  depth_cloud_unit_sphere->points[pointSearchInd[0]].z * r1);

                float r2 = depth_cloud_unit_sphere->points[pointSearchInd[1]].intensity;
                Eigen::Vector3f B(depth_cloud_unit_sphere->points[pointSearchInd[1]].x * r2,
                                  depth_cloud_unit_sphere->points[pointSearchInd[1]].y * r2,
                                  depth_cloud_unit_sphere->points[pointSearchInd[1]].z * r2);

                float r3 = depth_cloud_unit_sphere->points[pointSearchInd[2]].intensity;
                Eigen::Vector3f C(depth_cloud_unit_sphere->points[pointSearchInd[2]].x * r3,
                                  depth_cloud_unit_sphere->points[pointSearchInd[2]].y * r3,
                                  depth_cloud_unit_sphere->points[pointSearchInd[2]].z * r3);

                // https://math.stackexchange.com/questions/100439/determine-where-a-vector-will-intersect-a-plane
                Eigen::Vector3f V(features_3d_sphere->points[i].x,
                                  features_3d_sphere->points[i].y,
                                  features_3d_sphere->points[i].z);

                Eigen::Vector3f N = (A - B).cross(B - C);
                float s = (N(0) * A(0) + N(1) * A(1) + N(2) * A(2)) / (N(0) * V(0) + N(1) * V(1) + N(2) * V(2));

                float min_depth = min(r1, min(r2, r3));
                float max_depth = max(r1, max(r2, r3));
                // ROS_DEBUG("max_depth - min_depth = %f, s = %f", max_depth - min_depth, s);
                if (max_depth - min_depth > 2 || s <= 0.5)
                {
                    continue;
                }
                else if (s - max_depth > 0)
                {
                    s = max_depth;
                }
                else if (s - min_depth < 0)
                {
                    s = min_depth;
                }

                // ROS_DEBUG("feature %d: s = %f, min_depth = %f, max_depth = %f", i, s, min_depth, max_depth);
                // convert feature into cartesian space if depth is available
                features_3d_sphere->points[i].x *= s;
                features_3d_sphere->points[i].y *= s;
                features_3d_sphere->points[i].z *= s;
                // the obtained depth here is for unit sphere, VINS estimator needs depth for normalized feature (by value z), (lidar x = camera z)
                features_3d_sphere->points[i].intensity = features_3d_sphere->points[i].x;
            }
        }

        // visualize features in cartesian 3d space (including the feature without depth (default 1))
#if IF_OFFICIAL
        publishCloud(&pub_depth_feature, features_3d_sphere, stamp_cur, "vins_body_ros");
#else
        //? mod：发布点云坐标系
        publishCloud(&pub_depth_feature, features_3d_sphere, stamp_cur, "vins_cameraFLU");
#endif

        // update depth value for return
        for (int i = 0; i < (int)features_3d_sphere->size(); ++i)
        {
            // ROS_DEBUG("feature %d: x = %f, y = %f, z = %f, intensity = %f",
            //           i, features_3d_sphere->points[i].x,
            //           features_3d_sphere->points[i].y,
            //           features_3d_sphere->points[i].z,
            //           features_3d_sphere->points[i].intensity);
            if (features_3d_sphere->points[i].intensity > 3.0)
            {
                depth_of_point.values[i] = features_3d_sphere->points[i].intensity;
                depth_values[i] = features_3d_sphere->points[i].intensity; // 更新深度值
            } 
        }

        // visualization project points on image for visualization (it's slow!)
        if (pub_depth_image.getNumSubscribers() != 0)
        {
            vector<cv::Point2f> points_2d;
            vector<float> points_distance;

            for (int i = 0; i < (int)depth_cloud_local->size(); ++i)
            {
                // convert points from 3D to 2D
                Eigen::Vector3d p_3d(-depth_cloud_local->points[i].y,
                                     -depth_cloud_local->points[i].z,
                                     depth_cloud_local->points[i].x);
                Eigen::Vector2d p_2d;
                camera_model->spaceToPlane(p_3d, p_2d);

                points_2d.push_back(cv::Point2f(p_2d(0), p_2d(1)));
                points_distance.push_back(pointDistance(depth_cloud_local->points[i]));
            }

            cv::Mat showImage, circleImage;
            cv::cvtColor(imageCur, showImage, cv::COLOR_GRAY2RGB);
            circleImage = showImage.clone();
            for (int i = 0; i < (int)points_2d.size(); ++i)
            {
                float r, g, b;
                getColor(points_distance[i], 50.0, r, g, b);
                cv::circle(circleImage, points_2d[i], 0, cv::Scalar(r, g, b), 5);
            }
            cv::addWeighted(showImage, 1.0, circleImage, 0.7, 0, showImage); // blend camera image and circle image

            cv_bridge::CvImage bridge;
            bridge.image = showImage;
            bridge.encoding = "rgb8";
            sensor_msgs::Image::Ptr imageShowPointer = bridge.toImageMsg();
            imageShowPointer->header.stamp = stamp_cur;
            pub_depth_image.publish(imageShowPointer);
        }
        // 返回深度值和深度值列表
        pair<sensor_msgs::ChannelFloat32, vector<float>> result;
        result.first = depth_of_point;
        result.second = depth_values;
        return result;
    }

    pair<sensor_msgs::ChannelFloat32, vector<float>> get_depthv2(const ros::Time &stamp_cur, const cv::Mat &imageCur,
                                            const pcl::PointCloud<PointType>::Ptr &depthCloud,
                                            const camodocal::CameraPtr &camera_model,
                                            const vector<geometry_msgs::Point32> &features_2d)
    {
        // 0.1 initialize depth for return
        sensor_msgs::ChannelFloat32 depth_of_point; // 存储每个视觉特征点的深度值
        vector<float> depth_values(features_2d.size(), -1); // 初始化深度值为-1，表示没有深度信息
        depth_of_point.name = "depth";
        depth_of_point.values.resize(features_2d.size(), -1); // 初始化深度值为-1，表示没有深度信息

        // 0.2  check if depthCloud available
        if (depthCloud->size() == 0) {
            pair<sensor_msgs::ChannelFloat32, vector<float>> result;
            result.first = depth_of_point;
            result.second = depth_values;
            return result; // 如果点云为空，直接返回
        }
            

        // 0.3 look up transform at current image time
        try
        {

#if IF_OFFICIAL
            listener.waitForTransform("vins_world", "vins_body_ros", stamp_cur, ros::Duration(0.01));
            listener.lookupTransform("vins_world", "vins_body_ros", stamp_cur, transform);
#else
            //? mod: 直接监听vins_camFLU坐标系在世界坐标系下的表示，这样就把VIO的动态外参包括进去了。
            // 位姿监听结果存储在transform对象
            listener.waitForTransform("vins_world", "vins_cameraFLU", stamp_cur, ros::Duration(0.01));
            listener.lookupTransform("vins_world", "vins_cameraFLU", stamp_cur, transform);
#endif
        }
        catch (tf::TransformException ex) // 位姿监听失败，提前返回初始深度
        {
            // ROS_ERROR("image no tf");
            pair<sensor_msgs::ChannelFloat32, vector<float>> result;
            result.first = depth_of_point;
            result.second = depth_values;
            // 返回初始深度值和空的深度值列表
            return result;
        }

        // 位姿监听成功，提取平移和旋转信息
        double xCur, yCur, zCur, rollCur, pitchCur, yawCur;
        xCur = transform.getOrigin().x();
        yCur = transform.getOrigin().y();
        zCur = transform.getOrigin().z();
        tf::Matrix3x3 m(transform.getRotation());                                                       // 从原始的四元数转为旋转矩阵
        m.getRPY(rollCur, pitchCur, yawCur);                                                            // 从旋转矩阵中提取出欧拉角（roll, pitch, yaw）
        Eigen::Affine3f transNow = pcl::getTransformation(xCur, yCur, zCur, rollCur, pitchCur, yawCur); // 将激光点云数据与相机的视角对齐

        // 0.4 transform cloud from global frame to camera frame
        pcl::PointCloud<PointType>::Ptr depth_cloud_local(new pcl::PointCloud<PointType>());
        //; 这里就是把vins_world坐标系下的点云，转到了camera的FLU坐标系下
        // 将激光点云从世界坐标系转换到相机坐标系下。这一步是将激光点云数据与相机的视角对齐，为后续操作做准备
        pcl::transformPointCloud(*depthCloud, *depth_cloud_local, transNow.inverse());

        // 0.5 project undistorted normalized (z) 2d features onto a unit sphere
        // 将视觉特征点投影到单位球面
        pcl::PointCloud<PointType>::Ptr features_3d_sphere(new pcl::PointCloud<PointType>());
        for (int i = 0; i < (int)features_2d.size(); ++i)
        {
            // normalize 2d feature to a unit sphere
            Eigen::Vector3f feature_cur(features_2d[i].x, features_2d[i].y, features_2d[i].z); // z always equal to 1
            feature_cur.normalize();
            // convert to ROS standard
            PointType p;
            p.x = feature_cur(2);
            p.y = -feature_cur(0);
            p.z = -feature_cur(1);
            p.intensity = -1; // intensity will be used to save depth // 每个激光点的深度信息被保存在intensity字段中
            features_3d_sphere->push_back(p);
        }

        // 3. project depth cloud on a range image, filter points satcked in the same region
        // 构建LiDAR深度图
        float bin_res = 180.0 / (float)num_bins; // currently only cover the space in front of lidar (-90 ~ 90)
        cv::Mat rangeImage = cv::Mat(num_bins, num_bins, CV_32F, cv::Scalar::all(FLT_MAX));

        for (int i = 0; i < (int)depth_cloud_local->size(); ++i)
        {
            PointType p = depth_cloud_local->points[i];
            // filter points not in camera view
            if (p.x < 0 || abs(p.y / p.x) > 10 || abs(p.z / p.x) > 10)
                continue;
            // find row id in range image
            float row_angle = atan2(p.z, sqrt(p.x * p.x + p.y * p.y)) * 180.0 / M_PI + 90.0; // degrees, bottom -> up, 0 -> 360
            int row_id = round(row_angle / bin_res);
            // find column id in range image
            float col_angle = atan2(p.x, p.y) * 180.0 / M_PI; // degrees, left -> right, 0 -> 360
            int col_id = round(col_angle / bin_res);
            // id may be out of boundary
            if (row_id < 0 || row_id >= num_bins || col_id < 0 || col_id >= num_bins)
                continue;
            // only keep points that's closer
            float dist = pointDistance(p);
            if (dist < rangeImage.at<float>(row_id, col_id))
            {
                rangeImage.at<float>(row_id, col_id) = dist;
                pointsArray[row_id][col_id] = p;
            }
        }

        // 4. extract downsampled depth cloud from range image
        pcl::PointCloud<PointType>::Ptr depth_cloud_local_filter2(new pcl::PointCloud<PointType>());
        for (int i = 0; i < num_bins; ++i)
        {
            for (int j = 0; j < num_bins; ++j)
            {
                if (rangeImage.at<float>(i, j) != FLT_MAX)
                    depth_cloud_local_filter2->push_back(pointsArray[i][j]);
            }
        }
        *depth_cloud_local = *depth_cloud_local_filter2;

#if IF_OFFICIAL
        publishCloud(&pub_depth_cloud, depth_cloud_local, stamp_cur, "vins_body_ros");
#else
        //? mod: 发布点云的坐标系
        publishCloud(&pub_depth_cloud, depth_cloud_local, stamp_cur, "vins_cameraFLU");
#endif

        // 5. project depth cloud onto a unit sphere
        pcl::PointCloud<PointType>::Ptr depth_cloud_unit_sphere(new pcl::PointCloud<PointType>());
        for (int i = 0; i < (int)depth_cloud_local->size(); ++i)
        {
            PointType p = depth_cloud_local->points[i];
            float range = pointDistance(p);
            p.x /= range;
            p.y /= range;
            p.z /= range;
            p.intensity = range; // 此时LiDAR点云的深度信息被保存在intensity字段中
            depth_cloud_unit_sphere->push_back(p);
        }
        if (depth_cloud_unit_sphere->size() < 10) {
            // 如果单位球面上的点云数量小于10，直接返回初始深度值和空的深度值列表
            pair<sensor_msgs::ChannelFloat32, vector<float>> result;
            result.first = depth_of_point;
            result.second = depth_values;
            return result;
        }

        // 6. create a kd-tree using the spherical depth cloud
        pcl::KdTreeFLANN<PointType>::Ptr kdtree(new pcl::KdTreeFLANN<PointType>());
        kdtree->setInputCloud(depth_cloud_unit_sphere);

        // 7. find the feature depth using kd-tree
        vector<int> pointSearchInd;
        vector<float> pointSearchSqDis;
        float dist_sq_threshold = pow(sin(bin_res / 180.0 * M_PI) * 5.0, 2);
        dist_sq_threshold = 0.1;

        for (int i = 0; i < (int)features_3d_sphere->size(); ++i)
        {
            kdtree->nearestKSearch(features_3d_sphere->points[i], 5, pointSearchInd, pointSearchSqDis);
            // std::cout << "------------------------------------------------------------" << std::endl;
            // std::cout << "1、Feature " << i << ": kd-tree search results:" << std::endl;
            // for (int j = 0; j < pointSearchInd.size(); ++j)
            // {
            //     std::cout << "  Neighbor " << j
            //               << ": distance^2 = " << pointSearchSqDis[j]
            //               << ", depth = " << depth_cloud_unit_sphere->points[pointSearchInd[j]].intensity << std::endl;
            // }
            // std::cout << "2、dist_sq_threshold: " << dist_sq_threshold << std::endl;

            if (pointSearchInd.size() == 5 && pointSearchSqDis[4] < dist_sq_threshold)
            {
                std::vector<std::pair<float, int>> depth_with_index;
                for (int j = 0; j < pointSearchInd.size(); ++j)
                {
                    float depth = depth_cloud_unit_sphere->points[pointSearchInd[j]].intensity;
                    depth_with_index.emplace_back(depth, j);
                }

                std::sort(depth_with_index.begin(), depth_with_index.end());

                std::vector<std::vector<std::pair<float, int>>> clusters;
                std::vector<std::pair<float, int>> current_cluster;
                float depth_threshold = 0.5;
                int min_cluster_size = 3;

                // 修复：使用不同的变量名避免冲突
                for (size_t k = 0; k < depth_with_index.size(); ++k)
                {
                    if (current_cluster.empty() ||
                        fabs(depth_with_index[k].first - current_cluster.back().first) <= depth_threshold)
                    {
                        current_cluster.push_back(depth_with_index[k]);
                    }
                    else
                    {
                        if (current_cluster.size() >= min_cluster_size)
                        {
                            clusters.push_back(current_cluster);
                        }
                        current_cluster.clear();
                        current_cluster.push_back(depth_with_index[k]);
                    }
                }

                if (current_cluster.size() >= min_cluster_size)
                {
                    clusters.push_back(current_cluster);
                }

                if (clusters.empty())
                {
                    // std::cout << "No valid clusters found, skipping feature " << i << std::endl;
                    continue;
                }

                std::vector<std::pair<float, int>> best_cluster;
                float min_range = std::numeric_limits<float>::max();
                for (const auto &cluster : clusters)
                {
                    float range = cluster.back().first - cluster.front().first;
                    if (range < min_range)
                    {
                        min_range = range;
                        best_cluster = cluster;
                    }
                }

                if (!best_cluster.empty())
                {
                    // std::cout << "Selected cluster: ";
                    // for (auto &p : best_cluster)
                    // {
                    //     std::cout << p.first << " ";
                    // }
                    // std::cout << std::endl;
                }
                else
                {
                    // std::cout << "No valid cluster selected" << std::endl;
                    continue;
                }

                if (best_cluster.size() >= 3)
                {
                    float r1 = best_cluster[0].first;
                    float r2 = best_cluster[1].first;
                    float r3 = best_cluster[2].first;

                    int idx1 = best_cluster[0].second;
                    int idx2 = best_cluster[1].second;
                    int idx3 = best_cluster[2].second;

                    // 增强的边界检查
                    if (idx1 >= pointSearchInd.size() || idx2 >= pointSearchInd.size() || idx3 >= pointSearchInd.size() ||
                        idx1 < 0 || idx2 < 0 || idx3 < 0)
                    {
                        std::cout << "  -> idx1=" << idx1 << ", idx2=" << idx2 << ", idx3=" << idx3
                                  << ", pointSearchInd.size=" << pointSearchInd.size() << std::endl;
                        std::cout << "Index out of bounds in best_cluster mapping, skipping this feature." << std::endl;
                        continue;
                    }

                    // 验证深度值的有效性
                    if (r1 <= 0 || r2 <= 0 || r3 <= 0)
                    {
                        std::cout << "Invalid depth values: r1=" << r1 << ", r2=" << r2 << ", r3=" << r3 << std::endl;
                        continue;
                    }

                    Eigen::Vector3f A(depth_cloud_unit_sphere->points[pointSearchInd[idx1]].x * r1,
                                      depth_cloud_unit_sphere->points[pointSearchInd[idx1]].y * r1,
                                      depth_cloud_unit_sphere->points[pointSearchInd[idx1]].z * r1);

                    Eigen::Vector3f B(depth_cloud_unit_sphere->points[pointSearchInd[idx2]].x * r2,
                                      depth_cloud_unit_sphere->points[pointSearchInd[idx2]].y * r2,
                                      depth_cloud_unit_sphere->points[pointSearchInd[idx2]].z * r2);

                    Eigen::Vector3f C(depth_cloud_unit_sphere->points[pointSearchInd[idx3]].x * r3,
                                      depth_cloud_unit_sphere->points[pointSearchInd[idx3]].y * r3,
                                      depth_cloud_unit_sphere->points[pointSearchInd[idx3]].z * r3);

                    Eigen::Vector3f V(features_3d_sphere->points[i].x,
                                      features_3d_sphere->points[i].y,
                                      features_3d_sphere->points[i].z);

                    // 计算法向量
                    Eigen::Vector3f AB = A - B;
                    Eigen::Vector3f BC = B - C;
                    Eigen::Vector3f N = AB.cross(BC);

                    // 检查法向量是否有效
                    float N_norm = N.norm();
                    if (N_norm < 1e-6)
                    {
                        std::cout << "Degenerate plane (collinear points), skipping feature " << i << std::endl;
                        continue;
                    }

                    // 计算分母
                    float denominator = N(0) * V(0) + N(1) * V(1) + N(2) * V(2);
                    if (fabs(denominator) < 1e-6)
                    {
                        std::cout << "Ray parallel to plane, skipping feature " << i << std::endl;
                        continue;
                    }

                    float s = (N(0) * A(0) + N(1) * A(1) + N(2) * A(2)) / denominator;

                    // std::cout << "3、r1:" << r1 << std::endl;
                    // std::cout << "3、r2:" << r2 << std::endl;
                    // std::cout << "3、r3:" << r3 << std::endl;
                    // std::cout << "3、s: " << s << std::endl;

                    float min_depth = std::min({r1, r2, r3});
                    float max_depth = std::max({r1, r2, r3});
                    float diff_depth = max_depth - min_depth;

                    // std::cout << "4、max_depth - min_depth: " << diff_depth << std::endl;

                    // 检查计算结果的有效性
                    if (diff_depth > 3 || s <= 0.5 || !std::isfinite(s))
                    {
                        // std::cout << "Invalid calculation result, skipping feature " << i << std::endl;
                        // ROS_ERROR("Invalid calculation result, skipping feature %d", i);
                        continue;
                    }
                    else if (s - max_depth > 0)
                    {
                        s = max_depth;
                    }
                    else if (s - min_depth < 0)
                    {
                        s = min_depth;
                    }

                    // 更新特征点坐标
                    features_3d_sphere->points[i].x *= s;
                    features_3d_sphere->points[i].y *= s;
                    features_3d_sphere->points[i].z *= s;
                    features_3d_sphere->points[i].intensity = features_3d_sphere->points[i].x;
                }
            }
        }

// visualize features in cartesian 3d space (including the feature without depth (default 1))
#if IF_OFFICIAL
        publishCloud(&pub_depth_feature, features_3d_sphere, stamp_cur, "vins_body_ros");
#else
        //? mod：发布点云坐标系
        publishCloud(&pub_depth_feature, features_3d_sphere, stamp_cur, "vins_cameraFLU");
#endif

        // update depth value for return
        for (int i = 0; i < (int)features_3d_sphere->size(); ++i)
        {
            // if (features_3d_sphere->points[i].intensity > 3.0)
            depth_of_point.values[i] = features_3d_sphere->points[i].intensity; // 更新深度值
            depth_values[i] = features_3d_sphere->points[i].intensity; // 更新深度值
            // std::cout << "5、get_depth!!! " << std::endl;
        }

        // visualization project points on image for visualization (it's slow!)
        if (pub_depth_image.getNumSubscribers() != 0)
        {
            vector<cv::Point2f> points_2d; // 3D点云投影到2D图像上的坐标
            vector<float> points_distance; // 对应的深度

            for (int i = 0; i < (int)depth_cloud_local->size(); ++i) // LiDAR的3D点云
            {
                // convert points from 3D to 2D
                Eigen::Vector3d p_3d(-depth_cloud_local->points[i].y,
                                     -depth_cloud_local->points[i].z,
                                     depth_cloud_local->points[i].x);
                Eigen::Vector2d p_2d;
                camera_model->spaceToPlane(p_3d, p_2d);

                points_2d.push_back(cv::Point2f(p_2d(0), p_2d(1)));
                points_distance.push_back(pointDistance(depth_cloud_local->points[i]));
            }

            cv::Mat showImage, circleImage;
            cv::cvtColor(imageCur, showImage, cv::COLOR_GRAY2RGB);
            circleImage = showImage.clone();
            for (int i = 0; i < (int)points_2d.size(); ++i)
            {
                float r, g, b;
                getColor(points_distance[i], 50.0, r, g, b);
                cv::circle(circleImage, points_2d[i], 0, cv::Scalar(r, g, b), 5);
            }
            cv::addWeighted(showImage, 1.0, circleImage, 0.7, 0, showImage); // 原始图像 showImage 和绘制了彩色特征点的图像 circleImage 混合

            cv_bridge::CvImage bridge;
            bridge.image = showImage;
            bridge.encoding = "rgb8";
            sensor_msgs::Image::Ptr imageShowPointer = bridge.toImageMsg();
            imageShowPointer->header.stamp = stamp_cur;
            pub_depth_image.publish(imageShowPointer);
        }
        // 返回深度值和深度值列表
        pair<sensor_msgs::ChannelFloat32, vector<float>> result;
        result.first = depth_of_point;
        result.second = depth_values;
        return result;
    }

    void getColor(float p, float np, float &r, float &g, float &b)
    {
        float inc = 6.0 / np;
        float x = p * inc;
        r = 0.0f;
        g = 0.0f;
        b = 0.0f;
        if ((0 <= x && x <= 1) || (5 <= x && x <= 6))
            r = 1.0f;
        else if (4 <= x && x <= 5)
            r = x - 4;
        else if (1 <= x && x <= 2)
            r = 1.0f - (x - 1);

        if (1 <= x && x <= 3)
            g = 1.0f;
        else if (0 <= x && x <= 1)
            g = x - 0;
        else if (3 <= x && x <= 4)
            g = 1.0f - (x - 3);

        if (3 <= x && x <= 5)
            b = 1.0f;
        else if (2 <= x && x <= 3)
            b = x - 2;
        else if (5 <= x && x <= 6)
            b = 1.0f - (x - 5);
        r *= 255.0;
        g *= 255.0;
        b *= 255.0;
    }
};
#if IF_GYRO


class Frame
{
public:
    Frame();
    Frame(const Frame& frame);
    Frame(double &t, cv::Mat &im, cv::Mat &im_dist, Frame* pLastFrame, CameraParams *pCameraParams,
          std::vector<IMU::Point> &vImu, int keypointNumber = 512, double th = 1.0);

    void DetectKeyPoints();

    void SetCurFrameWithoutGeometryValid(Frame* pframe) {curFrameWithoutGeometryValid = pframe;}

    void SetPredictKeyPointsAndMask();
    
    void TrackCntUp();

    void updateTrackCnt();

    void Reset();
    
    void Display(std::string winname, int drawFlowType, bool bDrawPatch, bool bDrawMistracks, bool bDrawGyroPredictPosition);

    bool updateID(unsigned int i);
public:
    static long unsigned int nNextId;

    long unsigned int mnId;
    int mN;     // KeyPoints number
    double mThresholdOfPredictNewKeyPoint;
    double mTimeStamp;
    cv::Mat mGray;          // rectified
    cv::Mat mGrayDistort;   // original distorted image, just used for display
    Frame *mpLastFrame;
    Frame *curFrameWithoutGeometryValid;

    cv::Mat mRcl;
    CameraParams *mpCameraParams;
    float mfx, mfy, mcx, mcy, mfx_inv, mfy_inv;

    std::vector<IMU::Point> mvImuFromLastFrame;
    std::vector<cv::KeyPoint> mvKeys;
    std::vector<cv::KeyPoint> mvKeysUn;
    std::vector<cv::KeyPoint> mvKeysNormal;
    std::vector<cv::Point2f> mvFlowVelocityInNormalPlane;   // Note: the flow velocity is calculated only
                                                            // when the corresponding feature is successfully
                                                            // tracked in its next frame.
    cv::Mat mMask;
    std::vector<int> mvPtIndexInLastFrame;  // The index of the corresponding features in the reference frame.
                                            // Note: if >= 0, the ndex of the corresponding features
                                            //       else if < 0, the keypoints are new detected.
    
    std::vector<int> ids;
    std::vector<int> track_cnt;
    
    std::vector<cv::Point2f> mvPtPredict;   // Pixels predicted from reference frame. (Distorted)
    std::vector<cv::Point2f> mvPtPredictUn; // Pixels predicted from reference frame. (Undistorted)
    std::vector<cv::Point2f> mvPtGyroPredictUn; // Pixels predicted from reference frame.
    std::vector<uchar> mvStatus;            // States. 1: valid predict; 0: unvalid predict
                                            // Note: the vector size is equal to the keypoint number of reference frame
    std::vector<float> mvNcc;

    std::vector<std::vector<cv::Point2f>> mvvFlowsPredictCorners;

    std::vector<float> frameDepth;
    static int n_id;
};

class GyroAidedTracker
{

public:
    static const float TH_NCC_HIGH;
    static const float TH_NCC_LOW;
    static const float TH_RATIO;

    enum eType{
        OPENCV_OPTICAL_FLOW_PYR_LK = 0,
        GYRO_PREDICT = 1,
        GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED = 2,
        GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED_CONSIDER_ILLUMINATION = 3,
        GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED_CONSIDER_ILLUMINATION_DEFORMATION = 4,
        GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED_CONSIDER_ILLUMINATION_DEFORMATION_REGULAR = 6,
        IMAGE_ONLY_OPTICAL_FLOW_CONSIDER_ILLUMINATION = 5
    };

    enum ePredictMethod{
        PIXEL_AWARE_PREDICTION = 1, // pixel-aware gyro-aided feature prediction
        SINGLE_HOMOGRAPHY = 2       // the simplified configuration, just used for comparison.
    };

    struct sMatch{
        int queryIdx;   //!< query descriptor index
        int trainIdx;   //!< train descriptor index
        float distance; //!< train image index
        float ncc;
        int level;      //!< level == 1, search region: 1.0 * mRadiusForFindNearNeighbor
        //!< level == 2, search region: 2.0 * mRadiusForFindNearNeighbor
        //!< level == 3, search region: 3.0 * mRadiusForFindNearNeighbor
        sMatch() {
            queryIdx = -1;
            trainIdx = -1;
            distance = -1;
            ncc = 0.0f;
            level = 0;
        }

        sMatch(int queryIdx_, int trainIdx_, float distance_, float ncc_=0.0f, int level_=0) {
            queryIdx = queryIdx_;
            trainIdx = trainIdx_;
            distance = distance_;
            ncc = ncc_;
            level = level_;
        }

        // less is better
        bool operator<(const sMatch &m) const{
            return distance < m.distance;
        }

        void operator=(const sMatch &m) {
            queryIdx = m.queryIdx;
            trainIdx = m.trainIdx;
            distance = m.distance;
            ncc = m.ncc;
            level = m.level;
        }
    };

public:
    GyroAidedTracker(double t, double t_ref, const cv::Mat &imgGrayRef_, const cv::Mat &imgGrayCur_,
                     const std::vector<cv::KeyPoint> &vKeysRef_, const std::vector<cv::KeyPoint> &vKeysCur_,
                     const std::vector<cv::KeyPoint> &vKeysUnRef_, const std::vector<cv::KeyPoint> &vKeysUnCur_,
                     const std::vector<IMU::Point> &vImuFromLastFrame, const cv::Point3f &bias_,
                     cv::Mat K_, cv::Mat DistCoef_, const cv::Mat &normalizeTable_,
                     eType type_ = GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED_CONSIDER_ILLUMINATION_DEFORMATION,
                     ePredictMethod predictMethod_ = PIXEL_AWARE_PREDICTION,
                     std::string saveFolderPath="",
                     int halfPatchSize_ = 5);

    GyroAidedTracker(const Frame& pFrameRef, const Frame& pFrameCur,
                     const IMU::Calib& imuCalib,
                     const cv::Point3f &biasg_,
                     const cv::Mat &normalizeTable,
                     sensor_msgs::PointCloudPtr lastFeature,
                     eType type_ = GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED_CONSIDER_ILLUMINATION_DEFORMATION,
                     ePredictMethod predictMethod_ = PIXEL_AWARE_PREDICTION,
                     std::string saveFolderPath="",
                     int halfPatchSize_ = 5);

    void Initialize();

    void SetRegularizationPenalty(bool flag) {mbRegularizationPenalty = flag;}

    void SetBackToFrame(Frame& pFrame);

    int TrackFeatures();
    int GeometryValidation();

    void SetRclAndTcl(const cv::Mat &Rcl_, const cv::Mat &Tcl_);
    void SetRcl(const cv::Mat Rcl_);

    cv::Mat GetRcl() {return mRcl.clone();};
    void SetType(eType type_){mType = type_;}

    // Search matches between keyoints in current frame and reference frame, using gyroscope integration
    // Find minimum distance
    int SearchByGyroPredict(); // Unuse

    // Search matches between keypoints in current frame and reference frame, using optical flow tracking (KLT)
    int SearchByOpencvKLT(); // Unuse
private:
    void GyroPredictOnePixel(cv::Point2f &pt_ref, cv::Point2f &pt_predict, cv::Point2f &pt_predict_distort, cv::Point2f &flow);
    void GyroPredictOnePixel(cv::Point2f &pt_ref, float &Z_depth, cv::Point2f &pt_predict, cv::Point2f &pt_predict_distort, cv::Point2f &flow);
    // Predict features using gyroscope integrated rotation (Rcl), do not use depth and translation
    int GyroPredictFeatures();
    //void GyroPredictFeaturesParallel(const cv::Range& range);

    // Predict features using gyroscope integrated rotation (Rcl) and further optimize by find the best matched patch
    int GyroPredictFeaturesAndOpticalFlowRefined();

    void IntegrateGyroMeasurements();
    cv::Mat IntegrateOneGyroMeasurement(cv::Point3f &gyro, double dt);

    float CheckHomography(cv::Mat &H21, float &score, std::vector<bool> &vbMatchesInliers, std::vector<cv::Point2f> &vPts1, std::vector<cv::Point2f> &vPts2, float sigma);
    float CheckFundamental(cv::Mat &F21, float &score, std::vector<bool> &vbMatchesInliers, std::vector<cv::Point2f> &vPts1, std::vector<cv::Point2f> &vPts2, float sigma);

    void SaveMsgToFile(std::string filename, std::string &msg);

    // Find the nearest and the second nearest ORB features points to the predicted point.
    void FindAndSortNearNeighbor(const cv::Range& range, int level);

    // Match reference keypoints and current keypoints using the results of FindAndSortNearNeighbor()
    void MatchFeatures(std::vector<sMatch> &vMatches, const vector<vector<sMatch>> &vvNearNeighbors);

public:
    eType mType;
    ePredictMethod mPredictMethod;

    std::string mSaveFolderPath;

    double mTimeStamp;
    double mTimeStampRef;
    const cv::Mat &mImgGrayRef;
    const cv::Mat &mImgGrayCur;
    const std::vector<cv::KeyPoint> &mvKeysRef;      // Keypoints in original reference image
    const std::vector<cv::KeyPoint> &mvKeysRefUn;    // Undistorted keypoint of reference image. Used for Gyro. predict
    const std::vector<cv::KeyPoint> &mvKeysCur;      // Keypoints in original current image
    const std::vector<cv::KeyPoint> &mvKeysCurUn;    // Undistorted keypoint of current image. Used for Gyro. predict
    
    const std::vector<float> &mvframeDepth;

    const std::vector<IMU::Point> &mvImuFromLastFrame;
    const cv::Point3f &mBias;

    std::vector<cv::Point2f> mvPtPredict;   // Pixels predicted through gyro integration. (Distorted)
    std::vector<cv::Point2f> mvPtPredictUn; // Pixels predicted through gyro integration. (Undistorted)
    std::vector<cv::Point2f> mvPtGyroPredict; // Pixels predicted from reference frame. (Distorted)
    std::vector<cv::Point2f> mvPtGyroPredictUn; // Pixels predicted from reference frame. (Undistorted)
    
    std::vector<std::vector<cv::Point2f>> mvvPtPredictCorners;      // for corners of the predicted pixels. (Distorted)
    std::vector<std::vector<cv::Point2f>> mvvPtPredictCornersUn;    // for corners of the predicted pixels. (Undistorted)
    std::vector<std::vector<cv::Point2f>> mvvFlowsPredictCorners;

    std::vector<uchar> mvStatus;            // States. 1: matched; 0: unmatched
    std::vector<float> mvError;             // Record errors
    std::vector<double> mvDisparities;      // Disparities
    std::vector<sMatch> mvMatches;          // queryIdx: index in reference detected keys;
    // trainIdx: index in current detected keys
    vector<vector<sMatch>> mvvNearNeighbors;     // neighbors of each predicted points

    // States for patch matched
    int mHalfPatchSize;
//    float mRadiusForFindNearNeighbor;

    std::vector<cv::Point2f> mvPatchCorners; // Patch vector of four corners.
    cv::Mat mMatPatchCorners;   // mMatPatchCorners is used for predicting the affine deformation matrix
    std::vector<cv::Mat> mvAffineDeformationMatrix; // The affine deformation matrix of predicted by gyro-aided. A = [1 + dxx, dxy; dyx, 1 + dyy]

    std::vector<cv::Point2f> mvPtPredictAfterPatchMatched;   // Pixels predicted by patch match. (Distorted)
    std::vector<cv::Point2f> mvPtPredictAfterPatchMatchedUn; // Pixels predicted by patch match. (Un-Distorted)
    std::vector<uchar> mvStatusAfterPatchMatched;            // States. 1: matched; 0: unmatched
    std::vector<double> mvPixelErrorsOfPatchMatched;
    std::vector<double> mvDistanceBetweenPredictedAndPatchMatched;
    std::vector<float> mvNccAfterPatchMatched;

    std::vector<cv::Point2f> mvFlowsPredictUn;  // Flows of gyro. predict
    std::vector<cv::Point2f> mvFlowsErrorUn;  // Flows between the gyro. predict pixel and the detected features

    bool mbNCC;  // if true, use ncc to find the nearest matches; else, use distance

    float mTimeCost = 0;
    float mTimeCostGyroPredict = 0;
    float mTimeCostOptFlow = 0;
    float mTimeCostOptFlowResultFilterOut = 0;
    float mTimeCostGeometryValidation = 0;
    float mTImeCostTotalFeatureTrack = 0;

    float mTimeFeaturePredict = 0;
    float mTimeFindNearest = 0;
    float mTimeFilterOut = 0;

    cv::Mat mRbc;
    IMU::Calib *mpIMUCalib;

    cv::Mat mRcl;       // The relative camera rotation from reference frame to current frame
    cv::Mat mTcl;       // The relative camera translation from reference frame to current frame
    float mr11, mr12, mr13, mr21, mr22, mr23, mr31, mr32, mr33;

    float mt1, mt2, mt3; // The relative camera translation from reference frame to current frame

    //GeometricCamera* mpCamera;
    cv::Mat mK;         // The camera intrinsic parameters
    cv::Mat mKRKinv;
    cv::Mat mKt;
    float mfx, mfy, mcx, mcy, mfx_inv, mfy_inv;

    cv::Mat mDistCoef;  // The camera distortion coeffections
    float mk1, mk2, mp1, mp2, mk3;

    int mWidth;
    int mHeight;
    int mN;
    const cv::Mat &mNormalizeTable;

    bool mbHasGyroPredictInitial = true;
    bool mbConsiderIllumination = true;
    bool mbConsiderAffineDeformation = false;
    bool mbRegularizationPenalty = false;   // true; // true also performs well

    sensor_msgs::PointCloudPtr mLastFeature;
};
class PatchMatch
{
public:
    PatchMatch(GyroAidedTracker* pMatcher_,
               int halfPatchSize_, int iterations_, int pyramids_,
               bool bHasGyroPredictInitial_, bool bInverse_,
               bool bConsiderIllumination_, bool bConsiderAffineDeformation_,
               bool bRegularizationPenalty_ = true,
               bool bCalculateNCC_ = false);

    void CreatePyramids();

    // Multi level optical flow tracking
    void OpticalFlowMultiLevel();

    // Optical flow considering the illumination change.
    void OpticalFlowConsideringIlluminationChange_onePixel(const int i,
                                                           const bool bConsiderIllumination,
                                                           const bool bConsiderAffineDeformation,
                                                           const bool bRegularizationPenalty);
    void SetMatcher();

    // Get a gray scale value from reference image (bi-linear interpolated)
    inline float GetPixelValue(const cv::Mat &img, float x, float y) const;

    void DistortPoints();

    // Zero-Normalized cross correlation
    float NCC(int halfPathSize, const cv::Mat &ref, const cv::Mat &cur, const cv::Point2f &pt_ref, const cv::Point2f &pt_cur, const cv::Mat &warp_mat);

private:
    GyroAidedTracker* mpMatcher;
    int mN;
    int mHalfPatchSize;
    int mIterations;
    int mPyramids;
    bool mbHasGyroPredictInitial;
    bool mbInverse;
    bool mbConsiderIllumination;
    bool mbConsiderAffineDeformation;
    bool mbCalculateNCC;

    // parameters for multi level
    double mPyramidScale;
    int mLevel;
    double mWinSizeInv;

    // parameters for regularization penalty term
    bool mbRegularizationPenalty;
    float mLambda;          // a factor that controls the overall strength of the penalty
    float mAlpha;           // a coefficient for distance
    int mMaxDistance;       // the max distance between patch matched position and gyro predict position (constant, unit: pixels)
    float mInvLogMaxDist;

    std::vector<float> mvScales;
    std::vector<bool> mvSuccess;
    std::vector<double> mvPixelErrorsOfPatchMatched;    // pixel errors of patched matched
    std::vector<float> mvNcc;

    std::vector<uchar> mvGyroPredictStatus;
    std::vector<cv::Mat> mvImgPyr1, mvImgPyr2;          // image pyramids
    std::vector<cv::Point2f> mvPtPyr1Un, mvPtPyr2, mvPtPyr2Un;
};

#include <stdio.h>
#include <sys/time.h>
class Timer
{
public:

    struct timeval start, end;
    Timer()
    {
        gettimeofday( &start, NULL );
    }

    void freshTimer()
    {
        gettimeofday( &start, NULL );
    }

    int runTime()
    {
        gettimeofday( &end, NULL );
        return 1000000 * ( end.tv_sec - start.tv_sec ) + end.tv_usec -start.tv_usec;
    }
    double runTime_us()
    {
        return runTime()/1.0;
    }
    double runTime_ms()
    {
        return runTime() / 1000.0;
    }
    double runTime_s()
    {
        return runTime() / 1000000.0;
    }
};

// get a gray scale value from reference image (bi-linear interpolated)
inline float GetPixelValue(const cv::Mat &img, float x, float y)
{
    // boundary check
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x > img.cols) x = img.cols - 1;
    if (y > img.rows) y = img.rows - 1;

    uchar *data = &img.data[int(y) * img.step + int(x)];
    float xx = x - std::floor(x);
    float yy = y - std::floor(y);
    float pixel = (1 - yy) * (1 - xx) * data[0] + (1 - yy) * xx * data[1]
                  + yy  * (1 - xx) * data[img.step]  + yy * xx * data[img.step + 1];
    return pixel;
}


// Zero-Normalized cross correlation
float NCC(int halfPathSize, std::vector<float> &vValuesRef, const float mean_ref, const cv::Mat &cur, const cv::Point2f &pt_cur, const cv::Mat &warp_mat);

#endif