#include <condition_variable>

#include "feature_tracker.h"

#define SHOW_UNDISTORTION 0

//condition variable for meas
std::condition_variable con;

// mtx lock for lidar buff
std::mutex mtx_lidar;

// mtx lock for imu buff
std::mutex mMutexIMU;

// mtx lock for img buff
std::mutex mMutexImage;

// mtx lock for gyro aided feature tracker
std::mutex mMutexFrame;

#if IF_GYRO
// gyro aided feature tracker thread global variables
double time_cur = 0;
double time_prev = 0;
bool data_valid = 0;
cv_bridge::CvImageConstPtr cv_ptr;
cv::Mat image_cur, image_cur_disort, show_img;
vector<IMU::Point> vImuMeas;
Frame curFrame, lastFrame;
int keypoint_number;
float threshold_of_predict_new_keypoint;
std::vector<std::pair<double, std::string>> vpTimeCorresponds;
int half_patch_size = 5;
std::string saveFolderPath;
Frame curFrameWithoutGeometryValid;  // used to display temporal tracked featrues
vector<float> lastFrameDepth;
double last_imu_t = 0;
sensor_msgs::PointCloudPtr lastFeature(new sensor_msgs::PointCloud());
auto tracker_mode = GyroAidedTracker::OPENCV_OPTICAL_FLOW_PYR_LK;
#endif
// global variable for saving the depthCloud shared between two threads
pcl::PointCloud<PointType>::Ptr depthCloud(new pcl::PointCloud<PointType>());

// global variables saving the lidar point cloud
deque<pcl::PointCloud<PointType>> cloudQueue;
deque<double> timeQueue;

// global depth register for obtaining depth of a feature
DepthRegister *depthRegister;

// imu buffer
queue<sensor_msgs::ImuConstPtr> imu_buf;

// image buffer
queue<sensor_msgs::ImageConstPtr> img_buf;

// feature publisher for VINS estimator
ros::Publisher pub_feature;
ros::Publisher pub_match;
ros::Publisher pub_restart;

// feature tracker variables
FeatureTracker trackerData[NUM_OF_CAM];
double first_image_time;
int pub_count = 1;
bool first_image_flag = true;
double last_image_time = 0;
bool init_pub = 0;

#if IF_GYRO

void imuBuff_callback(const sensor_msgs::ImuConstPtr &imu_msg)
{
    if (imu_msg->header.stamp.toSec() <= last_imu_t)
    {
        ROS_WARN("imu message in disorder!");
        return;
    }
    last_imu_t = imu_msg->header.stamp.toSec();

    mMutexIMU.lock();
    imu_buf.push(imu_msg);
    mMutexIMU.unlock();
    con.notify_one();
}

void imgBuff_callback(const sensor_msgs::ImageConstPtr &img_msg)
{

    double cur_time = img_msg->header.stamp.toSec();
    if (first_image_flag)
    {
        first_image_flag = false;
        first_image_time = cur_time;
        last_image_time = cur_time;
        return;
    }
    // detect unstable camera stream
    if (cur_time - last_image_time > 1.0 || cur_time < last_image_time)
    {
        ROS_WARN("image discontinue! reset the feature tracker!");
        first_image_flag = true;
        last_image_time = 0;
        pub_count = 1;
        std_msgs::Bool restart_flag;
        restart_flag.data = true;
        pub_restart.publish(restart_flag);
        return;
    }
    last_image_time = cur_time;
    // frequency control
    if (round(1.0 * pub_count / (cur_time - first_image_time)) <= FREQ)
    {
        PUB_THIS_FRAME = true;
        // reset the frequency control
        if (abs(1.0 * pub_count / (cur_time - first_image_time) - FREQ) < 0.01 * FREQ)
        {
            first_image_time = cur_time;
            pub_count = 0;
        }
    }
    else
    {
        PUB_THIS_FRAME = false;
    }

    mMutexImage.lock();
    img_buf.push(img_msg);
    mMutexImage.unlock();
    con.notify_one();
}

void makeIMU_point(const sensor_msgs::ImuConstPtr& imuConst, IMU::Point& point) {
    double t = imuConst->header.stamp.toSec();
    double dx = imuConst->linear_acceleration.x;
    double dy = imuConst->linear_acceleration.y;
    double dz = imuConst->linear_acceleration.z;
    double rx = imuConst->angular_velocity.x;
    double ry = imuConst->angular_velocity.y;
    double rz = imuConst->angular_velocity.z;
    point = IMU::Point(dx,dy,dz,rx,ry,rz,t);
}

void pub_feats (const double Time_cur, cv_bridge::CvImageConstPtr &cv_ptr, cv::Mat show_img, GyroAidedTracker& Tracker) {
    sensor_msgs::PointCloudPtr feature_points(new sensor_msgs::PointCloud);
    sensor_msgs::ChannelFloat32 id_of_point;
    sensor_msgs::ChannelFloat32 u_of_point;
    sensor_msgs::ChannelFloat32 v_of_point;
    sensor_msgs::ChannelFloat32 velocity_x_of_point;
    sensor_msgs::ChannelFloat32 velocity_y_of_point;

    feature_points->header.stamp = ros::Time(Time_cur);
    feature_points->header.frame_id = "vins_body";

    auto &un_pts  = curFrame.mvKeysNormal;
    auto &cur_pts = curFrame.mvKeysUn;
    auto &pts_velocity = curFrame.mvFlowVelocityInNormalPlane;
    auto &ids = curFrame.ids;
    
    for (unsigned int j = 0; j < ids.size(); j++)
    {
        if (curFrame.track_cnt[j] > 1)
        {
            int p_id = ids[j];
            geometry_msgs::Point32 p;
            p.x = un_pts[j].pt.x;
            p.y = un_pts[j].pt.y;
            p.z = 1;

            feature_points->points.push_back(p);
            id_of_point.values.push_back(p_id);
            u_of_point.values.push_back(cur_pts[j].pt.x);
            v_of_point.values.push_back(cur_pts[j].pt.y);
            velocity_x_of_point.values.push_back(pts_velocity[j].x);
            velocity_y_of_point.values.push_back(pts_velocity[j].y);
        }
    }

    feature_points->channels.push_back(id_of_point);
    feature_points->channels.push_back(u_of_point);
    feature_points->channels.push_back(v_of_point);
    feature_points->channels.push_back(velocity_x_of_point);
    feature_points->channels.push_back(velocity_y_of_point);

    // get feature depth from lidar point cloud
    pcl::PointCloud<PointType>::Ptr depth_cloud_temp(new pcl::PointCloud<PointType>());
    mtx_lidar.lock();
    *depth_cloud_temp = *depthCloud;
    mtx_lidar.unlock();

    auto get_depth = depthRegister->get_depthv2(ros::Time(Time_cur), show_img, depth_cloud_temp, trackerData[0].m_camera, feature_points->points);
    
    sensor_msgs::ChannelFloat32 depth_of_points = get_depth.first;
    lastFrameDepth = get_depth.second; // save the last frame depth for next frame

    feature_points->channels.push_back(depth_of_points);

    // skip the first image; since no optical speed on frist image
    if (!init_pub)
    {
        init_pub = 1;
    }
    else
        pub_feature.publish(feature_points);

    *lastFeature = *feature_points; 
    ROS_DEBUG("lastFeature depth size: %ld", lastFeature->channels.back().values.size()); 
    ROS_DEBUG("lastFeature point depth: %f", lastFeature->channels.back().values[0]);
    // publish features in image
    if (pub_match.getNumSubscribers() != 0)
    {
        cv_bridge::CvImageConstPtr ptr = cv_bridge::cvtColor(cv_ptr, sensor_msgs::image_encodings::RGB8);
        // cv::Mat stereo_img(ROW * NUM_OF_CAM, COL, CV_8UC3);
        cv::Mat stereo_img = ptr->image;

        for (int i = 0; i < NUM_OF_CAM; i++)
        {
            cv::Mat tmp_img = stereo_img.rowRange(i * ROW, (i + 1) * ROW);
            // cv::cvtColor(ptr->image, tmp_img, CV_GRAY2RGB);

            for (unsigned int j = 0; j < cur_pts.size(); j++)
            {
                if (SHOW_TRACK)
                {
                    // TODO：添加track count特征点计数
                    double len = std::min(1.0, 1.0 * curFrame.track_cnt[j] / WINDOW_SIZE);
                    cv::circle(tmp_img, cur_pts[j].pt, 4, cv::Scalar(255 * (1 - len), 255 * len, 0), 4);
                }
                else
                {
                    // depth
                    if (j < depth_of_points.values.size())
                    {
                        if (depth_of_points.values[j] > 0)
                            cv::circle(tmp_img, cur_pts[j].pt, 4, cv::Scalar(0, 255, 0), 4);
                        else
                            cv::circle(tmp_img, cur_pts[j].pt, 4, cv::Scalar(0, 0, 255), 4);
                    }
                }
            }
        }

        pub_match.publish(ptr->toImageMsg());
    }
}

void process_display() {
    int drawFlowType = 1; // 0: draw flows on the current frame; 1: draw match line across two frames
    bool bDrawPatch = true, bDrawMistracks = true, bDrawGyroPredictPosition = true;
    curFrame.Display("Pixel-Aware Gyro-Aided KLT Feature Tracking", drawFlowType, bDrawPatch, bDrawMistracks, bDrawGyroPredictPosition);
}

// gyro aided feature tracker thread
void process_thread()
{
    while (ros::ok)
    {   
        if (!img_buf.empty() && !imu_buf.empty())
        {
            double old_imu_t = imu_buf.front()->header.stamp.toSec();
            double old_img_t = img_buf.front()->header.stamp.toSec();
            if (std::abs(old_imu_t - old_img_t) > 3)
            {
                {
                    unique_lock<mutex> lock(mMutexImage);
                    ROS_INFO("erasing image buff ...");
                    while (!img_buf.empty())
                    {
                        img_buf.pop();
                    }
                }
                {
                    unique_lock<mutex> lock(mMutexIMU);
                    ROS_INFO("erasing imu buff ...");
                    while (!imu_buf.empty())
                    {
                        imu_buf.pop();
                    }
                }
            }
        }

        // test0612
        // std::cout << "imu_buf.back()->header.stamp.toSec(): " << imu_buf.back()->header.stamp.toSec() << std::endl;
        // std::cout << "img_buf.front()->header.stamp.toSec(): " << img_buf.front()->header.stamp.toSec() << std::endl;

        if (!img_buf.empty() && !imu_buf.empty() && imu_buf.back()->header.stamp.toSec() > img_buf.front()->header.stamp.toSec())
        {
            {
                unique_lock<mutex> lock(mMutexImage);
                time_cur = img_buf.front()->header.stamp.toSec();
                auto img_msg = img_buf.front();
                img_buf.pop();

                if (img_msg->encoding == "8UC1")
                {
                    sensor_msgs::Image img;
                    img.header = img_msg->header;
                    img.height = img_msg->height;
                    img.width = img_msg->width;
                    img.is_bigendian = img_msg->is_bigendian;
                    img.step = img_msg->step;
                    img.data = img_msg->data;
                    img.encoding = "mono8";
                    cv_ptr = cv_bridge::toCvCopy(img, sensor_msgs::image_encodings::MONO8);
                }
                else
                {
                    cv_ptr = cv_bridge::toCvCopy(img_msg, sensor_msgs::image_encodings::MONO8);
                }
                show_img = cv_ptr->image;
                image_cur_disort = cv_ptr->image.clone();
                // do rectify
                cv::remap(image_cur_disort, image_cur, pCameraParams->M1, pCameraParams->M2, cv::INTER_LINEAR);
            }

            // Load imu measurements
            {
                // Skip the imu measurement before pretime.
                // This may happen when the IMU message is delay.
                while (!imu_buf.empty() && imu_buf.front()->header.stamp.toSec() < time_prev && std::abs(imu_buf.front()->header.stamp.toSec() - time_prev) > 3.0)
                {
                    unique_lock<mutex> lock(mMutexIMU);
                    ROS_INFO("pop up imu_buf, time_prev: %.4f, imu.t: %.4f", time_prev, std::to_string(imu_buf.front()->header.stamp.toSec()));
                    imu_buf.pop();
                }

                // Load imu measurements from previous frame
                while (!imu_buf.empty() && imu_buf.front()->header.stamp.toSec() < time_cur)
                {
                    unique_lock<mutex> lock(mMutexIMU);
                    sensor_msgs::ImuConstPtr imuConst = imu_buf.front();
                    double t = imuConst->header.stamp.toSec();
                    double dx = imuConst->linear_acceleration.x;
                    double dy = imuConst->linear_acceleration.y;
                    double dz = imuConst->linear_acceleration.z;
                    double rx = imuConst->angular_velocity.x;
                    double ry = imuConst->angular_velocity.y;
                    double rz = imuConst->angular_velocity.z;
                    vImuMeas.push_back(IMU::Point(dx, dy, dz, rx, ry, rz, t));
                    imu_buf.pop();
                }

                data_valid = true;
                if (vImuMeas.empty())
                    data_valid = false;
            }
        }
        if (data_valid) {
            curFrame = Frame(time_cur, image_cur, image_cur_disort, &lastFrame, pCameraParams, vImuMeas, keypoint_number, threshold_of_predict_new_keypoint);
            if (lastFrame.mGray.empty()) { // if lastFrame is empty, then detect keyPoints
                curFrame.DetectKeyPoints();
            } else {
                cv::Point3f bias_g(0, 0, 0);
                /// Pixel-Aware Gyro-Aided KLT Feature Tracking
                GyroAidedTracker gyroPredictMatcher(lastFrame, curFrame, imuCalib, bias_g, cv::Mat(), lastFeature,
                                                    tracker_mode,
                                                    GyroAidedTracker::PIXEL_AWARE_PREDICTION,
                                                    "", half_patch_size);
                int _n_predict = gyroPredictMatcher.TrackFeatures();
                curFrame.TrackCntUp();
                curFrameWithoutGeometryValid = Frame(curFrame);
                gyroPredictMatcher.SetBackToFrame(curFrameWithoutGeometryValid);
                curFrame.SetCurFrameWithoutGeometryValid(&curFrameWithoutGeometryValid);
                int _cnt_inlier = gyroPredictMatcher.GeometryValidation();
                gyroPredictMatcher.SetBackToFrame(curFrame);

                // 设置预测的特征点和掩码
                curFrame.SetPredictKeyPointsAndMask();

                curFrame.DetectKeyPoints();

                for (unsigned int i = 0;; i++) {
                    bool completed = false;
                    for (int j = 0; j < NUM_OF_CAM; j++)
                        if (j != 1 || !STEREO_TRACK)
                            completed |= curFrame.updateID(i);
                    if (!completed)
                        break;
                }
                // int drawFlowType = 1; // 0: draw flows on the current frame; 1: draw match line across two frames
                // bool bDrawPatch = true, bDrawMistracks = true, bDrawGyroPredictPosition = true;
                // curFrame.Display("Pixel-Aware Gyro-Aided KLT Feature Tracking", drawFlowType, bDrawPatch, bDrawMistracks, bDrawGyroPredictPosition);
                if (!lastFrameDepth.empty())
                {
                    int cnt_vaild = 0;
                    for (auto it : lastFrameDepth)
                    {
                        if (it != -1)
                        {
                            cnt_vaild++;
                        }
                    }
                    if (cnt_vaild < (keypoint_number - OpticalFlowThreshold))
                    {
                        curFrame.frameDepth = lastFrameDepth;
                        tracker_mode = GyroAidedTracker::GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED_CONSIDER_ILLUMINATION_DEFORMATION;
                    }
                    else
                    {
                        tracker_mode = GyroAidedTracker::OPENCV_OPTICAL_FLOW_PYR_LK;
                    }
                }
                if (PUB_THIS_FRAME) {
                    pub_count++;
                    pub_feats(time_cur, cv_ptr, show_img, gyroPredictMatcher);
                }
            }
            // update states
            {
                lastFrame = Frame(curFrame);
                time_prev = time_cur;
                vImuMeas.clear();
                data_valid = false;
            }
        }
    }
}
#endif

void img_callback(const sensor_msgs::ImageConstPtr &img_msg)
{
    double cur_img_time = img_msg->header.stamp.toSec();

    if(first_image_flag)
    {
        first_image_flag = false;
        first_image_time = cur_img_time;
        last_image_time = cur_img_time;
        return;
    }
    // detect unstable camera stream
    if (cur_img_time - last_image_time > 1.0 || cur_img_time < last_image_time)
    {
        ROS_WARN("image discontinue! reset the feature tracker!");
        first_image_flag = true; 
        last_image_time = 0;
        pub_count = 1;
        std_msgs::Bool restart_flag;
        restart_flag.data = true;
        pub_restart.publish(restart_flag);
        return;
    }
    last_image_time = cur_img_time;
    // frequency control
    if (round(1.0 * pub_count / (cur_img_time - first_image_time)) <= FREQ)
    {
        PUB_THIS_FRAME = true;
        // reset the frequency control
        if (abs(1.0 * pub_count / (cur_img_time - first_image_time) - FREQ) < 0.01 * FREQ)
        {
            first_image_time = cur_img_time;
            pub_count = 0;
        }
    }
    else
    {
        PUB_THIS_FRAME = false;
    }

    cv_bridge::CvImageConstPtr ptr;
    if (img_msg->encoding == "8UC1")
    {
        sensor_msgs::Image img;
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

    cv::Mat show_img = ptr->image;
    TicToc t_r;
    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        ROS_DEBUG("processing camera %d", i);
        if (i != 1 || !STEREO_TRACK)
            trackerData[i].readImage(ptr->image.rowRange(ROW * i, ROW * (i + 1)), cur_img_time);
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

    // ROS_INFO("5. after updater ID");
    //     for (auto id : trackerData->ids) {
    //         std::cout << id << " ";
    //     }
    //     std::cout << endl;

   if (PUB_THIS_FRAME)
   {
        pub_count++;
        sensor_msgs::PointCloudPtr feature_points(new sensor_msgs::PointCloud);
        sensor_msgs::ChannelFloat32 id_of_point;
        sensor_msgs::ChannelFloat32 u_of_point;
        sensor_msgs::ChannelFloat32 v_of_point;
        sensor_msgs::ChannelFloat32 velocity_x_of_point;
        sensor_msgs::ChannelFloat32 velocity_y_of_point;

        feature_points->header.stamp = img_msg->header.stamp;
        feature_points->header.frame_id = "vins_body";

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
                    geometry_msgs::Point32 p;
                    p.x = un_pts[j].x;
                    p.y = un_pts[j].y;
                    p.z = 1;
                    ROS_DEBUG("point x: %f, point y: %f", p.x, p.y);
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

        // get feature depth from lidar point cloud
        pcl::PointCloud<PointType>::Ptr depth_cloud_temp(new pcl::PointCloud<PointType>());
        mtx_lidar.lock();
        *depth_cloud_temp = *depthCloud;
        mtx_lidar.unlock();

        auto get_depth = depthRegister->get_depth(img_msg->header.stamp, show_img, depth_cloud_temp, trackerData[0].m_camera, feature_points->points);
        sensor_msgs::ChannelFloat32 depth_of_points = get_depth.first;
        feature_points->channels.push_back(depth_of_points);
        
        // skip the first image; since no optical speed on frist image
        if (!init_pub)
        {
            init_pub = 1;
        }
        else
            pub_feature.publish(feature_points);

        // publish features in image
        if (pub_match.getNumSubscribers() != 0)
        {
            ptr = cv_bridge::cvtColor(ptr, sensor_msgs::image_encodings::RGB8);
            //cv::Mat stereo_img(ROW * NUM_OF_CAM, COL, CV_8UC3);
            cv::Mat stereo_img = ptr->image;

            for (int i = 0; i < NUM_OF_CAM; i++)
            {
                cv::Mat tmp_img = stereo_img.rowRange(i * ROW, (i + 1) * ROW);
                cv::cvtColor(show_img, tmp_img, CV_GRAY2RGB);

                for (unsigned int j = 0; j < trackerData[i].cur_pts.size(); j++)
                {
                    if (SHOW_TRACK)
                    {
                        // track count
                        double len = std::min(1.0, 1.0 * trackerData[i].track_cnt[j] / WINDOW_SIZE);
                        cv::circle(tmp_img, trackerData[i].cur_pts[j], 4, cv::Scalar(255 * (1 - len), 255 * len, 0), 4);
                    } else {
                        // depth 
                        if(j < depth_of_points.values.size())
                        {
                            if (depth_of_points.values[j] > 0)
                                cv::circle(tmp_img, trackerData[i].cur_pts[j], 4, cv::Scalar(0, 255, 0), 4);
                            else
                                cv::circle(tmp_img, trackerData[i].cur_pts[j], 4, cv::Scalar(0, 0, 255), 4);
                        }
                    }
                }
            }

            pub_match.publish(ptr->toImageMsg());
        }
    }
}

void lidar_callback(const sensor_msgs::PointCloud2ConstPtr& laser_msg)
{
    static int lidar_count = -1;
    if (++lidar_count % (LIDAR_SKIP+1) != 0)
        return;

    // 0. listen to transform
    static tf::TransformListener listener;
#if IF_OFFICIAL
    static tf::StampedTransform transform;   //; T_vinsworld_camera_FLU
#else
    static tf::StampedTransform transform_world_cFLU;   //; T_vinsworld_camera_FLU
    static tf::StampedTransform transform_cFLU_imu;    //; T_cameraFLU_imu
#endif

    try{  
        //? mod: 监听T_vinsworld_cameraFLU 和 T_cameraFLU_imu
        listener.waitForTransform("vins_world", "vins_cameraFLU", laser_msg->header.stamp, ros::Duration(0.01));
        listener.lookupTransform("vins_world", "vins_cameraFLU", laser_msg->header.stamp, transform_world_cFLU);
        listener.waitForTransform("vins_cameraFLU", "vins_body_imuhz", laser_msg->header.stamp, ros::Duration(0.01));
        listener.lookupTransform("vins_cameraFLU", "vins_body_imuhz", laser_msg->header.stamp, transform_cFLU_imu);

    } 
    catch (tf::TransformException& ex){
        // ROS_ERROR("lidar no tf");
        return;
    }


    double xCur, yCur, zCur, rollCur, pitchCur, yawCur;
#if IF_OFFICIAL
    xCur = transform.getOrigin().x();
    yCur = transform.getOrigin().y();
    zCur = transform.getOrigin().z();
    tf::Matrix3x3 m(transform.getRotation());
#else
    xCur = transform_world_cFLU.getOrigin().x();
    yCur = transform_world_cFLU.getOrigin().y();
    zCur = transform_world_cFLU.getOrigin().z();
    tf::Matrix3x3 m(transform_world_cFLU.getRotation());
#endif
    m.getRPY(rollCur, pitchCur, yawCur);
    //; T_vinswolrd_cameraFLU
    Eigen::Affine3f transNow = pcl::getTransformation(xCur, yCur, zCur, rollCur, pitchCur, yawCur);

    // 1. convert laser cloud message to pcl
    pcl::PointCloud<PointType>::Ptr laser_cloud_in(new pcl::PointCloud<PointType>());
    pcl::fromROSMsg(*laser_msg, *laser_cloud_in);

    // 2. downsample new cloud (save memory)
    pcl::PointCloud<PointType>::Ptr laser_cloud_in_ds(new pcl::PointCloud<PointType>());
    static pcl::VoxelGrid<PointType> downSizeFilter;
    downSizeFilter.setLeafSize(0.2, 0.2, 0.2);
    downSizeFilter.setInputCloud(laser_cloud_in);
    downSizeFilter.filter(*laser_cloud_in_ds);
    *laser_cloud_in = *laser_cloud_in_ds;

    // 3. 把lidar坐标系下的点云转到相机的FLU坐标系下表示，因为下一步需要使用相机FLU坐标系下的点云进行初步过滤
#if IF_OFFICIAL
    pcl::PointCloud<PointType>::Ptr laser_cloud_offset(new pcl::PointCloud<PointType>());
    Eigen::Affine3f transOffset = pcl::getTransformation(L_C_TX, L_C_TY, L_C_TZ, L_C_RX, L_C_RY, L_C_RZ);
    pcl::transformPointCloud(*laser_cloud_in, *laser_cloud_offset, transOffset);
    *laser_cloud_in = *laser_cloud_offset;
#else
    pcl::PointCloud<PointType>::Ptr laser_cloud_offset(new pcl::PointCloud<PointType>());
    //; T_cFLU_lidar
    tf::Transform transform_cFLU_lidar = transform_cFLU_imu * Transform_imu_lidar;
    double roll, pitch, yaw, x, y, z;
    x = transform_cFLU_lidar.getOrigin().getX();
    y = transform_cFLU_lidar.getOrigin().getY();
    z = transform_cFLU_lidar.getOrigin().getZ();
    tf::Matrix3x3(transform_cFLU_lidar.getRotation()).getRPY(roll, pitch, yaw);
    Eigen::Affine3f transOffset = pcl::getTransformation(x, y, z, roll, pitch, yaw);
    //; lidar本体坐标系下的点云，转到相机FLU坐标系下表示
    pcl::transformPointCloud(*laser_cloud_in, *laser_cloud_offset, transOffset);
    *laser_cloud_in = *laser_cloud_offset;
#endif

    // 4. filter lidar points (only keep points in camera view)
    //; 根据已经转到相机FLU坐标系下的点云，先排除不在相机FoV内的点云
    pcl::PointCloud<PointType>::Ptr laser_cloud_in_filter(new pcl::PointCloud<PointType>());
    for (int i = 0; i < (int)laser_cloud_in->size(); ++i)
    {
        PointType p = laser_cloud_in->points[i];
        if (p.x >= 0 && abs(p.y / p.x) <= 10 && abs(p.z / p.x) <= 10)
            laser_cloud_in_filter->push_back(p);
    }
    *laser_cloud_in = *laser_cloud_in_filter;

    // 5. transform new cloud into global odom frame
    pcl::PointCloud<PointType>::Ptr laser_cloud_global(new pcl::PointCloud<PointType>());
    //; cameraFLU坐标系下的点云，转到vinsworld系下表示
    pcl::transformPointCloud(*laser_cloud_in, *laser_cloud_global, transNow);

    // 6. save new cloud
    double timeScanCur = laser_msg->header.stamp.toSec();
    cloudQueue.push_back(*laser_cloud_global);
    timeQueue.push_back(timeScanCur);

    // 7. pop old cloud
    while (!timeQueue.empty())
    {
        if (timeScanCur - timeQueue.front() > 5.0)
        {
            cloudQueue.pop_front();
            timeQueue.pop_front();
        } else {
            break;
        }
    }

    std::lock_guard<std::mutex> lock(mtx_lidar);
    // 8. fuse global cloud
    depthCloud->clear();
    for (int i = 0; i < (int)cloudQueue.size(); ++i)
        *depthCloud += cloudQueue[i];

    // 9. downsample global cloud
    pcl::PointCloud<PointType>::Ptr depthCloudDS(new pcl::PointCloud<PointType>());
    downSizeFilter.setLeafSize(0.2, 0.2, 0.2);
    downSizeFilter.setInputCloud(depthCloud);
    downSizeFilter.filter(*depthCloudDS);
    *depthCloud = *depthCloudDS;
}

int main(int argc, char **argv)
{
    // initialize ROS node
    ros::init(argc, argv, "vins");
    ros::NodeHandle n;
    ROS_INFO("\033[1;32m----> Visual Feature Tracker Started.\033[0m");
    ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::Info);
    readParameters(n);

    // read camera params
    for (int i = 0; i < NUM_OF_CAM; i++)
        trackerData[i].readIntrinsicParameter(CAM_NAMES[i]);

    // load fisheye mask to remove features on the boundry
    if(FISHEYE)
    {
        for (int i = 0; i < NUM_OF_CAM; i++)
        {
            trackerData[i].fisheye_mask = cv::imread(FISHEYE_MASK, 0);
            if(!trackerData[i].fisheye_mask.data)
            {
                ROS_ERROR("load fisheye mask fail");
                ROS_BREAK();
            }
            else
                ROS_INFO("load mask success");
        }
    }

    // initialize depthRegister (after readParameters())
    depthRegister = new DepthRegister(n);
    
    // subscriber to image and lidar
#if IF_GYRO
    ros::Subscriber sub_imu   = n.subscribe(IMU_TOPIC,         5,    imuBuff_callback);
    ros::Subscriber sub_img   = n.subscribe(IMAGE_TOPIC,       5,    imgBuff_callback);
    ros::Subscriber sub_lidar = n.subscribe(POINT_CLOUD_TOPIC, 5,    lidar_callback);
#else
    ros::Subscriber sub_img   = n.subscribe(IMAGE_TOPIC,       5,    img_callback);
    ros::Subscriber sub_lidar = n.subscribe(POINT_CLOUD_TOPIC, 5,    lidar_callback);
#endif 

    if (!USE_LIDAR)
        sub_lidar.shutdown();

    // messages to vins estimator
    pub_feature = n.advertise<sensor_msgs::PointCloud>(PROJECT_NAME + "/vins/feature/feature",     5);
    pub_match   = n.advertise<sensor_msgs::Image>     (PROJECT_NAME + "/vins/feature/feature_img", 5);
    pub_restart = n.advertise<std_msgs::Bool>         (PROJECT_NAME + "/vins/feature/restart",     5);

#if IF_GYRO
    // three ROS spinners for parallel processing (image and lidar)
    ros::MultiThreadedSpinner spinner(3);
    ROS_INFO("Starting gyro aided feature tracker thread...");
    std::thread measurement_process{process_thread};
    // std::thread display_process{process_display};
#else
    // two ROS spinners for parallel processing (image and lidar)
    ROS_INFO("Starting feature tracker thread...");
    ros::MultiThreadedSpinner spinner(2);
#endif

    spinner.spin();

    return 0;
}