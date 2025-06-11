#include "parameters.h"

std::string IMAGE_TOPIC;
std::string IMU_TOPIC;
std::string POINT_CLOUD_TOPIC;
std::string PROJECT_NAME;

std::vector<std::string> CAM_NAMES;
std::string FISHEYE_MASK;
int MAX_CNT;
int MIN_DIST;
int WINDOW_SIZE;
int FREQ;
double F_THRESHOLD;
double H_THRESHOLD;
int SHOW_TRACK;
int STEREO_TRACK;
int EQUALIZE;
int ROW;
int COL;
int FOCAL_LENGTH;
int FISHEYE;
bool PUB_THIS_FRAME;
#if IF_GYRO
double timeDelay;
CameraParams* pCameraParams;
IMU::Calib imuCalib;
double OpticalFlowThreshold;
#endif

#if IF_OFFICIAL
double L_C_TX;
double L_C_TY;
double L_C_TZ;
double L_C_RX;
double L_C_RY;
double L_C_RZ;
#else
//? mod: lidar -> imu外参
// [R_imu_lidar, t_imu_lidar;
//         0,          1    ]
tf::Transform Transform_imu_lidar;
#endif

int USE_LIDAR;
int LIDAR_SKIP;


void readParameters(ros::NodeHandle &n)
{
    std::string config_file;
    n.getParam("vins_config_file_klt", config_file);
    cv::FileStorage fsSettings(config_file, cv::FileStorage::READ);
    if(!fsSettings.isOpened())
    {
        std::cerr << "ERROR: Wrong path to settings" << std::endl;
    }

    // project name
    fsSettings["project_name"] >> PROJECT_NAME;
    std::string pkg_path = ros::package::getPath(PROJECT_NAME);

    // sensor topics
    fsSettings["image_topic"]       >> IMAGE_TOPIC;
    fsSettings["imu_topic"]         >> IMU_TOPIC;
    fsSettings["point_cloud_topic"] >> POINT_CLOUD_TOPIC;

    // lidar configurations
    fsSettings["use_lidar"] >> USE_LIDAR;
    fsSettings["lidar_skip"] >> LIDAR_SKIP;

    // feature and image settings
    MAX_CNT = fsSettings["max_cnt"];
    MIN_DIST = fsSettings["min_dist"];
    ROW = fsSettings["image_height"];
    COL = fsSettings["image_width"];
    FREQ = fsSettings["freq"];
    F_THRESHOLD = fsSettings["F_threshold"];
    SHOW_TRACK = fsSettings["show_track"];
    EQUALIZE = fsSettings["equalize"];
#if IF_GYRO
    H_THRESHOLD = fsSettings["H_threshold"];
    OpticalFlowThreshold = fsSettings["OpticalFlowThreshold"];
    fsSettings["max_cnt"] >> keypoint_number;
    threshold_of_predict_new_keypoint = fsSettings["ThresholdOfPredictNewKeyPoint"];
    half_patch_size = fsSettings["HalfPatchSize"];
    fsSettings["td"] >> timeDelay;
    // camera parameters
    string type = fsSettings["model_type"];
    cv::FileNode node_proj, node_dist;
    node_dist = fsSettings["distortion_parameters"];
    node_proj = fsSettings["projection_parameters"];
    float fx = node_proj["fx"]; float fy = node_proj["fy"];
    float cx = node_proj["cx"]; float cy = node_proj["cy"];   
    float k1 = node_dist["k1"]; float k2 = node_dist["k2"];
    float p1 = node_dist["p1"]; float p2 = node_dist["p2"];
    float k3 = 0;
    // TODO: yaml文件中没有camera.k3参数
    // cv::FileNode node;
    // node = fsSettings["Camera.k3"];
    // if(!node.empty() && node.isReal()) k3 = float(node);
    int width = fsSettings["image_width"]; 
    int height = fsSettings["image_height"];
    int fps = fsSettings["image_fps"];
    // int width = fsSettings["Camera.width"]; int height = fsSettings["Camera.height"];
    // int fps = fsSettings["Camera.fps"];
    pCameraParams = new CameraParams(type, fx, fy, cx, cy, k1, k2, p1, p2, k3, width, height, fps);

    cv::Mat cv_R, cv_T;
    fsSettings["extrinsicRotation"] >> cv_R;
    fsSettings["extrinsicTranslation"] >> cv_T;

    // IMU calibration (Tbc, Tcb, noise)
    double ng = fsSettings["gyr_n"]; double na = fsSettings["acc_n"];
    double ngw = fsSettings["gyr_w"]; double naw = fsSettings["acc_w"];
    int imuFPS = fsSettings["imu_FPS"];

    cv::Mat Tbc = cv::Mat::eye(4, 4, CV_32F);
    
    // 填充旋转部分
    cv_R.copyTo(Tbc(cv::Rect(0, 0, 3, 3)));  // 将 cv_R 填充到 Tbc 的左上角 3x3 部分

    // 填充平移部分
    Tbc.at<float>(0, 3) = cv_T.at<float>(0, 0);
    Tbc.at<float>(1, 3) = cv_T.at<float>(1, 0);
    Tbc.at<float>(2, 3) = cv_T.at<float>(2, 0);

    imuCalib = IMU::Calib(Tbc, ng, na, ngw, naw, imuFPS);
#endif
#if IF_OFFICIAL
    L_C_TX = fsSettings["lidar_to_cam_tx"];
    L_C_TY = fsSettings["lidar_to_cam_ty"];
    L_C_TZ = fsSettings["lidar_to_cam_tz"];
    L_C_RX = fsSettings["lidar_to_cam_rx"];
    L_C_RY = fsSettings["lidar_to_cam_ry"];
    L_C_RZ = fsSettings["lidar_to_cam_rz"];
#endif

    // fisheye mask
    FISHEYE = fsSettings["fisheye"];
    if (FISHEYE == 1)
    {
        std::string mask_name;
        fsSettings["fisheye_mask"] >> mask_name;
        FISHEYE_MASK = pkg_path + mask_name;
    }

    // camera config
    CAM_NAMES.push_back(config_file);

    WINDOW_SIZE = 20;
    STEREO_TRACK = false;
    FOCAL_LENGTH = 460;
    PUB_THIS_FRAME = false;

    if (FREQ == 0)
        FREQ = 100;

    fsSettings.release();

    //? add: 读取params_lidar.yaml中的参数
#if IF_OFFICIAL

#else
    std::vector<double> t_imu_lidar_V;
    std::vector<double> R_imu_lidar_V;
    n.param<std::vector<double>>("/lvi_sam/extrinsicTranslation", t_imu_lidar_V, std::vector<double>());
    n.param<std::vector<double>>("/lvi_sam/extrinsicRotation", R_imu_lidar_V, std::vector<double>());
    Eigen::Vector3d t_imu_lidar = Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>(t_imu_lidar_V.data(), 3, 1);
    Eigen::Matrix3d R_tmp = Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>(R_imu_lidar_V.data(), 3, 3);
    ROS_ASSERT(abs(R_tmp.determinant()) > 0.9);   // 防止配置文件中写错，这里加一个断言判断一下
    Eigen::Quaterniond Q_imu_lidar = Eigen::Quaterniond(R_tmp).normalized();
    Eigen::Matrix3d R_imu_lidar = Q_imu_lidar.toRotationMatrix();
    
    Transform_imu_lidar = tf::Transform(tf::Quaternion(Q_imu_lidar.x(), Q_imu_lidar.y(), Q_imu_lidar.z(), Q_imu_lidar.w()), 
        tf::Vector3(t_imu_lidar(0), t_imu_lidar(1), t_imu_lidar(2)));

    ROS_WARN_STREAM("=vins-feature_tracker read R_imu_lidar : =====================");
    std::cout << R_imu_lidar << std::endl;
    ROS_WARN_STREAM("=vins-feature_tracker read t_lidar_imu : =====================");
    std::cout << t_imu_lidar(0)  << ", " << t_imu_lidar(1) << ", " << t_imu_lidar(2) << std::endl;
#endif
    
    usleep(100);
}

float pointDistance(PointType p)
{
    return sqrt(p.x*p.x + p.y*p.y + p.z*p.z);
}

float pointDistance(PointType p1, PointType p2)
{
    return sqrt((p1.x-p2.x)*(p1.x-p2.x) + (p1.y-p2.y)*(p1.y-p2.y) + (p1.z-p2.z)*(p1.z-p2.z));
}

void publishCloud(ros::Publisher *thisPub, pcl::PointCloud<PointType>::Ptr thisCloud, ros::Time thisStamp, std::string thisFrame)
{
    if (thisPub->getNumSubscribers() == 0)
        return;
    sensor_msgs::PointCloud2 tempCloud;
    pcl::toROSMsg(*thisCloud, tempCloud);
    tempCloud.header.stamp = thisStamp;
    tempCloud.header.frame_id = thisFrame;
    thisPub->publish(tempCloud); 
}
#if IF_GYRO
namespace IMU
{
    void Bias::CopyFrom(Bias &b)
    {
        bax = b.bax;
        bay = b.bay;
        baz = b.baz;
        bwx = b.bwx;
        bwy = b.bwy;
        bwz = b.bwz;
    }

    std::ostream& operator<< (std::ostream &out, const Bias &b)
    {
        if(b.bwx>0)
            out << " ";
        out << b.bwx << ",";
        if(b.bwy>0)
            out << " ";
        out << b.bwy << ",";
        if(b.bwz>0)
            out << " ";
        out << b.bwz << ",";
        if(b.bax>0)
            out << " ";
        out << b.bax << ",";
        if(b.bay>0)
            out << " ";
        out << b.bay << ",";
        if(b.baz>0)
            out << " ";
        out << b.baz;

        return out;
    }

    void Calib::Set(const cv::Mat &Tbc_, const float &ng, const float &na, const float &ngw, const float &naw, const int &fps_)
    {
        Tbc = Tbc_.clone();
        Tcb = cv::Mat::eye(4,4,CV_32F);
        Tcb.rowRange(0,3).colRange(0,3) = Tbc.rowRange(0,3).colRange(0,3).t();
        Tcb.rowRange(0,3).col(3) = -Tbc.rowRange(0,3).colRange(0,3).t()*Tbc.rowRange(0,3).col(3);

        Cov = cv::Mat::eye(6,6,CV_32F);
        const float ng2 = ng*ng;
        const float na2 = na*na;
        Cov.at<float>(0,0) = ng2;
        Cov.at<float>(1,1) = ng2;
        Cov.at<float>(2,2) = ng2;
        Cov.at<float>(3,3) = na2;
        Cov.at<float>(4,4) = na2;
        Cov.at<float>(5,5) = na2;

        CovWalk = cv::Mat::eye(6,6,CV_32F);
        const float ngw2 = ngw*ngw;
        const float naw2 = naw*naw;
        CovWalk.at<float>(0,0) = ngw2;
        CovWalk.at<float>(1,1) = ngw2;
        CovWalk.at<float>(2,2) = ngw2;
        CovWalk.at<float>(3,3) = naw2;
        CovWalk.at<float>(4,4) = naw2;
        CovWalk.at<float>(5,5) = naw2;

        fps = fps_;
        dt = 1.0 / fps;
    }

    Calib::Calib(const Calib &calib)
    {
        Tbc = calib.Tbc.clone();
        Tcb = calib.Tcb.clone();
        Cov = calib.Cov.clone();
        CovWalk = calib.CovWalk.clone();
        fps = calib.fps;
        dt = calib.dt;
    }

} //namespace IMU
#endif