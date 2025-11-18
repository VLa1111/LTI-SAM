#include "feature_tracker.h"
#include <opencv2/features2d.hpp>

int FeatureTracker::n_id = 0;
bool FIRST_FRAME = true;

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

void reduceVector(vector<float> &v, vector<uchar> status)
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
    // 跟踪多的稳定性好，排在前面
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
            // 将已有特征点的区域灰度值置0，以该点为中心，MIN_DIST为半径的实心圆：该区域不需要再检测新的特征点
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

void FeatureTracker::readImage(const cv::Mat &_img, double _cur_time)
{
    cv::Mat img;
    TicToc t_r;
    cur_time = _cur_time;

    if (EQUALIZE) // CLAHE开关
    {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
        TicToc t_c;
        clahe->apply(_img, img);
        ROS_DEBUG("CLAHE costs: %fms", t_c.toc());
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

    if (cur_pts.size() > 0) // 若上一时刻有特征点，则开始光流跟踪
    {
        TicToc t_o;
        vector<uchar> status;
        vector<float> err;
        cv::calcOpticalFlowPyrLK(cur_img, forw_img, cur_pts, forw_pts, status, err, cv::Size(21, 21), 3); // 在当前帧进行光流跟踪
        // 输入： 前一帧图像、当前帧图像、前一帧特征点、当前帧特征点、跟踪状态、误差

        for (int i = 0; i < int(forw_pts.size()); i++)
            if (status[i] && !inBorder(forw_pts[i]))
                status[i] = 0;
        
        // 根据跟踪状态向量status，删除跟踪失败的特征点
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(forw_pts, status);
        reduceVector(ids, status);
        reduceVector(cur_un_pts, status);
        reduceVector(track_cnt, status);
        ROS_DEBUG("temporal optical flow costs: %fms", t_o.toc());
    }

    for (auto &n : track_cnt)
        n++;

    if (PUB_THIS_FRAME)
    {
        // 根据2D特征匹配关系计算基本矩阵（对极几何），并利用ransac去除外点
        rejectWithF();
        ROS_DEBUG("set mask begins");
        TicToc t_m;
        // 将已有特征点的区域灰度值置0，该区域不需要再检测新的特征点：提供给特征检测函数用
        setMask();
        ROS_DEBUG("set mask costs %fms", t_m.toc());

        ROS_DEBUG("detect feature begins");
        TicToc t_t;
        // 如果跟踪到的点少于设定值，则在最新帧提取新的特征点，保证跟踪质量
        int n_max_cnt = MAX_CNT - static_cast<int>(forw_pts.size());
        if (n_max_cnt > 0)
        {
            if(mask.empty())
                cout << "mask is empty " << endl;
            if (mask.type() != CV_8UC1)
                cout << "mask type wrong " << endl;
            if (mask.size() != forw_img.size())
                cout << "wrong size " << endl;
            // 根据指定数量，指定的掩膜区域提取新特征点，已有特征点的区域不需要再提取了，保证特征点的分布均匀
            cv::goodFeaturesToTrack(forw_img, n_pts, MAX_CNT - forw_pts.size(), 0.01, MIN_DIST, mask);
        }
        else
            n_pts.clear();
        ROS_DEBUG("detect feature costs: %fms", t_t.toc());

        ROS_DEBUG("add feature begins");
        TicToc t_a;
        // 将新提取的特征点添加到当前帧特征点列表中
        addPoints();
        ROS_DEBUG("selectFeature costs: %fms", t_a.toc());
    }
    prev_img = cur_img;
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts;
    cur_img = forw_img;
    cur_pts = forw_pts;
    // 根据相机模型去除视觉特征畸变，并计算特征运动速度（不矫正整个图像，只矫正提取了特征的）
    undistortedPoints();
    prev_time = cur_time;
}

void FeatureTracker::readImage_thermal(const cv::Mat &_img, double _cur_time)
{
    cv::Mat img;
    cv::Mat mag, ang, enhanced;
    TicToc t_r;
    cur_time = _cur_time;
    
    if (EQUALIZE) // CLAHE开关
    {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
        TicToc t_c;
        clahe->apply(_img, img);
        ROS_DEBUG("CLAHE costs: %fms", t_c.toc());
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

    // 先计算mag ang enhanced
    float mag_thresh;
    std::tie(mag, ang, enhanced, mag_thresh) = _compute_gradient(forw_img);
    
    int grid_size = 20;
    int grad_thresh = 30;
    // 提取特征点及其方向，并初始化生命周期
    if (cur_pts.size() == 0){
        std::cout << "yaw_rate:" << yaw_rate << std::endl;
        std::cout << "pitch_rate:" << pitch_rate << std::endl;
        std::vector<cv::Point2f> initial_pts; // 临时变量，用于存储初始的特征点
        std::vector<float> initial_orient;
        uniformFeatureDetection(mag, ang, cur_pts, grid_size, grad_thresh, yaw_rate, pitch_rate, initial_pts, initial_orient);
        // 将新提取的特征点添加到 cur_pts 和 cur_orient 中
        cur_pts.insert(cur_pts.end(), initial_pts.begin(), initial_pts.end());
        cur_orient.insert(cur_orient.end(), initial_orient.begin(), initial_orient.end());
        cur_lifetime = std::vector<int>(cur_pts.size(), 1);
        ids.push_back(-1);
        std::cout << "Initialized NUM of features:" << cur_pts.size() << std::endl;
    }

    if (cur_pts.size() == 0) std::cout << "cur_pts NO features!!!" << std::endl;

    // KLT
    vector<uchar> status;
    vector<float> err;                                                                    // Sober中没有用err
    cv::Size winSize(31, 31);                                                             // 窗口大小
    int maxLevel = 3;                                                                     // 金字塔的最大层数
    cv::TermCriteria criteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 20, 0.03); // 迭代终止条件
    cv::calcOpticalFlowPyrLK(cur_img, enhanced, cur_pts, forw_pts, status, err, winSize, maxLevel, criteria);

    // 特征点剔除1
    for (int i = 0; i < int(forw_pts.size()); i++)
        if (status[i] && !inBorder(forw_pts[i]))
            status[i] = 0;

    reduceVector(prev_pts, status);
    reduceVector(cur_pts, status);
    reduceVector(forw_pts, status);
    reduceVector(ids, status);
    reduceVector(cur_un_pts, status);
    reduceVector(track_cnt, status);
    reduceVector(cur_lifetime, status);
    reduceVector(cur_orient, status);

    // 特征点剔除2 - 方向一致性筛选
    std::vector<cv::Point2f> forw_pts; // 通过了第一次剔除的有效点
    forw_pts = forw_pts;

    std::vector<float> cur_orient;
    std::vector<int> cur_lifetime;
    // 获取有效特征点的当前方向
    for (size_t i = 0; i < forw_pts.size(); i++)
    {
        int x = std::min(std::max(cvRound(forw_pts[i].x), 0), ang.cols - 1);
        int y = std::min(std::max(cvRound(forw_pts[i].y), 0), ang.rows - 1);
        forw_orient.push_back(ang.at<float>(y, x));
    }

    // 获取上一帧对应特征点的方向和生命周期
    for (size_t i = 0; i < forw_pts.size(); i++)
    {
        cur_orient.push_back(cur_orient[i]);
        cur_lifetime.push_back(cur_lifetime[i]);
    }

    // 方向差异筛选 (参数应与Python版本一致)
    const float orient_thresh = 20.0f; // 方向差异阈值
    const int min_lifetime = 3;        // 最小生命周期阈值

    std::vector<uchar> orient_mask(forw_pts.size());
    for (size_t i = 0; i < forw_pts.size(); i++)
    {
        float diff = std::abs(forw_orient[i] - cur_orient[i]);
        diff = std::min(diff, 360.0f - diff); // 处理角度环绕
        orient_mask[i] = (diff < orient_thresh) || (cur_lifetime[i] < min_lifetime);
    }

    reduceVector(prev_pts, orient_mask);
    reduceVector(cur_pts, orient_mask);
    reduceVector(forw_pts, orient_mask);
    reduceVector(ids, orient_mask);
    reduceVector(cur_un_pts, orient_mask);
    reduceVector(track_cnt, orient_mask);
    reduceVector(cur_lifetime, orient_mask);
    reduceVector(cur_orient, orient_mask);
    reduceVector(forw_orient, orient_mask);
    for (size_t i = 0; i < cur_lifetime.size(); i++){
            cur_lifetime[i]++;
    }
    forw_lifetime = cur_lifetime;



    if (PUB_THIS_FRAME)
    {
        // 根据2D特征匹配关系计算基本矩阵（对极几何），并利用ransac去除外点
        rejectWithF();
        ROS_DEBUG("set mask begins");
        TicToc t_m;
        // 将已有特征点的区域灰度值置0，该区域不需要再检测新的特征点：提供给特征检测函数用
        setMask();
        ROS_DEBUG("set mask costs %fms", t_m.toc());

        ROS_DEBUG("detect feature begins");
        TicToc t_t;
        // 如果跟踪到的点少于设定值，则在最新帧提取新的特征点，保证跟踪质量
        int n_max_cnt = MAX_CNT - static_cast<int>(forw_pts.size());
        if (n_max_cnt > 0)
        {
            if(mask.empty())
                cout << "mask is empty " << endl;
            if (mask.type() != CV_8UC1)
                cout << "mask type wrong " << endl;
            if (mask.size() != forw_img.size())
                cout << "wrong size " << endl;
            // 根据指定数量，指定的掩膜区域提取新特征点，已有特征点的区域不需要再提取了，保证特征点的分布均匀
            uniformFeatureDetection(mag, ang, forw_pts, grid_size, grad_thresh, 
                              yaw_rate, pitch_rate, new_pts, new_orient);
            
            // 随机选择部分新增特征点
            if (new_pts.size() > n_max_cnt){
                std::random_shuffle(new_pts.begin(), new_pts.end());
                new_pts.resize(n_max_cnt);
                new_orient.resize(n_max_cnt);
            }
        }
        else
            new_pts.clear();
        ROS_DEBUG("detect feature costs: %fms", t_t.toc());

        ROS_DEBUG("add feature begins");
        TicToc t_a;
        // 将新提取的特征点添加到当前帧特征点列表中
        for (size_t i = 0; i < new_pts.size(); i++)
        {
            forw_pts.push_back(new_pts[i]);
            ids.push_back(-1);
            track_cnt.push_back(1);
            forw_orient.push_back(new_orient[i]);
            forw_lifetime.insert(forw_lifetime.end(), new_pts.size(), 1);
        }
        ROS_DEBUG("selectFeature costs: %fms", t_a.toc());
    }
    prev_img = cur_img;
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts;
    cur_img = forw_img;
    cur_pts = forw_pts;
    cur_lifetime = forw_lifetime;
    // 根据相机模型去除视觉特征畸变，并计算特征运动速度（不矫正整个图像，只矫正提取了特征的）
    undistortedPoints();
    prev_time = cur_time;
}

void FeatureTracker::rejectWithF()
{
    if (forw_pts.size() >= 8)
    {
        ROS_DEBUG("FM ransac begins");
        TicToc t_f;
        vector<cv::Point2f> un_cur_pts(cur_pts.size()), un_forw_pts(forw_pts.size());
        for (unsigned int i = 0; i < cur_pts.size(); i++)
        {
            Eigen::Vector3d tmp_p;
            // 得到上一帧特征点的归一化平面坐标（虚拟相机）
            m_camera->liftProjective(Eigen::Vector2d(cur_pts[i].x, cur_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + COL / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + ROW / 2.0;
            un_cur_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());
            // 得到当前帧特征点的归一化平面坐标
            m_camera->liftProjective(Eigen::Vector2d(forw_pts[i].x, forw_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + COL / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + ROW / 2.0;
            un_forw_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());
        }

        vector<uchar> status;
        // cv::findFundamentalMat(un_cur_pts, un_forw_pts, cv::FM_RANSAC, F_THRESHOLD, 0.99, status);
        cv::findFundamentalMat(un_cur_pts, un_forw_pts, cv::FM_RANSAC, 1.0, 0.999, status);
        int size_a = cur_pts.size();
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(forw_pts, status);
        reduceVector(cur_un_pts, status);
        reduceVector(ids, status);
        reduceVector(track_cnt, status);
        ROS_DEBUG("FM ransac: %d -> %lu: %f", size_a, forw_pts.size(), 1.0 * forw_pts.size() / size_a);
        ROS_DEBUG("FM ransac costs: %fms", t_f.toc());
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
    ROS_INFO("reading paramerter of camera %s", calib_file.c_str());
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
        // std::cout << "cur_pts size: " << cur_pts.size() << ", ids size: " << ids.size() << std::endl;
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
                // 找到同一个特征点
                if (it != prev_un_pts_map.end())
                {
                    double v_x = (cur_un_pts[i].x - it->second.x) / dt;
                    double v_y = (cur_un_pts[i].y - it->second.y) / dt;
                    pts_velocity.push_back(cv::Point2f(v_x, v_y));
                }
                else
                    pts_velocity.push_back(cv::Point2f(0, 0)); // 新添加的点
            }
            else
            {
                pts_velocity.push_back(cv::Point2f(0, 0)); // 第一帧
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

cv::Mat FeatureTracker::_enhance_thermal_image(const cv::Mat &image){
    cv::Mat enhanced;
    cv::Mat denoised;

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
    // cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(20, cv::Size(8, 8));
    clahe->apply(image, enhanced);
    // cv::fastNlMeansDenoising(enhanced, denoised, 10, 7, 21);
    // return denoised;
    return enhanced;
}

std::tuple<cv::Mat, cv::Mat, cv::Mat, float> FeatureTracker::_compute_gradient(const cv::Mat &image) {
    cv::Mat blurred, grad_x, grad_y, mag, ang;

    cv::Mat enhanced = _enhance_thermal_image(image);
    cv::GaussianBlur(enhanced, blurred, cv::Size(5, 5), 1.5);
    blurred.convertTo(blurred, CV_32F);
    cv::Sobel(blurred, grad_x, CV_32F, 1, 0, 3);
    cv::Sobel(blurred, grad_y, CV_32F, 0, 1, 3);

    double grad_x_min, grad_x_max, grad_y_min, grad_y_max;
    cv::minMaxLoc(grad_x, &grad_x_min, &grad_x_max);
    cv::minMaxLoc(grad_y, &grad_y_min, &grad_y_max);
    std::cout << "grad_x range: " << grad_x_min << " - " << grad_x_max << std::endl;
    std::cout << "grad_y range: " << grad_y_min << " - " << grad_y_max << std::endl;

    // cv::Sobel(enhanced, grad_x, CV_32F, 1, 0, 3);
    // cv::Sobel(enhanced, grad_y, CV_32F, 0, 1, 3);
    cv::cartToPolar(grad_x, grad_y, mag, ang, true);

    // // 可视化 mag (梯度幅值)
    cv::Mat mag_show;
    cv::normalize(mag, mag_show, 0, 255, cv::NORM_MINMAX);
    mag_show.convertTo(mag_show, CV_8U);
    cv::applyColorMap(mag_show, mag_show, cv::COLORMAP_JET);
    cv::imshow("Gradient Magnitude", mag_show);

    // // 可视化 ang (梯度方向)
    // // cv::Mat ang_show;
    // // ang.convertTo(ang_show, CV_8U, 255.0/360.0);
    // // cv::applyColorMap(ang_show, ang_show, cv::COLORMAP_HSV);
    // // cv::imshow("Gradient Angle", ang_show);

    // // 可视化 mag 梯度分布
    // cv::Mat mag_norm;
    // cv::normalize(mag, mag_norm, 0, 255, cv::NORM_MINMAX);
    // mag_norm.convertTo(mag_norm, CV_8U);

    // int histSize = 64;
    // float range[] = {0, 256};
    // const float *histRange = {range};
    // cv::Mat hist;
    // cv::calcHist(&mag_norm, 1, 0, cv::Mat(), hist, 1, &histSize, &histRange);

    // int hist_w = 512;
    // int hist_h = 300;
    // int margin = 50;
    // int bin_w = cvRound((double)(hist_w - 2 * margin) / histSize);
    // cv::Mat hist_img(hist_h, hist_w, CV_8UC3, cv::Scalar(255,255,255));

    // double max_val;
    // cv::minMaxLoc(hist, 0, &max_val);

    // // 绘制 Y 轴
    // cv::line(hist_img, cv::Point(margin, margin), cv::Point(margin, hist_h - margin), cv::Scalar(0, 0, 0), 1);
    // // 绘制 X 轴
    // cv::line(hist_img, cv::Point(margin, hist_h - margin), cv::Point(hist_w - margin, hist_h - margin), cv::Scalar(0, 0, 0), 1);

    // for (int i = 0; i < histSize; i++) {
    //     float binVal = hist.at<float>(i);
    //     int height = cvRound((binVal / max_val) * (hist_h - 2 * margin));
    //     int x1 = margin + i * bin_w;
    //     int y1 = hist_h - margin;
    //     int y2 = y1 - height;
    //     cv::rectangle(hist_img, cv::Point(x1, y1), cv::Point(x1 + bin_w - 1, y2), cv::Scalar(100, 100, 255), cv::FILLED);
    // }

    // // 添加 X 轴刻度（梯度值）
    // int step = histSize / 4; // 每隔多少 bin 标一个刻度
    // for (int i = 0; i <= histSize; i += step)
    // {
    //     int x = margin + i * bin_w;
    //     int grad_val = i * 256 / histSize;
    //     cv::line(hist_img, cv::Point(x, hist_h - margin), cv::Point(x, hist_h - margin + 5), cv::Scalar(0, 0, 0), 1);
    //     cv::putText(hist_img, std::to_string(grad_val), cv::Point(x - 10, hist_h - margin + 20), cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 0, 0), 1);
    // }

    // // 添加 Y 轴刻度（频率）
    // for (int i = 0; i <= 5; i++)
    // {
    //     int y = hist_h - margin - i * (hist_h - 2 * margin) / 5;
    //     int freq = static_cast<int>(max_val * i / 5);
    //     cv::line(hist_img, cv::Point(margin - 5, y), cv::Point(margin, y), cv::Scalar(0, 0, 0), 1);
    //     cv::putText(hist_img, std::to_string(freq), cv::Point(5, y + 5), cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 0, 0), 1);
    // }

    // cv::putText(hist_img, "Gradient Magnitude Distribution", cv::Point(margin, 25), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,0,0), 2);

    // cv::imshow("Gradient Histogram With Axis", hist_img);

    // // 添加滑动条以控制刷新率
    cv::waitKey(1);

    // 计算 mag 的高强度部分
    cv::Mat flat = mag.reshape(1, 1);  // 展成一行
    std::vector<float> vec;
    flat.copyTo(vec);
    std::sort(vec.begin(), vec.end()); // 排序后，低梯度值在前，高梯度值在后
    int idx = static_cast<int>(vec.size() * 0.95); // 取前百分之几的梯度
    float mag_thresh = vec[idx];
    std::cout << "mag_thresh: " << mag_thresh << std::endl;
    std::cout << "mag max: " << *std::max_element(vec.begin(), vec.end()) << std::endl;

    return std::make_tuple(mag, ang, enhanced, mag_thresh);
}

void FeatureTracker::uniformFeatureDetection(
    const cv::Mat &mag, const cv::Mat &ang, 
    const std::vector<cv::Point2f> &existing_pts, 
    int grid_size, int grad_thresh, 
    float yaw_rate, float pitch_rate, 
    std::vector<cv::Point2f> &keypoints, 
    std::vector<float> &orientations)
{
    keypoints.clear();
    orientations.clear();

    int h = mag.rows;
    int w = mag.cols;

    // 标记已有特征点所在的网格
    std::map<std::pair<int, int>, bool> existing_grid;
    for (const auto &pt : existing_pts)
    {
        int gx = static_cast<int>(pt.x) / grid_size;
        int gy = static_cast<int>(pt.y) / grid_size;
        existing_grid[{gx, gy}] = true;
    }

    // 遍历每个网格
    for (int y = 0; y < h; y += grid_size)
    {
        for (int x = 0; x < w; x += grid_size)
        {
            int gx = x / grid_size;
            int gy = y / grid_size;

            // 跳过已有特征点所在的网格
            if (existing_grid[{gx, gy}])
                continue;

            // 优先区域提取（基于 IMU 数据）
            bool priority_region = false;
            if (std::abs(yaw_rate) > std::abs(pitch_rate))
            {
                if (yaw_rate > 0)
                    priority_region = x < w * 2 / 3;
                else if (yaw_rate < 0)
                    priority_region = x > w / 3;
            }
            else if (std::abs(pitch_rate) > 0.05)
            {
                if (pitch_rate > 0)
                    priority_region = y > h / 3;
                else if (pitch_rate < 0)
                    priority_region = y < h * 2 / 3;
            }

            if (!priority_region && (rand() % 100) > 30) // 非优先区域有一定概率跳过
                continue;

            // 明确网格区域
            int y_end = std::min(y + grid_size, h);
            int x_end = std::min(x + grid_size, w);
            cv::Rect grid_rect(x, y, x_end - x, y_end - y);
            cv::Mat block_mag = mag(grid_rect);
            cv::Mat block_ang = ang(grid_rect);
            // 在网格区域内寻找最大梯度
            double max_val; // 最大梯度值
            cv::Point max_loc; // 对应的位置（在grid中的相对坐标）
            cv::minMaxLoc(block_mag, nullptr, &max_val, nullptr, &max_loc); // 使用 OpenCV 的 minMaxLoc 查找 梯度最大值及其位置

            if (max_val > grad_thresh)
            {
                // 将相对坐标转为全局坐标
                int kp_x = x + max_loc.x; 
                int kp_y = y + max_loc.y;

                // 检查局部梯度一致性
                int local_y_start = std::max(0, kp_y - 1);
                int local_y_end = std::min(h, kp_y + 2);
                int local_x_start = std::max(0, kp_x - 1);
                int local_x_end = std::min(w, kp_x + 2);
                cv::Mat local_mag = mag(cv::Rect(local_x_start, local_y_start, local_x_end - local_x_start, local_y_end - local_y_start));

                cv::Scalar mean, stddev;
                cv::meanStdDev(local_mag, mean, stddev);
                if (stddev[0] < 5) // 局部梯度变化太小，可能是噪声
                    continue;

                keypoints.emplace_back(kp_x, kp_y);
                // std::cout << "here!!!keypoints: " << kp_x << " " << kp_y << std::endl;
                orientations.push_back(block_ang.at<float>(max_loc.y, max_loc.x));
            }
        }
    }
}


void FeatureTracker::readImage_thermal_v2(const cv::Mat &_img, double _cur_time)
{
    cv::Mat img;
    cv::Mat mag, ang, enhanced;
    int grid_size = 3;
    int grad_thresh = 10;
    cv::Size winSize(10, 10); // 窗口大小
    int maxLevel = 3;
    const float orient_thresh = 20.0f; // 方向差异阈值
    const int min_lifetime = 6;        // 最小生命周期阈值
    TicToc t_r;
    cur_time = _cur_time;

    if (EQUALIZE) // CLAHE开关
    {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
        TicToc t_c;
        clahe->apply(_img, img);
        ROS_DEBUG("CLAHE costs: %fms", t_c.toc());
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

    // 先计算mag ang enhanced
    float mag_thresh;
    std::tie(mag, ang, enhanced, mag_thresh) = _compute_gradient(forw_img);

    if (cur_pts.size() > 0){
        TicToc t_o;
        vector<uchar> status;
        vector<float> err;                                                                    // Sober中没有用err                                                 // 金字塔的最大层数
        cv::TermCriteria criteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 20, 0.03); // 迭代终止条件
        cv::calcOpticalFlowPyrLK(cur_img, enhanced, cur_pts, forw_pts, status, err, winSize, maxLevel, criteria);

        // 特征点剔除1 - 剔除图像边界外的点
        for (int i = 0; i < int(forw_pts.size()); i++)
            if (status[i] && !inBorder(forw_pts[i]))
                status[i] = 0;

        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(forw_pts, status);
        reduceVector(ids, status);
        reduceVector(cur_un_pts, status);
        reduceVector(track_cnt, status);
        reduceVector(cur_lifetime, status);
        reduceVector(cur_orient, status);

        // 特征点剔除2 - 方向一致性筛选
        // 获取有效特征点的当前方向
        for (size_t i = 0; i < forw_pts.size(); i++)
        {
            int x = std::min(std::max(cvRound(forw_pts[i].x), 0), ang.cols - 1);
            int y = std::min(std::max(cvRound(forw_pts[i].y), 0), ang.rows - 1);
            forw_orient.push_back(ang.at<float>(y, x));
        }

        // 方向差异筛选 (参数应与Python版本一致)
        std::vector<uchar> orient_mask(forw_pts.size());
        for (size_t i = 0; i < forw_pts.size(); i++)
        {
            float diff = std::abs(forw_orient[i] - cur_orient[i]);
            diff = std::min(diff, 360.0f - diff); // 处理角度环绕
            orient_mask[i] = (diff < orient_thresh) || (cur_lifetime[i] < min_lifetime);
        }

        reduceVector(prev_pts, orient_mask);
        reduceVector(cur_pts, orient_mask);
        reduceVector(forw_pts, orient_mask);
        reduceVector(ids, orient_mask);
        reduceVector(cur_un_pts, orient_mask);
        reduceVector(track_cnt, orient_mask);
        reduceVector(cur_lifetime, orient_mask);
        reduceVector(cur_orient, orient_mask);
        reduceVector(forw_orient, orient_mask);
        for (size_t i = 0; i < cur_lifetime.size(); i++)
        {
            cur_lifetime[i]++;
        }
        forw_lifetime = cur_lifetime;

        ROS_DEBUG("temporal optical flow costs: %fms", t_o.toc());
    }

    for (auto &n : track_cnt)
        n++;

    if (PUB_THIS_FRAME){
        // 根据2D特征匹配关系计算基本矩阵（对极几何），并利用ransac去除外点
        rejectWithF();
        ROS_DEBUG("set mask begins");
        TicToc t_m;
        // 将已有特征点的区域灰度值置0，该区域不需要再检测新的特征点：提供给特征检测函数用
        setMask();
        ROS_DEBUG("set mask costs %fms", t_m.toc());

        ROS_DEBUG("detect feature begins");
        TicToc t_t;
        // 如果跟踪到的点少于设定值，则在最新帧提取新的特征点，保证跟踪质量
        int n_max_cnt = MAX_CNT - static_cast<int>(forw_pts.size());
        if (n_max_cnt > 0)
        {
            if (mask.empty())
                cout << "mask is empty " << endl;
            if (mask.type() != CV_8UC1)
                cout << "mask type wrong " << endl;
            if (mask.size() != forw_img.size())
                cout << "wrong size " << endl;
            // 根据指定数量，指定的掩膜区域提取新特征点，已有特征点的区域不需要再提取了，保证特征点的分布均匀
            uniformFeatureDetection(mag, ang, forw_pts, grid_size, grad_thresh,
                                    yaw_rate, pitch_rate, new_pts, new_orient);

            // 随机选择部分新增特征点
            if (new_pts.size() > n_max_cnt)
            {
                std::random_shuffle(new_pts.begin(), new_pts.end());
                new_pts.resize(n_max_cnt);
                new_orient.resize(n_max_cnt);
            }
        }
        else
            new_pts.clear();
        ROS_DEBUG("detect feature costs: %fms", t_t.toc());

        ROS_DEBUG("add feature begins");
        TicToc t_a;
        // 将新提取的特征点添加到当前帧特征点列表中
        thermal_addPoints();
        ROS_DEBUG("selectFeature costs: %fms", t_a.toc());
    }
    prev_img = cur_img;
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts;
    cur_img = forw_img;
    cur_pts = forw_pts;
    cur_lifetime = forw_lifetime;
    cur_orient = forw_orient;
    // 根据相机模型去除视觉特征畸变，并计算特征运动速度（不矫正整个图像，只矫正提取了特征的）
    undistortedPoints();
    prev_time = cur_time;
}

// void FeatureTracker::thermal_addPoints(){
//     size_t n = new_pts.size();
//     if (n != new_orient.size()){
//         ROS_ERROR("thermal_addPoints: new_pts.size() != new_orient.size()");
//         return;
//     }

//     for (size_t i = 0; i < n; ++i){
//         forw_pts.push_back(new_pts[i]);
//         ids.push_back(-1);
//         track_cnt.push_back(1);
//         forw_orient.push_back(new_orient[i]);
//         forw_lifetime.push_back(1);
//     }
// }

void FeatureTracker::thermal_addPoints(){
    size_t n = n_pts.size();
    for (size_t i = 0; i < n; ++i){
        forw_pts.push_back(n_pts[i]);
        ids.push_back(-1);
        track_cnt.push_back(1);
    }
}


void FeatureTracker::readImage_thermal_v3(const cv::Mat &_img, double _cur_time)
{
    cv::Mat img;
    TicToc t_r;
    cur_time = _cur_time;

    cv::Mat mag, ang, enhanced;
    float mag_thresh;
    cv::Size winSize(21, 21); // 光流的窗口大小
    int maxLevel = 3;
    const float orient_thresh = 20.0f; // 方向差异阈值
    cv::Mat prev_mag, cur_mag;
    
    if (EQUALIZE) // CLAHE开关
    {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
        TicToc t_c;
        clahe->apply(_img, img);
        ROS_DEBUG("CLAHE costs: %fms", t_c.toc());
    }
    else
        img = _img;
    // 原代码
    if (forw_img.empty())
    {
        prev_img = cur_img = forw_img = img;
    }
    else
    {
        forw_img = img;
    }

    forw_pts.clear();
    // forw_orient.clear(); 

    // 先计算mag ang enhanced
    std::tie(mag, ang, enhanced, mag_thresh) = _compute_gradient(forw_img);

    if (cur_pts.size() > 0){
        TicToc t_o;
        vector<uchar> status;
        vector<float> err;                                                                    // Sober中没有用err                                                 // 金字塔的最大层数
        cv::TermCriteria criteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 20, 0.03); // 迭代终止条件
        // cv::calcOpticalFlowPyrLK(cur_img, enhanced, cur_pts, forw_pts, status, err, winSize, maxLevel, criteria);
        cv::calcOpticalFlowPyrLK(cur_img, enhanced, cur_pts, forw_pts, status, err, winSize, maxLevel);
        // cv::calcOpticalFlowPyrLK(cur_mag, mag, cur_pts, forw_pts, status, err, winSize, maxLevel);

        // 特征点剔除1 - 剔除图像边界外的点
        for (int i = 0; i < int(forw_pts.size()); i++)
            if (status[i] && !inBorder(forw_pts[i]))
                status[i] = 0;

        // // 特征点删除2 - 梯度方向一致性
        // if (!cur_orient.empty()){
        //     for (size_t i = 0; i < forw_pts.size(); i++){
        //         if (status[i]){
        //             int x = std::min(std::max(cvRound(forw_pts[i].x), 0), ang.cols - 1);
        //             int y = std::min(std::max(cvRound(forw_pts[i].y), 0), ang.rows - 1);
        //             float _forw_orient = ang.at<float>(y, x);

        //             float diff = std::abs(_forw_orient - cur_orient[i]);
        //             diff = std::min(diff, 360.0f - diff);

        //             if (diff >= orient_thresh)
        //             {
        //                 status[i] = 0; // 方向差异过大，标记为无效
        //             }
        //         }
        //     }
        // }

        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(forw_pts, status);
        reduceVector(ids, status);
        reduceVector(cur_un_pts, status);
        reduceVector(track_cnt, status);
        reduceVector(cur_orient, status);

        // for (size_t i = 0; i < forw_pts.size(); i++)
        // {
        //     int x = std::min(std::max(cvRound(forw_pts[i].x), 0), ang.cols - 1);
        //     int y = std::min(std::max(cvRound(forw_pts[i].y), 0), ang.rows - 1);
        //     forw_orient.push_back(ang.at<float>(y, x));
        // }

        ROS_DEBUG("temporal optical flow costs: %fms", t_o.toc());
    }


    for (auto &n : track_cnt)
        n++;

    if (PUB_THIS_FRAME){
        // 根据2D特征匹配关系计算基本矩阵（对极几何），并利用ransac去除外点
        rejectWithF();
        ROS_DEBUG("set mask begins");
        TicToc t_m;
        // 将已有特征点的区域灰度值置0，该区域不需要再检测新的特征点：提供给特征检测函数用
        setMask();
        ROS_DEBUG("set mask costs %fms", t_m.toc());

        ROS_DEBUG("detect feature begins");
        TicToc t_t;
        // 如果跟踪到的点少于设定值，则在最新帧提取新的特征点，保证跟踪质量
        int n_max_cnt = MAX_CNT - static_cast<int>(forw_pts.size());
        if (n_max_cnt > 0)
        {
            if (mask.empty())
                cout << "mask is empty " << endl;
            if (mask.type() != CV_8UC1)
                cout << "mask type wrong " << endl;
            if (mask.size() != forw_img.size())
                cout << "wrong size " << endl;
            // cv::imshow("Feature Mask", mask);
            // cv::waitKey(1);
            extractGlobalStrongGradients(mag, mag_thresh, n_max_cnt, MIN_DIST, mask, n_pts);
        }
        else
            n_pts.clear();
        ROS_DEBUG("detect feature costs: %fms", t_t.toc());

        ROS_DEBUG("add feature begins");
        TicToc t_a;
        // 将新提取的特征点添加到当前帧特征点列表中
        thermal_addPoints();
        for (size_t i = 0; i < n_pts.size(); ++i){
            // 为新特征点添加方向信息
            int x = min(max(cvRound(n_pts[i].x), 0), ang.cols - 1);
            int y = min(max(cvRound(n_pts[i].y), 0), ang.rows - 1);
            forw_orient.push_back(ang.at<float>(y, x));
        }

        ROS_DEBUG("selectFeature costs: %fms", t_a.toc());
    }
    // 原代码
    prev_img = cur_img;
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts;
    cur_img = forw_img;
    cur_pts = forw_pts;
    cur_orient = forw_orient;
    // 根据相机模型去除视觉特征畸变，并计算特征运动速度（不矫正整个图像，只矫正提取了特征的）
    undistortedPoints();
    prev_time = cur_time;
}

// mag图上提取和跟踪
// void FeatureTracker::readImage_thermal_v3(const cv::Mat &_img, double _cur_time)
// {
//     cv::Mat img;
//     TicToc t_r;
//     cur_time = _cur_time;

//     cv::Mat mag, ang, enhanced;
//     float mag_thresh;
//     cv::Size winSize(21, 21); // 光流的窗口大小
//     int maxLevel = 3;
//     const float orient_thresh = 20.0f; // 方向差异阈值
//     cv::Mat prev_mag, cur_mag;
    
//     if (EQUALIZE) // CLAHE开关
//     {
//         cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
//         TicToc t_c;
//         clahe->apply(_img, img);
//         ROS_DEBUG("CLAHE costs: %fms", t_c.toc());
//     }
//     else
//         img = _img;
//     // 原代码
//     // if (forw_img.empty())
//     // {
//     //     prev_img = cur_img = forw_img = img;
//     // }
//     // else
//     // {
//     //     forw_img = img;
//     // }
//     if (mag.empty())
//     {
//         std::tie(mag, ang, enhanced, mag_thresh) = _compute_gradient(img);
//         // 确保梯度幅值图是单通道
//         // if (mag.channels() > 1) {
//         //     cv::cvtColor(mag, mag, cv::COLOR_BGR2GRAY);
//         // }
//         prev_mag = cur_mag = mag;
//         prev_img = cur_img = img;
//     }
//     else
//     {
//         std::tie(mag, ang, enhanced, mag_thresh) = _compute_gradient(img);
//         // if (mag.channels() > 1){
//         //     cv::cvtColor(mag, mag, cv::COLOR_BGR2GRAY);
//         // }
//     }

//     forw_pts.clear();
//     // forw_orient.clear(); 

//     // 先计算mag ang enhanced
//     // std::tie(mag, ang, enhanced, mag_thresh) = _compute_gradient(forw_img);
//     std::cout << "cur_pts.size() = " << cur_pts.size() << std::endl;
//     if (cur_pts.size() > 0){
//         TicToc t_o;
//         vector<uchar> status;
//         vector<float> err;                                                                    // Sober中没有用err                                                 // 金字塔的最大层数
//         cv::TermCriteria criteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 20, 0.03); // 迭代终止条件
//         // cv::calcOpticalFlowPyrLK(cur_img, enhanced, cur_pts, forw_pts, status, err, winSize, maxLevel, criteria);
//         // cv::calcOpticalFlowPyrLK(cur_img, enhanced, cur_pts, forw_pts, status, err, winSize, maxLevel);
//         cv::calcOpticalFlowPyrLK(cur_mag, mag, cur_pts, forw_pts, status, err, winSize, maxLevel);

//         // 特征点剔除1 - 剔除图像边界外的点
//         for (int i = 0; i < int(forw_pts.size()); i++)
//             if (status[i] && !inBorder(forw_pts[i]))
//                 status[i] = 0;

//         // // 特征点删除2 - 梯度方向一致性
//         // if (!cur_orient.empty()){
//         //     for (size_t i = 0; i < forw_pts.size(); i++){
//         //         if (status[i]){
//         //             int x = std::min(std::max(cvRound(forw_pts[i].x), 0), ang.cols - 1);
//         //             int y = std::min(std::max(cvRound(forw_pts[i].y), 0), ang.rows - 1);
//         //             float _forw_orient = ang.at<float>(y, x);

//         //             float diff = std::abs(_forw_orient - cur_orient[i]);
//         //             diff = std::min(diff, 360.0f - diff);

//         //             if (diff >= orient_thresh)
//         //             {
//         //                 status[i] = 0; // 方向差异过大，标记为无效
//         //             }
//         //         }
//         //     }
//         // }

//         reduceVector(prev_pts, status);
//         reduceVector(cur_pts, status);
//         reduceVector(forw_pts, status);
//         reduceVector(ids, status);
//         reduceVector(cur_un_pts, status);
//         reduceVector(track_cnt, status);
//         reduceVector(cur_orient, status);

//         // for (size_t i = 0; i < forw_pts.size(); i++)
//         // {
//         //     int x = std::min(std::max(cvRound(forw_pts[i].x), 0), ang.cols - 1);
//         //     int y = std::min(std::max(cvRound(forw_pts[i].y), 0), ang.rows - 1);
//         //     forw_orient.push_back(ang.at<float>(y, x));
//         // }

//         ROS_DEBUG("temporal optical flow costs: %fms", t_o.toc());
//     }


//     for (auto &n : track_cnt)
//         n++;

//     if (PUB_THIS_FRAME){
//         // 根据2D特征匹配关系计算基本矩阵（对极几何），并利用ransac去除外点
//         rejectWithF();
//         ROS_DEBUG("set mask begins");
//         TicToc t_m;
//         // 将已有特征点的区域灰度值置0，该区域不需要再检测新的特征点：提供给特征检测函数用
//         setMask();
//         ROS_DEBUG("set mask costs %fms", t_m.toc());

//         ROS_DEBUG("detect feature begins");
//         TicToc t_t;
//         // 如果跟踪到的点少于设定值，则在最新帧提取新的特征点，保证跟踪质量
//         int n_max_cnt = MAX_CNT - static_cast<int>(forw_pts.size());
//         if (n_max_cnt > 0)
//         {
//             if (mask.empty())
//                 cout << "mask is empty " << endl;
//             if (mask.type() != CV_8UC1)
//                 cout << "mask type wrong " << endl;
//             if (mask.size() != forw_img.size())
//                 cout << "wrong size " << endl;
//             // cv::imshow("Feature Mask", mask);
//             // cv::waitKey(1);
//             extractGlobalStrongGradients(mag, mag_thresh, n_max_cnt, MIN_DIST, mask, n_pts);
//         }
//         else
//             n_pts.clear();
//         ROS_DEBUG("detect feature costs: %fms", t_t.toc());

//         ROS_DEBUG("add feature begins");
//         TicToc t_a;
//         // 将新提取的特征点添加到当前帧特征点列表中
//         thermal_addPoints();
//         for (size_t i = 0; i < n_pts.size(); ++i){
//             // 为新特征点添加方向信息
//             int x = min(max(cvRound(n_pts[i].x), 0), ang.cols - 1);
//             int y = min(max(cvRound(n_pts[i].y), 0), ang.rows - 1);
//             forw_orient.push_back(ang.at<float>(y, x));
//         }

//         ROS_DEBUG("selectFeature costs: %fms", t_a.toc());
//     }
//     // 原代码
//     // prev_img = cur_img;
//     // prev_pts = cur_pts;
//     // prev_un_pts = cur_un_pts;
//     // cur_img = forw_img;
//     // cur_pts = forw_pts;
//     // cur_orient = forw_orient;
//     prev_mag = cur_mag;
//     prev_pts = cur_pts;
//     prev_un_pts = cur_un_pts;
//     cur_mag = mag;
//     cur_pts = forw_pts;
//     cur_orient = forw_orient;
//     // 根据相机模型去除视觉特征畸变，并计算特征运动速度（不矫正整个图像，只矫正提取了特征的）
//     undistortedPoints();
//     prev_time = cur_time;
// }


void FeatureTracker::extractGlobalStrongGradients(
    const cv::Mat &mag,
    float mag_thresh,
    int max_features,
    float min_dist,
    const cv::Mat &mask,
    std::vector<cv::Point2f> &out_pts)
{
    out_pts.clear();
    std::vector<cv::Point2f> candidates;

    // Step 1: 找出 mask 区域内、梯度超过阈值的点
    for (int y = 0; y < mag.rows; y++) {
        for (int x = 0; x < mag.cols; x++) {
            if (mask.at<uchar>(y, x) > 0 && mag.at<float>(y, x) >= mag_thresh) {
                candidates.emplace_back(x, y);
            }
        }
    }

    std::cout << "Candidates after gradient + mask filter: " << candidates.size() << std::endl;


    // Step 2: 按 mag 值排序（从强到弱）
    std::sort(candidates.begin(), candidates.end(), [&](const cv::Point2f &a, const cv::Point2f &b) {
        return mag.at<float>(a.y, a.x) > mag.at<float>(b.y, b.x);
    });

    // Step 3: 距离筛选
    for (const auto &pt : candidates) {
        bool keep = true;
        for (const auto &selected : out_pts) {
            if (cv::norm(pt - selected) < min_dist) {
                keep = false;
                break;
            }
        }
        if (keep) {
            out_pts.push_back(pt);
            if (static_cast<int>(out_pts.size()) >= max_features) break;
        }
    }
}


void FeatureTracker::readImage_thermal_v4(const cv::Mat &_img, double _cur_time)
{
    cv::Mat img;
    TicToc t_r;
    cur_time = _cur_time;

    if (EQUALIZE) // CLAHE开关
    {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
        TicToc t_c;
        clahe->apply(_img, img);
        ROS_DEBUG("CLAHE costs: %fms", t_c.toc());
    }
    else
        img = _img;
    // // 用DoG转为边缘图像
    // cv::Mat blur1, blur2;
    // cv::GaussianBlur(img, blur1, cv::Size(9, 9), 2.0);
    // cv::GaussianBlur(img, blur2, cv::Size(0, 0), 4.0);
    // cv::Mat dog = blur1 - blur2;
    // cv::normalize(dog, dog, 0, 255, cv::NORM_MINMAX);
    // img = dog;
    // cv::imshow("DoG img", img);
    // cv::waitKey(1);

    if (forw_img.empty())
    {
        prev_img = cur_img = forw_img = img;
    }
    else
    {
        forw_img = img;
    }

    forw_pts.clear();

    if (cur_pts.size() > 0) // 若上一时刻有特征点，则开始光流跟踪
    {
        TicToc t_o;
        vector<uchar> status;
        vector<float> err;
        cv::calcOpticalFlowPyrLK(cur_img, forw_img, cur_pts, forw_pts, status, err, cv::Size(21, 21), 3); // 在当前帧进行光流跟踪
        // 输入： 前一帧图像、当前帧图像、前一帧特征点、当前帧特征点、跟踪状态、误差

        for (int i = 0; i < int(forw_pts.size()); i++)
            if (status[i] && !inBorder(forw_pts[i]))
                status[i] = 0;
        
        // 根据跟踪状态向量status，删除跟踪失败的特征点
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(forw_pts, status);
        reduceVector(ids, status);
        reduceVector(cur_un_pts, status);
        reduceVector(track_cnt, status);
        ROS_DEBUG("temporal optical flow costs: %fms", t_o.toc());
    }

    for (auto &n : track_cnt)
        n++;

    if (PUB_THIS_FRAME)
    {
        // 根据2D特征匹配关系计算基本矩阵（对极几何），并利用ransac去除外点
        rejectWithF();
        ROS_DEBUG("set mask begins");
        TicToc t_m;
        // 将已有特征点的区域灰度值置0，该区域不需要再检测新的特征点：提供给特征检测函数用
        setMask();
        ROS_DEBUG("set mask costs %fms", t_m.toc());

        ROS_DEBUG("detect feature begins");
        TicToc t_t;
        // 如果跟踪到的点少于设定值，则在最新帧提取新的特征点，保证跟踪质量
        int n_max_cnt = MAX_CNT - static_cast<int>(forw_pts.size());
        if (n_max_cnt > 0)
        {
            if(mask.empty())
                cout << "mask is empty " << endl;
            if (mask.type() != CV_8UC1)
                cout << "mask type wrong " << endl;
            if (mask.size() != forw_img.size())
                cout << "wrong size " << endl;
            // 根据指定数量，指定的掩膜区域提取新特征点，已有特征点的区域不需要再提取了，保证特征点的分布均匀
            cv::goodFeaturesToTrack(forw_img, n_pts, MAX_CNT - forw_pts.size(), 0.01, MIN_DIST, mask);
        }
        else
            n_pts.clear();
        ROS_DEBUG("detect feature costs: %fms", t_t.toc());

        ROS_DEBUG("add feature begins");
        TicToc t_a;
        // 将新提取的特征点添加到当前帧特征点列表中
        addPoints();
        ROS_DEBUG("selectFeature costs: %fms", t_a.toc());
    }
    prev_img = cur_img;
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts;
    cur_img = forw_img;
    cur_pts = forw_pts;
    // 根据相机模型去除视觉特征畸变，并计算特征运动速度（不矫正整个图像，只矫正提取了特征的）
    undistortedPoints();
    prev_time = cur_time;
}


void FeatureTracker::readImage_thermal_v5(const cv::Mat &_img, double _cur_time)
{
    cv::Mat img;
    TicToc t_r;
    cur_time = _cur_time;

    if (EQUALIZE) // CLAHE开关
    {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
        TicToc t_c;
        clahe->apply(_img, img);
        ROS_DEBUG("CLAHE costs: %fms", t_c.toc());
    }
    else
        img = _img;

    // forw表示当前，cur表示上一帧
    if (forw_img.empty())
    {
        prev_img = cur_img = forw_img = img;
    }
    else
    {
        forw_img = img;
    }

    forw_pts.clear();

    if (cur_pts.size() > 0) // 若上一时刻有特征点，则开始光流跟踪
    {
        TicToc t_o;
        vector<uchar> status;
        vector<float> err;
        // IROS 2019参数设置
        cv::calcOpticalFlowPyrLK(cur_img, forw_img, cur_pts, forw_pts, status, err, cv::Size(21, 21), 5, cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01), 0, 0.003); 
        // 输入： 前一帧图像、当前帧图像、前一帧特征点、当前帧特征点、跟踪状态、误差

        for (int i = 0; i < int(forw_pts.size()); i++)
            if (status[i] && !inBorder(forw_pts[i]))
                status[i] = 0;
        
        // 根据跟踪状态向量status，删除跟踪失败的特征点
        reduceVector(prev_pts, status); // 没用到
        reduceVector(cur_pts, status);
        reduceVector(forw_pts, status);
        reduceVector(ids, status);
        reduceVector(cur_un_pts, status); // 去畸变后的坐标
        reduceVector(track_cnt, status); // 跟踪次数
        ROS_DEBUG("temporal optical flow costs: %fms", t_o.toc());

        // 匹配可视化
        cv::Mat vis_img;
        cv::cvtColor(forw_img, vis_img, cv::COLOR_GRAY2BGR); // 转为彩色图方便画线

        for (size_t i = 0; i < cur_pts.size(); i++)
        {
            cv::Point2f p1 = cur_pts[i];                           // 上一帧点
            cv::Point2f p2 = forw_pts[i];                          // 当前帧点
            cv::line(vis_img, p1, p2, cv::Scalar(0, 255, 0), 1);   // 绿色线段表示运动轨迹
            cv::circle(vis_img, p2, 2, cv::Scalar(0, 0, 255), -1); // 红色圆点表示当前点
        }

        cv::imshow("Feature Tracking", vis_img);
        cv::waitKey(1); // 控制可视化速度
    }

    // if (cur_pts.size() > 0) // 若上一时刻有特征点，则开始光流跟踪
    // {
    //     TicToc t_o;
    //     vector<uchar> status_forward, status_backward;
    //     vector<float> err_forward, err_backward;

    //     // 前向光流跟踪：从当前帧跟踪到下一帧
    //     cv::calcOpticalFlowPyrLK(cur_img, forw_img, cur_pts, forw_pts, status_forward, err_forward,
    //                              cv::Size(7, 7), 3,
    //                              cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
    //                              0, 0.003);

    //     // 反向光流跟踪：从下一帧跟踪回当前帧
    //     vector<cv::Point2f> back_pts;
    //     cv::calcOpticalFlowPyrLK(forw_img, cur_img, forw_pts, back_pts, status_backward, err_backward,
    //                              cv::Size(7, 7), 3,
    //                              cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
    //                              0, 0.003);

    //     // 计算往返误差并剔除不可靠的点
    //     vector<uchar> status_final(forw_pts.size(), 1);
    //     for (int i = 0; i < int(forw_pts.size()); i++)
    //     {
    //         if (status_forward[i] && status_backward[i])
    //         {
    //             // 计算往返误差
    //             float dist = cv::norm(cur_pts[i] - back_pts[i]);
    //             if (dist > 1.0) // 设置往返误差阈值（可以根据需求调整）
    //                 status_final[i] = 0;
    //         }
    //         else
    //         {
    //             status_final[i] = 0;
    //         }

    //         // 检查是否在图像边界内
    //         if (status_final[i] && !inBorder(forw_pts[i]))
    //             status_final[i] = 0;
    //     }

    //     // 根据最终状态向量 status_final，删除不可靠的特征点
    //     reduceVector(prev_pts, status_final);
    //     reduceVector(cur_pts, status_final);
    //     reduceVector(forw_pts, status_final);
    //     reduceVector(ids, status_final);
    //     reduceVector(cur_un_pts, status_final);
    //     reduceVector(track_cnt, status_final);

    //     ROS_DEBUG("temporal optical flow costs: %fms", t_o.toc());
    // }

    // 更新跟踪计数
    for (auto &n : track_cnt)
        n++;

    if (PUB_THIS_FRAME)
    {
        // 根据2D特征匹配关系计算基本矩阵（对极几何），并利用ransac去除外点
        rejectWithF();
        ROS_DEBUG("set mask begins");
        TicToc t_m;
        // 特征点均匀化
        // 将已有特征点的区域灰度值置0，该区域不需要再检测新的特征点：提供给特征检测函数用
        setMask();
        ROS_DEBUG("set mask costs %fms", t_m.toc());

        ROS_DEBUG("detect feature begins");
        TicToc t_t;
        // 如果跟踪到的点少于设定值，则在最新帧提取新的特征点，保证跟踪质量
        int n_max_cnt = MAX_CNT - static_cast<int>(forw_pts.size());
        if (n_max_cnt > 0)
        {
            if(mask.empty())
                cout << "mask is empty " << endl;
            if (mask.type() != CV_8UC1)
                cout << "mask type wrong " << endl;
            if (mask.size() != forw_img.size())
                cout << "wrong size " << endl;
            // 根据指定数量，指定的掩膜区域提取新特征点，已有特征点的区域不需要再提取了，保证特征点的分布均匀
            // qualityLevel 越高，则特征点的质量越好
            cv::goodFeaturesToTrack(forw_img, n_pts, MAX_CNT - forw_pts.size(), 0.01, MIN_DIST, mask);
        }
        else
            n_pts.clear();
        ROS_DEBUG("detect feature costs: %fms", t_t.toc());

        ROS_DEBUG("add feature begins");
        TicToc t_a;
        // 将新提取的特征点添加到当前帧特征点列表中
        addPoints();
        ROS_DEBUG("selectFeature costs: %fms", t_a.toc());
    }
    // if (PUB_THIS_FRAME)
    // {
    //     rejectWithF();
    //     ROS_DEBUG("set mask begins");
    //     TicToc t_m;
    //     setMask(); // 使用已有点更新掩膜（屏蔽已有特征点周围40像素的区域）
    //     ROS_DEBUG("set mask costs %fms", t_m.toc());

    //     ROS_DEBUG("detect feature begins");
    //     TicToc t_t;
    //     int n_max_cnt = MAX_CNT - static_cast<int>(forw_pts.size());
    //     if (n_max_cnt > 0)
    //     {
    //         if (mask.empty())
    //             cout << "mask is empty " << endl;
    //         if (mask.type() != CV_8UC1)
    //             cout << "mask type wrong " << endl;
    //         if (mask.size() != forw_img.size())
    //             cout << "wrong size " << endl;

    //         // 使用 FAST 检测器代替 GFTT
    //         std::vector<cv::KeyPoint> keypoints;
    //         cv::Ptr<cv::FastFeatureDetector> fast_detector = cv::FastFeatureDetector::create(20, true); // 阈值20，非极大值抑制开启

    //         // 先对整图使用FAST检测，再根据mask筛选
    //         fast_detector->detect(forw_img, keypoints, mask);

    //         // 取前 n_max_cnt 个角点（可选：按响应值排序）
    //         std::sort(keypoints.begin(), keypoints.end(), [](const cv::KeyPoint &a, const cv::KeyPoint &b)
    //                   { return a.response > b.response; });

    //         n_pts.clear();
    //         for (size_t i = 0; i < keypoints.size() && n_pts.size() < n_max_cnt; ++i)
    //         {
    //             cv::Point2f pt = keypoints[i].pt;

    //             // 这里可以加距离筛选（避免距离已有点太近）但你已有 setMask()，所以这步可省略
    //             n_pts.push_back(pt);
    //         }
    //     }
    //     else
    //         n_pts.clear();
    //     ROS_DEBUG("detect feature costs: %fms", t_t.toc());

    //     ROS_DEBUG("add feature begins");
    //     TicToc t_a;
    //     addPoints();
    //     ROS_DEBUG("selectFeature costs: %fms", t_a.toc());
    // }
    prev_img = cur_img;
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts; // 以上三个量没有用
    cur_img = forw_img;
    cur_pts = forw_pts;
    // 根据相机模型去除视觉特征畸变，并计算特征运动速度
    undistortedPoints();
    prev_time = cur_time;
}