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
    

    // prefer to keep features that are tracked for a long time
    vector<pair<int, pair<cv::Point2f, int>>> cnt_pts_id;

    for (unsigned int i = 0; i < forw_pts.size(); i++)
        cnt_pts_id.push_back(make_pair(track_cnt[i], make_pair(forw_pts[i], ids[i])));

    // ROS_INFO("3.1 cnt_pts_id");
    // for (auto id : cnt_pts_id) {
    //     std::cout << id.second.second << " ";
    // }
    // std::cout << endl;

    sort(cnt_pts_id.begin(), cnt_pts_id.end(), [](const pair<int, pair<cv::Point2f, int>> &a, const pair<int, pair<cv::Point2f, int>> &b)
         {
            return a.first > b.first;
         });

    // ROS_INFO("3.2 sort cnt_pts_id");
    // for (auto id : cnt_pts_id) {
    //     std::cout << id.second.second << " ";
    // }
    // std::cout << endl;

    forw_pts.clear();
    ids.clear();
    track_cnt.clear();

    for (auto &it : cnt_pts_id)
    {
        if ( mask.at<uchar>(it.second.first) == 255)
        {
            forw_pts.push_back(it.second.first);
            ids.push_back(it.second.second);
            track_cnt.push_back(it.first);
            cv::circle(mask, it.second.first, MIN_DIST, 0, -1);
        }
    }

    // ROS_INFO("3. after set mask");
    //     for (auto id : ids) {
    //         std::cout << id << " ";
    //     }
    //     std::cout << endl;
}

void FeatureTracker::addPoints()
{
    for (auto &p : n_pts)
    {
        forw_pts.push_back(p);
        ids.push_back(-1);
        track_cnt.push_back(1);
    }
    // ROS_INFO("4. after add points");
    //     for (auto id : ids) {
    //         std::cout << id << " ";
    //     }
    //     std::cout << endl;
}

void FeatureTracker::readImage(const cv::Mat &_img, double _cur_time)
{
    cv::Mat img;
    TicToc t_r;
    cur_time = _cur_time;

    if (EQUALIZE)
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

    if (cur_pts.size() > 0)
    {
        TicToc t_o;
        vector<uchar> status;
        vector<float> err;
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
        ROS_DEBUG("temporal optical flow costs: %fms", t_o.toc());
        // ROS_INFO("1. after Optical flow and reduce");
        // for (auto id : ids) {
        //     std::cout<<id<<" ";
        // }
        // std::cout<<endl;
    }

    for (auto &n : track_cnt)
        n++;

    if (PUB_THIS_FRAME)
    {
        rejectWithF();
        ROS_DEBUG("set mask begins");
        TicToc t_m;
        setMask();
        ROS_DEBUG("set mask costs %fms", t_m.toc());

        ROS_DEBUG("detect feature begins");
        TicToc t_t;
        int n_max_cnt = MAX_CNT - static_cast<int>(forw_pts.size());
        if (n_max_cnt > 0)
        {
            if(mask.empty())
                cout << "mask is empty " << endl;
            if (mask.type() != CV_8UC1)
                cout << "mask type wrong " << endl;
            if (mask.size() != forw_img.size())
                cout << "wrong size " << endl;
            cv::goodFeaturesToTrack(forw_img, n_pts, MAX_CNT - forw_pts.size(), 0.01, MIN_DIST, mask);
        }
        else
            n_pts.clear();
        ROS_DEBUG("detect feature costs: %fms", t_t.toc());

        ROS_DEBUG("add feature begins");
        TicToc t_a;
        addPoints();
        ROS_DEBUG("selectFeature costs: %fms", t_a.toc());
    }
    prev_img = cur_img;
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts;
    cur_img = forw_img;
    cur_pts = forw_pts;
    undistortedPoints();
    prev_time = cur_time;
}

void FeatureTracker::rejectWithF()
{
    if (forw_pts.size() >= 8)
    {
        ROS_DEBUG("FM ransac begins");
        TicToc t_f;
        vector<cv::Point2f> unCurPts(cur_pts.size()), unForwPts(forw_pts.size());
        for (unsigned int i = 0; i < cur_pts.size(); i++)
        {
            Eigen::Vector3d tmp_p;
            m_camera->liftProjective(Eigen::Vector2d(cur_pts[i].x, cur_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + COL / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + ROW / 2.0;
            unCurPts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());

            m_camera->liftProjective(Eigen::Vector2d(forw_pts[i].x, forw_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + COL / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + ROW / 2.0;
            unForwPts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());
        }

        vector<uchar> status;
        cv::findFundamentalMat(unCurPts, unForwPts, cv::FM_RANSAC, F_THRESHOLD, 0.99, status);
        int size_a = cur_pts.size();
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(forw_pts, status);
        reduceVector(cur_un_pts, status);
        reduceVector(ids, status);
        reduceVector(track_cnt, status);
        ROS_DEBUG("FM ransac: %d -> %lu: %f", size_a, forw_pts.size(), 1.0 * forw_pts.size() / size_a);
        ROS_DEBUG("FM ransac costs: %fms", t_f.toc());
        // ROS_INFO("2. after reject F");
        // for (auto id : ids) {
        //     std::cout << id << " ";
        // }
        // std::cout << endl;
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
    ROS_INFO("reading parameter of camera %s", calib_file.c_str());
    m_camera = CameraFactory::instance()->generateCameraFromYamlFile(calib_file);
}

void FeatureTracker::showUndistortion(const string &name)
{
    cv::Mat undistortedImg(ROW + 600, COL + 600, CV_8UC1, cv::Scalar(0));
    vector<Eigen::Vector2d> distorted_p, undistorted_p;
    for (int i = 0; i < COL; i++)
        for (int j = 0; j < ROW; j++)
        {
            Eigen::Vector2d a(i, j);
            Eigen::Vector3d b;
            m_camera->liftProjective(a, b);
            distorted_p.push_back(a);
            undistorted_p.push_back(Eigen::Vector2d(b.x() / b.z(), b.y() / b.z()));
            //printf("%f,%f->%f,%f,%f\n)\n", a.x(), a.y(), b.x(), b.y(), b.z());
        }
    for (int i = 0; i < int(undistorted_p.size()); i++)
    {
        cv::Mat pp(3, 1, CV_32FC1);
        pp.at<float>(0, 0) = undistorted_p[i].x() * FOCAL_LENGTH + COL / 2;
        pp.at<float>(1, 0) = undistorted_p[i].y() * FOCAL_LENGTH + ROW / 2;
        pp.at<float>(2, 0) = 1.0;
        //cout << trackerData[0].K << endl;
        //printf("%lf %lf\n", p.at<float>(1, 0), p.at<float>(0, 0));
        //printf("%lf %lf\n", pp.at<float>(1, 0), pp.at<float>(0, 0));
        if (pp.at<float>(1, 0) + 300 >= 0 && pp.at<float>(1, 0) + 300 < ROW + 600 && pp.at<float>(0, 0) + 300 >= 0 && pp.at<float>(0, 0) + 300 < COL + 600)
        {
            undistortedImg.at<uchar>(pp.at<float>(1, 0) + 300, pp.at<float>(0, 0) + 300) = cur_img.at<uchar>(distorted_p[i].y(), distorted_p[i].x());
        }
        else
        {
            //ROS_ERROR("(%f %f) -> (%f %f)", distorted_p[i].y, distorted_p[i].x, pp.at<float>(1, 0), pp.at<float>(0, 0));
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
    // calculate points velocity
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

#if IF_GYRO

int Frame::n_id = 0;

static void DistortVecPoints(std::vector<cv::Point2f>& v_pts, std::vector<cv::Point2f>& v_pts_dist, cv::Mat& K, cv::Mat& distCoef)
{
    float mfx = K.at<float>(0,0); float mfy = K.at<float>(1,1);
    float mcx = K.at<float>(0,2); float mcy = K.at<float>(1,2);
    float mfx_inv = 1.0 / mfx; float mfy_inv = 1.0 / mfy;

    float K1 = distCoef.at<float>(0); float K2 = distCoef.at<float>(1);
    float mp1 = distCoef.at<float>(2); float mp2 = distCoef.at<float>(3);
    float K3 = distCoef.total() == 5 ? distCoef.at<float>(4) : 0;

    v_pts_dist.resize(v_pts.size());
    for(size_t i = 0, i_end = v_pts.size(); i < i_end; i++){
        cv::Point2f pt = v_pts[i];

        float x = (pt.x - mcx) * mfx_inv;
        float y = (pt.y - mcy) * mfy_inv;

        float r2 = x * x + y * y;
        float r4 = r2 * r2;
        float r6 = r4 * r2;
        float x_distort = x * (1 + K1 * r2 + K2 * r4 + K3 * r6) + 2 * mp1 * x * y + mp2 * (r2 + 2 * x * x);
        float y_distort = y * (1 + K1 * r2 + K2 * r4 + K3 * r6) + mp1 * (r2 + 2 * y * y) + 2 * mp2 * x * y;
        float u_distort = mfx * x_distort + mcx;
        float v_distort = mfy * y_distort + mcy;

        v_pts_dist[i] = cv::Point2f(u_distort, v_distort); // Distort
    }
}


// Frame class
long unsigned int Frame::nNextId = 0;

Frame::Frame()
{
    mnId = 0;
}

Frame::Frame(const Frame& frame):
        mnId(frame.mnId),
        mN(frame.mN),
        mThresholdOfPredictNewKeyPoint(frame.mThresholdOfPredictNewKeyPoint),
        mTimeStamp(frame.mTimeStamp),
        mGray(frame.mGray.clone()), mGrayDistort(frame.mGrayDistort.clone()),
        mpLastFrame(frame.mpLastFrame),
        mRcl(frame.mRcl.clone()),
        mpCameraParams(frame.mpCameraParams),
        mfx(frame.mfx), mfy(frame.mfy), mcx(frame.mcx), mcy(frame.mcy),
        mfx_inv(frame.mfx_inv), mfy_inv(frame.mfy_inv),
        mvImuFromLastFrame(frame.mvImuFromLastFrame),
        mvKeys(frame.mvKeys),
        mvKeysUn(frame.mvKeysUn),
        mvKeysNormal(frame.mvKeysNormal),
        mvFlowVelocityInNormalPlane(frame.mvFlowVelocityInNormalPlane),
        mvPtIndexInLastFrame(frame.mvPtIndexInLastFrame),
        frameDepth(frame.frameDepth),
        track_cnt(frame.track_cnt),
        ids(frame.ids)

{
    mMask = cv::Mat::ones(mGray.rows, mGray.cols, CV_8UC1);
    mRcl = cv::Mat();
    curFrameWithoutGeometryValid = nullptr;

}

Frame::Frame(double &t, cv::Mat &im, cv::Mat &im_dist, Frame* pLastFrame, CameraParams *pCameraParams,
             std::vector<IMU::Point> &vImu, int keypointNumber, double th):
        mN(keypointNumber),
        mTimeStamp(t),
        mGrayDistort(im_dist),
        mpLastFrame(pLastFrame),
        mpCameraParams(pCameraParams),
        mvImuFromLastFrame(vImu)
{
    mnId = nNextId ++;

    mfx = mpCameraParams->mK.at<float>(0,0); mfy = mpCameraParams->mK.at<float>(1,1);
    mcx = mpCameraParams->mK.at<float>(0,2); mcy = mpCameraParams->mK.at<float>(1,2);
    mfx_inv = 1.0 / mfx; mfy_inv = 1.0 / mfy;

    mvKeys.reserve(mN);
    mvKeysUn.reserve(mN);
    mvKeysNormal.reserve(mN);
    mvFlowVelocityInNormalPlane.resize(mN);

    mvPtIndexInLastFrame.reserve(mN);

    mThresholdOfPredictNewKeyPoint = mN * th;

    if(im.channels() == 3)
        cv::cvtColor(im, mGray, CV_RGB2GRAY);
    else if(im.channels() == 4)
        cv::cvtColor(im, mGray, CV_RGBA2GRAY);
    else {
        im.copyTo(mGray);
    }

    mMask = cv::Mat::ones(im.rows, im.cols, CV_8UC1); // cv::Mat(im.rows, im.cols, CV_8UC1);

    mRcl = cv::Mat();

    curFrameWithoutGeometryValid = nullptr;
    if (pLastFrame)
        track_cnt = pLastFrame->track_cnt;
    else
        track_cnt.reserve(mN);
}

void Frame::Reset()
{
    mvKeys.clear();
    mvKeysUn.clear();
    mvKeysNormal.clear();
    mvvFlowsPredictCorners.clear();
    mvFlowVelocityInNormalPlane.clear();

    mMask = cv::Mat::ones(mGray.rows, mGray.cols, CV_8UC1);

    mvPtIndexInLastFrame.clear();
    mvPtPredict.clear();
    mvPtPredictUn.clear();
    mvPtGyroPredictUn.clear();
    mvStatus.clear();
    mvNcc.clear();

}

void Frame::TrackCntUp() {
    // update track featues cnt
    for (int i = 0; i < track_cnt.size(); i++)
    {
        track_cnt[i]++;
    }
}

void Frame::updateTrackCnt() {

    std::vector<pair<int, pair<cv::Point2f, int>>> cnt_pts_id;
    std::vector<pair<int, pair<cv::Point2f, int>>> un_cnt_pts_id;
    // ROS_INFO("3.0 track cnt:");
    for (unsigned int i = 0; i < mvPtPredict.size(); i++) {
        // std::cout<<track_cnt[i]<<" ";
        cnt_pts_id.push_back(make_pair(track_cnt[i], make_pair(mvPtPredict[i], ids[i])));
        un_cnt_pts_id.push_back(make_pair(track_cnt[i], make_pair(mvPtPredictUn[i], ids[i])));
    }
    // ROS_INFO("3.1 cnt_pts_id");
    // for (auto id : cnt_pts_id) {
    //     std::cout << id.second.second << " ";
    // }
    // std::cout << endl;
    sort(cnt_pts_id.begin(), cnt_pts_id.end(), [](const pair<int, pair<cv::Point2f, int>> &a, const pair<int, pair<cv::Point2f, int>> &b)
         {
            return a.first > b.first;
         });
    sort(un_cnt_pts_id.begin(), un_cnt_pts_id.end(), [](const pair<int, pair<cv::Point2f, int>> &a, const pair<int, pair<cv::Point2f, int>> &b)
         {
            return a.first > b.first;
         });
    // ROS_INFO("3.2 sort cnt_pts_id");
    // for (auto id : cnt_pts_id) {
    //     std::cout << id.second.second << " ";
    // }
    // std::cout << endl;

    mvPtPredict.clear();
    mvPtPredictUn.clear();
    ids.clear();
    track_cnt.clear();    

    for (auto &it : cnt_pts_id) {
        mvPtPredict.push_back(it.second.first);
        ids.push_back(it.second.second);
        track_cnt.push_back(it.first);
    }
    for (auto &it : un_cnt_pts_id) {
        mvPtPredictUn.push_back(it.second.first);
    }
    // ROS_INFO("3.3 before reduce, ids: %d", ids.size());
    reduceVector(ids, mvStatus);
    reduceVector(track_cnt, mvStatus);

}

void Frame::SetPredictKeyPointsAndMask()
{
    updateTrackCnt();
    // ROS_INFO("3.4 after reduce, ids: %d", ids.size());
    // int half_path_size = 7;
    int half_path_size = 10;
    int cnt = 0;
    cv::Mat roi = cv::Mat::zeros(half_path_size*2, half_path_size*2, CV_8UC1); // 全黑，禁止在该小区域内提取新特征点
    for (size_t i = 0, iend = mvStatus.size(); i < iend; ++i)
    {
        if(!mvStatus[i]) // 当前帧中第 i 个特征点的状态，判断该点是否有效
            continue;

        cv::Point2f pt_pred = mvPtPredict[i]; // 该特征点在当前帧中的预测位置（像素坐标）
        cv::Point2f pt_pred_un = mvPtPredictUn[i];
        cv::Point2f pt_pred_normal;
        pt_pred_normal.x = (pt_pred_un.x - mcx) * mfx_inv; // 该特征点在当前帧中的归一化坐标
        pt_pred_normal.y = (pt_pred_un.y - mcy) * mfy_inv;

        // set predicted points to mvKeys and mvKeysUn
        mvKeys.push_back(cv::KeyPoint(pt_pred, half_path_size));
        mvKeysUn.push_back(cv::KeyPoint(pt_pred_un, half_path_size));
        mvKeysNormal.push_back(cv::KeyPoint(pt_pred_normal, half_path_size));
        mvPtIndexInLastFrame.push_back(i);

        // When the feature is tracked from lastFrame, we calculate
        // its flow velocity in normalized plane for the last frame.
        cv::KeyPoint pt_normal_lastF = mpLastFrame->mvKeysNormal[i];
        cv::Point2f dpt_normal = pt_pred_normal - pt_normal_lastF.pt;
        cv::Point2f dv = dpt_normal / (mTimeStamp - mpLastFrame->mTimeStamp);

        mpLastFrame->mvFlowVelocityInNormalPlane[cnt] = dv;

        cnt ++;

        // set mask
        int _x = std::min(std::max(0, int(pt_pred_un.x) - half_path_size), mpCameraParams->width - roi.cols);
        int _y = std::min(std::max(0, int(pt_pred_un.y) - half_path_size), mpCameraParams->height - roi.rows);
        cv::Rect roi_rect = cv::Rect(_x, _y, roi.cols, roi.rows);
        cv::circle(mMask, pt_pred_un, MIN_DIST, 0, -1);  
        // roi.copyTo(mMask(roi_rect));

        // if ( mask.at<uchar>(it.second.first) == 255)
        // {
        //     forw_pts.push_back(it.second.first);
        //     ids.push_back(it.second.second);
        //     track_cnt.push_back(it.first);
        //     cv::circle(mask, it.second.first, MIN_DIST, 0, -1);
        // }
    }
}

// Default. detect new feature when the predicted features are less than a threshold.
void Frame::DetectKeyPoints()
{
    // 1. 设置预测的特征点和掩码
    // SetPredictKeyPointsAndMask();
    int num_predicted = mvKeysUn.size();

    static bool reach_max_feature_flag = false; // ensure to detect max feature

    // 2. We detected new features only when the predicted features are less than a threshold.
    if(num_predicted < mThresholdOfPredictNewKeyPoint || !reach_max_feature_flag)
    {
        std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
 
        // 需要检测的新特征点数量
        int n_new = mN - num_predicted;
        if (n_new <= 0) return;

        std::vector<cv::Point2f> corners_un;

        // 3. 使用 cv::goodFeaturesToTrack 检测新特征点
        int block_size = 3;
        double min_distance = 20;
        // double min_distance = 100;
        double quality_level = 0.01;
        // cv::goodFeaturesToTrack(mGray, corners_un, n_new, quality_level, min_distance, mMask, block_size, true, 0.04);
        cv::goodFeaturesToTrack(mGray, corners_un, n_new, quality_level, min_distance, mMask);


        std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();    // start timer
        double timeOfDetectNewFeatures = 1000 * std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();

        // 4. 处理检测到的特征点
        for (auto pt: corners_un) {
            mvKeysUn.push_back(cv::KeyPoint(pt, 0));
            mvPtIndexInLastFrame.push_back(-1);
            float x_normal = (pt.x - mcx) * mfx_inv;
            float y_normal = (pt.y - mcy) * mfy_inv;
            mvKeysNormal.push_back(cv::KeyPoint(x_normal, y_normal, 1));
            ids.push_back(-1);
            track_cnt.push_back(1);
        }

        // Distort points
        // 5. 畸变处理
        std::vector<cv::Point2f> corners_dist;
        DistortVecPoints(corners_un, corners_dist, mpCameraParams->mK, mpCameraParams->mDistCoef);
        for(size_t i = 0, i_end = corners_dist.size(); i < i_end; i++){
            mvKeys.push_back(cv::KeyPoint(corners_dist[i], 0));
        }

        std::chrono::steady_clock::time_point t3 = std::chrono::steady_clock::now();    // start timer
        double timeOfDistortPoints = 1000 * std::chrono::duration_cast<std::chrono::duration<double> >(t3 - t2).count();

//        LOG(INFO) << "detect new keypoint: num_predicted: " << num_predicted << ", n_new: " << n_new
//                  << ", corners_un.size(): " << corners_un.size()
//                  << ", mvKeysUn.size(): " << mvKeysUn.size();
//        LOG(INFO) << "timeOfDetectNewFeatures: " << timeOfDetectNewFeatures
//                  << ", timeOfDistortPoints: " << timeOfDistortPoints;

        // 6. 更新状态
        reach_max_feature_flag = mvKeysUn.size() == mN;
    }

    mN = mvKeysUn.size(); // 更新特征点数量
}

/**
 * @brief Frame::Display
 * @param winname
 * @param drawFlowType      0: draw flows on the current frame; 1: draw match line across two frames
 * @param bDrawPatch        true: draw square patches on the reference frame and deformed patches on the current frame
 * @param bDrawMistracks    true: draw mistacks
 * @param bDrawGyroPredictPosition  true: draw gyro predict positions
 */
void Frame::Display(std::string winname, int drawFlowType, bool bDrawPatch, bool bDrawMistracks, bool bDrawGyroPredictPosition)
{
    cv::Scalar COLOR_BLUE(255, 0, 0);
    cv::Scalar COLOR_GREEN(0, 255, 0);
    cv::Scalar COLOR_RED(0, 0, 255);
    cv::Scalar COLOR_WHITE(255, 255, 255);
    cv::Scalar COLOR_YELLOW(0, 255, 255);

    int margin = 10;
    int h = mpCameraParams->height, w = mpCameraParams->width;
    cv::Mat im_out = cv::Mat(h, 2 * w + margin, CV_8UC1, cv::Scalar(255));
    mpLastFrame->mGray.copyTo(im_out.rowRange(0, h).colRange(0, w));
    mGray.copyTo(im_out.rowRange(0, h).colRange(w+margin, 2*w+margin));

    if(im_out.channels() < 3) //this should be always true
        cv::cvtColor(im_out, im_out, CV_GRAY2BGR);

    int cnt_new_detected = 0;
    std::set<int> sPtIndexInLastFrame;
    for(size_t i = 0, iend = mvKeysUn.size(); i < iend; i++){
        if(mvKeysUn[i].size > 1){ // this keypoint is tracked by gyro prediction and patch matched.

            sPtIndexInLastFrame.insert(mvPtIndexInLastFrame[i]); // record good tracks after geometric validation

            // draw patches
            if(bDrawPatch && mvvFlowsPredictCorners[mvPtIndexInLastFrame[i]].size() > 0){

                // on current frame
                cv::Point2f pt_cur = mvKeysUn[i].pt + cv::Point2f(w + margin,0);
                cv::Point2f pt_tl = mvvFlowsPredictCorners[mvPtIndexInLastFrame[i]][0] + pt_cur;
                cv::Point2f pt_tr = mvvFlowsPredictCorners[mvPtIndexInLastFrame[i]][1] + pt_cur;
                cv::Point2f pt_bl = mvvFlowsPredictCorners[mvPtIndexInLastFrame[i]][2] + pt_cur;
                cv::Point2f pt_br = mvvFlowsPredictCorners[mvPtIndexInLastFrame[i]][3] + pt_cur;

                cv::line(im_out, pt_tl, pt_tr, COLOR_GREEN, 1, cv::LINE_AA);
                cv::line(im_out, pt_tr, pt_br, COLOR_GREEN, 1, cv::LINE_AA);
                cv::line(im_out, pt_bl, pt_br, COLOR_GREEN, 1, cv::LINE_AA);
                cv::line(im_out, pt_tl, pt_bl, COLOR_GREEN, 1, cv::LINE_AA);

                // on reference frame
                cv::Point2f lr = pt_tr - pt_tl; int w = int(sqrt(lr.x * lr.x + lr.y * lr.y)/2.0 + 0.5);
                cv::Point2f pt_ref = mpLastFrame->mvKeysUn[mvPtIndexInLastFrame[i]].pt;
                pt_tl = cv::Point2f(-w, -w) + pt_ref;
                pt_tr = cv::Point2f(w, -w) + pt_ref;
                pt_bl = cv::Point2f(-w, w) + pt_ref;
                pt_br = cv::Point2f(w, w) + pt_ref;
                cv::line(im_out, pt_tl, pt_tr, COLOR_GREEN, 1, cv::LINE_AA);
                cv::line(im_out, pt_tr, pt_br, COLOR_GREEN, 1, cv::LINE_AA);
                cv::line(im_out, pt_bl, pt_br, COLOR_GREEN, 1, cv::LINE_AA);
                cv::line(im_out, pt_tl, pt_bl, COLOR_GREEN, 1, cv::LINE_AA);
            }
        }
        else {  // new predict feature
            cnt_new_detected ++;
        }
    }

    // tracked results
    int circle_radius = 2;
    int circle_thickness = -1;
    int line_thickness = 1;
    int cnt_total_tracks = 0, cnt_good_tracks = 0, cnt_bad_tracks = 0;

    // draw the gyro predicd and patch-matched features that do not filter out by geometry validation
    for(size_t i = 0, iend = curFrameWithoutGeometryValid->mvStatus.size(); i < iend; i++){
        cv::Point2f pt_cur = curFrameWithoutGeometryValid->mvPtPredictUn[i] + cv::Point2f(w+margin,0);
        cv::Point2f pt_ref = mpLastFrame->mvKeysUn[i].pt;

        if(!curFrameWithoutGeometryValid->mvStatus[i]){ // Loss-tracked, red circle in reference frame
            cv::circle(im_out, pt_ref, circle_radius, COLOR_BLUE, circle_thickness);
            continue;
        }

        cnt_total_tracks ++;

        if(bDrawMistracks && sPtIndexInLastFrame.find(i) == sPtIndexInLastFrame.end()){   // Mistracked, red circle, red line
            cnt_bad_tracks ++;

            cv::circle(im_out, pt_cur, circle_radius, COLOR_RED, circle_thickness); // Bad track, red circle in reference frame
            cv::circle(im_out, pt_ref, circle_radius, COLOR_RED, circle_thickness); // Bad track, red circle in current frame

            // draw flows
            if (drawFlowType == 0)      // flow on the current frame
                cv::line(im_out, pt_ref + cv::Point2f(w+margin, 0), pt_cur, COLOR_RED, line_thickness, cv::LINE_AA);
            else if (drawFlowType == 1) // line across two frames
                cv::line(im_out, pt_ref, pt_cur, COLOR_RED, line_thickness, cv::LINE_AA);
        }else {
            cnt_good_tracks ++;

            cv::circle(im_out, pt_ref, circle_radius, COLOR_GREEN, circle_thickness);   // Good track, green circle in reference frame
            cv::circle(im_out, pt_cur, circle_radius, COLOR_GREEN, circle_thickness);   // Good track, green circle in current frame

            // draw flows
            if (drawFlowType == 0)      // flow on current frame
                cv::line(im_out, pt_ref + cv::Point2f(w+margin, 0), pt_cur, COLOR_WHITE, line_thickness, cv::LINE_AA);
            else if (drawFlowType == 1) // line across two frames
                cv::line(im_out, pt_ref, pt_cur, COLOR_WHITE, line_thickness, cv::LINE_AA);
        }

        // draw gyro predict position
        if(bDrawGyroPredictPosition && !curFrameWithoutGeometryValid->mvPtGyroPredictUn.empty()){
             cv::Point2f pt_gyro = curFrameWithoutGeometryValid->mvPtGyroPredictUn[i] + cv::Point2f(w + margin,0);
             if(pt_gyro.x != 0 && pt_gyro.y != 0){
                 cv::circle(im_out, pt_gyro, circle_radius, COLOR_YELLOW, 1); // yellow circle
             }
        }
    }


    std::stringstream s;
    int ref_kp_num = mvStatus.size();

    s << std::fixed << std::setprecision(4)
      << "Id: " << mnId
      << ", T: " << std::to_string(mTimeStamp)
      << ", RGT: " << 100.0 * cnt_good_tracks / ref_kp_num << "%"
      << ", RGP: " << 100.0 * cnt_good_tracks / cnt_total_tracks << "%"
         ;

    cv::Size textSize = cv::getTextSize(s.str(),cv::FONT_HERSHEY_PLAIN,1,1,0);
    cv::Mat imText = cv::Mat(im_out.rows + textSize.height + 10, im_out.cols, im_out.type());
    im_out.copyTo(imText.rowRange(0, im_out.rows).colRange(0, im_out.cols));
    imText.rowRange(im_out.rows, imText.rows) = cv::Mat::zeros(textSize.height + 10, im_out.cols, im_out.type());

    cv::Scalar txt_color_fg(255, 255, 255);
    cv::Scalar txt_color_bg(0, 0, 0);

    cv::putText(imText, s.str(), cv::Point(5, imText.rows-5), cv::FONT_HERSHEY_PLAIN, 1, txt_color_fg, 1.0, cv::LINE_AA);

    std::vector<std::string> vTxt;
    if(!mvPtGyroPredictUn.empty()){
        vTxt.push_back("Gyro-Aided KLT Feature Tracking");
    }
    else {  // for OPENCV_OPTICAL_FLOW_PYR_LK
        vTxt.push_back("Image-only KLT Feature Tracking");
    }

    vTxt.push_back("ID: " + std::to_string(mnId));
    vTxt.push_back("Keypoints: " + std::to_string(mpLastFrame->mvKeys.size()));
    vTxt.push_back("Tracks: " + std::to_string(cnt_total_tracks)
                   + " (G: " + std::to_string(cnt_good_tracks) + " | B: " + std::to_string(cnt_bad_tracks) + ")" );
    std::stringstream s_rgt; s_rgt << std::fixed << std::setprecision(2) << "RGT: " << 100.0 * cnt_good_tracks / ref_kp_num << "%";
    std::stringstream s_rgp; s_rgp << std::fixed << std::setprecision(2) << "RGP: " << 100.0 * cnt_good_tracks / cnt_total_tracks << "%";
    vTxt.push_back(s_rgt.str() + ", " + s_rgp.str());

    double sc = std::min(mGray.rows/640.0, 2.0);    // scale factor for consistent visualization across scales
    int Ht = int(sc * 30);
    for (size_t i = 0, iend = vTxt.size(); i < iend; i++) {
        cv::putText(imText, vTxt[i], cv::Point(int(8*sc) + w + margin, Ht*(i+1)), cv::FONT_HERSHEY_DUPLEX, 1.0*sc, txt_color_bg, 2.0, cv::LINE_AA);
        cv::putText(imText, vTxt[i], cv::Point(int(8*sc) + w + margin, Ht*(i+1)), cv::FONT_HERSHEY_DUPLEX, 1.0*sc, txt_color_fg, 1.0, cv::LINE_AA);
    }

    cv::imshow(winname, imText);
    cv::waitKey(1);
}

bool Frame::updateID(unsigned int i)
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

GyroAidedTracker::GyroAidedTracker(const Frame& pFrameRef, const Frame& pFrameCur,
                                   const IMU::Calib& imuCalib,
                                   const cv::Point3f &bias_g_,
                                   const cv::Mat &normalizeTable_,
                                   sensor_msgs::PointCloudPtr lastFeature,
                                   eType type_,
                                   ePredictMethod predictMethod_,
                                   std::string saveFolderPath,
                                   int halfPatchSize_):
        mType(type_), mPredictMethod(predictMethod_), mSaveFolderPath(saveFolderPath), mTimeStamp(pFrameCur.mTimeStamp),
        mTimeStampRef(pFrameRef.mTimeStamp), mImgGrayRef(pFrameRef.mGray), mImgGrayCur(pFrameCur.mGray),
        mvKeysRef(pFrameRef.mvKeys), mvKeysRefUn(pFrameRef.mvKeysUn),
        mvKeysCur(pFrameCur.mvKeys), mvKeysCurUn(pFrameCur.mvKeysUn),
        mvframeDepth(pFrameRef.frameDepth),
        mvImuFromLastFrame(pFrameCur.mvImuFromLastFrame),
        mBias(bias_g_), mHalfPatchSize(halfPatchSize_),
        mRbc(imuCalib.Tbc.colRange(0,3).rowRange(0,3)),
        mK(pFrameCur.mpCameraParams->mK),
        mDistCoef(pFrameCur.mpCameraParams->mDistCoef), mWidth(pFrameCur.mpCameraParams->width), mHeight(pFrameCur.mpCameraParams->height),
        mNormalizeTable(normalizeTable_), mLastFeature(lastFeature)
{
    Initialize();
}

void GyroAidedTracker::Initialize()
{
    // create folder
    if (mSaveFolderPath.size() > 0){    // if the folder path is set, then we save processing results
        //mSaveFolderPath = mSaveFolderPath + "/mType_" + std::to_string(mType) + "_mPredictMethod_" + std::to_string(mPredictMethod) + "/";
        std::string command = "mkdir -p " + mSaveFolderPath;
//        int a = system(command.c_str());
    }

    mbNCC = true;
    mHalfPatchSize = mHalfPatchSize == 0? 5: mHalfPatchSize;
//    mRadiusForFindNearNeighbor = 2 * mHalfPatchSize; //4.0f;

    mfx = mK.at<float>(0,0); mfy = mK.at<float>(1,1);
    mcx = mK.at<float>(0,2); mcy = mK.at<float>(1,2);
    mfx_inv = 1.0 / mfx; mfy_inv = 1.0 / mfy;

    mk1 = mDistCoef.at<float>(0); mk2 = mDistCoef.at<float>(1);
    mp1 = mDistCoef.at<float>(2); mp2 = mDistCoef.at<float>(3);
    mk3 = mDistCoef.total() == 5? mDistCoef.at<float>(4): 0;

    mvPatchCorners.resize(4);
    mvPatchCorners[0] = cv::Point2f(- mHalfPatchSize, - mHalfPatchSize);// top left
    mvPatchCorners[1] = cv::Point2f(mHalfPatchSize, - mHalfPatchSize);  // top right
    mvPatchCorners[2] = cv::Point2f(- mHalfPatchSize, mHalfPatchSize);  // bottom left
    mvPatchCorners[3] = cv::Point2f(mHalfPatchSize, mHalfPatchSize);    // bottom right
    mMatPatchCorners = cv::Mat(mvPatchCorners).reshape(1).t();    // matB is used for predicting the affine deformation matrix

    mN = mvKeysRef.size();

    mvPtPredict = std::vector<cv::Point2f>(mN, cv::Point2f(0,0));
    mvPtPredictUn = std::vector<cv::Point2f>(mN, cv::Point2f(0,0));
    mvFlowsPredictUn = std::vector<cv::Point2f>(mN, cv::Point2f(0,0));
    mvStatus = std::vector<uchar>(mN, false);
    mvError.resize(mvKeysRef.size());
    mvDisparities.reserve(mN);
    mvMatches.reserve(mN);
    mvvNearNeighbors.resize(mN);

    // corners of the predicted pixels
    mvvPtPredictCorners.resize(mN);
    mvvPtPredictCornersUn.resize(mN);
    mvvFlowsPredictCorners.resize(mN);
    mvAffineDeformationMatrix.resize(mN);
}

void GyroAidedTracker::SetBackToFrame(Frame &pFrame)
{
    pFrame.mvPtGyroPredictUn = std::vector<cv::Point2f>(mvPtGyroPredictUn.begin(), mvPtGyroPredictUn.end());
    pFrame.mvPtPredict = std::vector<cv::Point2f>(mvPtPredict.begin(), mvPtPredict.end());
    pFrame.mvPtPredictUn = std::vector<cv::Point2f>(mvPtPredictUn.begin(), mvPtPredictUn.end());
    pFrame.mvStatus = std::vector<uchar>(mvStatus.begin(), mvStatus.end());
    pFrame.mvNcc = std::vector<float>(mvNccAfterPatchMatched.begin(), mvNccAfterPatchMatched.end());

    pFrame.mvvFlowsPredictCorners.resize(mvvFlowsPredictCorners.size());
    for(size_t i = 0, iend = mvvFlowsPredictCorners.size(); i < iend; i++){
        pFrame.mvvFlowsPredictCorners[i] = std::vector<cv::Point2f>(mvvFlowsPredictCorners[i].begin(), mvvFlowsPredictCorners[i].end());
    }

    pFrame.mRcl = mRcl.clone();
}

/**
 * @brief GyroAidedTracker::GyroPredictFeatures
 * @return The number of predicted features.
 * Predict features using gyroscope integrated rotation (Rcl), do not use depth and translation
 */
int GyroAidedTracker::GyroPredictFeatures()
{
    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

    cv::parallel_for_(cv::Range(0,mN), [&](const cv::Range& range){
        for (auto i = range.start; i < range.end; i++){
            cv::Point2f pt_ref_un = mvKeysRefUn[i].pt;
            cv::Point2f pt_predict_un;
            cv::Point2f pt_predict_distort;
            cv::Point2f flow;        
#if IF_DEPTH
            // If depth is available, we use it to predict the pixel.
            if (!mvframeDepth.empty() && mvframeDepth[i] > 0) {
                float Z_depth = mvframeDepth[i];
                // ROS_DEBUG("range: %d, Z_depth: %f", i, Z_depth);
                GyroPredictOnePixel(pt_ref_un, Z_depth, pt_predict_un, pt_predict_distort, flow);
            } else {
                // ROS_ERROR("range: %d no Z_depth.", i);
                GyroPredictOnePixel(pt_ref_un, pt_predict_un, pt_predict_distort, flow);
            }

#else
            GyroPredictOnePixel(pt_ref_un, pt_predict_un, pt_predict_distort, flow);
#endif
            // Check boarder.
            if (pt_predict_un.x < 0 || pt_predict_un.x >= mWidth || pt_predict_un.y < 0 || pt_predict_un.y >= mHeight)
                continue;

            if (pt_predict_distort.x < 0 || pt_predict_distort.x >= mWidth || pt_predict_distort.y < 0 || pt_predict_distort.y >= mHeight)
                continue;

            mvPtPredictUn[i] = pt_predict_un;
            mvPtPredict[i] = pt_predict_distort; // Distorted
            mvStatus[i] = true;
            mvFlowsPredictUn[i] = flow;

            // Predict four corners on undistorted image
            std::vector<cv::Point2f> vPtPredictCorners;
            std::vector<cv::Point2f> vPtPredictCornesUn;
            std::vector<cv::Point2f> vecC;  // predicted corner - center point

            // Predict the four corners of the patch window
            for (auto j = 0; j < mvPatchCorners.size(); j++) {
                cv::Point2f pt_corner_un(mvKeysRefUn[i].pt + mvPatchCorners[j]);

                cv::Point2f pt_predict_corner_un;
                cv::Point2f pt_predict_corner_distort;
                cv::Point2f flow_corner;
#if IF_DEPTH
                if (!mvframeDepth.empty() && mvframeDepth[i] > 0) {
                    // Use depth to predict the pixel
                    // pt_predict_un = pt_ref_un + Rcl * (pt_ref_un - mcx, pt_ref_un - mcy, Z_depth)
                    // pt_predict_distort = K * pt_predict_un
                    // flow = pt_predict_distort - pt_ref_un
                    float Z_depth = mvframeDepth[i];
                    GyroPredictOnePixel(pt_corner_un, Z_depth, pt_predict_corner_un, pt_predict_corner_distort, flow_corner);
                } else {
                    // ROS_DEBUG("range: %d Z_depth is not available.", i);
                    GyroPredictOnePixel(pt_corner_un, pt_predict_corner_un, pt_predict_corner_distort, flow_corner);
                }
                
#else
                GyroPredictOnePixel(pt_corner_un, pt_predict_corner_un, pt_predict_corner_distort, flow_corner);
#endif
                vPtPredictCornesUn.push_back(pt_predict_corner_un);
                vPtPredictCorners.push_back(pt_predict_corner_distort);

                // Since the affine matrix is applied on raw image, we use the distorted corners to estimate the matrix.
                vecC.push_back(pt_predict_corner_un - pt_predict_un);
            }
            mvvPtPredictCorners[i] = vPtPredictCorners;
            mvvPtPredictCornersUn[i] = vPtPredictCornesUn;
            mvvFlowsPredictCorners[i] = vecC;

            // Predict the affine deformation matrix A. A = [1 + dxx, dxy; dyx, 1 + dyy]. Note: on undistort image
            cv::Mat matC = cv::Mat(vecC).reshape(1).t();
            cv::Mat A = matC * mMatPatchCorners.t() * (mMatPatchCorners * mMatPatchCorners.t()).inv();
            mvAffineDeformationMatrix[i] = A;   // The affine matrix is applied on raw image
        }
    });

    int n_predict = 0;

    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    mTimeCostGyroPredict = std::chrono::duration_cast<std::chrono::duration<float> >(t2 - t1).count();

    mvPtGyroPredict = std::vector<cv::Point2f>(mvPtPredict.begin(), mvPtPredict.end());
    mvPtGyroPredictUn = std::vector<cv::Point2f>(mvPtPredictUn.begin(), mvPtPredictUn.end());

    return n_predict;
}

#if IF_DEPTH

/**
 * @brief GyroAidedTracker::GyroPredictOnePixel
 * @param pt_ref                Undistorted feature point on reference frame.
 * @param Z_depth               Depth of the feature point on reference frame.
 * @param pt_predict            Predicted point on current frame.
 * @param pt_predict_distort    Distorted the predicted point. Used to image show.
 * @param flow                  Optical Flow. flow = pt_predict - pt_ref
 */
void GyroAidedTracker::GyroPredictOnePixel(cv::Point2f &pt_ref,
                                           float       &Z_depth,
                                           cv::Point2f &pt_predict,
                                           cv::Point2f &pt_predict_distort,
                                           cv::Point2f &flow)
{
    float x_normal, y_normal;

    // 2D pixel [u, v] --> normal [x_normal, y_normal]
    if (!mNormalizeTable.empty()) {
        // Use previously calculated normalize table to obtain normalized value --> performs well
        x_normal = mNormalizeTable.at<cv::Vec2f>(int(pt_ref.y), int(pt_ref.x))[0];
        y_normal = mNormalizeTable.at<cv::Vec2f>(int(pt_ref.y), int(pt_ref.x))[1];
    }
    else {
        // Calculate normalized value at run time --> performs well too
        // pixel to camera
        x_normal = (pt_ref.x - mcx) * mfx_inv;
        y_normal = (pt_ref.y - mcy) * mfy_inv;
    }

    if (mPredictMethod == PIXEL_AWARE_PREDICTION) {   // the proposed, considering pixel coordinates
        // Complete formula: u2 = 1/(r3 * Kinv * u1 + t3) * K * R21 * Kinv * u1 + K * t21 / (r3 * Z1 * Kinv * u1 + t3)
        float denominator_part1 = (mr31 * pt_ref.x * mfx_inv + mr32 * pt_ref.y * mfy_inv + mr33 - (mcx*mfx_inv*mr31+mcy*mfy_inv*mr32)) + mt3 / Z_depth;
        float denominator_part2 = (mr31 * pt_ref.x * mfx_inv + mr32 * pt_ref.y * mfy_inv + mr33 - (mcx*mfx_inv*mr31+mcy*mfy_inv*mr32)) * Z_depth + mt3;
        if (fabs(denominator_part1) < 1e-6 || fabs(denominator_part2) < 1e-6) {
            ROS_ERROR("GyroAidedTracker::GyroPredictOnePixel: denominator is too small, pt_ref: (%f, %f), Z_depth: %f", pt_ref.x, pt_ref.y, Z_depth);
            pt_predict = pt_ref; // If denominator is too small, fallback to reference point
            pt_predict_distort = pt_ref;
            flow = cv::Point2f(0, 0);
            return;
        }

        float lambda_1 = 1.0 / denominator_part1;
        float lambda_2 = 1.0 / denominator_part2;
        float trans_x = mKt.at<float>(0, 0) * lambda_2;
        float trans_y = mKt.at<float>(0, 1) * lambda_2;
        float pt_x = (mKRKinv.at<float>(0, 0) * pt_ref.x + mKRKinv.at<float>(0, 1) * pt_ref.y + mKRKinv.at<float>(0, 2)) * lambda_1 + trans_x;
        float pt_y = (mKRKinv.at<float>(1, 0) * pt_ref.x + mKRKinv.at<float>(1, 1) * pt_ref.y + mKRKinv.at<float>(1, 2)) * lambda_1 + trans_y;
        
        pt_predict = cv::Point2f(pt_x, pt_y);

        float x = (pt_predict.x - mcx) * mfx_inv;
        float y = (pt_predict.y - mcy) * mfy_inv;

        float r2 = x * x + y * y;
        float r4 = r2 * r2;
        float r6 = r4 * r2;
        float x_distort = x * (1 + mk1 * r2 + mk2 * r4 + mk3 * r6) + 2 * mp1 * x * y + mp2 * (r2 + 2 * x * x);
        float y_distort = y * (1 + mk1 * r2 + mk2 * r4 + mk3 * r6) + mp1 * (r2 + 2 * y * y) + 2 * mp2 * x * y;
        float u_distort = mfx * x_distort + mcx;
        float v_distort = mfy * y_distort + mcy;
        pt_predict_distort = cv::Point2f(u_distort, v_distort); // Distorted

        flow = pt_predict - pt_ref; // Optical flow on undistorted image
    }
    else if (mPredictMethod == SINGLE_HOMOGRAPHY) {   // homography
        // u2 = K * R21 * Kinv * u1
        float lambda = 1.0;
        float pt_x = (mKRKinv.at<float>(0, 0) * pt_ref.x + mKRKinv.at<float>(0, 1) * pt_ref.y + mKRKinv.at<float>(0, 2)) * lambda;
        float pt_y = (mKRKinv.at<float>(1, 0) * pt_ref.x + mKRKinv.at<float>(1, 1) * pt_ref.y + mKRKinv.at<float>(1, 2)) * lambda;
        pt_predict = cv::Point2f(pt_x, pt_y);

        float x = (pt_predict.x - mcx) * mfx_inv;
        float y = (pt_predict.y - mcy) * mfy_inv;

        float r2 = x * x + y * y;
        float r4 = r2 * r2;
        float r6 = r4 * r2;
        float x_distort = x * (1 + mk1 * r2 + mk2 * r4 + mk3 * r6) + 2 * mp1 * x * y + mp2 * (r2 + 2 * x * x);
        float y_distort = y * (1 + mk1 * r2 + mk2 * r4 + mk3 * r6) + mp1 * (r2 + 2 * y * y) + 2 * mp2 * x * y;
        float u_distort = mfx * x_distort + mcx;
        float v_distort = mfy * y_distort + mcy;
        pt_predict_distort = cv::Point2f(u_distort, v_distort); // Distorted

        flow = pt_predict - pt_ref; // Optical flow on undistorted image
    }
}

#endif
/**
 * @brief GyroAidedTracker::GyroPredictOnePixel
 * @param pt_ref                Undistorted feature point on reference frame.
 * @param pt_predict            Predicted point on current frame.
 * @param pt_predict_distort    Distorted the predicted point. Used to image show.
 * @param flow                  Optical Flow. flow = pt_redict - pt_ref
 */
void GyroAidedTracker::GyroPredictOnePixel(cv::Point2f &pt_ref,
                                           cv::Point2f &pt_predict,
                                           cv::Point2f &pt_predict_distort,
                                           cv::Point2f &flow)
{
    float x_normal, y_normal;


    // 2D pixel [u, v] --> normal [x_normal, y_normal]
    if (!mNormalizeTable.empty()) {
        // Use previously calculated normalize table to obtain normalized value --> performs well
        x_normal = mNormalizeTable.at<cv::Vec2f>(int(pt_ref.y), int(pt_ref.x))[0];
        y_normal = mNormalizeTable.at<cv::Vec2f>(int(pt_ref.y), int(pt_ref.x))[1];
    }
    else {
        // Calculate normalized value at run time --> performs well too
        // pixel to camera
        x_normal = (pt_ref.x - mcx) * mfx_inv;
        y_normal = (pt_ref.y - mcy) * mfy_inv;
    }

    if(mPredictMethod == PIXEL_AWARE_PREDICTION){   // the proposed, considering pixel coordinates
        // u2 = 1/(r3 * Kinv * u1 + t3) * K * R21 * Kinv * u1 + K * t21 / (r3 * Z1 * Kinv * u1 + t3)
        // ==> u2 approx 1/(r3 * Kinv * u1) * K * R21 * Kinv * u1
        float lambda = 1.0 / (mr31 * x_normal + mr32 * y_normal + mr33);
        float pt_x = (mKRKinv.at<float>(0,0) * pt_ref.x + mKRKinv.at<float>(0,1) * pt_ref.y + mKRKinv.at<float>(0,2)) * lambda;
        float pt_y = (mKRKinv.at<float>(1,0) * pt_ref.x + mKRKinv.at<float>(1,1) * pt_ref.y + mKRKinv.at<float>(1,2)) * lambda;
        pt_predict = cv::Point2f(pt_x, pt_y);

        float x = (pt_predict.x - mcx) * mfx_inv;
        float y = (pt_predict.y - mcy) * mfy_inv;

        float r2 = x * x + y * y;
        float r4 = r2 * r2;
        float r6 = r4 * r2;
        float x_distort = x * (1 + mk1 * r2 + mk2 * r4 + mk3 * r6) + 2 * mp1 * x * y + mp2 * (r2 + 2 * x * x);
        float y_distort = y * (1 + mk1 * r2 + mk2 * r4 + mk3 * r6) + mp1 * (r2 + 2 * y * y) + 2 * mp2 * x * y;
        float u_distort = mfx * x_distort + mcx;
        float v_distort = mfy * y_distort + mcy;
        pt_predict_distort = cv::Point2f(u_distort, v_distort); // Distorted

        flow = pt_predict - pt_ref; // optical flow on undistorted image
    }
    else if(mPredictMethod == SINGLE_HOMOGRAPHY){   // homography
        // u2 = K * R21 * Kinv * u1
        float lambda = 1.0;
        float pt_x = (mKRKinv.at<float>(0,0) * pt_ref.x + mKRKinv.at<float>(0,1) * pt_ref.y + mKRKinv.at<float>(0,2)) * lambda;
        float pt_y = (mKRKinv.at<float>(1,0) * pt_ref.x + mKRKinv.at<float>(1,1) * pt_ref.y + mKRKinv.at<float>(1,2)) * lambda;
        pt_predict = cv::Point2f(pt_x, pt_y);

        float x = (pt_predict.x - mcx) * mfx_inv;
        float y = (pt_predict.y - mcy) * mfy_inv;

        float r2 = x * x + y * y;
        float r4 = r2 * r2;
        float r6 = r4 * r2;
        float x_distort = x * (1 + mk1 * r2 + mk2 * r4 + mk3 * r6) + 2 * mp1 * x * y + mp2 * (r2 + 2 * x * x);
        float y_distort = y * (1 + mk1 * r2 + mk2 * r4 + mk3 * r6) + mp1 * (r2 + 2 * y * y) + 2 * mp2 * x * y;
        float u_distort = mfx * x_distort + mcx;
        float v_distort = mfy * y_distort + mcy;
        pt_predict_distort = cv::Point2f(u_distort, v_distort); // Distorted

        flow = pt_predict - pt_ref; // optical flow on undistorted image
    }
}

int GyroAidedTracker::GyroPredictFeaturesAndOpticalFlowRefined()
{
    /// Step 1: Predict features using gyroscope integrated rotation
    if (mbHasGyroPredictInitial)
        int n_predict_gyro = GyroPredictFeatures();     // default: true
    else {
        for (int i = 0; i < mN; i++){
            mvPtPredictUn[i] = mvKeysRefUn[i].pt;
            mvPtPredict[i] = mvKeysRef[i].pt;
            mvStatus[i] = true;
            mvFlowsPredictUn[i] = cv::Point2f(0,0);
            mvAffineDeformationMatrix[i] = cv::Mat::eye(2,2,CV_32F);
        }
    }

    /// Step 2: For each gyro-perdicted points, use optical flow to refine its location.
    // for Opencv 3.4
    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
    int iterations = 10;
    int pyramids = 3;
    bool inverse = false;    // if false, the time cost is about 0.020s for tracking 800 features (performance: better)
    // if true, the time cost is about 0.010s (performance: worser)
    PatchMatch patchMatch(this, mHalfPatchSize, iterations, pyramids,
                          mbHasGyroPredictInitial, inverse, mbConsiderIllumination, mbConsiderAffineDeformation,
                          mbRegularizationPenalty);
    patchMatch.OpticalFlowMultiLevel();

    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    mTimeCostOptFlow = std::chrono::duration_cast<std::chrono::duration<float> >(t2 - t1).count();


    /// Step 3: Set patch matched results back to mvPredict and mvPredictUn.
    /// Step 3.1: Set thresholds for filtering out patch-matched refined pixels.
    std::chrono::steady_clock::time_point t3 = std::chrono::steady_clock::now();
    int N = mvKeysRefUn.size();

    double sumPixelError = 0;
    double maxPixelError = 0;
    int cnt = 0;
    for (int i = 0; i < N; ++i) {
        if (mvStatusAfterPatchMatched[i]) {
            double pixelError = mvPixelErrorsOfPatchMatched[i];
            maxPixelError = maxPixelError < pixelError? pixelError : maxPixelError;
            sumPixelError += pixelError;
            cnt ++;
        }
    }
    double avgPixelError = sumPixelError / cnt;
    // thPixelError: threshold for filtering out patch-matched predicted pixels
    //               that have large pixel errors between the reference keypoints and the patch-matched results.
    double thPixelError = 4.0 * avgPixelError > mHalfPatchSize? 4.0 * avgPixelError: mHalfPatchSize;  // tolerate 3 times average pixel error.

    // thDistance: threshold for filtering out patch-matched predicted pixels
    //             that have large distance between gyro. predict results and patch-matched results.
    double thDistance = mHalfPatchSize * 4.0;

    /// Step 3.2: Filter out and set back to mvPredict, mvPtPredictUn, and mvStatus.
    maxPixelError = 0;
    double maxDist = 0, sumDist = 0;
    int n_predict = 0;
    for (auto i = 0; i < N; i++) {
        double pixelError = mvPixelErrorsOfPatchMatched[i];
        double distance = mvDistanceBetweenPredictedAndPatchMatched[i];

        if (mvStatusAfterPatchMatched[i] && pixelError < thPixelError && distance < thDistance) {
            sumDist += distance;

            maxPixelError = maxPixelError < pixelError? pixelError : maxPixelError;
            maxDist = maxDist < distance? distance : maxDist;

            // Set back to mvPredict, mvPtPredictUn, and mvStatus
            mvPtPredict[i] = mvPtPredictAfterPatchMatched[i];
            mvPtPredictUn[i] = mvPtPredictAfterPatchMatchedUn[i];
            mvStatus[i] = true;
            n_predict ++;
        }else {
            mvStatus[i] = false;
        }
    }

    std::chrono::steady_clock::time_point t4 = std::chrono::steady_clock::now();
    mTimeCostOptFlowResultFilterOut = std::chrono::duration_cast<std::chrono::duration<float> >(t4 - t3).count();

    return n_predict;
}

int GyroAidedTracker::TrackFeatures()
{
    Timer timer, timer_total;
    IntegrateGyroMeasurements();
//    double t_integrate = timer.runTime_s(); timer.freshTimer();

#if SWITCH_MODE
    // Check if the translation is large enough to switch mode
    // mTcl is a 3x1 cv::Mat, we check its norm
    // double t_norm = cv::norm(mTcl);
    // ROS_INFO("t_norm in pixel frame: %.4f", t_norm);
    // if (t_norm > std::max(mWidth, mHeight) / 2.0) {
    //     ROS_INFO("2. translate invaild, setback to Optical flow");
    //     mType = OPENCV_OPTICAL_FLOW_PYR_LK;
    // } else {
    //     ROS_INFO("2. translate vaild, setback to Gyro flow");
    //     mType = GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED_CONSIDER_ILLUMINATION_DEFORMATION;
    // }
#endif

    int n_predict = 0;

    /// Step 1: Predict features using gyroscope integrated rotation
    if(mType == OPENCV_OPTICAL_FLOW_PYR_LK){
        // using opencv optical flow pyr LK
        vector<cv::Point2f> pt_ref_detected;
        for_each(mvKeysRefUn.begin(), mvKeysRefUn.end(), [&](cv::KeyPoint kp){
            pt_ref_detected.push_back(kp.pt);
        });

        // opencv optical flow tracking
        cv::Size winSize = cv::Size(2 * mHalfPatchSize + 1, 2 * mHalfPatchSize + 1);
        int maxLevel = 2;
        cv::TermCriteria criteria = cv::TermCriteria(cv::TermCriteria::COUNT+cv::TermCriteria::EPS, 30, 0.01);
        // TODO: test OPTFLOW_USE_INITIAL_FLOW
        int flags = 0; //cv::OPTFLOW_USE_INITIAL_FLOW;
        double minEigThreshold = 1e-4;
        cv::calcOpticalFlowPyrLK(mImgGrayRef, mImgGrayCur, pt_ref_detected, mvPtPredictUn,
                                 mvStatus, mvError, winSize, maxLevel, criteria, flags, minEigThreshold);

        mvPtPredict.resize(mvPtPredictUn.size());
        for (size_t i = 0; i < mvStatus.size(); i++) {
            if(mvError[i] >= 12.0)
                mvStatus[i] = false;

            mvFlowsPredictUn[i] = mvPtPredictUn[i] - mvKeysRefUn[i].pt;
        }

        // distort points for display
        DistortVecPoints(mvPtPredictUn, mvPtPredict, mK, mDistCoef);
    }
    else if (mType == GYRO_PREDICT)
        n_predict = GyroPredictFeatures();
    else {
        if (mType == IMAGE_ONLY_OPTICAL_FLOW_CONSIDER_ILLUMINATION) {
            mbHasGyroPredictInitial = false;
            mbConsiderIllumination = true;
            mbConsiderAffineDeformation = true;
            mbRegularizationPenalty = false;
        }
        else if (mType == GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED) {
            mbHasGyroPredictInitial = true;
            mbConsiderIllumination = false;
            mbConsiderAffineDeformation = false;
            mbRegularizationPenalty = false;
        }
        else if(mType == GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED_CONSIDER_ILLUMINATION) {
            mbHasGyroPredictInitial = true;
            mbConsiderIllumination = true;
            mbConsiderAffineDeformation = false;
            mbRegularizationPenalty = false;
        }
        else if(mType == GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED_CONSIDER_ILLUMINATION_DEFORMATION) {
            // Default
            mbHasGyroPredictInitial = true;
            mbConsiderIllumination = true;
            mbConsiderAffineDeformation = true;
            mbRegularizationPenalty = false;
        }
        else if(mType == GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED_CONSIDER_ILLUMINATION_DEFORMATION_REGULAR) {
            mbHasGyroPredictInitial = true;
            mbConsiderIllumination = true;
            mbConsiderAffineDeformation = true;
            mbRegularizationPenalty = true;
        }
        else {
            ROS_ERROR("Unsupport type!!! return -1;");
//            LOG(ERROR) << "Unsupport type!!! return -1;";
            return -1;
        }

        n_predict = GyroPredictFeaturesAndOpticalFlowRefined();

//        double t_predict = timer.runTime_s(); timer.freshTimer();
    }

    return n_predict;
}

// Step 2: use multi-view geometric to filter out outliers
int GyroAidedTracker::GeometryValidation()
{
    Timer timer;
    std::vector<cv::Point2f> vPts1, vPts2;
    std::vector<int> vIndexes;
    for(size_t i = 0, i_end = mvKeysRefUn.size(); i < i_end; i++){
        if(mvStatus[i]){
            vIndexes.push_back(i);
            vPts1.push_back(mvKeysRefUn[i].pt);
            vPts2.push_back(mvPtPredictUn[i]);
        }
    }

    // Perform geometrical validation to filter out outliers
    int cnt_inlier = 0;
    int cnt_outlier = 0;
    float track_score = 0;
    if(vPts1.size() > 8)
    {
        float sigma = 1.0;
        float score_F, score_H;
        std::vector<bool> vbMatchesInliers_F;
        std::vector<bool> vbMatchesInliers_H;
        cv::Mat F21, H21;

        std::thread threadH(&GyroAidedTracker::CheckHomography, this, std::ref(H21), std::ref(score_H), ref(vbMatchesInliers_H), ref(vPts1), ref(vPts2), ref(sigma));
        std::thread threadF(&GyroAidedTracker::CheckFundamental, this, std::ref(F21),std::ref(score_F), ref(vbMatchesInliers_F), ref(vPts1), ref(vPts2), ref(sigma));

        // Wait until both threads have finished
        threadH.join();
        threadF.join();

        float RH = score_H / (score_F + score_H);
        std::vector<bool> vbInliers;
        // Choose homography model or fundamental to remove outliers depending on a ratio (0.40~0.45)
        if(RH > 0.45){
            vbInliers = vbMatchesInliers_H; // choose H
            track_score = score_H;
        }
        else{
            vbInliers = vbMatchesInliers_F; // choose F
            track_score = score_F;
        }


        for (size_t i = 0, iend = vIndexes.size(); i < iend; i++) {
            if(!vbInliers[i]){
                mvStatus[vIndexes[i]] = false;  // mark outliers
                cnt_outlier ++;
            }
            else {
                cnt_inlier ++;
            }
        }
    }

    mTimeCostGeometryValidation = timer.runTime_s(); timer.freshTimer();
    mTImeCostTotalFeatureTrack = mTimeCostGyroPredict + mTimeCostOptFlow + mTimeCostOptFlowResultFilterOut + mTimeCostGeometryValidation;

    std::stringstream s1;
    s1 << "RefKey Num: " << mN << ", patchMatchPredict Num: " << vPts1.size()
       << ", Geo. valid: " << cnt_inlier
       << ", Pred. suc. rate: " << 100.0 * cnt_inlier / vPts1.size() << "%"
       << ", feature track rate: " << 100.0 * cnt_inlier / mN << "%"
       << ", IMU num: " << mvImuFromLastFrame.size()
       << ", track_score: " << track_score
       << ", recall rate: " << 100.0 * vPts1.size() / mN << "%"; // << std::endl;
    std::string msg1 = "T: " + std::to_string(mTimeStamp) + ", " + s1.str();
    SaveMsgToFile("trackFeatures.txt", msg1);

    std::stringstream s2;
    s2  << "Total FeatureTrack: " << mTImeCostTotalFeatureTrack
        << ", GyroPredict: " << mTimeCostGyroPredict
        << ", OptFlow: " << mTimeCostOptFlow
        << ", OptFlowResultFilterOut: " << mTimeCostOptFlowResultFilterOut
        << ", GeometryValidation: " << mTimeCostGeometryValidation;// << std::endl;
    std::string msg2 = "T: " + std::to_string(mTimeStamp) + ", " + s2.str();
    SaveMsgToFile("timeCost.txt", msg2);

    return cnt_inlier;
}


void GyroAidedTracker::SetRcl(const cv::Mat Rcl_)
{
    Rcl_.copyTo(mRcl);
    mr11 = mRcl.at<float>(0,0); mr12 = mRcl.at<float>(0,1); mr13 = mRcl.at<float>(0,2);
    mr21 = mRcl.at<float>(1,0); mr22 = mRcl.at<float>(1,1); mr23 = mRcl.at<float>(1,2);
    mr31 = mRcl.at<float>(2,0); mr32 = mRcl.at<float>(2,1); mr33 = mRcl.at<float>(2,2);
    
    mKRKinv = mK * mRcl * mK.inv();

}

void GyroAidedTracker::SetRclAndTcl(const cv::Mat &Rcl_, const cv::Mat &Tcl_)
{
    Rcl_.copyTo(mRcl);
    Tcl_.copyTo(mTcl); // 保存平移量

    mr11 = mRcl.at<float>(0, 0); mr12 = mRcl.at<float>(0, 1); mr13 = mRcl.at<float>(0, 2);
    mr21 = mRcl.at<float>(1, 0); mr22 = mRcl.at<float>(1, 1); mr23 = mRcl.at<float>(1, 2);
    mr31 = mRcl.at<float>(2, 0); mr32 = mRcl.at<float>(2, 1); mr33 = mRcl.at<float>(2, 2);

    mt1 = mTcl.at<float>(0, 0); mt2 = mTcl.at<float>(1, 0); mt3 = mTcl.at<float>(2, 0); // 保存平移量分量

    mKRKinv = mK * mRcl * mK.inv();
    mKt = mK * mTcl; // 保存平移量在相机坐标系下的投影
}

void GyroAidedTracker::IntegrateGyroMeasurements()
{
    cv::Mat dR_ref_cur = cv::Mat::eye(3, 3, CV_32F);
    cv::Mat dT_ref_cur = cv::Mat::zeros(3, 1, CV_32F);
    const int n = mvImuFromLastFrame.size()-1;

    // Consider the gap between the IMU timestamp and camera timestamp.
    for (int i = 0; i < n; i++) {
        float t_step = 0;
        cv::Point3f angVel;
        cv::Point3f linAcc;
        if((i == 0) && (i < (n-1)))
        {
            float tab = mvImuFromLastFrame[i+1].t - mvImuFromLastFrame[i].t;
            float tini = mvImuFromLastFrame[i].t - mTimeStampRef;
            angVel = (mvImuFromLastFrame[i].w + mvImuFromLastFrame[i+1].w -
                      (mvImuFromLastFrame[i+1].w - mvImuFromLastFrame[i].w) * (tini/tab)) * 0.5f;
            linAcc = (mvImuFromLastFrame[i].a + mvImuFromLastFrame[i+1].a -
                      (mvImuFromLastFrame[i+1].a - mvImuFromLastFrame[i].a) * (tini/tab)) * 0.5f;
            t_step = mvImuFromLastFrame[i+1].t - mTimeStampRef;
        }
        else if(i < (n-1))
        {
            angVel = (mvImuFromLastFrame[i].w + mvImuFromLastFrame[i+1].w) * 0.5f;
            linAcc = (mvImuFromLastFrame[i].a + mvImuFromLastFrame[i+1].a) * 0.5f;
            t_step = mvImuFromLastFrame[i+1].t - mvImuFromLastFrame[i].t;
        }
        else if((i > 0) && (i == (n-1)))
        {
            float tab = mvImuFromLastFrame[i+1].t - mvImuFromLastFrame[i].t;
            float tend = mvImuFromLastFrame[i+1].t - mTimeStamp;
            angVel = (mvImuFromLastFrame[i].w + mvImuFromLastFrame[i+1].w -
                      (mvImuFromLastFrame[i+1].w - mvImuFromLastFrame[i].w) * (tend / tab)) * 0.5f;
            linAcc = (mvImuFromLastFrame[i].a + mvImuFromLastFrame[i+1].a -
                      (mvImuFromLastFrame[i+1].a - mvImuFromLastFrame[i].a) * (tend / tab)) * 0.5f;
            t_step = mTimeStamp - mvImuFromLastFrame[i].t;
        }
        else if((i == 0) && (i == (n-1)))
        {
            angVel = mvImuFromLastFrame[i].w;
            linAcc = mvImuFromLastFrame[i].a;
            t_step = mTimeStamp - mTimeStampRef;
        }

        cv::Mat deltaR = IntegrateOneGyroMeasurement(angVel, t_step);

        // 计算平移量
        cv::Mat acc_body = (cv::Mat_<float>(3, 1) << linAcc.x, linAcc.y, linAcc.z);
        cv::Mat acc_world = dR_ref_cur * acc_body; // 将加速度从IMU坐标系转换到世界坐标系
        dT_ref_cur += 0.5 * acc_world * t_step * t_step; // 平移量积分
        // ROS_INFO("translation in world frame: ");
        // cv::print(dT_ref_cur);
        dR_ref_cur *= deltaR;

    }
    cv::Mat Rcl = mRbc.t() * dR_ref_cur.t() * mRbc;
    cv::Mat Tcl = mRbc.t() * dT_ref_cur; // 将平移量转换到相机坐标系
    // ROS_INFO("translation in camera frame: ");
    // cv::print(Tcl);
    // SetRcl(Rcl);
    SetRclAndTcl(Rcl, Tcl);
}

cv::Mat GyroAidedTracker::IntegrateOneGyroMeasurement(cv::Point3f &gyro, double dt)
{
    const float x = (gyro.x - mBias.x) * dt;
    const float y = (gyro.y - mBias.y) * dt;
    const float z = (gyro.z - mBias.z) * dt;

    const float d2 = x * x + y * y + z * z;
    const float d = std::sqrt(d2);

    cv::Mat I = cv::Mat::eye(3, 3, CV_32F);
    cv::Mat W = (cv::Mat_<float>(3,3) << 0, -z, y,
            z, 0, -x,
            -y, x, 0);

    cv::Mat deltaR;
    if (d < 1e-4){
        deltaR = I + W;         // on-manifold equation (4)
    }
    else {
        deltaR = I + W * std::sin(d) / d + W * W * (1.0f - std::cos(d)) / d2;           // on-manifold equation (3)
    }

    return deltaR;
}

float GyroAidedTracker::CheckHomography(
        cv::Mat &H21,
        float &score,
        std::vector<bool> &vbMatchesInliers,
        std::vector<cv::Point2f> &vPts1, std::vector<cv::Point2f> &vPts2,
        float sigma)
{
    cv::Mat mask;
    H21 =  cv::findHomography(vPts1, vPts2, cv::FM_RANSAC, H_THRESHOLD, mask);

    cv::Mat H12 = H21.inv();

    const double h11 = H21.at<double>(0,0);
    const double h12 = H21.at<double>(0,1);
    const double h13 = H21.at<double>(0,2);
    const double h21 = H21.at<double>(1,0);
    const double h22 = H21.at<double>(1,1);
    const double h23 = H21.at<double>(1,2);
    const double h31 = H21.at<double>(2,0);
    const double h32 = H21.at<double>(2,1);
    const double h33 = H21.at<double>(2,2);

    const double h11inv = H12.at<double>(0,0);
    const double h12inv = H12.at<double>(0,1);
    const double h13inv = H12.at<double>(0,2);
    const double h21inv = H12.at<double>(1,0);
    const double h22inv = H12.at<double>(1,1);
    const double h23inv = H12.at<double>(1,2);
    const double h31inv = H12.at<double>(2,0);
    const double h32inv = H12.at<double>(2,1);
    const double h33inv = H12.at<double>(2,2);

    const int N = vPts1.size();
    vbMatchesInliers.resize(N);

    score = 0;
    const float th = 5.99;
    const float invSigmaSquare = 1.0/(sigma*sigma);

    int cnt_outlier = 0;
    int cnt_sum = 0;
    for(auto i = 0; i < N; i++){
        bool bIn = true;
        const cv::Point2f &pt1 = vPts1[i];
        const cv::Point2f &pt2 = vPts2[i];

        const float u1 = pt1.x;
        const float v1 = pt1.y;
        const float u2 = pt2.x;
        const float v2 = pt2.y;

        // Reprojection error in second image
        // x2 = H21 * x1
        const float w1in2inv = 1.0 / (h31 * u1 + h32 * v1 + h33);
        const float u1in2 = (h11 * u1 + h12 * v1 + h13) * w1in2inv;
        const float v1in2 = (h21 * u1 + h22 * v1 + h23) * w1in2inv;

        const float squareDist2 = (u2 - u1in2) * (u2 - u1in2) + (v2 - v1in2) * (v2 - v1in2);
        const float chiSquare2 = squareDist2 * invSigmaSquare;

        if(chiSquare2 > th)
            bIn = false;
        else{
            score += th - chiSquare2;
            cnt_sum ++;
        }

        // Reprojection error in the first image
        // x1 = H12 * x2
        const float w2in1inv = 1.0 / (h31inv * u2 + h32inv * v2 + h33inv);
        const float u2in1 = (h11inv * u2 + h12inv * v2 + h13inv) * w2in1inv;
        const float v2in1 = (h21inv * u2 + h22inv * v2 + h23inv) * w2in1inv;

        const float squareDist1 = (u1 - u2in1) * (u1 - u2in1) + (v1 - v2in1) * (v1 - v2in1);
        const float chiSquare1 = squareDist1 * invSigmaSquare;

        if(chiSquare1 > th)
            bIn = false;
        else{
            score += th - chiSquare1;
            cnt_sum ++;
        }

        if (bIn)
            vbMatchesInliers[i] = true;
        else{
            vbMatchesInliers[i] = false;
            cnt_outlier ++;
        }
    }

    return score;
}

float GyroAidedTracker::CheckFundamental(
        cv::Mat &F21,
        float &score,
        std::vector<bool> &vbMatchesInliers,
        std::vector<cv::Point2f> &vPts1,
        std::vector<cv::Point2f> &vPts2,
        float sigma)
{
    cv::Mat mask;

    F21 = cv::findFundamentalMat(vPts1, vPts2, cv::FM_RANSAC, F_THRESHOLD, 0.99, mask);

    const double f11 = F21.at<double>(0,0);
    const double f12 = F21.at<double>(0,1);
    const double f13 = F21.at<double>(0,2);
    const double f21 = F21.at<double>(1,0);
    const double f22 = F21.at<double>(1,1);
    const double f23 = F21.at<double>(1,2);
    const double f31 = F21.at<double>(2,0);
    const double f32 = F21.at<double>(2,1);
    const double f33 = F21.at<double>(2,2);

    const int N = vPts1.size();
    vbMatchesInliers.resize(N);

    score = 0;
    const float th = 3.84;
    const float thScore = 5.99;
    const float invSigmaSquare = 1.0/(sigma*sigma);

    int cnt_outlier = 0;
    int cnt_sum = 0;
    for(auto i = 0; i < N; i++){
        bool bIn = true;
        const cv::Point2f &pt1 = vPts1[i];
        const cv::Point2f &pt2 = vPts2[i];

        const float u1 = pt1.x;
        const float v1 = pt1.y;
        const float u2 = pt2.x;
        const float v2 = pt2.y;

        // Reprojection error in second image
        // l2 = F21 * p1
        const float a2 = f11 * u1 + f12 * v1 + f13;
        const float b2 = f21 * u1 + f22 * v1 + f23;
        const float c2 = f31 * u1 + f32 * v1 + f33;

        // square distance of p_2 to l_2
        const float num2 = a2 * u2 + b2 * v2 + c2;
        const float squareDist2 = num2 * num2 / (a2 * a2 + b2 * b2);
        const float chiSquare2 = squareDist2 * invSigmaSquare;

        if(chiSquare2 > th)
            bIn = false;
        else{
            score += thScore - chiSquare2;
            cnt_sum ++;
        }

        // Reprojection error in first image
        // l1 = p2^T * F21
        const float a1 = u2 * f11 + v2 * f21 + f31;
        const float b1 = u2 * f12 + v2 * f22 + f32;
        const float c1 = u2 * f13 + v2 * f23 + f33;

        // square distance of p_1 to l_1
        const float num1 = a1 * u1 + b1 * v1 + c1;
        const float squareDist1 = num1 * num1 / (a1 * a1 + b1 * b1);
        const float chiSquare1 = squareDist1 * invSigmaSquare;

        if (chiSquare1 > th)
            bIn = false;
        else{
            score += thScore - chiSquare1;
            cnt_sum ++;
        }

        if (bIn)
            vbMatchesInliers[i] = true;
        else{
            vbMatchesInliers[i] = false;
            cnt_outlier ++;
        }
    }

    return score;
}

void GyroAidedTracker::SaveMsgToFile(std::string filename, std::string &msg)
{
    std::ofstream fp(mSaveFolderPath + filename, ofstream::app);
    if(!fp.is_open()) {
        ROS_ERROR("cannot open: %s", (mSaveFolderPath + filename).c_str());
//        LOG(ERROR) << RED"cannot open: " << filename << RESET;
    }
    else {
        fp << std::fixed << std::setprecision(6);
        fp << msg << std::endl;
    }
}


PatchMatch::PatchMatch(GyroAidedTracker* pMatcher_,
                       int halfPatchSize_, int iterations_, int pyramids_,
                       bool bHasGyroPredictInitial_, bool bInverse_,
                       bool bConsiderIllumination_, bool bConsiderAffineDeformation_,
                       bool bRegularizationPenalty_,
                       bool bCalculateNCC_):
        mpMatcher(pMatcher_),
        mN(pMatcher_->mvKeysRef.size()),
        mHalfPatchSize(halfPatchSize_), mIterations(iterations_), mPyramids(pyramids_),
        mbHasGyroPredictInitial(bHasGyroPredictInitial_), mbInverse(bInverse_),
        mbConsiderIllumination(bConsiderIllumination_), mbConsiderAffineDeformation(bConsiderAffineDeformation_),
        mbCalculateNCC(bCalculateNCC_),
        mbRegularizationPenalty(bRegularizationPenalty_)
{
    // parameters for regularization penalty term
    mLambda = 1.0f;
    mAlpha = 0.5f;
    mMaxDistance = 25;
    mInvLogMaxDist = 1.0 / (std::log(mAlpha * mMaxDistance + 1));

    // parameters for multi level
    mPyramidScale = 0.5f;
    mLevel = 0;

    mWinSizeInv = 1.0f / (2.0f * mHalfPatchSize + 1.0f) / (2.0f * mHalfPatchSize + 1.0f);
    mvGyroPredictStatus = std::vector<uchar>(pMatcher_->mvStatus.begin(), pMatcher_->mvStatus.end());
}

void PatchMatch::CreatePyramids(){
    for (int i = 0; i < mPyramids; i++) {
        if (i == 0) {
            mvImgPyr1.push_back(mpMatcher->mImgGrayRef);
            mvImgPyr2.push_back(mpMatcher->mImgGrayCur);
            mvScales.push_back(1.0f);
        } else {
            cv::Mat img1_pyr, img2_pyr;
            cv::resize(mvImgPyr1[i-1], img1_pyr, cv::Size(mvImgPyr1[i-1].cols * mPyramidScale, mvImgPyr1[i-1].rows * mPyramidScale));
            cv::resize(mvImgPyr2[i-1], img2_pyr, cv::Size(mvImgPyr2[i-1].cols * mPyramidScale, mvImgPyr2[i-1].rows * mPyramidScale));
            mvImgPyr1.push_back(img1_pyr);
            mvImgPyr2.push_back(img2_pyr);
            mvScales.push_back(mvScales[i-1] * mPyramidScale);
        }
    }
}

// Multi-level optical flow tracking
void PatchMatch::OpticalFlowMultiLevel(){
    CreatePyramids();

    // Set initial points for top pyramid
    for (auto i = 0; i < mN; i++) {
        mvPtPyr1Un.push_back(mpMatcher->mvKeysRefUn[i].pt);
        if (mbHasGyroPredictInitial)
            mvPtPyr2Un.push_back(mpMatcher->mvPtPredictUn[i]);
        else {
            mvPtPyr2Un.push_back(mpMatcher->mvKeysRefUn[i].pt);
        }
    }

    // coarse-to-fine LK tracking in pyramids
    mvSuccess.clear(); mvSuccess.resize(mN);
    mvPixelErrorsOfPatchMatched.clear(); mvPixelErrorsOfPatchMatched.resize(mN);
    mvNcc.clear(); mvNcc.resize(mN);

    //const float pyramidScale_inv = 1.0 / mPyramidScale;
    for (int level = mPyramids - 1; level >= 0; level --) {
        mLevel = level;
//        std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

        // use opencv parallel_for_ function
        cv::parallel_for_(cv::Range(0,mN), [&](const cv::Range& range){
            for (auto i = range.start; i < range.end; i++)
                OpticalFlowConsideringIlluminationChange_onePixel(i,
                                                                  mbConsiderIllumination,
                                                                  mbConsiderAffineDeformation,
                                                                  mbRegularizationPenalty);
        });

//        std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
//        double t = std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();
    }

    // Distort
    DistortPoints();

    // Set mpMatcher
    SetMatcher();

    // Display
    /*
    cv::Mat img2_multi;
    cv::cvtColor(mvImgPyr1[0], img2_multi, CV_GRAY2BGR);
    for (int i = 0; i < mvPtPyr2Un.size(); i ++) {
        if (mvSuccess[i])
        {
            cv::circle(img2_multi, mpMatcher->mvPtPredict[i], 2, cv::Scalar(255, 0, 0), -1);    // blue, predict
            cv::circle(img2_multi, mvPtPyr2Un[i], 2, cv::Scalar(0, 140, 255), -1);  //DarkOrange, optical flow

            cv::line(img2_multi, mvPtPyr1Un[i], mpMatcher->mvPtPredict[i], cv::Scalar(255, 255, 255), 1); // white: reference to predict
            cv::line(img2_multi, mpMatcher->mvPtPredict[i], mvPtPyr2Un[i], cv::Scalar(0, 0, 255), 1); // red: predict to optical flow
        }
    }
    if (mpMatcher->mType == GyroAidedTracker::GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED)
        cv::imshow("tracked multi level", img2_multi);
    else if (mpMatcher->mType == GyroAidedTracker::GYRO_PREDICT_WITH_OPTICAL_FLOW_REFINED_CONSIDER_ILLUMINATION)
        cv::imshow("tracked multi level (considering illumination change)", img2_multi);
    cv::waitKey(1);
    */

}



/**
 * Optical flow considering the illumination change.
 * Assumption: (1 + g(x, y)) * I1(x, y, t) = I2(x + u, y + v, t + 1) + b(x, y)
 * Note: If bConsiderAffineDeformation == true, then we consider the affine
 *       deformation of the patch. The affine deformation matrix A modeled as:
 *              A = [1 + dxx, dxy;
 *                  dyx, 1 + dyy].
 *
 *       If mbRegularizationPenalty == true, then we also consider the regularization penalty term.
 *       The regularization error term is:
 *               P(x) = lambda * ln(alpha * d + 1) / ln(alpha * d_max + 1),
 *       where $d$ is the distance between patch matched position and gyro predict position,
 *       $alpha$ is a coefficient factor for distance, $d_max$ is the max distance,
 *       $lambda$ is a factor that controls the overall strength of the penalty.
 *
 *       Let dx = u - u_gyro, dy = v - v_gyro, then d = sqrt(dx * dx + dy * dy), we have
 *       dP(x) / dx = dP/dd * dd/dx
 *
 *
 * @brief OpticalFlowConsideringIlluminationChange_onePixel
 */
void PatchMatch::OpticalFlowConsideringIlluminationChange_onePixel(
        const int i,
        const bool bConsiderIllumination,
        const bool bConsiderAffineDeformation,
        const bool bRegularizationPenalty)
{
    if (!mvGyroPredictStatus[i])
        return;

    // Use distorted points to perform the patch match on raw image
    cv::Point2f pt = mvPtPyr1Un[i] * mvScales[mLevel]; // (float)(1./(1<<mLevel));
    cv::Point2f nextPt;
    if (mLevel == mPyramids - 1){
        nextPt = mvPtPyr2Un[i] * mvScales[mLevel]; // initial for points on the top level
    }else {
        nextPt = mvPtPyr2Un[i] * 1.0f / mPyramidScale; //2.0f; // initial for points on the next level
    }

    // dx, dy need to be estimated.
    float dx = nextPt.x - pt.x;
    float dy = nextPt.y - pt.y;

    // dg, db also need to be estimated.
    float dg = 0.0f;
    float db = 0.0f;

    float cost = 0.0f, lastCost = 0.0f;
    bool succ = true;   // indicate if this point succeeded

    // calculate the warp patch (i.e., affine deformation patch)
    cv::Mat warp_patch(cv::Size(mHalfPatchSize*2+1, mHalfPatchSize*2+1), CV_32FC2);
    if (bConsiderAffineDeformation) {
        cv::Mat A = mpMatcher->mvAffineDeformationMatrix[i];
        assert(A.empty() == false);
        for (int x = - mHalfPatchSize; x <= mHalfPatchSize; x ++) {
            for (int y = - mHalfPatchSize; y <= mHalfPatchSize; y++) {
                float wx = A.at<float>(0,0) * x + A.at<float>(0,1) * y;
                float wy = A.at<float>(1,0) * x + A.at<float>(1,1) * y;
                warp_patch.at<cv::Vec2f>(x + mHalfPatchSize, y + mHalfPatchSize)[0] = wx;
                warp_patch.at<cv::Vec2f>(x + mHalfPatchSize, y + mHalfPatchSize)[1] = wy;
            }
        }
    }

    // Gauss-Newton iterations
    Eigen::Matrix4d H = Eigen::Matrix4d::Zero();    // hessian for patch match
    Eigen::Vector4d b = Eigen::Vector4d::Zero();    // bias
    Eigen::Vector4d J;                              // jacobian for patch match
    for(int iter = 0; iter < mIterations; iter++) {
        if (!mbInverse) {
            H = Eigen::Matrix4d::Zero();
            b = Eigen::Vector4d::Zero();
        } else{
            // only reset b. not support yet
            b = Eigen::Vector4d::Zero();
        }

        // try to compute cost and jacobian in multi-thread
        int N_index = (2 * mHalfPatchSize + 1) * (2 * mHalfPatchSize + 1);
        vector<Eigen::Vector4d> vJ; vJ.resize(N_index);
        vector<float> vE; vE.resize(N_index);
        vector<bool> vFlag(N_index, false);
        int index = 0;

        vector<cv::Point2f> vPt_x_y; vPt_x_y.resize(N_index);
        vector<cv::Point2f> vPt_wx_wy; vPt_wx_wy.resize(N_index);
        for (int y = - mHalfPatchSize; y <= mHalfPatchSize; y ++) {
            for (int x = - mHalfPatchSize; x <= mHalfPatchSize; x++) {
                float wx = x, wy = y;
                if (bConsiderAffineDeformation) {
                    wx = warp_patch.at<cv::Vec2f>(x + mHalfPatchSize, y + mHalfPatchSize)[0];
                    wy = warp_patch.at<cv::Vec2f>(x + mHalfPatchSize, y + mHalfPatchSize)[1];
                }

                vPt_x_y[index].x = x; vPt_x_y[index].y = y;
                vPt_wx_wy[index].x = wx; vPt_wx_wy[index].y = wy;

                index ++;
            }
        }

        for (auto i = 0; i < N_index; i++){
            int x = vPt_x_y[i].x, y = vPt_x_y[i].y;
            float wx = vPt_wx_wy[i].x, wy = vPt_wx_wy[i].y;

            float error = GetPixelValue(mvImgPyr2[mLevel], pt.x + dx + wx, pt.y + dy + wy) + db
                          - (1.0f + dg) * GetPixelValue(mvImgPyr1[mLevel], pt.x + x, pt.y + y);

            // Jacobian
            Eigen::Vector4d J;
            if (!mbInverse) {
                // For each new estimation, we calculate a new Jacobian
                float Ix = 0.5 * (GetPixelValue(mvImgPyr2[mLevel], pt.x + dx + wx + 1, pt.y + dy + wy)
                                  - GetPixelValue(mvImgPyr2[mLevel], pt.x + dx + wx - 1, pt.y + dy + wy));
                float Iy = 0.5 * (GetPixelValue(mvImgPyr2[mLevel], pt.x + dx + wx, pt.y + dy + wy + 1)
                                  - GetPixelValue(mvImgPyr2[mLevel], pt.x + dx + wx, pt.y + dy + wy - 1));
                float de_dg = - GetPixelValue(mvImgPyr1[mLevel], pt.x, pt.y);
                J = Eigen::Vector4d(Ix, Iy, de_dg, 1);
            } else if (iter == 0)  {
                // In inverse mode, J keeps the same for all iterations.
                // Note this J does not change when dx, dy is updated, so we can store it
                // and only compute error.
                float Ix = 0.5 * (GetPixelValue(mvImgPyr1[mLevel], pt.x + x + 1, pt.y + y)
                                  - GetPixelValue(mvImgPyr1[mLevel], pt.x + x - 1, pt.y + y));
                float Iy = 0.5 * (GetPixelValue(mvImgPyr1[mLevel], pt.x + x, pt.y + y + 1)
                                  - GetPixelValue(mvImgPyr1[mLevel], pt.x + x, pt.y + y - 1));
                float de_dg = - GetPixelValue(mvImgPyr1[mLevel], pt.x, pt.y);
                J = Eigen::Vector4d(Ix, Iy, de_dg, 1);
            }

            vJ[i] = J;
            vE[i] = error;
            vFlag[i] = true;
        }


        cost = 0;
        for (auto i_i = 0; i_i < N_index; i_i ++) {
            // Jacobian
            if (!mbInverse) {
                J = vJ[i_i];
            }else if(iter == 0){
                J = vJ[i_i];
            }

            // compute H, b and set cost
            b += -J * vE[i_i];
            cost += vE[i_i] * vE[i_i];
            if (!mbInverse || iter == 0) {
                H += J * J.transpose();
            }

        }

        // for gyro regularization penalty term
        if(bRegularizationPenalty)
        {
            double d = std::sqrt(dx * dx + dy * dy);
            double e_penalty = mLambda * mInvLogMaxDist * std::log(mAlpha * d + 1);

            double JdePenalty_dx = mLambda * mInvLogMaxDist * mAlpha / (mAlpha * d + 1) * (dx / d);
            double JdePenalty_dy = mLambda * mInvLogMaxDist * mAlpha / (mAlpha * d + 1) * (dy / d);
//            double de_dlambda = e_penalty / mLambda;
            Eigen::Vector4d JPenalty(JdePenalty_dx, JdePenalty_dy, 0, 0);
            H += JPenalty * JPenalty.transpose();
            b += JPenalty * e_penalty;
            cost += e_penalty * e_penalty;
        }


        // Compute update
        // Eigen::Vector4d update = H.ldlt().solve(b); // solve: A * x = b
        Eigen::Vector4d update = H.llt().solve(b);

        // Check termination condition
        if (std::isnan(update[0])) {
            // sometimes occured when we have a black or white patch and H is irreversible
            succ = false;
            break;
        }

        if (iter > 0 && cost > lastCost)
            break;

        // Update dx, dy
        dx += update[0];
        dy += update[1];
        if (bConsiderIllumination){
            dg += update[2];
            db += update[3];
        }

        lastCost = cost;
        succ = true;

        // Check converging
        if (update.norm() < 1e-2)
            break; // converge

    } // end for: iter \in [0, iterations)

    mvPtPyr2Un[i] = pt + cv::Point2f(dx, dy);

    if (mLevel == 0){
        mvSuccess[i] = succ;
        mvPixelErrorsOfPatchMatched[i] = std::sqrt(lastCost * mWinSizeInv);
    }

    // calculate zero-normilized cross correlation
    if(mbCalculateNCC){
        if (bConsiderAffineDeformation){
            mvNcc[i] = NCC(mHalfPatchSize, mpMatcher->mImgGrayRef, mpMatcher->mImgGrayCur,
                           mvPtPyr1Un[i],  mvPtPyr2Un[i], mpMatcher->mvAffineDeformationMatrix[i]);
        }else {
            mvNcc[i] = NCC(mHalfPatchSize, mpMatcher->mImgGrayRef, mpMatcher->mImgGrayCur,
                           mvPtPyr1Un[i],  mvPtPyr2Un[i], cv::Mat());
        }
    }else {
        mvNcc[i] = 1;
    }
}

// Set mpMatcher
void PatchMatch::SetMatcher()
{
    mpMatcher->mvPtPredictAfterPatchMatched.resize(mN);
    mpMatcher->mvPtPredictAfterPatchMatchedUn.resize(mN);
    mpMatcher->mvStatusAfterPatchMatched.resize(mN);
    mpMatcher->mvPixelErrorsOfPatchMatched.resize(mN);
    mpMatcher->mvDistanceBetweenPredictedAndPatchMatched.resize(mN);
    mpMatcher->mvNccAfterPatchMatched.resize(mN);
    for (auto i = 0; i < mN; i ++){
        mpMatcher->mvPtPredictAfterPatchMatched[i] = mvPtPyr2[i];
        mpMatcher->mvPtPredictAfterPatchMatchedUn[i] = mvPtPyr2Un[i];
        mpMatcher->mvStatusAfterPatchMatched[i] = mvSuccess[i];
        mpMatcher->mvPixelErrorsOfPatchMatched[i] = mvPixelErrorsOfPatchMatched[i];

        cv::Point2f pt_dist = mpMatcher->mvPtPredictUn[i] - mvPtPyr2Un[i];
        mpMatcher->mvDistanceBetweenPredictedAndPatchMatched[i] = std::sqrt(pt_dist.x * pt_dist.x + pt_dist.y * pt_dist.y);
        mpMatcher->mvNccAfterPatchMatched[i] = mvNcc[i];
    }
}

// Get a gray scale value from reference image (bi-linear interpolated)
inline float PatchMatch::GetPixelValue(const cv::Mat &img, float x, float y) const
{
    // boundary check
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x >= img.cols) x = img.cols - 1;
    if (y >= img.rows) y = img.rows - 1;

    uchar *data = &img.data[int(y) * img.step + int(x)];
    float xx = x - std::floor(x), yy = y - std::floor(y);
    float a = 1.0f - xx, b = 1.0f - yy;
    float pixel = b * (a * data[0] + xx * data[1])
                  + yy  * (a * data[img.step]  + xx * data[img.step + 1]);

    return pixel;
}


void PatchMatch::DistortPoints(){
    if (mpMatcher->mDistCoef.at<float>(0) == 0.0)
        mvPtPyr2 = mvPtPyr2Un;
    else {
        mvPtPyr2.resize(mN);
        DistortVecPoints(mvPtPyr2Un, mvPtPyr2, mpMatcher->mK, mpMatcher->mDistCoef);
    }
}

/**
 * Zero-Normalized cross correlation
 * @brief NCC
 * @param ref
 * @param cur
 * @param pt_ref
 * @param pt_cur
 * @param warp_mat: 2x2 affine deformation matrix
 * @return score, [-1, 1]
 *
 * NCC(A, B) =           \Sigma_{i,j}(A(i,j) - \bar{A}(i,j)) \cdot (B(i,j) - \bar{B}(i,j))
 *            ----------------------------------------------------------------------------------------
 *             sqrt( \Sigma_{i,j}(A(i,j) - \bar{A}(i,j))^2 \cdot \Sigma_{i,j}(B(i,j) - \bar{B}(i,j))^2 )
 *
 */
float PatchMatch::NCC(int halfPathSize, const cv::Mat &ref, const cv::Mat &cur, const cv::Point2f &pt_ref, const cv::Point2f &pt_cur, const cv::Mat &warp_mat)
{
    // First: calculate mean value
    float mean_ref = 0.0f, mean_cur = 0.0f;
    std::vector<float> vValuesRef, vValuesCur;
    for (int x = -halfPathSize; x <= halfPathSize; x++)
        for (int y = -halfPathSize; y <= halfPathSize; y++) {
            float value_ref = GetPixelValue(ref, pt_ref.x + x, pt_ref.y + y);
            mean_ref += value_ref;
            vValuesRef.push_back(value_ref);

            // consider the affine deformation matrix
            float value_cur = 0;
            if (warp_mat.empty())
                value_cur = GetPixelValue(cur, pt_cur.x + x, pt_cur.y + y);
            else {
                float wx = warp_mat.at<float>(0,0) * x + warp_mat.at<float>(0,1) * y;
                float wy = warp_mat.at<float>(1,0) * x + warp_mat.at<float>(1,1) * y;
                value_cur = GetPixelValue(cur, pt_cur.x + wx, pt_cur.y + wy);
            }
            mean_cur += value_cur;
            vValuesCur.push_back(value_cur);
        }

    mean_ref /= vValuesRef.size();
    mean_cur /= vValuesCur.size();

    // Second: calculate Zero-mean NCC

    float numerator = 0, demonstrator_1 = 0, demonstrator_2 = 0;
    for (auto i = 0; i < vValuesRef.size(); i++) {
        numerator += ((vValuesRef[i] - mean_ref) * (vValuesCur[i] - mean_cur));
        demonstrator_1 += (vValuesRef[i] - mean_ref) * (vValuesRef[i] - mean_ref);
        demonstrator_2 += (vValuesCur[i] - mean_cur) * (vValuesCur[i] - mean_cur);
    }

    return numerator / std::sqrt(demonstrator_1 * demonstrator_2 + 1e-10);    // avoid denominator == 0
}

#endif