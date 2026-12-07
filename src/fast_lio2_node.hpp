/*******************************************************************************
 * Copyright (c) 2025.
 * IWIN-FINS Lab, Shanghai Jiao Tong University, Shanghai, China.
 * All rights reserved.
 ******************************************************************************/

// fast_lio2_node.hpp

#include <atomic>
#include <condition_variable>
#include <fins/node.hpp>
#include <memory>
#include <mutex>
#include <thread>

#include "laserMapping.cpp"

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

class FastLIO : public fins::Node {
public:
  void define() override {
    set_name("FastLIO");
    set_description("Fast LIO-2 SLAM Node");
    set_category("SLAM");

    register_input<sensor_msgs::msg::Imu>("imu", &FastLIO::on_imu);

    register_input<livox_ros_driver2::msg::CustomMsg>("lidar",
                                                         &FastLIO::on_livox);

    register_input<sensor_msgs::msg::PointCloud2>("lidar_standard",
                                                     &FastLIO::on_lidar);
    
    register_input<geometry_msgs::msg::TransformStamped>("$T_{base}^{lidar}$",
                                                         &FastLIO::on_transform);

    register_output<pcl::PointCloud<pcl::PointXYZI>::Ptr>("cloud");
    register_output<pcl::PointCloud<pcl::PointXYZI>::Ptr>("cloud_body");
    register_input<geometry_msgs::msg::TransformStamped>("initial_alignment", &FastLIO::on_initial_alignment);
    register_output<geometry_msgs::msg::TransformStamped>("$T_{map}^{odom}$");
    register_output<geometry_msgs::msg::PoseWithCovarianceStamped>("localization_pose");
    register_output<std_msgs::msg::String>("localization_status");
    register_output<std_msgs::msg::Float64>("localization_confidence");
    register_output<nav_msgs::msg::Path>("path");
    register_output<nav_msgs::msg::Odometry>("odometry");
    register_output<geometry_msgs::msg::TransformStamped>("$T_{odom}^{base}$");
    // 诊断量：定位漂移分析（有效点数/点到面残差/帧耗时）
    register_output<std_msgs::msg::Float64>("diag_effect_feat_num");
    register_output<std_msgs::msg::Float64>("diag_residual_mean");
    register_output<std_msgs::msg::Float64>("diag_frame_time_ms");
  }

  void initialize() override {
    logger->info("Initializing FastLIO Node...");
    mapper_ = std::make_shared<LaserMapping>(this);
    mapper_->initialize();

    is_running_ = true;
    has_new_data_ = false;
    mapping_thread_ = std::thread(&FastLIO::mapping_worker_loop, this);

    logger->info("FastLIO Node initialized with independent mapping thread.");
  }

  void pause() override {
    logger->info("FastLIO Node is paused...");
    is_running_ = false;
    trigger_cv_.notify_all();

    if (mapping_thread_.joinable()) {
      mapping_thread_.join();
    }
  }

  void run() override {

  }
  void reset() override {
    pause();
    mapper_.reset();
  }

  void on_initial_alignment(const geometry_msgs::msg::TransformStamped &msg) {
    if (mapper_) { mapper_->queue_initial_alignment(msg); notify_backend(); }
  }

  void on_transform(const geometry_msgs::msg::TransformStamped &msg) {
    if (mapper_) {
      mapper_->update_transform(msg);
    }
  }

  void on_lidar(const fins::Msg<sensor_msgs::msg::PointCloud2> &msg) {
    if (mapper_) {
      // FINS_TIME_BLOCK(logger, "Lidar Callback");
      // logger->info("Received standard lidar point cloud with {} points.", msg->width * msg->height);
      mapper_->standard_pcl_cbk(msg.ptr(), msg.acq_time);
      notify_backend();
    }
  }

  void on_livox(const fins::Msg<livox_ros_driver2::msg::CustomMsg> &msg) {
    if (mapper_) {
      // FINS_TIME_BLOCK(logger, "Livox Callback");
      mapper_->livox_pcl_cbk(msg.ptr(), msg.acq_time);
      notify_backend();
    }
  }

  void on_imu(const fins::Msg<sensor_msgs::msg::Imu> &msg) {
    if (mapper_) {
      // FINS_TIME_BLOCK(logger, "IMU Callback");
      mapper_->imu_cbk(msg.ptr(), msg.acq_time);
      notify_backend();
    }
  }

private:
  void notify_backend() {
    {
      std::lock_guard<std::mutex> lock(trigger_mtx_);
      has_new_data_ = true;
    }
    trigger_cv_.notify_one();
  }

  void mapping_worker_loop() {
    logger->info("Backend mapping worker started.");

    while (is_running_) {
      {
        std::unique_lock<std::mutex> lock(trigger_mtx_);
        trigger_cv_.wait(lock, [this] { return !is_running_ || has_new_data_; });
        has_new_data_ = false;
      }

      if (!is_running_)
        break;

      if (mapper_) {
        // FINS_TIME_BLOCK(logger, "LIVMapper Trigger");
        mapper_->loop_once();
      }
    }
    logger->info("Backend mapping worker exiting.");
  }

  std::shared_ptr<LaserMapping> mapper_;

  std::thread mapping_thread_;
  std::mutex trigger_mtx_;
  std::condition_variable trigger_cv_;
  std::atomic<bool> is_running_{false};
  bool has_new_data_{false};
};

EXPORT_NODE(FastLIO)