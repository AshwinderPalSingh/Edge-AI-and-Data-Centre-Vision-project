#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <mutex>
#include <vector>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <std_msgs/msg/string.hpp>

namespace leftdrive
{
class Ackermann : public gazebo::ModelPlugin
{
public:
  void Load(gazebo::physics::ModelPtr model, sdf::ElementPtr settings) override
  {
    model_ = std::move(model);
    pose_ = model_->WorldPose();
    node_ = gazebo_ros::Node::Get(settings);
    if (settings->HasElement("max_speed")) {
      max_speed_ = std::clamp(settings->Get<double>("max_speed"), 0.0, 7.0);
    }
    if (settings->HasElement("command_timeout_ms")) {
      command_timeout_ = std::chrono::milliseconds(settings->Get<int>("command_timeout_ms"));
    }
    guard_events_ = node_->create_publisher<std_msgs::msg::String>("contact_guard", 10);
    command_ = node_->create_subscription<geometry_msgs::msg::Twist>(
      "cmd_vel", rclcpp::QoS(1), [this](geometry_msgs::msg::Twist::SharedPtr msg) {
        if (!std::isfinite(msg->linear.x) || !std::isfinite(msg->angular.z)) {
          return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        desired_speed_ = std::clamp(msg->linear.x, 0.0, max_speed_);
        desired_steer_ = std::clamp(msg->angular.z, -0.64, 0.64);
        last_command_ = std::chrono::steady_clock::now();
      });
    update_ = gazebo::event::Events::ConnectWorldUpdateBegin(
      std::bind(&Ackermann::Step, this, std::placeholders::_1));
  }

private:
  using Vec2 = ignition::math::Vector2d;

  static std::array<Vec2, 2> Axes(double yaw)
  {
    const double c = std::cos(yaw), s = std::sin(yaw);
    return {Vec2(c, s), Vec2(-s, c)};
  }

  static bool Overlaps(
    const ignition::math::Pose3d & ego, const ignition::math::Pose3d & other, bool barrier)
  {
    auto a = Axes(ego.Rot().Yaw()), b = Axes(other.Rot().Yaw());
    Vec2 delta(other.Pos().X() - ego.Pos().X(), other.Pos().Y() - ego.Pos().Y());
    if (delta.Length() > 5.6) {return false;}
    // Hatchback mesh origin lies 0.34 m behind the centre of its footprint.
    if (!barrier) {delta += 0.34355 * b[0];}
    for (const auto & axis : {a[0], a[1], b[0], b[1]}) {
      const double radii = 2.29 * std::abs(axis.Dot(a[0])) + 0.92 * std::abs(axis.Dot(a[1])) +
        (barrier ? .23 : 2.02) * std::abs(axis.Dot(b[0])) +
        (barrier ? 1.46 : 1.09) * std::abs(axis.Dot(b[1]));
      if (std::abs(axis.Dot(delta)) > radii) {return false;}
    }
    return true;
  }

  gazebo::physics::ModelPtr Contact(const ignition::math::Pose3d & candidate, double now)
  {
    if (now >= next_scan_) {
      actors_.clear();
      for (const auto & model : model_->GetWorld()->Models()) {
        const auto & name = model->GetName();
        if (name.rfind("traffic_", 0) == 0 || name.rfind("barrier_", 0) == 0 || name == "lead_vehicle" ||
            name == "north_blockage" || name == "west_blockage")
        {
          actors_.push_back(model);
        }
      }
      next_scan_ = now + 0.8;
    }
    for (const auto & actor : actors_) {
      if (Overlaps(candidate, actor->WorldPose(), actor->GetName().rfind("barrier_", 0) == 0)) {
        return actor;
      }
    }
    return {};
  }

  void Step(const gazebo::common::UpdateInfo & info)
  {
    const double dt = (info.simTime - last_sim_).Double();
    last_sim_ = info.simTime;
    if (dt <= 0.0 || dt > 0.1) {
      return;
    }
    double target_speed, target_steer;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto age = std::chrono::steady_clock::now() - last_command_;
      const bool fresh = age < command_timeout_;
      target_speed = fresh ? desired_speed_ : 0.0;
      target_steer = fresh ? desired_steer_ : 0.0;
    }
    if (speed_ == 0.0 && target_speed == 0.0 && steer_ == target_steer) {
      return;
    }
    speed_ += std::clamp(target_speed - speed_, -2.5 * dt, 1.65 * dt);
    steer_ += std::clamp(target_steer - steer_, -1.6 * dt, 1.6 * dt);
    const double yaw = pose_.Rot().Yaw();
    const double delta = speed_ * std::tan(steer_) * dt / 2.86;
    const double mid = yaw + delta / 2.0;
    // Integrate at the rear axle. The model origin is 1.45 m ahead of it.
    auto candidate = pose_;
    candidate.Pos().X() += speed_ * dt * std::cos(mid) +
      1.45 * (std::cos(yaw + delta) - std::cos(yaw));
    candidate.Pos().Y() += speed_ * dt * std::sin(mid) +
      1.45 * (std::sin(yaw + delta) - std::sin(yaw));
    candidate.Rot() = ignition::math::Quaterniond(0.0, 0.0, yaw + delta);
    const auto contact = Contact(candidate, info.simTime.Double());
    if (contact) {
      speed_ = 0.0;
      if (contact->GetName() != last_contact_) {
        last_contact_ = contact->GetName();
        std_msgs::msg::String event;
        event.data = last_contact_;
        guard_events_->publish(event);
      }
      return;
    }
    last_contact_.clear();
    pose_ = candidate;
    model_->SetWorldPose(pose_);
  }

  gazebo::physics::ModelPtr model_;
  std::vector<gazebo::physics::ModelPtr> actors_;
  std::string last_contact_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr guard_events_;
  double max_speed_{3.5}, next_scan_{0.0};
  gazebo_ros::Node::SharedPtr node_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr command_;
  gazebo::event::ConnectionPtr update_;
  ignition::math::Pose3d pose_;
  gazebo::common::Time last_sim_;
  std::mutex mutex_;
  std::chrono::steady_clock::time_point last_command_;
  std::chrono::milliseconds command_timeout_{550};
  double desired_speed_{0.0}, desired_steer_{0.0}, speed_{0.0}, steer_{0.0};
};
GZ_REGISTER_MODEL_PLUGIN(Ackermann)
}  // namespace leftdrive
