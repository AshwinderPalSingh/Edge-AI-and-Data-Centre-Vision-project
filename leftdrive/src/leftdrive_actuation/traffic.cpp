#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>

namespace leftdrive
{
namespace
{
using Pose = ignition::math::Pose3d;
using Point = ignition::math::Vector2d;

enum Phase {Red, Amber, Green};

Phase DisplayedPhase(double now, double offset, bool east_west)
{
  const double cycle = std::fmod(now + offset + (east_west ? 15.0 : 0.0), 30.0);
  if (cycle < 10.5) {return Green;}
  if (cycle < 13.5) {return Amber;}
  return Red;
}

struct JunctionGate
{
  std::string junction;
  double distance, release, offset;
  bool signalized, east_west;
};

struct Signal
{
  struct Lamp
  {
    gazebo::physics::ModelPtr model;
    Pose visible;
  };
  std::array<Lamp, 3> lamps;
  double offset;
  bool east_west;
  int previous{-1};

  void Update(double now)
  {
    const auto phase = DisplayedPhase(now, offset, east_west);
    if (phase == previous) {return;}
    for (unsigned i = 0; i < lamps.size(); ++i) {
      auto pose = lamps[i].visible;
      if (i != static_cast<unsigned>(phase)) {pose.Pos().Z() -= 12.0;}
      lamps[i].model->SetWorldPose(pose);
    }
    previous = phase;
  }
};

// Moving scenery uses the same body sizes as the ego actuator's contact guard.
bool Conflict(const Pose & moving, const Pose & obstacle, const std::string & name)
{
  if (moving.Pos().Distance(obstacle.Pos()) > 6.0) {
    return false;
  }
  const Point forward(std::cos(moving.Rot().Yaw()), std::sin(moving.Rot().Yaw()));
  const Point other(std::cos(obstacle.Rot().Yaw()), std::sin(obstacle.Rot().Yaw()));
  const Point left(-forward.Y(), forward.X()), other_left(-other.Y(), other.X());
  Point delta(obstacle.Pos().X() - moving.Pos().X(), obstacle.Pos().Y() - moving.Pos().Y());
  const bool ego = name == "ego";
  const bool barrier = name.rfind("barrier_", 0) == 0;
  delta -= 0.34355 * forward;
  if (!ego && !barrier) {
    delta += 0.34355 * other;
  }
  for (const auto & axis : {forward, left, other, other_left}) {
    const double radius = 2.02 * std::abs(axis.Dot(forward)) + 1.09 * std::abs(axis.Dot(left)) +
      (barrier ? .23 : ego ? 2.29 : 2.02) * std::abs(axis.Dot(other)) +
      (barrier ? 1.46 : ego ? .92 : 1.09) * std::abs(axis.Dot(other_left));
    if (std::abs(delta.Dot(axis)) > radius) {
      return false;
    }
  }
  return true;
}

struct Actor
{
  gazebo::physics::ModelPtr model;
  std::vector<Point> points;
  std::vector<double> distances;
  double offset, cruise, speed{0.0};
  std::vector<JunctionGate> gates;

  double Ahead(double from, double to) const
  {
    const double length = distances.back();
    return std::fmod(to - from + length, length);
  }

  Point At(double distance) const
  {
    const double length = distances.back();
    distance = std::fmod(distance + length, length);
    auto after = std::upper_bound(distances.begin(), distances.end(), distance);
    const auto index = std::distance(distances.begin(), after);
    const double fraction = (distance - distances[index - 1]) /
      (distances[index] - distances[index - 1]);
    return points[index - 1] + (points[index] - points[index - 1]) * fraction;
  }

  Pose AtPose(double distance) const
  {
    const auto point = At(distance);
    const auto direction = At(distance + .40) - At(distance - .40);
    return Pose(point.X(), point.Y(), 5.01, 0.0, 0.0,
      std::atan2(direction.Y(), direction.X()));
  }
};
}  // namespace

class CityTraffic : public gazebo::WorldPlugin
{
public:
  void Load(gazebo::physics::WorldPtr world, sdf::ElementPtr settings) override
  {
    world_ = std::move(world);
    start_ = settings->Get<double>("start_delay");
    settings_ = settings;
    update_ = gazebo::event::Events::ConnectWorldUpdateBegin(
      [this](const gazebo::common::UpdateInfo & info) {Step(info.simTime.Double());});
  }

private:
  void Initialize()
  {
    if (settings_->HasElement("signal")) {
      for (auto entry = settings_->GetElement("signal"); entry; entry = entry->GetNextElement("signal")) {
        Signal signal{{}, entry->Get<double>("offset"), entry->Get<bool>("east_west")};
        const std::array<std::string, 3> phases{"red", "amber", "green"};
        for (unsigned i = 0; i < phases.size(); ++i) {
          auto lamp = entry->GetElement(phases[i]);
          auto model = world_->ModelByName(lamp->Get<std::string>("model"));
          if (!model) {break;}
          auto pose = model->WorldPose();
          pose.Pos().Z() = lamp->Get<double>("height");
          signal.lamps[i] = {model, pose};
        }
        if (std::all_of(signal.lamps.begin(), signal.lamps.end(),
            [](const auto & lamp) {return static_cast<bool>(lamp.model);}))
        {
          signals_.push_back(signal);
        }
      }
    }
    auto first = settings_->HasElement("actor") ? settings_->GetElement("actor") : nullptr;
    for (auto item = first; item; item = item->GetNextElement("actor")) {
      auto model = world_->ModelByName(item->Get<std::string>("model"));
      if (!model) {continue;}
      Actor actor{model, {}, {}, item->Get<double>("offset"), item->Get<double>("speed"), 0.0, {}};
      for (auto p = item->GetElement("waypoint"); p; p = p->GetNextElement("waypoint")) {
        const auto point = p->Get<Point>();
        if (actor.points.empty()) {
          actor.distances.push_back(0.0);
        } else {
          const double step = point.Distance(actor.points.back());
          if (step < 1e-5) {continue;}
          actor.distances.push_back(actor.distances.back() + step);
        }
        actor.points.push_back(point);
      }
      if (item->HasElement("signal_gate")) {
        for (auto gate = item->GetElement("signal_gate"); gate; gate = gate->GetNextElement("signal_gate")) {
          const bool has_junction = gate->HasElement("junction");
          actor.gates.push_back({
            has_junction ? gate->Get<std::string>("junction") : "", gate->Get<double>("distance"),
            has_junction ? gate->Get<double>("release") : 0.0, gate->Get<double>("offset"),
            !has_junction || gate->Get<bool>("signalized"), gate->Get<bool>("east_west")});
        }
      }
      if (actor.points.size() > 1) {actors_.push_back(std::move(actor));}
    }
    for (const auto & model : world_->Models()) {
      const auto & name = model->GetName();
      if (name == "ego" || name.rfind("traffic_", 0) == 0 || name.rfind("barrier_", 0) == 0) {
        obstacles_.push_back(model);
      }
    }
  }

  bool Blocked(const Actor & actor, const Pose & pose) const
  {
    for (const auto & model : obstacles_) {
      if (model != actor.model && Conflict(pose, model->WorldPose(), model->GetName())) {
        return true;
      }
    }
    return false;
  }

  bool SignalPermits(const JunctionGate & gate, const Actor & actor, double distance, double now) const
  {
    if (!gate.signalized) {return true;}
    const auto phase = DisplayedPhase(now, gate.offset, gate.east_west);
    return phase == Green ||
      (phase == Amber && distance - 2.55 < actor.speed * actor.speed / 7.0 + .35);
  }

  void ReleaseJunctions(double now)
  {
    for (auto it = junctions_.begin(); it != junctions_.end();) {
      const auto & [actor, gate] = it->second;
      const double distance = actor->Ahead(actor->offset, gate->distance);
      const double progress = actor->Ahead(gate->distance, actor->offset);
      const double span = actor->Ahead(gate->distance, gate->release);
      const bool cleared = progress > span + 2.4 && progress < span + 9.0;
      const bool outside_on_red = distance > 2.1 && distance < 13.0 &&
        !SignalPermits(*gate, *actor, distance, now);
      if (cleared || outside_on_red) {it = junctions_.erase(it);}
      else {++it;}
    }
  }

  double JunctionSpeed(Actor & actor, const JunctionGate & gate, double now)
  {
    const double distance = actor.Ahead(actor.offset, gate.distance);
    if (distance <= 2.1 || distance >= 19.0) {return actor.cruise;}
    const bool permitted = SignalPermits(gate, actor, distance, now);
    if (gate.junction.empty() && permitted) {return actor.cruise;}
    if (gate.junction.empty()) {
      return std::min(actor.cruise, std::sqrt(2.8 * std::max(0.0, distance - 2.55)));
    }
    auto owner = junctions_.find(gate.junction);
    if (permitted && owner == junctions_.end() && distance < 11.0 &&
        !Blocked(actor, actor.AtPose(gate.distance + 8.0)) &&
        !Blocked(actor, actor.AtPose(gate.release)) &&
        !Blocked(actor, actor.AtPose(gate.release + 4.2)))
    {
      owner = junctions_.emplace(gate.junction, std::make_pair(&actor, &gate)).first;
    }
    if (permitted && owner != junctions_.end() && owner->second.first == &actor) {
      return actor.cruise;
    }
    return std::min(actor.cruise, std::sqrt(2.8 * std::max(0.0, distance - 2.55)));
  }

  void Step(double now)
  {
    const double dt = now - last_;
    last_ = now;
    if (now < start_ || dt <= 0.0 || dt > .1) {return;}
    if (settings_) {
      Initialize();
      settings_.reset();
    }
    for (auto & signal : signals_) {
      signal.Update(now);
    }
    ReleaseJunctions(now);
    for (auto & actor : actors_) {
      // Brake for occupied footprints along the same curve, then yield at contact distance.
      double requested = actor.cruise;
      for (const auto & gate : actor.gates) {
        requested = std::min(requested, JunctionSpeed(actor, gate, now));
      }
      for (double ahead : {.3, 1.3, 2.5, 4.2}) {
        if (Blocked(actor, actor.AtPose(actor.offset + ahead))) {
          requested = std::min(requested, std::max(0.0, .9 * (ahead - .4)));
          break;
        }
      }
      actor.speed += std::clamp(requested - actor.speed, -3.5 * dt, 1.5 * dt);
      const double advance = actor.speed * dt;
      if (advance == 0.0) {continue;}
      const auto pose = actor.AtPose(actor.offset + advance);
      if (Blocked(actor, pose)) {
        actor.speed = 0.0;
        continue;
      }
      actor.offset = std::fmod(actor.offset + advance, actor.distances.back());
      actor.model->SetWorldPose(pose);
    }
  }

  gazebo::physics::WorldPtr world_;
  sdf::ElementPtr settings_;
  gazebo::event::ConnectionPtr update_;
  std::vector<Actor> actors_;
  std::vector<Signal> signals_;
  std::map<std::string, std::pair<Actor *, const JunctionGate *>> junctions_;
  std::vector<gazebo::physics::ModelPtr> obstacles_;
  double start_{0.0}, last_{0.0};
};
GZ_REGISTER_WORLD_PLUGIN(CityTraffic)
}  // namespace leftdrive
