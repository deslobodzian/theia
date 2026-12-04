#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#include "geometry/geometry_generated.h"
#include "rules_cc/cc/runfiles/runfiles.h"
#include "sim/topics.h"
#include "talOS/node/testing.h"
#include "talos_vision/camera_node.hpp"

namespace talos_vision {
namespace {

using namespace std::chrono_literals;

std::string Runfile(const char* env) {
  std::string error;
  std::unique_ptr<rules_cc::cc::runfiles::Runfiles> runfiles(
      rules_cc::cc::runfiles::Runfiles::CreateForTest(BAZEL_CURRENT_REPOSITORY,
                                                      &error));
  const char* location = std::getenv(env);
  if (!runfiles || location == nullptr) {
    throw std::runtime_error(std::string("runfile unavailable: ") + env + " " +
                             error);
  }
  return runfiles->Rlocation(location);
}

TEST(TalosCameraNodeTest, SimTruthRendersDetectsAndPublishesPoseObservation) {
  talos::testing::Sim sim{Runfile("TALOS_TEST_CONFIG")};
  sim.add<CameraNode>("front_left_camera");

  // Publish simulated robot ground-truth pose facing the demo arena tags.
  const double true_x = 2.7;
  const double true_y = 4.0;
  const double true_yaw = 0.08;
  sim.publish(sim::topics::kState,
              geometry::OdometrySample{
                  10'000'000ULL,
                  geometry::Pose2d{true_x, true_y, true_yaw},
                  geometry::Twist2d{0.0, 0.0, 0.0},
              });

  sim.step(20ms);

  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs.has_value());
  EXPECT_TRUE(obs->valid());
  EXPECT_GE(obs->tag_count(), 2u);
  EXPECT_NEAR(obs->pose().x_m(), true_x, 0.03);
  EXPECT_NEAR(obs->pose().y_m(), true_y, 0.03);
  EXPECT_NEAR(obs->pose().yaw_rad(), true_yaw, 0.03);

  const auto st =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st.has_value());
  EXPECT_TRUE(st->healthy());
  EXPECT_GE(st->frames_processed_count(), 1u);
  EXPECT_GE(st->visible_tag_count(), 2u);
}

}  // namespace
}  // namespace talos_vision
