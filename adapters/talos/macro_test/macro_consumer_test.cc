#include <gtest/gtest.h>

#include <string_view>

#include "talos_vision/camera_node.hpp"
#include "vision/vision_generated.h"
#include "vision_topics/topics.h"

namespace {

TEST(TalosVisionMacroTest,
     TopicsAndSingleVisionStatusDefinitionCompileTogether) {
  static_assert(sizeof(vision::VisionStatus) == 112);
  EXPECT_EQ(std::string_view(vision_topics::topics::kFrontLeftCameraState),
            "/front_left_camera/state");
  EXPECT_EQ(std::string_view(vision_topics::topics::kFrontLeftCameraStatus),
            "/front_left_camera/status");
  EXPECT_EQ(std::string_view(vision_topics::topics::kFrontRightCameraState),
            "/front_right_camera/state");
  EXPECT_EQ(std::string_view(vision_topics::topics::kFrontRightCameraStatus),
            "/front_right_camera/status");
  EXPECT_FALSE(talos::Descriptor<vision::VisionStatus>::kName.empty());
}

}  // namespace
