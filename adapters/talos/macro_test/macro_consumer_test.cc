#include <gtest/gtest.h>

#include <string_view>

#include "macro_test/topics.h"
#include "talos_vision/camera_node.hpp"
#include "vision/vision_generated.h"

namespace {

TEST(TalosVisionMacroTest,
     TopicsAndSingleVisionStatusDefinitionCompileTogether) {
  static_assert(sizeof(vision::VisionStatus) == 112);
  EXPECT_EQ(std::string_view(macro_test::topics::kFrontLeftCameraState),
            "/front_left_camera/state");
  EXPECT_EQ(std::string_view(macro_test::topics::kFrontLeftCameraStatus),
            "/front_left_camera/status");
  EXPECT_EQ(std::string_view(macro_test::topics::kFrontRightCameraState),
            "/front_right_camera/state");
  EXPECT_EQ(std::string_view(macro_test::topics::kFrontRightCameraStatus),
            "/front_right_camera/status");
  EXPECT_FALSE(talos::Descriptor<vision::VisionStatus>::kName.empty());
}

}  // namespace
