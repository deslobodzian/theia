"""Starlark macro for declaring reusable talOS camera nodes in robot repos."""

load("@talos//talOS/build:contract.bzl", "talos_cc_node", "talos_messages")

def talos_vision_cameras(
        name,
        cameras,
        data = [],
        include_prefix = "vision_topics",
        visibility = ["//visibility:public"]):
    """Generates topics-only talos_messages + one talos_cc_node per camera name.

    Reuses @talos_vision//:messages (compiled once under include_prefix = "vision")
    so downstream repos never recompile vision.fbs or duplicate C++/Python types.
    Defaults `include_prefix` to `"vision_topics"` so downstream topics never
    split the Python `vision` package provided by @talos_vision//:messages_py
    (`from vision import VisionStatus` + `from vision_topics import topics`).

    Example in a robot repo's main_processor/vision/BUILD:
        load("@talos_vision//:vision_node.bzl", "talos_vision_cameras")
        talos_vision_cameras(
            name = "messages",
            cameras = ["front_left_camera", "front_right_camera"],
            data = ["//main_processor/vision/data:all"],
        )

    Args:
      name: Base name for the generated topics-only talos_messages target.
      cameras: List of camera subsystem names; emits one talos_cc_node and
        `/<cam>/state` + `/<cam>/status` topics per camera.
      data: Optional data dependencies passed to each generated talos_cc_node.
      include_prefix: C++ include prefix and Python module prefix for the
        generated topics library (defaults to `"vision_topics"`; `"vision"` is
        rejected to avoid splitting `@talos_vision//:messages_py`).
      visibility: Bazel visibility applied to the generated targets.
    """
    effective_prefix = include_prefix if include_prefix != None else native.package_name().split("/")[-1]
    if effective_prefix == "vision":
        fail("talos_vision_cameras: include_prefix cannot be 'vision' (collides with @talos_vision//:messages Python package 'vision'); use 'vision_topics' or another prefix")

    talos_messages(
        name = name,
        srcs = [],
        include_prefix = include_prefix,
        topics = {
            cam + "_" + role: "/" + cam + "/" + role
            for cam in cameras
            for role in ["state", "status"]
        },
        deps = [
            str(Label("//:messages")),
            str(Label("@talos//talOS/msgs:geometry")),
        ],
        visibility = visibility,
    )

    for cam in cameras:
        talos_cc_node(
            name = cam,
            srcs = [Label("//:camera_node.cc")],
            node_name = cam,
            data = data,
            deps = [Label("//:camera_node")],
            visibility = visibility,
        )
