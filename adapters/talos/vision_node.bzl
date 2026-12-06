"""Starlark macro for declaring reusable talOS camera nodes in robot repos."""

load("@talos//talOS/build:contract.bzl", "talos_cc_node", "talos_messages")

def talos_vision_cameras(
        name,
        cameras,
        data = [],
        include_prefix = None,
        visibility = ["//visibility:public"]):
    """Generates topics-only talos_messages + one talos_cc_node per camera name.

    Reuses @talos_vision//:messages (compiled once under include_prefix = "vision")
    so downstream repos never recompile vision.fbs or duplicate C++/Python types.

    Example in a robot repo's main_processor/vision/BUILD:
        load("@talos_vision//:vision_node.bzl", "talos_vision_cameras")
        talos_vision_cameras(
            name = "messages",
            cameras = ["front_left_camera", "front_right_camera"],
            data = ["//main_processor/vision/data:all"],
        )
    """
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
