"""Starlark macro for declaring reusable talOS camera nodes in robot repos."""

load("@talos//talOS/build:contract.bzl", "talos_cc_node", "talos_messages")

def talos_vision_cameras(name, cameras, data = [], visibility = ["//visibility:public"]):
    """Generates talos_messages + one talos_cc_node per camera name.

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
        srcs = [Label("//:vision.fbs")],
        topics = {
            cam + "_" + role: "/" + cam + "/" + role
            for cam in cameras
            for role in ["state", "status"]
        },
        deps = [Label("@talos//talOS/msgs:geometry")],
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
