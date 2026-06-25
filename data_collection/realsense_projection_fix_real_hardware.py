import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
pipeline.start(config)

profile = pipeline.get_active_profile()
depth_stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()
intr = depth_stream.get_intrinsics()

print(f"fx={intr.fx:.4f}  fy={intr.fy:.4f}")
print(f"cx={intr.ppx:.4f}  cy={intr.ppy:.4f}")
print(f"distortion model: {intr.model}")
print(f"coeffs: {intr.coeffs}")   # should be near-zero for D455 (no fisheye)

pipeline.stop()