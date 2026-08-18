import cv2
from robocrew.core.utils import basic_augmentation

class RobotCamera:
    def __init__(self, usb_port):
        self.usb_port = usb_port
        self.capture = cv2.VideoCapture(usb_port)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def release(self):
        self.capture.release()
        
    def reopen(self):
        self.capture.open(self.usb_port)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def capture_image(self, camera_fov=120, center_angle=0, navigation_mode="normal"):
        self.capture.grab() # Clear the buffer
        _, frame = self.capture.read()
        frame = basic_augmentation(frame, h_fov=camera_fov, center_angle=center_angle, navigation_mode=navigation_mode)
        _, buffer = cv2.imencode('.jpg', frame)
        return buffer.tobytes()


class RealSenseRobotCamera:
    """Center head camera backed by an Intel RealSense (D435i).

    Drop-in replacement for ``RobotCamera`` (same ``capture_image`` / ``release`` /
    ``reopen`` API) but built on lerobot's ``RealSenseCamera`` abstraction - the
    approach XLeRobot and LeRobot use for RealSense cameras. A RealSense exposes
    several ``/dev/video*`` nodes, so it is addressed by serial number (stable across
    reboots / re-plugging) rather than a device path.

    ``color_mode=BGR`` keeps the existing cv2 / ``basic_augmentation`` / ``imencode``
    pipeline correct (lerobot returns RGB by default; this pipeline expects BGR).

    Depth is streamed when ``use_depth=True`` and available via ``capture_depth()``,
    following lerobot's RealSense config. Note: the LLM image and the current
    RGB-trained ACT policy do not consume depth - it is captured for future
    depth-aware policies / navigation, in line with XLeRobot's roadmap.
    """

    def __init__(self, serial_number_or_name, width=640, height=480, fps=30, use_depth=True):
        # Imported lazily so environments without pyrealsense2 can still import this module.
        from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
        from lerobot.cameras.realsense.camera_realsense import RealSenseCamera
        from lerobot.cameras.configs import ColorMode, Cv2Rotation

        self._RealSenseCameraConfig = RealSenseCameraConfig
        self._RealSenseCamera = RealSenseCamera
        self._ColorMode = ColorMode
        self._Cv2Rotation = Cv2Rotation

        self.serial_number_or_name = str(serial_number_or_name)
        self.width = width
        self.height = height
        self.fps = fps
        self.use_depth = use_depth
        self.camera = None
        self._imu_pipe = None  # lazy, separate motion pipeline (coexists with color/depth)
        self._connect()

    def _connect(self):
        config = self._RealSenseCameraConfig(
            serial_number_or_name=self.serial_number_or_name,
            fps=self.fps,
            width=self.width,
            height=self.height,
            color_mode=self._ColorMode.BGR,
            use_depth=self.use_depth,
            rotation=self._Cv2Rotation.NO_ROTATION,
        )
        self.camera = self._RealSenseCamera(config)
        self.camera.connect()

    def release(self):
        if self._imu_pipe is not None:
            try:
                self._imu_pipe.stop()
            except Exception:
                pass
            self._imu_pipe = None
        if self.camera is not None:
            try:
                self.camera.disconnect()
            finally:
                self.camera = None

    def reopen(self):
        if self.camera is None:
            self._connect()

    def imu_pitch_deg(self, samples=10):
        """Gravity-referenced camera tilt from the RealSense IMU, as (pitch, roll) in degrees.

        pitch = how far the optical axis points below horizontal: 0 = level (forward),
        +90 = straight down. roll = side-to-side tilt (0 = upright). Absolute and
        drift-free (from the accelerometer's gravity vector), so it reflects the true
        head angle including servo droop / an uneven floor, not just the commanded joint.
        Returns ``None`` if the IMU is unavailable (missing udev rules / no motion module).
        """
        import math
        try:
            import pyrealsense2 as rs
            if self._imu_pipe is None:
                pipe = rs.pipeline()
                cfg = rs.config()
                cfg.enable_device(self.serial_number_or_name)
                cfg.enable_stream(rs.stream.accel)
                pipe.start(cfg)
                self._imu_pipe = pipe
            ax = ay = az = 0.0
            n = 0
            for _ in range(max(1, samples)):
                frames = self._imu_pipe.wait_for_frames()
                a = frames.first_or_default(rs.stream.accel)
                if not a:
                    continue
                m = a.as_motion_frame().get_motion_data()
                ax += m.x; ay += m.y; az += m.z; n += 1
            if n == 0:
                return None
            ax /= n; ay /= n; az /= n
            # librealsense IMU frame: +x right, +y down, +z forward (out of lens).
            pitch = math.degrees(math.atan2(-az, math.hypot(ax, ay)))
            roll = math.degrees(math.atan2(ax, -ay))
            return pitch, roll
        except Exception:
            # IMU is optional; never let a missing/locked motion module break capture.
            if self._imu_pipe is not None:
                try:
                    self._imu_pipe.stop()
                except Exception:
                    pass
                self._imu_pipe = None
            return None

    def capture_image(self, camera_fov=69, center_angle=0, navigation_mode="normal"):
        if self.camera is None:
            self._connect()
        frame = self.camera.read()  # BGR HxWx3 (color_mode=BGR)
        frame = basic_augmentation(frame, h_fov=camera_fov, center_angle=center_angle, navigation_mode=navigation_mode)
        _, buffer = cv2.imencode('.jpg', frame)
        return buffer.tobytes()

    def capture_depth(self):
        """Latest depth map (H x W, uint16 depth in mm) or ``None`` if depth is disabled."""
        if not self.use_depth or self.camera is None:
            return None
        return self.camera.read_depth()

    def measure_distance_cm(self, patch_frac=0.15, percentile=20.0):
        """Distance (in cm) to whatever is in the CENTRAL patch of the depth frame.

        Samples a central patch (``patch_frac`` of width/height), drops invalid 0-mm
        readings, and returns a low percentile (biased toward the nearest surface, so a
        small object in front of a far wall wins) in centimetres. Returns ``None`` when
        depth is disabled or no valid pixels are found (too close/far/reflective).

        Meaningful only when the head looks FORWARD (NORMAL mode); in PRECISION mode the
        head is tilted down so the central patch is the floor, not the target.
        """
        import numpy as np

        depth = self.capture_depth()
        if depth is None:
            return None
        depth = np.asarray(depth)
        if depth.ndim == 3:  # some builds return H x W x 1/3
            depth = depth[..., 0]
        h, w = depth.shape[:2]
        ph, pw = max(1, int(h * patch_frac)), max(1, int(w * patch_frac))
        cy, cx = h // 2, w // 2
        patch = depth[cy - ph // 2: cy + ph // 2 + 1, cx - pw // 2: cx + pw // 2 + 1]
        valid = patch[patch > 0]
        if valid.size == 0:
            return None
        return float(np.percentile(valid, percentile)) / 10.0