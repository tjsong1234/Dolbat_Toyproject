"""Webots external supervisor and lockstep camera/ROS 2 controller."""
import hashlib
import math
import time

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from cv_bridge import CvBridge
from dolbat_core.runtime import Runtime
from dolbat_core.sim_camera import CameraModel
from dolbat_interfaces.msg import ControlFrame, PathFrame, PreprocessedFrame, VideoFrame
from dolbat_pipeline.common import frame_qos
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Header

from .motion import Vehicle
from .path_comparison import PathComparison
from .record import RunRecord, dashboard, planned_sliding
from .replay import write_sliding_replay
from .road import LANE_WIDTH_M, Road
from .world import Scene


VIEWS = ('chase', 'top', 'side', 'driver')
WINDOW = 'Dolbat | front camera and perception'


def simulation_stamp(sim_time):
    ns = round(sim_time * 1e9)
    return Time(sec=ns // 10**9, nanosec=ns % 10**9)


def camera_frame(device):
    pixels = device.getImage()
    if pixels is None:
        raise RuntimeError(f'Webots camera has no image: {device.getName()}')
    bgra = np.frombuffer(pixels, np.uint8).reshape(device.getHeight(), device.getWidth(), 4)
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)


class SimDriver(Node):
    def __init__(self):
        super().__init__('sim_driver')
        defaults = dict(track='fixed', seed=1, frames=0, mode='sync', view='chase',
                        output_dir='outputs/simulation', record=True, display=False, speed_mps=1.,
                        timeout_sec=30.)
        self.cfg = {k: self.declare_parameter(k, v).value for k, v in defaults.items()}
        if (self.cfg['view'] not in VIEWS or self.cfg['mode'] not in ('sync', 'realtime')
                or self.cfg['track'] not in ('fixed', 'procedural')
                or self.cfg['frames'] < 0 or self.cfg['seed'] < 0
                or not 0. < self.cfg['speed_mps'] <= 4.
                or not 0. < self.cfg['timeout_sec'] < math.inf):
            raise ValueError(f'Invalid simulation parameters: {self.cfg}')
        self.bridge = CvBridge()
        self.cam_model = CameraModel()
        self.runtime = Runtime(profile='simulation')
        self.video = self.create_publisher(VideoFrame, '/dolbat/video', frame_qos())
        self.clock_pub = self.create_publisher(Clock, '/clock', QoSProfile(
            depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.index = 0
        self.expected_stamp = None
        self.answers = {}
        self.required = {'control', 'path'}
        topics = [('control', ControlFrame, '/dolbat/control'), ('path', PathFrame, '/dolbat/path')]
        self.draw = self.cfg['record'] or self.cfg['display']
        if self.draw:
            topics += [('pre', PreprocessedFrame, '/dolbat/preprocessed'),
                       ('sliding', VideoFrame, '/dolbat/sliding_debug')]
            self.required.update(('pre', 'sliding'))
        for name, message_type, topic in topics:
            self.create_subscription(message_type, topic,
                                     lambda msg, key=name: self.receive(key, msg), frame_qos())

    def receive(self, key, msg):
        if msg.end_of_stream or self.expected_stamp is None:
            return
        if msg.frame_index != self.index or msg.header.stamp != self.expected_stamp:
            raise RuntimeError(f'{key} frame identity mismatch, expected frame {self.index}')
        if key in self.answers:
            raise RuntimeError(f'Duplicate {key} for frame {self.index}')
        self.answers[key] = msg
        if key == 'control':
            self.control_received = time.monotonic()

    def wait_for(self, predicate, context):
        deadline = time.monotonic() + self.cfg['timeout_sec']
        while not predicate():
            if not rclpy.ok():
                raise ExternalShutdownException()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'{context}; frame {self.index}, received {list(self.answers)}')
            rclpy.spin_once(self, timeout_sec=min(.1, remaining))

    def publish_camera(self, image, stamp, fps):
        header = Header(stamp=stamp, frame_id='dolbat_camera_optical')
        sensor = self.bridge.cv2_to_imgmsg(image, encoding='bgr8')
        sensor.header = header
        self.clock_pub.publish(Clock(clock=stamp))
        self.video.publish(VideoFrame(header=header, frame_index=self.index,
                                      source_fps=fps, image=sensor))

    def check_camera(self, camera):
        w, h = camera.getWidth(), camera.getHeight()
        if ((w, h) != (self.cam_model.width, self.cam_model.height)
                or not math.isclose(camera.getFov(), self.cam_model.hfov_rad, abs_tol=1e-6)):
            raise RuntimeError('Webots front camera settings differ from simulation calibration')

    def run(self):
        # Loaded only by the controller subprocess started with Webots' libraries.
        from controller import Supervisor
        robot = Supervisor()
        basic = round(robot.getBasicTimeStep())
        period = max(1, round(1000/(24*basic))) * basic
        dt, fps = period/1000., 1000./period
        road = Road(mode=self.cfg['track'], seed=self.cfg['seed'])
        scene = Scene(robot, road)
        camera = robot.getDevice('front_camera')
        camera.enable(period)
        self.check_camera(camera)
        selectable_camera = robot.getDevice('spectator_camera')
        fixed_cameras = {view: robot.getDevice(view + '_camera') for view in ('chase', 'top')}
        selectable_enabled = False
        if self.draw:
            for device in fixed_cameras.values():
                device.enable(period)
        keyboard = robot.getKeyboard()
        keyboard.enable(period)
        car = Vehicle()
        comparison_history = PathComparison(self.runtime.control_config.lookahead_m)
        view = self.cfg['view']
        archive = RunRecord(self.cfg['output_dir'], fps, dict(
            self.cfg, comparison_lookahead_m=self.runtime.control_config.lookahead_m))
        completed = False
        start_wall = time.monotonic()
        start_sim = robot.getTime()
        sim_s = 0.
        try:
            if self.cfg['display']:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW, 1280, 640)
            self.wait_for(lambda: self.video.get_subscription_count() > 0
                          and self.count_publishers('/dolbat/control') > 0, 'Pipeline discovery timed out')
            start_wall = time.monotonic()
            self.get_logger().info(f"Camera {fps:.3f} Hz, {view} view; Webots keys 1/2/3/4 change view")
            while rclpy.ok() and (self.cfg['frames'] == 0 or self.index < self.cfg['frames']):
                step_start = time.monotonic()
                key = keyboard.getKey()
                if key in (ord('q'), ord('Q'), 27):
                    break
                if ord('1') <= key <= ord('4'):
                    view = VIEWS[key - ord('1')]
                # Chase and top recordings have permanent camera mounts. Only
                # side/driver need an additional sensor for the selectable movie.
                need_selectable = self.cfg['record'] and view not in fixed_cameras
                if need_selectable != selectable_enabled:
                    if need_selectable:
                        selectable_camera.enable(period)
                    else:
                        selectable_camera.disable()
                    selectable_enabled = need_selectable
                lateral = scene.update(car.x, car.y, car.yaw, car.steering, car.distance, view=view)
                if robot.step(period) == -1:
                    if self.cfg['frames']:
                        raise RuntimeError(f'Webots closed before completing frame {self.index}')
                    break
                stamp = simulation_stamp(robot.getTime())
                sim_s = robot.getTime() - start_sim
                raw = camera_frame(camera)
                outside = int(abs(lateral) > LANE_WIDTH_M*.5)
                _, _, road_yaw = road.project(car.x, car.y)
                render_ms = 1000. * (time.monotonic() - step_start)
                self.expected_stamp = stamp
                self.answers.clear()
                sent = time.monotonic()
                self.publish_camera(raw, stamp, fps)
                self.wait_for(lambda: self.required <= self.answers.keys(), 'Pipeline response timed out')
                control, path = self.answers['control'], self.answers['path']
                valid = bool(control.valid and math.isfinite(control.steering_rad) and len(path.path_bev_cm))
                steering = float(control.steering_rad) if valid else None
                rear_plan = self.runtime.rear_path(np.asarray(path.path_bev_cm).reshape(-1, 2))
                comparison = comparison_history.update(
                    self.index, sim_s, car.distance, car.x, car.y, car.yaw, rear_plan)
                foot = comparison.foot_world
                # Pose and sensor data are from the same tick. Applied steering is
                # the command that moves this pose to the next camera sample.
                row = dict(frame=self.index, sim_s=sim_s, wall_s=time.monotonic()-start_wall,
                           x_m=car.x, y_m=car.y, yaw_rad=car.yaw, speed_mps=car.speed,
                           distance_m=car.distance, requested_steering_rad=steering,
                           valid=int(valid), control_status=control.status, perception_status=path.perception_status,
                           path_status=path.status, lateral_error_m=lateral, outside_lane=outside,
                           control_latency_ms=(self.control_received-sent)*1000., render_step_ms=render_ms,
                           camera_blake2b=hashlib.blake2b(raw, digest_size=12).hexdigest(),
                           heading_error_rad=math.remainder(car.yaw-road_yaw, 2*math.pi),
                           target_x_m=control.target_x_m if valid else None,
                           target_y_m=control.target_y_m if valid else None,
                           plan_reference_frame=comparison.reference_frame,
                           plan_reference_time_s=comparison.reference_time_s,
                           plan_reference_age_m=comparison.reference_age_m,
                           plan_foot_x_m=foot[0] if foot is not None else None,
                           plan_foot_y_m=foot[1] if foot is not None else None,
                           plan_error_cm=(comparison.signed_error_m * 100
                                          if comparison.signed_error_m is not None else None))
                car.advance(steering, self.cfg['speed_mps'], dt, self.runtime.control_config.wheelbase_m)
                row['steering_rad'] = car.steering
                encode_start = time.monotonic()
                leave = False
                if self.draw:
                    chase = camera_frame(fixed_cameras['chase'])
                    top = camera_frame(fixed_cameras['top'])
                    binary = self.bridge.imgmsg_to_cv2(self.answers['pre'].binary, 'mono8')
                    sliding = self.bridge.imgmsg_to_cv2(self.answers['sliding'].image, 'bgr8')
                    planned = planned_sliding(sliding, path, self.runtime)
                    dash = dashboard(raw, chase, binary, planned, path, control,
                                     self.runtime, self.cam_model, row, top=top, comparison=comparison)
                    if self.cfg['record']:
                        archive.save_plan(self.index, rear_plan)
                        selected = camera_frame(selectable_camera) if selectable_enabled else (
                            chase if view == 'chase' else top)
                        archive.video('camera', raw)
                        archive.video('spectator', selected)
                        archive.video('spectator_chase', chase)
                        archive.video('spectator_top', top)
                        archive.video('diagnostic', dash)
                        archive.video('_sliding_plan', planned)
                    if self.cfg['display']:
                        cv2.imshow(WINDOW, dash)
                        button = cv2.waitKey(1) & 0xff
                        leave = (button in (ord('q'), ord('Q'), 27)
                                 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1)
                        if ord('1') <= button <= ord('4'):
                            view = VIEWS[button - ord('1')]
                row['encoding_ms'] = 1000.*(time.monotonic()-encode_start)
                archive.append(row)
                if (self.index + 1) % 240 == 0:
                    self.get_logger().info(
                        f"Frame {self.index + 1}, distance {car.distance:.2f} m, "
                        f"valid {archive.valid}/{archive.frames}")
                robot.setLabel(0, f"{view}   {row['speed_mps']:.2f} m/s   "
                               f"{math.degrees(car.steering):+.1f} deg   {path.perception_status}",
                               .02, .02, .045, 0xFFFFFF, 0., 'Arial')
                self.index += 1
                self.expected_stamp = None
                if leave:
                    break
                if self.cfg['mode'] == 'realtime':
                    time.sleep(max(0., start_wall + self.index * dt - time.monotonic()))
            completed = self.cfg['frames'] == 0 or self.index == self.cfg['frames']
            if not completed:
                raise RuntimeError(f"Stopped after {self.index} of {self.cfg['frames']} requested frames")
        except (KeyboardInterrupt, ExternalShutdownException):
            completed = self.cfg['frames'] == 0 and self.index > 0
            raise
        finally:
            try:
                archive.finish(completed, time.monotonic()-start_wall, sim_s)
                if completed and self.cfg['record'] and archive.frames:
                    write_sliding_replay(archive.root, archive.fps, self.runtime.mapping,
                                         self.runtime.translation, archive.frames)
            finally:
                if self.cfg['display']:
                    cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SimDriver()
        node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
