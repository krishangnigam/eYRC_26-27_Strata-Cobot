#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 4A of StrataCobot (SC) Theme (eYRC 2026-27): Task 1A on
*  the real RealSense camera in the e-Yantra lab, reached through Remote Labs.
*
*****************************************************************************************
'''

# Team ID:          6494
# Author List:      Krishang Nigam, Harshil Jayswal, Masum Pancholi, Divy Vaghasiya
# Filename:         task4a.py
# Functions:
#                     detect_ores, quat_rotate, ore_tf.__init__, ore_tf.depthimagecb,
#                     ore_tf.colorimagecb, ore_tf.caminfocb, ore_tf._on_mouse,
#                     ore_tf._camera_to_base, ore_tf._face_depth, ore_tf._match,
#                     ore_tf._select_ores, ore_tf.process_image, ore_tf.publish_ores, ore_tf._show, main
# Nodes:
#                     Publishing Topics  - [ /tf ]
#                     Subscribing Topics - [ /camera/camera/color/image_raw,
#                                           /camera/camera/aligned_depth_to_color/image_raw,
#                                           /camera/camera/color/camera_info, /tf_static ]
#
# Usage, in a Remote Labs slot (or at home on a recorded bag):
#                     ros2 run algorithms task4a.py
#                     ros2 launch algorithms task4A.launch.py
#
# What changed from our Task 1A node, for the real camera:
#   * use_sim_time is a parameter, off by default. The lab has no /clock; with it on the
#     timers never fire and nothing is published.
#   * Colour bounds are wider, and every blob must also look like an ore face (size, fill,
#     shape), because room lighting spreads one ore over a range of colours and the arena
#     has tape and cables on it.
#   * Depth is the median over the whole coloured face, not a small square at its centre,
#     and each ore's position is the median of its last TRACK_HISTORY positions: real depth
#     is noisy, worst at the edges.
#   * Ores are tracked in base_link (metres), not in pixels, and their transforms are
#     published by a separate, faster timer so they never go stale.
#   * The camera -> base_link transform is applied with plain numpy (no tf2_geometry_msgs),
#     so the node needs only what the lab workspace has installed.


################### IMPORT MODULES #######################

import os
import sys
import math
from collections import deque

import cv2
import numpy as np
import rclpy
import tf2_ros
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from rclpy.executors import ExternalShutdownException
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image


##################### TASK CONSTANTS #######################

ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']

color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

base_frame = 'base_link'

# HSV bounds (OpenCV: H 0-179). Wider than in simulation; TUNE THESE ON A RECORDED BAG.
# Click a pixel in the window to print its HSV in the terminal.
color_bounds = {
    'azurite_ore':    [(np.array([92, 90, 50]),  np.array([130, 255, 255]))],
    'malachite_ore':  [(np.array([40, 80, 40]),  np.array([90, 255, 255]))],
    # orange sits at the low end of the hue circle; a second band catches red-orange
    'vanadinite_ore': [(np.array([0, 110, 90]),  np.array([20, 255, 255])),
                       (np.array([172, 110, 90]), np.array([179, 255, 255]))],
}

# What an ore face looks like in the image. Areas are fractions of the image area, so the
# same values work at 640x480 and 1280x720.
min_area_frac = 0.00005          # smallest face
max_area_frac = 0.01             # largest face (rejects big tape or posters)
min_fill_ratio = 0.55            # contour area / its min-area rectangle
max_aspect_ratio = 3.0           # long side / short side of that rectangle

# Optional region of interest in the image, as fractions (x0, y0, x1, y1). Full frame by
# default; narrow it once the arena's place in the real image is known.
roi_frac = (0.0, 0.0, 1.0, 1.0)

# Where an ore may be, in base_link (metres). Anything outside is not an ore on the arena.
workspace_x = (-1.3, 1.3)
workspace_y = (-1.3, 1.3)
workspace_z = (-0.50, 0.30)          # wide until the real arena height is known from a bag

# Tracking in base_link.
match_dist_m = 0.06              # a detection this close to a track is that track
confirm_hits = 4                 # detections before a track is published
max_tracks_per_type = 2          # two ores of each kind are published
max_candidates_per_type = 6      # but this many candidates are tracked, so a look-alike
                                 # (a marker, tape) cannot take an ore's place
plane_tol_m = 0.03               # published ores lie within this of the ores' common height
stale_misses = 50                # a candidate unseen for this many frames (10 s) is dropped
track_history = 25               # positions kept per track; their median is published
min_depth_pixels = 15            # valid depth pixels needed inside a face

depth_min_m = 0.2                # RealSense readings outside this are ignored
depth_max_m = 3.0

process_period_s = 0.2           # image processing
publish_period_s = 0.1           # transform publishing

window_name = 'Task 4A - Ore Detection'


##################### FUNCTION DEFINITION #######################

def detect_ores(image):
    '''
    Description:    Finds the coloured ore faces in a colour image.

    Args:
        image           (ndarray):  BGR colour image

    Returns:
        detections      (list):     one dict per face: type, centre pixel (cX, cY),
                                    contour, and its area / fill / aspect for the logs
    '''
    detections = []
    height, width = image.shape[:2]
    image_area = float(height * width)
    x0, y0 = int(roi_frac[0] * width), int(roi_frac[1] * height)
    x1, y1 = int(roi_frac[2] * width), int(roi_frac[3] * height)

    hsv = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV)
    kernel = np.ones((3, 3), np.uint8)

    for ore_type in ore_types:
        mask = np.zeros((height, width), np.uint8)
        for lower, upper in color_bounds[ore_type]:
            mask |= cv2.inRange(hsv, lower, upper)
        roi_mask = np.zeros_like(mask)
        roi_mask[y0:y1, x0:x1] = 255
        mask &= roi_mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)    # speckle
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)   # small holes

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not min_area_frac * image_area <= area <= max_area_frac * image_area:
                continue
            (_, _), (rect_w, rect_h), _ = cv2.minAreaRect(contour)
            if min(rect_w, rect_h) < 1.0:
                continue
            fill = area / (rect_w * rect_h)
            aspect = max(rect_w, rect_h) / min(rect_w, rect_h)
            if fill < min_fill_ratio or aspect > max_aspect_ratio:
                continue
            moments = cv2.moments(contour)
            if moments['m00'] == 0:
                continue
            detections.append({
                'type': ore_type,
                'px': (moments['m10'] / moments['m00'], moments['m01'] / moments['m00']),
                'contour': contour,
                'area': area, 'fill': fill, 'aspect': aspect,
            })
    return detections


def quat_rotate(q, v):
    '''
    Description:    Rotates a vector by a unit quaternion.

    Args:
        q               (tuple):    (x, y, z, w)
        v               (ndarray):  3-vector

    Returns:
        rotated         (ndarray):  the rotated 3-vector
    '''
    qv = np.array(q[:3])
    w = q[3]
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    '''
    ___CLASS___

    Description:    Detects the six ores with the real camera and broadcasts a transform
                    for each one, relative to base_link.
    '''

    def __init__(self):
        super().__init__('task4a_ore_tf')

        # Real hardware has no /clock. Pass use_sim_time:=true only for a simulation test.
        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', False)
        self.declare_parameter('show_window', True)
        self.show_window = bool(self.get_parameter('show_window').value)
        if self.show_window and not os.environ.get('DISPLAY'):
            # Without a display (the Remote Labs run bar, an evaluation) Qt aborts the whole
            # process when a window opens, before any transform is published.
            self.get_logger().warn('No DISPLAY: running without the detection window')
            self.show_window = False

        # Best-effort subscriptions receive from a camera publishing either best-effort or
        # reliable; a reliable subscription would get nothing from a best-effort camera.
        self.create_subscription(Image, color_topic, self.colorimagecb, qos_profile_sensor_data)
        self.create_subscription(Image, depth_topic, self.depthimagecb, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, qos_profile_sensor_data)

        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.buffer.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)

        self.cv_image = None
        self.color_header = None
        self.depth_image = None
        self.cam_info = None
        self.cam_to_base = None         # (translation, quaternion) of the camera in base_link

        # Per ore type, up to two tracks: id, history (deque of points), hits, confirmed
        self.ore_tracks = {ore_type: [] for ore_type in ore_types}
        self.last_detections = []
        self.frames_processed = 0

        if self.show_window:
            try:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, 800, 600)
                cv2.setMouseCallback(window_name, self._on_mouse)
            except cv2.error as exc:
                self.get_logger().warn(f'No display for the window ({exc}); running without it')
                self.show_window = False

        self.create_timer(process_period_s, self.process_image)
        self.create_timer(publish_period_s, self.publish_ores)
        self.get_logger().info('Task 4A node started: waiting for the camera and its transform')


    def depthimagecb(self, data):
        try:
            depth = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        except CvBridgeError as exc:
            self.get_logger().error(f'depthimagecb: {exc}')
            return
        depth = depth.astype(np.float32)
        if data.encoding in ('16UC1', 'mono16'):
            depth /= 1000.0                     # RealSense: millimetres
        self.depth_image = depth


    def colorimagecb(self, data):
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')
            self.color_header = data.header
        except CvBridgeError as exc:
            self.get_logger().error(f'colorimagecb: {exc}')


    def caminfocb(self, data):
        self.cam_info = data                    # the real camera's intrinsics, read at run time


    def _on_mouse(self, event, x, y, flags, param):
        '''
        Description:    Tuning helper: a click prints the pixel's HSV and its depth.
        '''
        if event != cv2.EVENT_LBUTTONDOWN or self.cv_image is None:
            return
        if not (0 <= y < self.cv_image.shape[0] and 0 <= x < self.cv_image.shape[1]):
            return
        h, s, v = cv2.cvtColor(self.cv_image, cv2.COLOR_BGR2HSV)[y, x]
        depth = None
        if self.depth_image is not None and self.depth_image.shape[:2] == self.cv_image.shape[:2]:
            depth = float(self.depth_image[y, x])
        self.get_logger().info(f'Clicked ({x},{y}): HSV=({int(h)},{int(s)},{int(v)}) depth={depth}')


    def _camera_to_base(self, frame_id):
        '''
        Description:    Looks up (once) the static transform from the camera's optical frame
                        to base_link.

        Returns:
            found           (bool):     True when the transform is known
        '''
        if self.cam_to_base is not None:
            return True
        try:
            tf = self.tf_buffer.lookup_transform(base_frame, frame_id, Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return False
        t, r = tf.transform.translation, tf.transform.rotation
        self.cam_to_base = (np.array([t.x, t.y, t.z]), (r.x, r.y, r.z, r.w))
        self.get_logger().info(f'Camera in {base_frame}: ({t.x:.3f}, {t.y:.3f}, {t.z:.3f})')
        return True


    def _face_depth(self, contour):
        '''
        Description:    Median depth over the coloured face, eroded a little so the noisy
                        edges are left out, and the pixel it belongs to.

        Returns:
            reading         (tuple):    (u, v, depth_m), or None without enough valid depth
        '''
        mask = np.zeros(self.depth_image.shape[:2], np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
        eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=2)
        if cv2.countNonZero(eroded) >= min_depth_pixels:
            mask = eroded
        values = self.depth_image[mask > 0]
        good = values[np.isfinite(values) & (values > depth_min_m) & (values < depth_max_m)]
        if good.size < min_depth_pixels:
            return None
        rows, cols = np.nonzero(mask)
        return float(cols.mean()), float(rows.mean()), float(np.median(good))


    def _match(self, ore_type, points):
        '''
        Description:    Matches this frame's points for one ore type to its tracks, nearest
                        first, and starts tracks for the rest while fewer than two exist.

        Args:
            ore_type        (str):      the ore type
            points          (list):     (x, y, z) positions in base_link
        '''
        tracks = self.ore_tracks[ore_type]
        pairs = []
        for ti, track in enumerate(tracks):
            centre = np.median(np.array(track['history']), axis=0)
            for pi, point in enumerate(points):
                distance = float(np.linalg.norm(centre - np.array(point)))
                if distance <= match_dist_m:
                    pairs.append((distance, ti, pi))
        pairs.sort()
        used_tracks, used_points = set(), set()
        for _, ti, pi in pairs:
            if ti in used_tracks or pi in used_points:
                continue
            used_tracks.add(ti)
            used_points.add(pi)
            tracks[ti]['history'].append(points[pi])
            tracks[ti]['hits'] += 1
            tracks[ti]['misses'] = 0

        for ti, track in enumerate(tracks):
            if ti not in used_tracks:
                track['misses'] += 1
        # An unconfirmed track that keeps disappearing was noise; a confirmed one long unseen is gone
        tracks[:] = [t for t in tracks
                     if (t['misses'] <= 3) or (t['confirmed'] and t['misses'] <= stale_misses)]

        for pi, point in enumerate(points):
            if pi in used_points or len(tracks) >= max_candidates_per_type:
                continue
            tracks.append({'history': deque([point], maxlen=track_history),
                           'hits': 1, 'misses': 0, 'confirmed': False, 'id': None})

        for track in tracks:
            if not track['confirmed'] and track['hits'] >= confirm_hits:
                track['confirmed'] = True


    def _select_ores(self):
        '''
        Description:    Chooses, for each ore type, the two candidates that are published.
                        Every ore lies on the same surface, so candidates are kept only when
                        their height is within plane_tol_m of the median height of all
                        confirmed candidates; among those, the ones already published stay,
                        and the most often seen fill the rest. Of two newly chosen ores, the
                        one with the smaller y in base_link is number 1; a number, once given,
                        stays with its ore.
        '''
        def centre(track):
            return np.median(np.array(track['history']), axis=0)

        heights = [float(centre(t)[2]) for ore_type in ore_types
                   for t in self.ore_tracks[ore_type] if t['confirmed']]
        if not heights:
            return
        plane_z = float(np.median(heights))

        for ore_type in ore_types:
            confirmed = [t for t in self.ore_tracks[ore_type] if t['confirmed']]
            on_plane = [t for t in confirmed if abs(float(centre(t)[2]) - plane_z) <= plane_tol_m]
            keep = [t for t in on_plane if t['id'] is not None]
            rest = sorted((t for t in on_plane if t['id'] is None), key=lambda t: -t['hits'])
            chosen = (keep + rest)[:max_tracks_per_type]

            for track in confirmed:
                if track not in chosen and track['id'] is not None:
                    point = centre(track)
                    self.get_logger().warn(f'{ore_type}_{track["id"]} dropped: at '
                                           f'({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f}), '
                                           f'off the ores\' height {plane_z:.3f}')
                    track['id'] = None
            taken = {t['id'] for t in chosen if t['id'] is not None}
            new = sorted((t for t in chosen if t['id'] is None), key=lambda t: float(centre(t)[1]))
            for track in new:
                track['id'] = 1 if 1 not in taken else 2
                taken.add(track['id'])
                point = centre(track)
                self.get_logger().info(f'{ore_type}_{track["id"]} confirmed at '
                                       f'({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f})')


    def process_image(self):
        '''
        Description:    Timer: detects the ore faces, places each one in base_link and
                        updates the tracks.
        '''
        if self.cv_image is None or self.depth_image is None or self.cam_info is None:
            return
        if self.depth_image.shape[:2] != self.cv_image.shape[:2]:
            self.get_logger().warn('Depth and colour images differ in size: is the depth aligned?',
                                   throttle_duration_sec=5.0)
            return
        if not self._camera_to_base(self.color_header.frame_id):
            self.get_logger().warn(f'No transform {self.color_header.frame_id} -> {base_frame} yet',
                                   throttle_duration_sec=5.0)
            return

        fx, fy = float(self.cam_info.k[0]), float(self.cam_info.k[4])
        cx, cy = float(self.cam_info.k[2]), float(self.cam_info.k[5])
        translation, rotation = self.cam_to_base

        frame = self.cv_image.copy()
        detections = detect_ores(frame)
        points_by_type = {ore_type: [] for ore_type in ore_types}
        for det in detections:
            reading = self._face_depth(det['contour'])
            det['point'] = None
            if reading is None:
                continue
            u, v, depth = reading
            in_camera = np.array([(u - cx) * depth / fx, (v - cy) * depth / fy, depth])
            point = translation + quat_rotate(rotation, in_camera)
            if not (workspace_x[0] <= point[0] <= workspace_x[1]
                    and workspace_y[0] <= point[1] <= workspace_y[1]
                    and workspace_z[0] <= point[2] <= workspace_z[1]):
                continue
            det['point'] = tuple(float(c) for c in point)
            points_by_type[det['type']].append(det['point'])

        for ore_type in ore_types:
            self._match(ore_type, points_by_type[ore_type])
        self._select_ores()

        self.last_detections = detections
        self.frames_processed += 1
        if self.frames_processed % 25 == 0:
            counts = {t: sum(1 for k in self.ore_tracks[t] if k['id'] is not None) for t in ore_types}
            self.get_logger().info(f'Faces this frame: {len(detections)}; confirmed: {counts}')
        if self.show_window:
            self._show(frame, detections)


    def publish_ores(self):
        '''
        Description:    Timer: publishes every confirmed ore at the median of its recent
                        positions, continuously, as the task requires.
        '''
        stamp = self.get_clock().now().to_msg()
        for ore_type in ore_types:
            for track in self.ore_tracks[ore_type]:
                if not track['confirmed'] or track['id'] is None:
                    continue
                x, y, z = np.median(np.array(track['history']), axis=0)
                t = TransformStamped()
                t.header.stamp = stamp
                t.header.frame_id = base_frame
                t.child_frame_id = f'{ore_type}_{track["id"]}'
                t.transform.translation.x = float(x)
                t.transform.translation.y = float(y)
                t.transform.translation.z = float(z)
                t.transform.rotation.w = 1.0
                self.br.sendTransform(t)


    def _show(self, frame, detections):
        '''
        Description:    Draws every face found (grey: rejected by position, yellow: candidate)
                        and every confirmed ore (green, with its name). 's' saves the image.
        '''
        for det in detections:
            colour = (0, 255, 255) if det['point'] is not None else (128, 128, 128)
            cv2.drawContours(frame, [det['contour']], -1, colour, 1)
        for ore_type in ore_types:
            for track in self.ore_tracks[ore_type]:
                if not track['confirmed'] or track['id'] is None:
                    continue
                near = [d for d in detections if d['type'] == ore_type and d['point'] is not None]
                if not near:
                    continue
                centre = np.median(np.array(track['history']), axis=0)
                best = min(near, key=lambda d: np.linalg.norm(np.array(d['point']) - centre))
                u, v = int(best['px'][0]), int(best['px'][1])
                cv2.circle(frame, (u, v), 14, (0, 255, 0), 2)
                cv2.putText(frame, f'{ore_type}_{track["id"]}', (u + 10, max(v - 8, 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            cv2.imwrite('SC#6494_task4A_detection.png', frame)
            self.get_logger().info('Saved SC#6494_task4A_detection.png')


##################### FUNCTION DEFINITION #######################

def main():
    rclpy.init(args=sys.argv)
    node = ore_tf()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass                                    # Ctrl+C, or the Remote Labs Stop button
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
