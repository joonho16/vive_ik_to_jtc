#!/usr/bin/env python3
import math, time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.time import Time
from rclpy.duration import Duration as RclpyDuration

from geometry_msgs.msg import PoseStamped
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import Constraints, JointConstraint
from sensor_msgs.msg import JointState
from builtin_interfaces.msg import Duration

import tf2_ros

MOVEIT_ERROR_MAP = {
    -1: "FAILURE",
    1: "SUCCESS",
    2: "PLANNING_FAILED",
    3: "INVALID_MOTION_PLAN",
    4: "MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE",
    5: "CONTROL_FAILED",
    6: "UNABLE_TO_AQUIRE_SENSOR_DATA",
    7: "TIMED_OUT",
    8: "PREEMPTED",
    9: "START_STATE_IN_COLLISION",
    10: "START_STATE_VIOLATES_PATH_CONSTRAINTS",
    11: "GOAL_IN_COLLISION",
    12: "GOAL_VIOLATES_PATH_CONSTRAINTS",
    13: "GOAL_CONSTRAINTS_VIOLATED",
    14: "INVALID_GROUP_NAME",
    15: "INVALID_GOAL_CONSTRAINTS",
    16: "INVALID_ROBOT_STATE",
    17: "INVALID_LINK_NAME",
    18: "INVALID_OBJECT_NAME",
    19: "FRAME_TRANSFORM_FAILURE",
    20: "COLLISION_CHECKING_UNAVAILABLE",
    21: "ROBOT_STATE_STALE",
    22: "SENSOR_INFO_STALE",
    23: "NO_IK_SOLUTION"
}

def quat_conj(q):  # (x,y,z,w)
    x,y,z,w = q; return (-x,-y,-z,w)

def quat_mul(q1, q2):
    x1,y1,z1,w1 = q1; x2,y2,z2,w2 = q2
    return (
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    )

def quat_norm(q):
    x,y,z,w = q
    n = math.sqrt(x*x+y*y+z*z+w*w) or 1.0
    return (x/n, y/n, z/n, w/n)

def quat_rotate_vec(q, v):
    # Rotate vector v by quaternion q: v' = q * v * q*
    x,y,z,w = quat_norm(q)
    vx,vy,vz = v
    # optimized formula
    t2  =  w*x; t3  =  w*y; t4  =  w*z
    t5  = -x*x; t6  =  x*y; t7  =  x*z
    t8  = -y*y; t9  =  y*z; t1  = -z*z
    rx = 2*((t8 + t1)*vx + (t6 - t4)*vy + (t3 + t7)*vz) + vx
    ry = 2*((t4 + t6)*vx + (t5 + t1)*vy + (t9 - t2)*vz) + vy
    rz = 2*((t7 - t3)*vx + (t2 + t9)*vy + (t5 + t8)*vz) + vz
    return (rx, ry, rz)

def quat_to_rpy(q):
    x, y, z, w = q
    # roll (x)
    sinr_cosp = 2*(w*x + y*z)
    cosr_cosp = 1 - 2*(x*x + y*y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    # pitch (y)
    sinp = 2*(w*y - z*x)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi/2, sinp)
    else:
        pitch = math.asin(sinp)
    # yaw (z)
    siny_cosp = 2*(w*z + x*y)
    cosy_cosp = 1 - 2*(y*y + z*z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw

def rpy_to_quat(r, p, y):
    cr = math.cos(r/2); sr = math.sin(r/2)
    cp = math.cos(p/2); sp = math.sin(p/2)
    cy = math.cos(y/2); sy = math.sin(y/2)
    # ZYX intrinsic
    w = cr*cp*cy + sr*sp*sy
    x = sr*cp*cy - cr*sp*sy
    yq = cr*sp*cy + sr*cp*sy
    z = cr*cp*sy - sr*sp*cy
    return (x, yq, z, w)

class ViveIKToJTC(Node):
    def __init__(self):
        super().__init__('vive_ik_to_jtc')

        # ---- Parameters ----
        self.declare_parameter('force_base_link_frame', True)
        self.declare_parameter('group_name', 'manipulator')
        self.declare_parameter('ik_service', '/compute_ik')
        self.declare_parameter('traj_topic', '/joint_trajectory_controller/joint_trajectory')
        self.declare_parameter('tracker_topic', '/tracker/pose')
        self.declare_parameter('reach_time', 0.12)          # [s]
        self.declare_parameter('avoid_collisions', False)
        self.declare_parameter('ik_timeout_ms', 200)        # [ms]
        self.declare_parameter('ik_link_name', '')          # e.g. 'tool_frame'
        self.declare_parameter('joint_names', [
            'joint_1','joint_2','joint_3','joint_4','joint_5','joint_6','joint_7'
        ])
        self.declare_parameter('max_rate_hz', 50.0)
        self.declare_parameter('debug_verbose', True)

        # Stabilizers
        self.declare_parameter('min_pos_step', 0.01)        # [m]
        self.declare_parameter('min_yaw_step', 0.035)       # [rad] ≈2°
        self.declare_parameter('pos_alpha', 0.7)            # LPF
        self.declare_parameter('deadband', 0.002)           # [m]
        self.declare_parameter('max_joint_step', 0.03)      # [rad/frame]
        self.declare_parameter('use_orientation', False)    # track orientation

        # Zeroing
        self.declare_parameter('zero_on_start', True)

        # Orientation sign/offset (for axis flip & trimming)
        self.declare_parameter('roll_sign',  1.0)
        self.declare_parameter('pitch_sign', 1.0)
        self.declare_parameter('yaw_sign',   1.0)
        self.declare_parameter('roll_offset_deg',  0.0)
        self.declare_parameter('pitch_offset_deg', 0.0)
        self.declare_parameter('yaw_offset_deg',   0.0)

        # ---- Fetch params ----
        self.force_base_link_frame = bool(self.get_parameter('force_base_link_frame').value)
        self.group_name      = self.get_parameter('group_name').get_parameter_value().string_value
        self.ik_service      = self.get_parameter('ik_service').get_parameter_value().string_value
        self.traj_topic      = self.get_parameter('traj_topic').get_parameter_value().string_value
        self.tracker_topic   = self.get_parameter('tracker_topic').get_parameter_value().string_value
        self.reach_time      = float(self.get_parameter('reach_time').value)
        self.avoid_collisions= bool(self.get_parameter('avoid_collisions').value)
        self.ik_timeout_ms   = int(self.get_parameter('ik_timeout_ms').value)
        self.ik_link_name    = self.get_parameter('ik_link_name').get_parameter_value().string_value
        self.joint_names     = [str(x) for x in self.get_parameter('joint_names').value]
        self.max_rate_hz     = float(self.get_parameter('max_rate_hz').value)
        self.debug_verbose   = bool(self.get_parameter('debug_verbose').value)

        self.min_pos_step    = float(self.get_parameter('min_pos_step').value)
        self.min_yaw_step    = float(self.get_parameter('min_yaw_step').value)
        self.pos_alpha       = float(self.get_parameter('pos_alpha').value)
        self.deadband        = float(self.get_parameter('deadband').value)
        self.max_joint_step  = float(self.get_parameter('max_joint_step').value)
        self.use_orientation = bool(self.get_parameter('use_orientation').value)
        self.zero_on_start   = bool(self.get_parameter('zero_on_start').value)

        # RPY sign/offset load
        self.roll_sign  = float(self.get_parameter('roll_sign').value)
        self.pitch_sign = float(self.get_parameter('pitch_sign').value)
        self.yaw_sign   = float(self.get_parameter('yaw_sign').value)
        self.roll_off   = math.radians(float(self.get_parameter('roll_offset_deg').value))
        self.pitch_off  = math.radians(float(self.get_parameter('pitch_offset_deg').value))
        self.yaw_off    = math.radians(float(self.get_parameter('yaw_offset_deg').value))

        # Frames
        self.base_frame = 'base_link'
        self.tip_link = self.ik_link_name if self.ik_link_name else 'tool_frame'

        # Zero origin state (tracker)
        self._have_zero = False
        self._p0 = (0.0, 0.0, 0.0)
        self._q0 = (0.0, 0.0, 0.0, 1.0)

        # EE zero absolute pose (in base)
        self._ee0_pos = None  # (x,y,z)
        self._ee0_quat = None # (x,y,z,w)

        # ---- TF2 buffer/listener ----
        self.tf_buffer = tf2_ros.Buffer(cache_time=RclpyDuration(seconds=5.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=True)

        # ---- QoS ----
        sensor_qos = QoSProfile(depth=10)
        sensor_qos.reliability = QoSReliabilityPolicy.BEST_EFFORT
        sensor_qos.history = QoSHistoryPolicy.KEEP_LAST

        # ---- Callback group ----
        self.cb_group = ReentrantCallbackGroup()

        # ---- Comms ----
        self.pub = self.create_publisher(JointTrajectory, self.traj_topic, 10)
        self.sub_pose = self.create_subscription(
            PoseStamped, self.tracker_topic, self._pose_cb,
            qos_profile=sensor_qos, callback_group=self.cb_group
        )
        self.sub_js = self.create_subscription(
            JointState, '/joint_states', self._js_cb,
            qos_profile=sensor_qos, callback_group=self.cb_group
        )
        self.cli = self.create_client(GetPositionIK, self.ik_service, callback_group=self.cb_group)

        from std_srvs.srv import Trigger
        self._srv_reset = self.create_service(Trigger, '~/reset_zero', self._on_reset_zero)
        self.get_logger().info('Zeroing service ready: ' + self.get_name() + '/reset_zero')

        # ---- State ----
        self._last_js = None
        self._last_pub_t = 0.0
        self._ik_inflight = False

        self._last_pose = None          # (px_rel,py_rel,pz_rel,yaw_rel)
        self._filt_pos = None           # filtered (x_rel,y_rel,z_rel)
        self._last_q = None             # previous joint vector
        self._ik_sent_t = None

        if not self.cli.wait_for_service(timeout_sec=5.0):
            self.get_logger().warn(f'IK service not ready: {self.ik_service}')

        self.get_logger().info(
            f'ViveIKToJTC up: tracker={self.tracker_topic}, ik={self.ik_service}, '
            f'out={self.traj_topic}, group={self.group_name}, tip={self.tip_link}'
        )

    def _on_reset_zero(self, req, resp):
        self._have_zero = False
        resp.success = True
        resp.message = 'Zero origin will be captured on next pose.'
        return resp

    # Cache current joint state for IK seed
    def _js_cb(self, msg: JointState):
        self._last_js = msg

    def _pose_cb(self, pose_msg: PoseStamped):
        # /joint_states 아직이면 대기
        if self._last_js is None:
            if self.debug_verbose: self.get_logger().debug('SKIP: no /joint_states yet')
            return

        # Rate limit
        now = time.time()
        if self.max_rate_hz > 0.0 and (now - self._last_pub_t) < (1.0 / self.max_rate_hz):
            if self.debug_verbose: self.get_logger().debug('SKIP: rate limit')
            return

        if not self.cli.service_is_ready():
            if self.debug_verbose: self.get_logger().debug('SKIP: IK service not ready')
            return

        # 프레임 강제(임시). TF 정합되면 false로.
        if self.force_base_link_frame or not pose_msg.header.frame_id:
            pose_msg.header.frame_id = self.base_frame

        # --- 입력 포즈 (현재는 Vive->ROS 매핑을 외부에서 처리한다고 가정: x,y,z 그대로) ---
        px, py, pz = pose_msg.pose.position.x, pose_msg.pose.position.y, pose_msg.pose.position.z

        # 현재 입력 쿼터니언
        qx, qy, qz, qw = (pose_msg.pose.orientation.x,
                          pose_msg.pose.orientation.y,
                          pose_msg.pose.orientation.z,
                          pose_msg.pose.orientation.w)
        q_curr = (qx, qy, qz, qw)

        # 입력 NaN 체크
        if any(v != v for v in [px, py, pz, qx, qy, qz, qw]):
            self.get_logger().error('INPUT_BAD: NaN in target pose')
            return

        # ---- Zeroing ----
        if self.zero_on_start and not self._have_zero:
            self._p0 = (px, py, pz)
            self._q0 = q_curr
            # EE 현재 절대 포즈 저장 (base->tip)
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.base_frame, self.tip_link, Time(), timeout=RclpyDuration(seconds=0.5))
                t = tf.transform.translation
                r = tf.transform.rotation
                self._ee0_pos  = (t.x, t.y, t.z)
                self._ee0_quat = (r.x, r.y, r.z, r.w)
                if self.debug_verbose:
                    self.get_logger().info(
                        f'Zero captured: ee0_pos=({t.x:.3f},{t.y:.3f},{t.z:.3f}) tip={self.tip_link}')
            except Exception as e:
                self.get_logger().warn(
                    f'Zero capture TF lookup failed ({self.base_frame}->{self.tip_link}): {e}')
                self._ee0_pos  = (0.0,0.0,0.0)
                self._ee0_quat = (0.0,0.0,0.0,1.0)
            self._have_zero = True
            if self.debug_verbose: self.get_logger().debug('Zero captured (first pose)')
            return  # 첫 프레임 스킵

        # 상대 위치/자세 (tracker 기준)
        px_rel = px - self._p0[0]
        py_rel = py - self._p0[1]
        pz_rel = pz - self._p0[2]
        q_rel = quat_mul(quat_conj(self._q0), q_curr)

        # ---- RPY 부호/오프셋 보정 ----
        r, p, y = quat_to_rpy(q_rel)
        r = self.roll_sign  * r + self.roll_off
        p = self.pitch_sign * p + self.pitch_off
        y = self.yaw_sign   * y + self.yaw_off
        q_rel_fixed = rpy_to_quat(r, p, y)

        # 게이트용 yaw (상대자세 기준; 보정 후)
        yaw_rel = y

        # ---- 변화 게이트 (상대값 기준) ----
        if self._last_pose is None:
            self._last_pose = (px_rel, py_rel, pz_rel, yaw_rel)
        else:
            lpx, lpy, lpz, lyaw = self._last_pose
            if (abs(px_rel-lpx) < self.min_pos_step and
                abs(py_rel-lpy) < self.min_pos_step and
                abs(pz_rel-lpz) < self.min_pos_step and
                abs(yaw_rel-lyaw) < self.min_yaw_step):
                if self.debug_verbose: self.get_logger().debug('SKIP: gate threshold not met')
                return
            self._last_pose = (px_rel, py_rel, pz_rel, yaw_rel)

        # ---- LPF + 데드밴드 (상대값 기준) ----
        if self._filt_pos is None:
            self._filt_pos = (px_rel, py_rel, pz_rel)
        else:
            fx, fy, fz = self._filt_pos
            a = self.pos_alpha
            fx = a*fx + (1-a)*px_rel
            fy = a*fy + (1-a)*py_rel
            fz = a*fz + (1-a)*pz_rel
            if abs(fx - self._filt_pos[0]) < self.deadband: fx = self._filt_pos[0]
            if abs(fy - self._filt_pos[1]) < self.deadband: fy = self._filt_pos[1]
            if abs(fz - self._filt_pos[2]) < self.deadband: fz = self._filt_pos[2]
            self._filt_pos = (fx, fy, fz)

        # --- 합성: goal_abs = EE_zero * delta ---
        if self._ee0_pos is None or self._ee0_quat is None:
            if self.debug_verbose:
                self.get_logger().warn('EE zero pose not set; using base origin (may cause IK fail)')
            ee0_p = (0.0, 0.0, 0.0)
            ee0_q = (0.0, 0.0, 0.0, 1.0)
        else:
            ee0_p = self._ee0_pos
            ee0_q = self._ee0_quat

        dr = quat_rotate_vec(ee0_q, self._filt_pos)
        px_abs = ee0_p[0] + dr[0]
        py_abs = ee0_p[1] + dr[1]
        pz_abs = ee0_p[2] + dr[2]

        if self.use_orientation:
            q_abs = quat_mul(ee0_q, q_rel_fixed)
        else:
            q_abs = ee0_q

        # ---- IK target pose (absolute in base_link) ----
        pose_msg.pose.position.x = px_abs
        pose_msg.pose.position.y = py_abs
        pose_msg.pose.position.z = pz_abs
        pose_msg.pose.orientation.x = q_abs[0]
        pose_msg.pose.orientation.y = q_abs[1]
        pose_msg.pose.orientation.z = q_abs[2]
        pose_msg.pose.orientation.w = q_abs[3]

        # 이전 IK 처리 중이면 스킵
        if self._ik_inflight:
            if self.debug_verbose: self.get_logger().debug('SKIP: IK inflight')
            return

        # ---- Build IK request (non-blocking) ----
        req = GetPositionIK.Request()
        req.ik_request.group_name = self.group_name
        req.ik_request.pose_stamped = pose_msg
        req.ik_request.avoid_collisions = self.avoid_collisions
        req.ik_request.timeout = Duration(sec=0, nanosec=self.ik_timeout_ms * 1_000_000)
        if self.ik_link_name:
            req.ik_request.ik_link_name = self.ik_link_name

        # Seed with current joint state (유효성 검사)
        if self._last_js:
            if (len(self._last_js.name) != len(self._last_js.position)) or any(v != v for v in self._last_js.position):
                self.get_logger().error('SEED_BAD: joint_state name/position mismatch or NaN in seed')
            req.ik_request.robot_state.joint_state.name = list(self._last_js.name)
            req.ik_request.robot_state.joint_state.position = list(self._last_js.position)

        # Joint consistency constraints(직전 q 주변 ±0.3rad)
        req.ik_request.constraints = Constraints()
        if self._last_q is not None:
            for n, q0 in zip(self.joint_names, self._last_q):
                jc = JointConstraint()
                jc.joint_name = n
                jc.position = float(q0)
                jc.tolerance_above = 0.3
                jc.tolerance_below = 0.3
                jc.weight = 1.0
                req.ik_request.constraints.joint_constraints.append(jc)

        if self.debug_verbose:
            js_ok = (self._last_js is not None and len(self._last_js.name) == len(self._last_js.position))
            self.get_logger().info(
                f'IK_CALL group={self.group_name} link={self.ik_link_name or "<default eef>"} '
                f'avoid_collisions={self.avoid_collisions} timeout_ms={self.ik_timeout_ms} '
                f'frame={pose_msg.header.frame_id} pos=({pose_msg.pose.position.x:.3f},'
                f'{pose_msg.pose.position.y:.3f},{pose_msg.pose.position.z:.3f}) '
                f'ori=({pose_msg.pose.orientation.x:.3f},{pose_msg.pose.orientation.y:.3f},'
                f'{pose_msg.pose.orientation.z:.3f},{pose_msg.pose.orientation.w:.3f}) '
                f'seed_ok={js_ok} seed_n={len(self._last_js.name) if self._last_js else 0} '
                f'constraints={len(req.ik_request.constraints.joint_constraints)}'
            )

        self._ik_inflight = True
        self._ik_sent_t = time.time()
        fut = self.cli.call_async(req)
        fut.add_done_callback(self._on_ik_done)  # 비동기 완료 콜백

    def _on_ik_done(self, fut):
        lat_ms = (time.time() - (self._ik_sent_t or time.time())) * 1000.0
        try:
            res = fut.result()
        except Exception as e:
            self.get_logger().error(f'IK exception: {e}')
            self._ik_inflight = False
            return

        if res is None:
            self.get_logger().warn(f'IK_RESP: None (no result) lat={lat_ms:.1f}ms')
            self._ik_inflight = False
            return

        code = int(res.error_code.val)
        label = MOVEIT_ERROR_MAP.get(code, f'UNKNOWN({code})')

        if code != 1:
            hint = ''
            if code == 7:   hint = '→ increase ik_timeout_ms or reduce call rate / relax constraints'
            if code == 23:  hint = '→ unreachable/singular; relax orientation/position or widen joint constraints'
            if code in (11,12,13,9,10): hint = '→ collision/constraint; try avoid_collisions=False for test'
            if code == 19:  hint = '→ frame issue; confirm frame_id and transforms'
            js = res.solution.joint_state
            self.get_logger().warn(
                f'IK_RESP: {label}({code}) lat={lat_ms:.1f}ms joints={len(js.name)} {hint}'
            )
            self._ik_inflight = False
            return

        if self.debug_verbose:
            self.get_logger().info(f'IK_RESP: {label} lat={lat_ms:.1f}ms joints={len(res.solution.joint_state.name)}')

        # 이름→값 매핑 후 7개만 추출
        js = res.solution.joint_state
        name_to_pos = {n: p for n, p in zip(js.name, js.position)}
        try:
            qvec = [name_to_pos[n] for n in self.joint_names]
        except KeyError as e:
            self.get_logger().error(f'Joint name not in IK solution: {e}')
            self._ik_inflight = False
            return

        # 조인트 슬루 제한(프레임당 Δq 상한)
        if self._last_q is None:
            self._last_q = list(qvec)
        else:
            limited = []
            step = self.max_joint_step
            for qp, q in zip(self._last_q, qvec):
                dq = q - qp
                if dq >  step: q = qp + step
                if dq < -step: q = qp - step
                limited.append(q)
            qvec = limited
            self._last_q = list(qvec)

        # ---- Publish trajectory ----
        traj = JointTrajectory()
        traj.joint_names = self.joint_names
        pt = JointTrajectoryPoint()
        pt.positions = qvec
        sec = int(self.reach_time)
        nsec = int((self.reach_time - sec) * 1e9)
        pt.time_from_start = Duration(sec=sec, nanosec=nsec)
        traj.points.append(pt)

        self.pub.publish(traj)
        self._last_pub_t = time.time()
        self._ik_inflight = False
        self.get_logger().info(f'Published q={["%.3f"%q for q in qvec]} rt={self.reach_time:.2f}s')


def main():
    rclpy.init()
    node = ViveIKToJTC()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
