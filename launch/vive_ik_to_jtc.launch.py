from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='vive_ik_to_jtc',
            executable='vive_ik_to_jtc',
            name='vive_ik_to_jtc',
            output='screen',
            arguments=['--ros-args', '--log-level', 'vive_ik_to_jtc:=debug'],
            parameters=[
                {'group_name': 'manipulator'},
                {'ik_service': '/compute_ik'},
                {'traj_topic': '/joint_trajectory_controller/joint_trajectory'},
                {'tracker_topic': '/vive/right_wrist/pose'},
                {'reach_time': 0.5},
                {'avoid_collisions': False},
                {'ik_timeout_ms': 100},
                {'force_base_link_frame': True},
                {'zero_on_start': True},
                {'debug_verbose': True},
                {'ik_link_name': 'end_effector_link'},  

                # Gen3 7DoF
                {'joint_names': [
                    'joint_1','joint_2','joint_3',
                    'joint_4','joint_5','joint_6','joint_7'
                ]},

                # 안정화 파라미터
                {'max_rate_hz': 60.0},
                {'min_pos_step': 0.0},
                {'min_yaw_step': 0.0},
                {'pos_alpha': 0.7},
                {'deadband': 0.002},
                {'max_joint_step': 0.03},

                # Orientation 사용 + 보정 (축 반대면 해당 sign을 -1.0으로)
                {'use_orientation': True},
                {'roll_sign':  -1.0},   # 필요에 맞게 ±1.0
                {'pitch_sign': 1.0},
                {'yaw_sign':   -1.0},
                {'roll_offset_deg':  0.0},
                {'pitch_offset_deg': 0.0},
                {'yaw_offset_deg':   0.0},
            ]
        )
    ])
