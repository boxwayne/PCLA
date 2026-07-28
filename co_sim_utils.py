import math
import socket
import struct
import numpy as np
import carla




def rad2deg(r: float) -> float:
    return r * 180.0 / math.pi


def deg2rad(d: float) -> float:
    return d * math.pi / 180.0


def wrap_deg(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def wrap_pi(a):
    # keep angles in [-pi, pi) for nicer printing
    return (a + math.pi) % (2.0*math.pi) - math.pi


def _R_from_euler_zyx(roll, pitch, yaw):
    # R = Rz(yaw) * Ry(pitch) * Rx(roll)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr],
    ])

def _euler_zyx_from_R(R: np.ndarray, eps: float = 1e-8):
    """
    Extract (roll, pitch, yaw) from rotation matrix assuming CARLA uses:
        R = Rz(yaw) * Ry(pitch) * Rx(roll)

    Empirically from your printed matrices:
      - matrix corresponds to yaw_math = -yaw_carla
      - matrix corresponds to roll_math = -roll_carla
      - pitch matches directly

    So we:
      1) extract ZYX (yaw_math, pitch, roll_math) from R
      2) return (roll_carla, pitch_carla, yaw_carla) = (-roll_math, pitch, -yaw_math)

    Returns radians: (roll, pitch, yaw) in CARLA sign convention.
    """

    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValueError(f"R must be 3x3, got {R.shape}")

    # Optional: project to nearest proper rotation matrix (numerical stability)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt

    # ZYX extraction for:
    # R = Rz(yaw_math) * Ry(pitch) * Rx(roll_math)
    #
    # R[2,0] = -sin(pitch)
    sp = -float(R[2, 0])
    sp = float(np.clip(sp, -1.0, 1.0))
    pitch = math.asin(sp)

    cp = float(np.hypot(R[0, 0], R[1, 0]))  # |cos(pitch)|, stable

    if cp > eps:
        # yaw_math from R[1,0]=sin(yaw)*cos(pitch), R[0,0]=cos(yaw)*cos(pitch)
        yaw_math = math.atan2(float(R[1, 0]), float(R[0, 0]))

        # roll_math from R[2,1]=cos(pitch)*sin(roll), R[2,2]=cos(pitch)*cos(roll)
        roll_math = math.atan2(float(R[2, 1]), float(R[2, 2]))
    else:
        # Gimbal lock: cos(pitch) ~ 0
        # Choose roll_math = 0, solve yaw_math from the remaining terms.
        roll_math = 0.0
        # When pitch ~ +pi/2, R[0,1] ~ sin(yaw), R[1,1] ~ cos(yaw)
        # When pitch ~ -pi/2, signs differ; this formula works with atan2(-R[0,1], R[1,1]) for ZYX
        yaw_math = math.atan2(-float(R[0, 1]), float(R[1, 1]))

    yaw_math = wrap_pi(yaw_math)
    pitch = wrap_pi(pitch)
    roll_math = wrap_pi(roll_math)

    # Convert to CARLA signs (per your observed matrices)
    roll_carla = wrap_pi(-roll_math)
    yaw_carla = wrap_pi(-yaw_math)

    return roll_carla, pitch, yaw_carla

def _map_R_vdbs_to_carla(R_vdbs):
    # Only flip Z axis: T = diag(1,1,-1), then R' = T R T
    T = np.array([[1.0,0.0,0.0],
         [0.0,1.0,0.0],
         [0.0,0.0,-1.0]])
    return T @ R_vdbs @ T.T


def vdbs_to_carla_pose(x: float, y: float, z: float, roll: float, pitch: float, yaw: float):
    """
    Robust pose conversion using rotation-matrix bridging.

    Inputs (from Simulink/VDBS):
      - position: (x,y,z) in VDBS earth frame (Z-down)
      - euler: (roll,pitch,yaw) = (phi,theta,psi) in radians, ZYX convention

    Output (for CARLA):
      - position: Z-up
      - euler: extracted back from mapped rotation matrix
    """
    # position: only flip Z
    x_c, y_c, z_c = x, y, -z

    # orientation: Euler -> R (VDBS) -> map Z flip -> Euler (CARLA)
    R_vdbs = _R_from_euler_zyx(roll, pitch, yaw)
    R_carla = _map_R_vdbs_to_carla(R_vdbs)
    roll_c, pitch_c, yaw_c = _euler_zyx_from_R(R_carla)
    return x_c, y_c, z_c, wrap_pi(roll_c), -wrap_pi(pitch_c), -wrap_pi(yaw_c)

def vdbs_to_carla_twist(vx: float, vy: float, vz: float, wx: float, wy: float, wz: float):
    """
    Convert velocities from VDBS Z-down -> CARLA Z-up.
    - linear z flips
    """
    vx_c, vy_c, vz_c = vx, vy, -vz
    wx_c, wy_c, wz_c = wx, wy, wz
    return vx_c, vy_c, vz_c, wx_c, wy_c, wz_c


def recv_all(sock, nbytes):
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("socket closed while receiving")
        buf.extend(chunk)
    return bytes(buf)


class SimulinkEgoBridge:
    def __init__(self, host="127.0.0.1", port=9999):
        self.host = host
        self.port = int(port)
        self.server_socket = None
        self.client_socket = None
        self.client_address = None

    def start(self):
        if self.client_socket is not None:
            return

        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(1)
        print(f"waiting for Simulink connection on {self.host}:{self.port}...", flush=True)
        self.client_socket, self.client_address = self.server_socket.accept()
        print(f"Simulink connected from {self.client_address}", flush=True)

    def close(self):
        for sock in (self.client_socket, self.server_socket):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

        self.client_socket = None
        self.server_socket = None
        self.client_address = None

    def receive_state(self):
        if self.client_socket is None:
            raise RuntimeError("Simulink bridge is not connected")

        buf = recv_all(self.client_socket, 6 * 8)
        x, y, vx, vy, yaw, wz = struct.unpack("<6d", buf)

        z, vz, roll, pitch, wx, wy = -0.2, 0.0, 0.0, 0.0, 0.0, 0.0
        y = -y
        vy = -vy
        yaw = -yaw
        wz = -wz

        x_c, y_c, z_c, roll_c, pitch_c, yaw_c = vdbs_to_carla_pose(
            x, y, z, roll, pitch, yaw
        )
        vx_c, vy_c, vz_c, wx_c, wy_c, wz_c = vdbs_to_carla_twist(
            vx, vy, vz, wx, wy, wz
        )

        return {
            "location": carla.Location(x=x_c, y=y_c, z=z_c),
            "rotation": carla.Rotation(
                pitch=rad2deg(pitch_c),
                yaw=rad2deg(yaw_c),
                roll=rad2deg(roll_c),
            ),
            "velocity": carla.Vector3D(x=vx_c, y=vy_c, z=vz_c),
            "angular_velocity": carla.Vector3D(
                x=rad2deg(wx_c),
                y=rad2deg(wy_c),
                z=rad2deg(wz_c),
            ),
            "forward_speed": vx_c,
        }

    def apply_state(self, vehicle):
        state = self.receive_state()
        vehicle.set_target_velocity(state["velocity"])
        vehicle.enable_constant_velocity(state["velocity"])
        vehicle.set_target_angular_velocity(state["angular_velocity"])
        vehicle.set_transform(carla.Transform(state["location"], state["rotation"]))
        return state

    def send_control(self, control):
        if self.client_socket is None:
            raise RuntimeError("Simulink bridge is not connected")

        control_signal = (
            float(control.throttle),
            float(control.brake),
            -1.0 * float(control.steer),
        )
        self.client_socket.sendall(struct.pack("<3d", *control_signal))


def set_spector(world: carla.World, vehicle: carla.Vehicle, spectator: carla.Actor):
    ego = vehicle
    # ego_tf = ego.get_transform()
    # spectator.set_transform(
    #     carla.Transform(location=carla.Location(x=ego_tf.location.x, y=ego_tf.location.y, z=35), rotation=carla.Rotation(pitch=-90, yaw=0, roll=0)))
    camera_pose = np.array(carla.Transform(location=carla.Location(x=-5.0, y=0.0, z=2.0), rotation=carla.Rotation(
        pitch=10.0, yaw=0.0, roll=0.0)).get_matrix())
    ego_tf_g = np.array(ego.get_transform().get_matrix())
    sptr_tf_g = ego_tf_g @ camera_pose
    sptr_x_g = float(sptr_tf_g[0, 3])
    sptr_y_g = float(sptr_tf_g[1, 3])
    sptr_z_g = float(sptr_tf_g[2, 3])
    sptr_R_g = sptr_tf_g[:3, :3]
    sptr_roll, sptr_pitch, sptr_yaw = _euler_zyx_from_R(sptr_R_g)
    spectator.set_transform(carla.Transform(location=carla.Location(x=sptr_x_g, y=sptr_y_g, z=sptr_z_g),
                                            rotation=carla.Rotation(pitch=rad2deg(sptr_pitch), yaw=-rad2deg(sptr_yaw),
                                                                    roll=rad2deg(sptr_roll))))
