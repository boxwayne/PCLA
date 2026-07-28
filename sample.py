import socket
import struct
import csv
import os
import numpy as np
import carla
import time
from PCLA import PCLA
from co_sim_utils import vdbs_to_carla_pose, vdbs_to_carla_twist, rad2deg, deg2rad, set_spector


# fixed time step in CARLA world
DT = 0.05


def recv_all(sock, nbytes):
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError('socket closed while receiving')
        buf.extend(chunk)
    return bytes(buf)


def save_x_history(x_history, output_dir, tag, need_diff=False):
    if not x_history:
        return

    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, tag + '_history.csv')
    with open(csv_path, 'w', newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=['step', tag])
        writer.writeheader()
        writer.writerows(x_history)

    steps = [row['step'] for row in x_history]
    x_values = [row[tag] for row in x_history]
    if need_diff:
        x_dot = np.diff(x_values) / DT

        diff_csv_path = os.path.join(output_dir, tag + '_diff_history.csv')
        with open(diff_csv_path, 'w', newline='') as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=['step', tag + '_diff'])
            writer.writeheader()
            writer.writerows(
                {'step': steps[i], tag + '_diff': float(x_dot[i])}
                for i in range(len(x_dot))
            )

    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 4))
        plt.plot(steps, x_values, label=tag, linewidth=2)
        plt.xlabel('step')
        plt.ylabel(tag)
        plt.title(tag + ' History')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, tag + '_history.png'))

        if need_diff:
            plt.figure(figsize=(10, 4))
            plt.plot(steps[:-1], x_dot, label=tag + '_diff', linewidth=2)
            plt.xlabel('step')
            plt.ylabel(tag + '_diff')
            plt.title(tag + ' Diff History')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, tag + '_diff_history.png'))
        plt.close()
    except ImportError:
        print('matplotlib is not installed; saved history CSV files only.')


def compare_x_history(x_history, y_history, output_dir, tag1, tag2):
    if not x_history or not y_history:
        return

    os.makedirs(output_dir, exist_ok=True)
    count = min(len(x_history), len(y_history))
    steps = [x_history[i]['step'] for i in range(count)]
    tag = tag1.split('_')[0]
    dev_rows = [
        {
            'step': steps[i],
            tag: float(x_history[i][tag1] - y_history[i][tag2]),
        }
        for i in range(count)
    ]

    csv_path = os.path.join(output_dir, tag + '_history_compare.csv')
    with open(csv_path, 'w', newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=['step', tag])
        writer.writeheader()
        writer.writerows(dev_rows)

    try:
        import matplotlib.pyplot as plt

        dev = [row[tag] for row in dev_rows]
        plt.figure(figsize=(10, 4))
        plt.plot(steps, dev, label=tag, linewidth=2)
        plt.xlabel('step')
        plt.ylabel(tag)
        plt.title(tag + ' History Compare')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, tag + '_history_compare.png'))

        plt.close()
    except ImportError:
        print('matplotlib is not installed; saved history compare CSV files only.')


def main():
    # 10.21.13.26
    HOST_IP  = "localhost" # Change to the IP of the machine running CARLA if not on the same machine
    client = carla.Client(HOST_IP, 2000)
    client.set_timeout(10.0)
    client.load_world("Town02")
    synchronous_master = False
    pcla = None
    settings = None
    x_bf_history = []
    x_af_history = []
    steering_history = []
    throttle_history = []
    brake_history = []
    roll_bf_history = []
    pitch_bf_history = []
    yaw_bf_history = []
    roll_af_history = []
    pitch_af_history = []
    yaw_af_history = []
    vx_bf_history = []
    vx_af_history = []
    vy_bf_history = []

    try:
        world = client.get_world()
        traffic_manager = client.get_trafficmanager(8000)
        
        settings = world.get_settings()
        asynch = False
        if not asynch:
            traffic_manager.set_synchronous_mode(True)
            if not settings.synchronous_mode:
                synchronous_master = True
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = DT
                settings.substepping = True
                settings.max_substep_delta_time = 0.005
                settings.max_substeps = 10
            else:
                synchronous_master = False
        else:
            print("You are currently in asynchronous mode. If this is a traffic simulation, \
                    you could experience some issues. If it's not working correctly, switch to \
                    synchronous mode by using traffic_manager.set_synchronous_mode(True)")
        #settings.no_rendering_mode = True
        world.apply_settings(settings)
        
        # Finding actors
        bpLibrary = world.get_blueprint_library()

        ## Finding vehicle
        vehicleBP = bpLibrary.filter('model3')[0]

        vehicle_spawn_points = world.get_map().get_spawn_points()

        ### Spawn vehicle
        vehicle = world.spawn_actor(vehicleBP, vehicle_spawn_points[31])
        vehicle.set_simulate_physics(False)
        vehicle.set_enable_gravity(False)
        
        # Retrieve the spectator object
        spectator = world.get_spectator()

        # Set the spectator with our transform
        spectator.set_transform(carla.Transform(carla.Location(x=4.16, y=109.5, z=30), carla.Rotation(pitch=-90, yaw=0, roll=0)))

        world.tick()

        agent = "if_if"
        route = "./sample_route.xml"
        pcla = PCLA(agent, vehicle, route, client)
        
        print('\nSpawned the vehicle with model =', agent,', press Ctrl+C to exit.\n')
        step = 0

        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(('127.0.0.1', 9999))
        s.listen(5)
        print('waiting for connection...')
        sock, addr = s.accept()
        while True:
            try:
                # receive state from Simulink (VDBS pose + twist)
                EXPECTED_BYTES = 6 * 8  # 12 doubles
                buf = recv_all(sock, EXPECTED_BYTES)
                # MATLAB typically sends little-endian doubles -> use '<' for little-endian
                x, y, vx, vy, yaw, wz = struct.unpack('<6d', buf)
                z, vz, roll, pitch, wx, wy = -0.2, 0.0, 0.0, 0.0, 0.0, 0.0
                y = -y
                vy = -vy
                yaw = -yaw
                wz = -wz
                x_cg_c, y_cg_c, z_cg_c, roll_c, pitch_c, yaw_c = vdbs_to_carla_pose(x, y, z, roll, pitch, yaw)
                vx_c, vy_c, vz_c, wx_c, wy_c, wz_c = vdbs_to_carla_twist(vx, vy, vz, wx, wy, wz)
                vehicle.set_target_velocity(carla.Vector3D(x=vx_c, y=vy_c, z=vz_c))
                vehicle.enable_constant_velocity(carla.Vector3D(x=vx_c, y=vy_c, z=vz_c))
                vehicle.set_target_angular_velocity(carla.Vector3D(x=rad2deg(wx_c), y=rad2deg(wy_c), z=rad2deg(wz_c)))
                vehicle.set_transform(
                    carla.Transform(
                        carla.Location(x=x_cg_c, y=y_cg_c, z=z_cg_c),
                        carla.Rotation(
                            pitch=rad2deg(pitch_c),
                            yaw=rad2deg(yaw_c),
                            roll=rad2deg(roll_c)
                        )
                    )
                )
                print('location before tick: ', x_cg_c, y_cg_c, z_cg_c)
                print('rotation before tick: ', rad2deg(pitch_c), rad2deg(yaw_c), rad2deg(roll_c))
                print('velocity before tick: ', vx_c)
                x_bf_history.append({'step': step, 'x_bf': float(x_cg_c)})
                roll_bf_history.append({'step': step, 'roll_bf': float(rad2deg(roll_c))})
                pitch_bf_history.append({'step': step, 'pitch_bf': float(rad2deg(pitch_c))})
                yaw_bf_history.append({'step': step, 'yaw_bf': float(rad2deg(yaw_c))})
                vx_bf_history.append({'step': step, 'vx_bf': float(vx_c)})
                vy_bf_history.append({'step': step, 'vy_bf': float(vy_c)})
                pcla.agent_instance.sensor_interface.set_sensor_override('speed', {'speed': vx_c})
                # ego_action = pcla.get_action()
                # vehicle.apply_control(ego_action)
                world.tick()
                # time.sleep(0.1)

                set_spector(world, vehicle, spectator)

                ego_action = pcla.get_action()
                ego_loc = vehicle.get_transform().location
                ego_rot = vehicle.get_transform().rotation
                ego_vx = vehicle.get_velocity().x
                x_af_history.append({'step': step, 'x_af': float(ego_loc.x)})
                steering_history.append({'step': step, 'steering': -1.0 * float(ego_action.steer)})
                throttle_history.append({'step': step, 'throttle': float(ego_action.throttle)})
                brake_history.append({'step': step, 'brake': float(ego_action.brake)})
                roll_af_history.append({'step': step, 'roll_af': float(ego_rot.roll)})
                pitch_af_history.append({'step': step, 'pitch_af': float(ego_rot.pitch)})
                yaw_af_history.append({'step': step, 'yaw_af': float(ego_rot.yaw)})
                vx_af_history.append({'step': step, 'vx_af': float(ego_vx)})
                print('location after tick: ', ego_loc.x, ego_loc.y, ego_loc.z)
                print('rotation after tick: ', ego_rot.pitch, ego_rot.yaw, ego_rot.roll)
                print('velocity after tick: ', ego_vx)
                # send to Simulink: wheel z + control commands (constant)

                # ... process and compute control_signal (3 floats)
                control_signal = (ego_action.throttle, ego_action.brake, -1 * ego_action.steer)
                # print("ego action: ", ego_action.steer, ego_action.throttle, ego_action.brake)

                # Send back in the same endianness Simulink expects (use '<3d' for little-endian)
                out = struct.pack('<3d', *control_signal)
                sock.sendall(out)

                step += 1
                print("step: ", step)
            except Exception as e:
                print(f'\nError at step {step}:')
                print(f'{type(e).__name__}: {e}\n')
                import traceback
                traceback.print_exc()
                break
    
    finally:
        sock.close()
        #settings.no_rendering_mode = False
        if settings is not None:
            settings.synchronous_mode = False
            world.apply_settings(settings)

        save_x_history(x_bf_history, os.getcwd(), 'x_bf', need_diff=True)
        save_x_history(x_af_history, os.getcwd(), 'x_af', need_diff=True)
        save_x_history(steering_history, os.getcwd(), 'steering')
        save_x_history(throttle_history, os.getcwd(), 'throttle')
        save_x_history(brake_history, os.getcwd(), 'brake')
        save_x_history(roll_bf_history, os.getcwd(), 'roll_bf')
        save_x_history(pitch_bf_history, os.getcwd(), 'pitch_bf')
        save_x_history(yaw_bf_history, os.getcwd(), 'yaw_bf')
        save_x_history(roll_af_history, os.getcwd(), 'roll_af')
        save_x_history(pitch_af_history, os.getcwd(), 'pitch_af')
        save_x_history(yaw_af_history, os.getcwd(), 'yaw_af')
        save_x_history(vx_bf_history, os.getcwd(), 'vx_bf')
        save_x_history(vx_af_history, os.getcwd(), 'vx_af')
        save_x_history(vy_bf_history, os.getcwd(), 'vy_bf')
        compare_x_history(x_bf_history, x_af_history, os.getcwd(), 'x_bf', 'x_af')
        compare_x_history(vx_bf_history, vx_af_history, os.getcwd(), 'vx_bf', 'vx_af')
        compare_x_history(roll_bf_history, roll_af_history, os.getcwd(), 'roll_bf', 'roll_af')
        compare_x_history(pitch_bf_history, pitch_af_history, os.getcwd(), 'pitch_bf', 'pitch_af')
        compare_x_history(yaw_bf_history, yaw_af_history, os.getcwd(), 'yaw_bf', 'yaw_af')

        # Destroy vehicle
        print('\nCleaning up the vehicle')
        if pcla is not None:
            pcla.cleanup()
        time.sleep(0.5)

if __name__ == '__main__':

    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        print('Done.')
