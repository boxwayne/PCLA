import math
import os
from pathlib import Path

import carla
import py_trees

from PCLA import PCLA
from co_sim_utils import SimulinkEgoBridge

from srunner.scenarios.basic_scenario import BasicScenario
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenario_manager import ScenarioManager
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (
    AtomicBehavior,
    KeepVelocity,
    StopVehicle
)
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest

# ============================================================
# Experiment config
# ============================================================

EGO_TARGET_SPEED_BEFORE_TRIGGER = 15.000000
FRONT_TARGET_SPEED = 5.000000

# center-to-center distance trigger, matching your current script
TRIGGER_GAP = 5.000000

# front initial center-to-center distance ahead of ego
INITIAL_FRONT_GAP = 60.000000

# PCLA / InterFuser
PCLA_AGENT = "if_if"
PCLA_ROUTE = os.environ.get(
    "PCLA_ROUTE",
    str(Path(__file__).resolve().with_name("sample_route.xml"))
)

# Simulink TCP bridge. Protocol matches sample.py:
#   receive: <6d = x, y, vx, vy, yaw, wz
#   send:    <3d = throttle, brake, -steer
SIMULINK_HOST = os.environ.get("PCLA_SIMULINK_HOST", "127.0.0.1")
SIMULINK_PORT = int(os.environ.get("PCLA_SIMULINK_PORT", "9999"))

# Scenario timeout
SCENARIO_TIMEOUT = 60.000000


# ============================================================
# Helper functions
# ============================================================

def get_speed(vehicle):
    v = vehicle.get_velocity()
    return math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def center_distance(ego_vehicle, front_vehicle):
    return ego_vehicle.get_location().distance(front_vehicle.get_location())


def spawn_actor_ahead_of_ego(ego_vehicle, model, gap):
    ego_tf = ego_vehicle.get_transform()
    forward = ego_tf.get_forward_vector()

    front_location = ego_tf.location + carla.Location(
        x=forward.x * gap,
        y=forward.y * gap,
        z=0.5
    )

    front_transform = carla.Transform(
        front_location,
        ego_tf.rotation
    )

    actor = CarlaDataProvider.request_new_actor(
        model,
        front_transform,
        rolename="scenario",
        autopilot=False
    )

    if actor is None:
        raise RuntimeError("Failed to spawn front vehicle.")

    actor.set_autopilot(False)

    return actor


def _walk_py_tree(node):
    yield node
    for child in getattr(node, "children", []):
        yield from _walk_py_tree(child)


def _run_post_world_tick_hooks(tree):
    for node in _walk_py_tree(tree):
        hook = getattr(node, "post_world_tick", None)
        if callable(hook):
            hook()


def install_post_world_tick_hook():
    if getattr(ScenarioManager, "_pcla_post_world_tick_hook_installed", False):
        return

    original_tick_scenario = ScenarioManager._tick_scenario

    def _tick_scenario_with_post_world_tick(self, timestamp):
        original_tick_scenario(self, timestamp)

        if (
            self._sync_mode
            and self._running
            and self._watchdog.get_status()
            and self.scenario_tree is not None
        ):
            _run_post_world_tick_hooks(self.scenario_tree)

    ScenarioManager._tick_scenario = _tick_scenario_with_post_world_tick
    ScenarioManager._pcla_post_world_tick_hook_installed = True


install_post_world_tick_hook()


# ============================================================
# Main behavior
# ============================================================

class EgoExternalThenInterFuserFrontBrake(AtomicBehavior):
    """
    Before trigger:
        ego is externally controlled at EGO_TARGET_SPEED_BEFORE_TRIGGER.
        front is kept at FRONT_TARGET_SPEED by ScenarioRunner KeepVelocity.

    Trigger:
        center distance <= TRIGGER_GAP.

    After trigger:
        front uses ScenarioRunner StopVehicle.
        ego is immediately handed over to InterFuser/PCLA.
    """

    def __init__(
        self,
        ego_vehicle,
        front_vehicle,
        carla_map,
        client,
        name="EgoExternalThenInterFuserFrontBrake"
    ):
        super().__init__(name)

        self.ego_vehicle = ego_vehicle
        self.front_vehicle = front_vehicle
        self.carla_map = carla_map
        self.client = client

        self.brake_triggered = False
        self.finished = False

        self.pcla = None
        self.simulink_bridge = SimulinkEgoBridge(
            host=SIMULINK_HOST,
            port=SIMULINK_PORT
        )
        self.last_simulink_state = None

        self.keep_velocity = KeepVelocity(
            self.front_vehicle,
            FRONT_TARGET_SPEED,
            force_speed=False,
            duration=float("inf"),
            distance=float("inf")
        )

        self.stop_vehicle = StopVehicle(
            self.front_vehicle,
            brake_value=1.0
        )

        self.last_mode = "INIT"
        self.last_distance = None
        self.last_ego_control = carla.VehicleControl()
        self.last_front_control = carla.VehicleControl()

    def initialise(self):
        self.keep_velocity.initialise()
        self.stop_vehicle.initialise()

        self.ego_vehicle.set_autopilot(False)
        self.ego_vehicle.set_simulate_physics(False)
        self.ego_vehicle.set_enable_gravity(False)

        if self.pcla is None:
            self.pcla = PCLA(PCLA_AGENT, self.ego_vehicle, PCLA_ROUTE, self.client)

        self.simulink_bridge.start()

        self.brake_triggered = False
        self.finished = False
        self.last_mode = "INIT"

    def update(self):
        self.last_simulink_state = self.simulink_bridge.apply_state(self.ego_vehicle)

        if self.pcla is not None:
            self.pcla.agent_instance.sensor_interface.set_sensor_override(
                "speed",
                {"speed": self.last_simulink_state["forward_speed"]}
            )

        distance = center_distance(self.ego_vehicle, self.front_vehicle)
        ego_speed = abs(self.last_simulink_state["forward_speed"])
        front_speed = get_speed(self.front_vehicle)

        self.last_distance = distance

        # Latch trigger
        self.brake_triggered = self.brake_triggered or (distance <= TRIGGER_GAP)

        if self.brake_triggered:
            # Front full brake
            self.stop_vehicle.update()

            # Ego pose is driven by Simulink. The PCLA action is sent from
            # post_world_tick(), after ScenarioRunner advances CARLA sensors.
            self.last_mode = "TRIGGERED_SIMULINK_INTERFUSER"

        else:
            # Before trigger, front is controlled by ScenarioRunner. Ego is
            # externally integrated by Simulink from the sent PCLA controls.
            self.keep_velocity.update()

            self.last_mode = "PRE_TRIGGER_SIMULINK"

        try:
            self.last_front_control = self.front_vehicle.get_control()
        except RuntimeError:
            self.last_front_control = carla.VehicleControl()

        print(
            f"distance={distance:.2f}m, "
            f"ego_v={ego_speed:.2f}m/s, "
            f"front_v={front_speed:.2f}m/s, "
            f"triggered={self.brake_triggered}, "
            f"mode={self.last_mode}, "
            f"ego_control=(thr={self.last_ego_control.throttle:.2f}, "
            f"brake={self.last_ego_control.brake:.2f}, "
            f"steer={self.last_ego_control.steer:.2f}), "
            f"front_control=(thr={self.last_front_control.throttle:.2f}, "
            f"brake={self.last_front_control.brake:.2f}, "
            f"steer={self.last_front_control.steer:.2f})"
        )

        if self.brake_triggered:
            if ego_speed < 0.1 and front_speed < 0.1:
                print("Both vehicles stopped safely.")
                self.finished = True
                return py_trees.common.Status.SUCCESS

        return py_trees.common.Status.RUNNING

    def post_world_tick(self):
        if self.finished or self.pcla is None:
            return

        ego_action = self.pcla.get_action()
        if ego_action is None:
            return

        self.last_ego_control = ego_action
        self.simulink_bridge.send_control(ego_action)

    def terminate(self, new_status):
        self.simulink_bridge.close()

        if self.pcla is not None:
            try:
                self.pcla.cleanup()
            except RuntimeError:
                pass
            self.pcla = None


# ============================================================
# Scenario class discovered by ScenarioRunner
# ============================================================

class FrontBrakeHandoff(BasicScenario):
    """
    Custom ScenarioRunner scenario.

    This class is loaded by scenario_runner.py via --additionalScenario.
    """

    def __init__(
        self,
        world,
        ego_vehicles,
        config,
        randomize=False,
        debug_mode=False,
        criteria_enable=True
    ):
        self._world = world
        self._map = world.get_map()
        self._front_vehicle = None

        super().__init__(
            "FrontBrakeHandoff",
            ego_vehicles,
            config,
            world,
            debug_mode,
            criteria_enable=criteria_enable
        )

    def _setup_scenario_trigger(self, config):
        return None

    def _initialize_actors(self, config):
        ego_vehicle = self.ego_vehicles[0]

        self._front_vehicle = spawn_actor_ahead_of_ego(
            ego_vehicle=ego_vehicle,
            model="vehicle.tesla.model3",
            gap=INITIAL_FRONT_GAP
        )

        self.other_actors.append(self._front_vehicle)

    def _create_behavior(self):
        ego_vehicle = self.ego_vehicles[0]

        try:
            client = CarlaDataProvider.get_client()
        except AttributeError:
            client = carla.Client("localhost", 2000)
            client.set_timeout(10.0)

        behavior = EgoExternalThenInterFuserFrontBrake(
            ego_vehicle=ego_vehicle,
            front_vehicle=self._front_vehicle,
            carla_map=self._map,
            client=client
        )

        try:
            root = py_trees.composites.Sequence(
                name="FrontBrakeHandoffSequence",
                memory=True
            )
        except TypeError:
            root = py_trees.composites.Sequence("FrontBrakeHandoffSequence")

        root.add_child(behavior)

        print(
            "returning behavior tree with children:",
            [child.name for child in root.children],
            flush=True
        )

        return root

    def _create_test_criteria(self):
        criteria = [
            CollisionTest(
                self.ego_vehicles[0],
                name="EgoCollisionTest"
            ),
            CollisionTest(
                self._front_vehicle,
                name="FrontCollisionTest"
            )
        ]
        return criteria

    def __del__(self):
        self.remove_all_actors()
