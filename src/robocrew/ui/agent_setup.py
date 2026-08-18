from robocrew.robots.XLeRobot.tools import create_vla_single_arm_manipulation
import json
import os
import shlex
import subprocess
import sys
import streamlit as st
from robocrew.core.camera import RobotCamera, RealSenseRobotCamera
from robocrew.robots.XLeRobot.servo_controls import ServoControler, _check_calibration_file
from robocrew.robots.XLeRobot.xlerobot_LLM_agent import XLeRobotAgent
from robocrew.core.tools import finish_task, create_execute_subtask
from robocrew.robots.XLeRobot.tools import (
    create_go_to_precision_mode, \
    create_go_to_normal_mode, \
    create_move_backward, \
    create_move_forward, \
    create_strafe_right, \
    create_strafe_left, \
    create_approach_target, \
    create_look_around, \
    create_turn_right, \
    create_turn_left
)

CALIBRATION_TTYD_PORT = 8283
VLA_FILE = os.path.join(os.path.expanduser("~"), ".cache", "robocrew", "tools", "vla_tools.json")
# Center head camera = Intel RealSense D435i, addressed by serial number.
# A RealSense exposes several /dev/video* nodes, so lerobot / XLeRobot address it by
# serial (stable across reboots / re-plugging) rather than a device path.
REALSENSE_CENTER_SERIAL = "336222071302"
# RealSense D435 colour HFOV ~= 69 deg (the old webcam was ~90-120). The angle ruler
# in basic_augmentation - which the model uses to aim - is derived from this FOV.
REALSENSE_CENTER_FOV = 69
# Detailed XLeRobot playbook (manipulation + precision-mode + tool-choice guidance).
# Weak local models (e.g. mistral-small) need this explicit guidance to reliably pick
# the right tool; without it they fall back to the short generic base_system_prompt.
XLEROBOT_PROMPT_FILE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "robots", "XLeRobot", "xlerobot.prompt"
)
# High-level PLANNER playbook (look around, break the mission into goal-oriented
# subtasks, delegate each to the controller via execute_subtask).
PLANNER_PROMPT_FILE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "robots", "XLeRobot", "planner.prompt"
)


def _load_xlerobot_prompt() -> str | None:
    try:
        with open(XLEROBOT_PROMPT_FILE, "r", encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _load_planner_prompt() -> str | None:
    try:
        with open(PLANNER_PROMPT_FILE, "r", encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _is_process_running(process) -> bool:
    return process is not None and process.poll() is None


def _start_calibration_terminal(missing_files: list[str]) -> None:
    if not missing_files:
        return

    file_to_port = {
        "left_arm.json": "/dev/arm_left",
        "right_arm.json": "/dev/arm_right",
    }
    pyexe = shlex.quote(sys.executable)
    steps: list[str] = []
    for file_name in missing_files:
        calibration_id = os.path.splitext(file_name)[0]
        arm_port = file_to_port[file_name]
        code = (
            "from robocrew.robots.XLeRobot.servo_controls import _run_lerobot_calibrate, _check_calibration_file;"
            f"print('Starting calibration: {file_name} on {arm_port}');"
            f"_run_lerobot_calibrate('{arm_port}', '{calibration_id}', _check_calibration_file('{file_name}'));"
            f"print('Calibration finished: {file_name}')"
        )
        steps.append(f"{pyexe} -c {shlex.quote(code)}")

    bash_cmd = " ; ".join(steps) + " ; sleep 2 ; kill -9 $PPID"
    ttyd_cmd = ["ttyd", "-W", "-p", str(CALIBRATION_TTYD_PORT), "bash", "-c", bash_cmd]
    st.session_state.calibration_process = subprocess.Popen(ttyd_cmd, env=os.environ.copy())


def _get_missing_calibration_files() -> list[str]:
    return [
        name
        for name in ("left_arm.json", "right_arm.json")
        if not _check_calibration_file(name).exists()
    ]

@st.cache_resource
def get_hardware():
    # RealSense D435i center camera (serial-addressed), depth enabled following
    # lerobot's RealSense config. ServoControler drives both arms.
    return (
        RealSenseRobotCamera(
            REALSENSE_CENTER_SERIAL, width=640, height=480, fps=30, use_depth=True
        ),
        ServoControler("/dev/arm_right", "/dev/arm_left"),
    )

def init_agent():
    if st.session_state.recording_process:
        st.session_state.init_error = "Hardware busy: Recording in progress."
        return

    missing_files = _get_missing_calibration_files()
    calibration_process = st.session_state.get("calibration_process")
    if not missing_files and calibration_process is not None and calibration_process.poll() is not None:
        st.session_state.calibration_process = None

    if missing_files:
        if _is_process_running(calibration_process):
            st.session_state.init_error = "Calibration in progress."
            return
        try:
            _start_calibration_terminal(missing_files)
            st.session_state.agent = None
            st.session_state.init_error = "Calibration started in terminal."
        except Exception as e:
            st.session_state.agent = None
            st.session_state.init_error = f"Failed to start calibration terminal: {e}"
        return
        
    with st.spinner("Initializing Robot Agent..."):
        try:
            main_camera, servo_controller = get_hardware()
            
            vla_tools = []
            if os.path.exists(VLA_FILE):
                with open(VLA_FILE, "r") as f:
                    for t in json.load(f):

                        if not t.get("active", True): 
                            continue
                            
                        cam_cfg = {
                            # Keys camera1/camera2 match the SmolVLA (smolvla_base) input space
                            # and the record_arm.sh dataset. camera1 = Intel RealSense D435i
                            # (scene view, addressed by serial); camera2 = right wrist webcam on
                            # the stable by-path node (old /dev/camera_right symlink is dead).
                            # 640x480 MJPG matches the recorded training distribution.
                            "camera1": {
                                "type": "intelrealsense",
                                "serial_number_or_name": REALSENSE_CENTER_SERIAL,
                                "width": 640, "height": 480, "fps": 30,
                                "use_depth": False,
                            },
                            "camera2": {
                                "index_or_path": "/dev/v4l/by-path/pci-0000:80:14.0-usb-0:3:1.0-video-index0",
                                "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG",
                            },
                        }
                        
                        vla_tools.append(create_vla_single_arm_manipulation(
                            tool_name=t["tool_name"], tool_description=t["tool_description"],
                            task_prompt=t["task_prompt"], server_address=t["server_address"],
                            policy_name=t["policy_name"], policy_type=t["policy_type"],
                            arm_port=t["arm_port"], servo_controler=servo_controller,
                            camera_config=cam_cfg, main_camera_object=main_camera,
                            policy_device=t["policy_device"], execution_time=t["execution_time"],
                            load_on_startup=False
                        ))

            model = "ollama:qwen3-vl-ctx8k"
            lidar_port = "/dev/lidar" if os.path.exists("/dev/lidar") else None

            # --- CONTROLLER (low-level executor) ------------------------------
            # Runs ONE concrete subtask at a time (navigate / manipulate) and ends
            # it by calling finish_task. Owns the movement + VLA tools and the
            # LiDAR (fine navigation benefits from obstacle distance).
            controller_tools = [
                create_move_forward(servo_controller),
                create_move_backward(servo_controller),
                create_turn_left(servo_controller),
                create_turn_right(servo_controller),
                create_strafe_left(servo_controller),
                create_strafe_right(servo_controller),
                create_go_to_precision_mode(servo_controller),
                create_go_to_normal_mode(servo_controller),
                create_look_around(servo_controller, main_camera),
                create_approach_target(servo_controller, main_camera),
                finish_task,
            ] + vla_tools

            controller = XLeRobotAgent(
                # Local planner via Ollama (no API quota). Must be a vision + tool-calling model.
                # qwen3-vl:8b has BOTH vision and tools at ~6GB VRAM (vs mistral-small3.2's ~15GB),
                # leaving GPU headroom for a VLA policy. (qwen2.5vl had vision but NO tool-calling.)
                # -ctx8k = same weights with num_ctx=8192 so camera image + task + history
                # don't get truncated by Ollama's default 4096 window.
                model=model,
                name="Controller",
                tools=controller_tools,
                main_camera=main_camera,
                servo_controler=servo_controller,
                # Explicit XLeRobot playbook so the weak local model reliably chooses the
                # right tool (precision mode, green-line check, manipulation sequence).
                # Falls back to the short generic base prompt if the file is missing.
                system_prompt=_load_xlerobot_prompt(),
                lidar_usb_port=lidar_port,
                # RealSense D435 colour HFOV (~69 deg) so the angle ruler the model uses
                # to aim matches the new center camera (was defaulting to 90).
                camera_fov=REALSENSE_CENTER_FOV,
                # Fewer past turns = fewer camera images competing for the context window
                # (each image is ~1-2k tokens). 3 keeps recent context without truncation.
                history_len=3,
            )

            # --- PLANNER (high-level strategist) ------------------------------
            # Looks around, breaks the mission into goal-oriented subtasks and
            # delegates each to the controller via execute_subtask (which blocks
            # until the controller calls finish_task). Ends the mission with
            # finish_task. No servo/LiDAR passed here: look_around already holds a
            # servo reference, and this avoids resetting the head / opening
            # /dev/lidar a second time.
            planner_tools = [
                create_look_around(servo_controller, main_camera),
                create_execute_subtask(controller),
                finish_task,
            ]

            st.session_state.agent = XLeRobotAgent(
                model=model,
                name="Planner",
                tools=planner_tools,
                main_camera=main_camera,
                system_prompt=_load_planner_prompt(),
                camera_fov=REALSENSE_CENTER_FOV,
                history_len=3,
            )
            st.session_state.controller = controller
            st.session_state.init_error = ""
        except Exception as e:
            st.session_state.agent = None
            st.session_state.init_error = str(e)
            st.error(f"Init failed: {e}")