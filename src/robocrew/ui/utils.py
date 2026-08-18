import os
import re
import socket
import subprocess
import streamlit as st

RULES_FILE = "/etc/udev/rules.d/99-robocrew.rules"

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

def save_udev_rules(new_content):
    """Write the robocrew udev rules. Returns ``(ok, message)``.

    Writes directly when the rules dir/file is writable; otherwise tries
    non-interactive sudo; if that also fails (no passwordless sudo) the content is
    staged to a temp file and a copy-paste command is returned so the user can apply
    it manually in a terminal.
    """
    try:
        dir_ok = os.access(os.path.dirname(RULES_FILE), os.W_OK)
        file_ok = (not os.path.exists(RULES_FILE)) or os.access(RULES_FILE, os.W_OK)
        if dir_ok and file_ok:
            with open(RULES_FILE, "w") as f:
                f.write(new_content)
            subprocess.run(["udevadm", "control", "--reload-rules"], check=False)
            subprocess.run(["udevadm", "trigger"], check=False)
            return True, "Saved."

        # Need root. Stage the content first so the user can apply it either way.
        import tempfile
        with tempfile.NamedTemporaryFile("w", delete=False, suffix="-99-robocrew.rules") as tmp:
            tmp.write(new_content)
            tmp_name = tmp.name

        # Try non-interactive sudo (works only if passwordless sudo is configured).
        res = subprocess.run(["sudo", "-n", "cp", tmp_name, RULES_FILE], capture_output=True, text=True)
        if res.returncode == 0:
            subprocess.run(["sudo", "-n", "udevadm", "control", "--reload-rules"])
            subprocess.run(["sudo", "-n", "udevadm", "trigger"])
            return True, "Saved (via sudo)."

        cmd = (f"sudo cp {tmp_name} {RULES_FILE} && "
               f"sudo udevadm control --reload-rules && sudo udevadm trigger")
        msg = (f"Cannot write {RULES_FILE} without root, and passwordless sudo is not set up. "
               f"The new rules were staged to {tmp_name}. Run this once in a terminal to apply:\n\n{cmd}")
        return False, msg
    except PermissionError as e:
        return False, f"Permission denied writing {RULES_FILE}: {e}"
    except Exception as e:
        return False, str(e)

def get_hardware_status():
    aliases_in_rules = set()
    if os.path.exists(RULES_FILE):
        with open(RULES_FILE, "r") as f:
            content = f.read()
        aliases_in_rules.update(re.findall(r'SYMLINK\+="(.*?)"', content))
    
    aliases = set(["camera_center", "camera_left", "camera_right", "arm_left", "arm_right"])
    aliases.update(aliases_in_rules)
    
    aliases = sorted(list(aliases))

    status = {}
    err_msg = st.session_state.get("init_error", "")
    is_recording = st.session_state.recording_process is not None
    
    for alias in aliases:
        path = f"/dev/{alias}"
        is_required = alias in ["camera_center", "camera_left", "camera_right", "arm_left", "arm_right"]
        
        if alias not in aliases_in_rules:
            status[alias] = {"state": "undefined", "label": "No Rule", "required": is_required}
        elif not os.path.exists(path):
            status[alias] = {"state": "disconnected", "label": "Disconnected", "required": is_required}
        elif is_recording:
            status[alias] = {"state": "warning", "label": "Busy (Recording)", "required": is_required}
        elif err_msg and path in err_msg:
            status[alias] = {"state": "error", "label": "Power/Comm Error", "required": is_required}
        elif not st.session_state.agent:
            status[alias] = {"state": "warning", "label": "Standby", "required": is_required}
        else:
            status[alias] = {"state": "success", "label": "Ready", "required": is_required}
    return status