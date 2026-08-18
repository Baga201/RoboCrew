import streamlit as st
import speech_recognition as sr
from langchain_core.messages import HumanMessage


@st.fragment(run_every="1s")
def _render_live_view():
    # Auto-refreshing live preview so the center (RealSense) camera keeps updating even
    # while the agent is idle. Without this fragment Streamlit only re-runs on interaction,
    # so the preview shows a single frozen frame. The lerobot RealSense runs a background
    # read thread, so each capture returns the latest frame - the stream itself is live.
    agent = st.session_state.get("agent")
    if not agent:
        return
    try:
        imgs = agent.fetch_camera_images_base64()
        if imgs:
            st.image(f"data:image/jpeg;base64,{imgs[0]}", width="stretch")
    except Exception:
        st.error("Vision broken")
    try:
        if getattr(agent, "latest_lidar_b64", None):
            st.image(f"data:image/png;base64,{agent.latest_lidar_b64}", width="stretch")
    except Exception:
        pass


def render_conversation_tab():
    if not st.session_state.agent: return st.info("LLM Agent offline.")

    st.markdown("""
        <style>
        button[data-testid="stChatInputSubmitButton"] { display: none !important; }
        div[data-testid="stChatInput"] { margin-right: 0 !important; }
        </style>
    """, unsafe_allow_html=True)

    col_v, col_c = st.columns([1, 1])
    
    with col_v:
        if st.session_state.get("agent_active"):
            # While a command runs, the agent blocks the Streamlit thread (a whole subtask
            # runs inside one step), so the run_every fragment can't refresh. Use a plain
            # placeholder that the agent's frame sink pushes into mid-loop instead.
            live_ph = st.empty()
            last = getattr(st.session_state.agent, "latest_frame_b64", None)
            if last:
                live_ph.image(f"data:image/jpeg;base64,{last}", width="stretch")
            st.session_state["_live_ph"] = live_ph
        else:
            _render_live_view()

        status_container = st.container()
                
    with col_c:
        chat_container = st.container(height=370)
        with chat_container:
            for msg in st.session_state.agent.message_history:
                if msg.type == "system": continue
                if msg.type == "tool":
                    with st.chat_message("assistant"):
                        with st.expander(f"🛠️ {msg.name or 'System Action'}"): st.write(msg.content)
                    continue
                with st.chat_message("user" if msg.type == "human" else "assistant"):
                    if isinstance(msg.content, str): st.write(msg.content)
                    elif isinstance(msg.content, list):
                        for item in msg.content:
                            if item.get("type") == "text": st.write(item.get("text"))
                            elif item.get("type") == "image_url": st.markdown("🖼️ *[Image]*")
                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                    for tc in msg.tool_calls: st.info(f"⚙️ {tc['name']}")
        
        c_in, c_mic = st.columns([4.2, 2.8], vertical_alignment="bottom")
        with c_in: p_text = st.chat_input("Command...", disabled=st.session_state.agent_active)
        with c_mic: audio = st.audio_input("Mic", disabled=st.session_state.agent_active, label_visibility="collapsed")
        
        final_p = p_text
        if audio and audio != st.session_state.get("last_audio"):
            st.session_state.last_audio = audio
            try:
                r = sr.Recognizer()
                with sr.AudioFile(audio) as src: final_p = r.recognize_google(r.record(src))
            except: status_container.error("Mic error")

        if final_p:
            st.session_state.agent.task, st.session_state.agent_active, st.session_state.agent_step = final_p, True, 0
            st.rerun()

    if st.session_state.agent_active:
        with status_container:
            if st.button("🛑 STOP", use_container_width=True):
                st.session_state.agent_active, st.session_state.agent.task = False, None
                st.rerun()
                
            with st.spinner(f"🧠 Step {st.session_state.agent_step+1}"):
                # Route every frame the planner AND controller capture into the live
                # placeholder so the preview updates during the blocking subtask loop.
                live_ph = st.session_state.get("_live_ph")
                if live_ph is not None:
                    def _frame_sink(b64, ph=live_ph):
                        ph.image(f"data:image/jpeg;base64,{b64}", width="stretch")
                    st.session_state.agent._frame_sink = _frame_sink
                    ctrl = st.session_state.get("controller")
                    if ctrl is not None:
                        ctrl._frame_sink = _frame_sink
                try:
                    res = st.session_state.agent.main_loop_content()
                except Exception as e:
                    if "Check bit not equal to 1" in str(e) or "Wrong body size" in str(e):
                        st.rerun()
                    else:
                        raise e
                st.session_state.agent_step += 1

        agent = st.session_state.agent
        # The AI message for this step may be followed by ToolMessages, so scan back for it.
        ai_msg = next((m for m in reversed(agent.message_history) if m.type == "ai"), None)
        had_tool_calls = bool(getattr(ai_msg, "tool_calls", [])) if ai_msg is not None else False

        if agent.task is None:
            # finish_task (or planner completion) cleared the task -> stop cleanly.
            st.session_state.agent_active = False
            st.session_state.no_action_steps = 0
        elif not had_tool_calls:
            # Model narrated without calling a tool, so nothing happened and the robot
            # froze. Nudge it to act instead of ending the run; bail after a few
            # consecutive idle turns so pure narration can't loop forever.
            idle = st.session_state.get("no_action_steps", 0) + 1
            st.session_state.no_action_steps = idle
            if idle >= 3:
                st.session_state.agent_active, agent.task = False, None
                st.session_state.no_action_steps = 0
            else:
                agent.message_history.append(HumanMessage(content=(
                    "You did not call any tool this turn, so nothing happened and the robot "
                    "did not move. You MUST call one of your available tools to make progress, "
                    "or call finish_task if the task is complete or you are truly stuck. "
                    "Do not reply with text only."
                )))
        else:
            st.session_state.no_action_steps = 0

        st.rerun()