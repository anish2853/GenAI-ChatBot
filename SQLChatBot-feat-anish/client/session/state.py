from __future__ import annotations

import streamlit as st


DEFAULT_SESSION_STATE = {
    "authenticated": False,
    "current_user": None,
    "chat_messages": [],
    "pending_query_for_clarification": None,
    "current_conversation_id": None,
    "selected_history_id": None,
    "sidebar_state": "expanded",
    "theme": "dark",
    "api_base_url": None,
    "db_host": "localhost",
    "db_port": 3306,
    "db_username": "root",
    "db_password": "",
    "groq_api_key": "",
    "groq_model": "",
    "connection_snapshot": None,
    "index_status_snapshot": None,
    "smart_compose_cache": {},
    "auth_view": "login", # login or signup
    "local_conversations": [], # Loaded from IndexedDB at startup
    "editing_chat_id": None,
}


def ensure_session_state() -> None:
    for key, default_value in DEFAULT_SESSION_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = default_value