"""
SQL ChatBot - Streamlit Frontend
Main entry point for the client application.
"""

from __future__ import annotations

import os
import sys
import uuid
import json
from datetime import datetime

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from client.api_client import APIClient
from client.history.store import ClientHistoryStore
from client.session.state import ensure_session_state
from client.ui.auth import render_login_page
from client.ui.sidebar import render_sidebar
from client.storage.indexeddb_bridge import IndexedDBBridge
from shared.models.api import (
    ChatMessage,
    DatabaseConnectRequest,
    LLMConfigRequest,
    QueryRequest,
)
from shared.models.config import default_api_base_url, default_groq_models


st.set_page_config(page_title="AI SQL Assistant", layout="wide", initial_sidebar_state="expanded")


@st.cache_resource
def get_api_client(base_url: str | None = None) -> APIClient:
    return APIClient(base_url=base_url)


@st.cache_resource
def get_history_store() -> ClientHistoryStore:
    return ClientHistoryStore()


def handle_query(prompt: str, client: APIClient, history_store: ClientHistoryStore):
    original_prompt = prompt
    pending_query = st.session_state.get("pending_query_for_clarification")
    if pending_query and prompt.strip().lower() in {"few", "some", "more", "all"}:
        prompt = f"{pending_query} {prompt.strip().lower()}"

    user_message = ChatMessage(role="user", message=original_prompt)
    st.session_state["chat_messages"] = history_store.append_message(
        st.session_state["chat_messages"], user_message
    )

    with st.spinner("Thinking..."):
        try:
            response = client.run_query(
                QueryRequest(
                    message=prompt,
                    conversation_id=st.session_state.get("current_conversation_id"),
                )
            )
        except Exception as error:
            st.error(str(error))
            return

    assistant_message = ChatMessage(
        role="assistant",
        message=response.message,
        sql=response.sql,
        columns=response.columns,
        rows=response.rows,
        metadata=response.metadata,
    )
    st.session_state["chat_messages"] = history_store.append_message(
        st.session_state["chat_messages"], assistant_message
    )

    if len(st.session_state["chat_messages"]) <= 2:
        title = original_prompt[:30] + "..." if len(original_prompt) > 30 else original_prompt
        conv_id = st.session_state.get("current_conversation_id")
        if not conv_id:
            conv_id = str(uuid.uuid4())
            st.session_state.current_conversation_id = conv_id
        
        new_conv = {
            "conversation_id": conv_id,
            "title": title,
            "updated_at": datetime.now().isoformat(),
            "messages": [m.model_dump() for m in st.session_state["chat_messages"]]
        }
        
        IndexedDBBridge.save_conversation(new_conv)
        
        found = False
        for i, c in enumerate(st.session_state.local_conversations):
            if c['conversation_id'] == conv_id:
                st.session_state.local_conversations[i] = new_conv
                found = True
                break
        if not found:
            st.session_state.local_conversations.insert(0, new_conv)
    else:
        conv_id = st.session_state.current_conversation_id
        for i, c in enumerate(st.session_state.local_conversations):
            if c['conversation_id'] == conv_id:
                st.session_state.local_conversations[i]['messages'] = [m.model_dump() for m in st.session_state["chat_messages"]]
                st.session_state.local_conversations[i]['updated_at'] = datetime.now().isoformat()
                IndexedDBBridge.save_conversation(st.session_state.local_conversations[i])
                break

    debug_payload = response.metadata.get("debug", {})
    if debug_payload.get("needs_clarification") or debug_payload.get("needs_quantity_followup"):
        st.session_state["pending_query_for_clarification"] = debug_payload.get(
            "normalized_query", original_prompt
        )
    else:
        st.session_state["pending_query_for_clarification"] = None


def render_chat_history() -> None:
    for message in st.session_state["chat_messages"]:
        role = message.role if hasattr(message, 'role') else message['role']
        msg_text = message.message if hasattr(message, 'message') else message['message']
        rows = message.rows if hasattr(message, 'rows') else message.get('rows', [])
        cols = message.columns if hasattr(message, 'columns') else message.get('columns', [])
        sql = message.sql if hasattr(message, 'sql') else message.get('sql', "")
        metadata = message.metadata if hasattr(message, 'metadata') else message.get('metadata', {})

        with st.chat_message(role):
            st.write(msg_text)
            if rows and cols:
                st.dataframe(pd.DataFrame(rows, columns=cols), width="stretch")
            if sql:
                with st.expander("SQL"):
                    st.code(sql, language="sql")
            if metadata:
                debug_payload = metadata.get("debug")
                if debug_payload:
                    with st.expander("Debug"):
                        st.json(debug_payload)

def main() -> None:
    ensure_session_state()
    
    # Initialize Storage
    IndexedDBBridge.init_db()

    # --- Robust Persistent Login Restoration ---
    if not st.session_state.authenticated:
        if "session" in st.query_params:
            try:
                session_data = json.loads(st.query_params["session"])
                st.session_state.authenticated = True
                st.session_state.current_user = session_data
                st.query_params.clear()
                st.rerun()
            except Exception:
                st.query_params.clear()
        
        components.html(
            """
            <script>
            (function() {
                const session = localStorage.getItem('sql_chatbot_session');
                if (session) {
                    const url = new URL(window.parent.location.href);
                    if (!url.searchParams.has('session')) {
                        url.searchParams.set('session', session);
                        window.parent.location.href = url.href;
                    }
                }
            })();
            </script>
            """,
            height=0,
            width=0,
        )

    if not st.session_state.authenticated:
        render_login_page()
        return

    # --- Main Application Flow ---
    api_base_url = st.session_state.get("api_base_url") or default_api_base_url()
    client = get_api_client(api_base_url)
    history_store = get_history_store()

    render_sidebar(client, history_store)

    st.title("AI SQL Assistant")

    chat_container = st.container()
    with chat_container:
        render_chat_history()

    prompt = st.chat_input("Ask your data...")
    if prompt:
        handle_query(prompt, client, history_store)
        st.rerun()

if __name__ == "__main__":
    main()