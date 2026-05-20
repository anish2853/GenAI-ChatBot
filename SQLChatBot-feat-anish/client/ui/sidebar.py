import streamlit as st
import uuid
from datetime import datetime
from client.storage.indexeddb_bridge import IndexedDBBridge

def render_sidebar(client, history_store):
    with st.sidebar:
        st.title("AI SQL")
        
        if st.button("+ New Chat", use_container_width=True, type="primary"):
            st.session_state.current_conversation_id = str(uuid.uuid4())
            st.session_state.chat_messages = []
            st.session_state.pending_query_for_clarification = None
            st.rerun()

        st.divider()
        
        st.subheader("Recent Chats")
        search_query = st.text_input("Search chats", placeholder="Search...", label_visibility="collapsed")
        
        conversations = st.session_state.get("local_conversations", [])
        
        # Display conversations
        chat_list_container = st.container(height=400)
        with chat_list_container:
            # Sort: Pinned first, then by updated_at
            sorted_convs = sorted(
                [c for c in conversations if not c.get('archived', False)],
                key=lambda x: (not x.get('pinned', False), x.get('updated_at', '')),
                reverse=True
            )
            
            if not sorted_convs:
                st.caption("No recent chats")
            else:
                for conv in sorted_convs:
                    title = conv.get('title', 'Untitled Chat')
                    if search_query.lower() in title.lower():
                        render_conversation_item(conv)

        st.divider()
        
        # Database Connection
        with st.expander("🔌 Database Connection"):
            with st.form("db_conn_form", clear_on_submit=False):
                host = st.text_input("Host", value=st.session_state.db_host, key="sb_db_host")
                port = st.number_input("Port", value=st.session_state.db_port, key="sb_db_port")
                username = st.text_input("Username", value=st.session_state.db_username, key="sb_db_user")
                password = st.text_input("Password", type="password", value=st.session_state.db_password, key="sb_db_pass")
                
                if st.form_submit_button("Connect & Index", use_container_width=True):
                    try:
                        from shared.models.api import DatabaseConnectRequest
                        result = client.connect_database(
                            DatabaseConnectRequest(
                                host=host, port=int(port), username=username, password=password
                            )
                        )
                        st.session_state.db_host = host
                        st.session_state.db_port = int(port)
                        st.session_state.db_username = username
                        st.session_state.db_password = password
                        st.session_state.connection_snapshot = result.model_dump()
                        st.success(f"Connected to {result.database}")
                    except Exception as e:
                        st.error(str(e))

        # LLM Config
        with st.expander("🧠 LLM Configuration"):
            with st.form("llm_config_form", clear_on_submit=False):
                from shared.models.config import default_groq_models
                models = default_groq_models()
                api_key = st.text_input(
                    "Groq API Key", 
                    type="password", 
                    value=st.session_state.groq_api_key, 
                    key="sb_llm_key",
                    placeholder="Enter your key here"
                )
                model = st.selectbox("Model", options=models, index=0, key="sb_llm_model")
                
                if st.form_submit_button("Save Config", use_container_width=True):
                    try:
                        from shared.models.api import LLMConfigRequest
                        client.configure_llm(LLMConfigRequest(api_key=api_key, model=model))
                        st.session_state.groq_api_key = api_key
                        st.session_state.groq_model = model
                        st.success("Config saved")
                    except Exception as e:
                        st.error(str(e))

        st.divider()
        
        # User Profile
        if st.session_state.current_user:
            with st.popover(f"👤 {st.session_state.current_user['username']}", use_container_width=True):
                if st.button("Logout", use_container_width=True, key="sb_logout"):
                    st.session_state.authenticated = False
                    st.session_state.current_user = None
                    st.session_state.chat_messages = []
                    st.session_state.current_conversation_id = None
                    # Clear session from IndexedDB
                    js = f"""
                    (function() {{
                        const request = indexedDB.open("{IndexedDBBridge.DB_NAME}");
                        request.onsuccess = (event) => {{
                            const db = event.target.result;
                            const tx = db.transaction("sessions", "readwrite");
                            tx.objectStore("sessions").delete("current_session");
                        }};
                    }})();
                    """
                    IndexedDBBridge.execute_js(js)
                    st.rerun()

def render_conversation_item(conv):
    conv_id = conv['conversation_id']
    title = conv.get('title', 'Untitled Chat')
    is_active = st.session_state.current_conversation_id == conv_id
    is_pinned = conv.get('pinned', False)
    
    # Inline Rename View
    if st.session_state.get("editing_chat_id") == conv_id:
        with st.container():
            new_title = st.text_input("Rename", value=title, key=f"edit_{conv_id}", label_visibility="collapsed")
            c1, c2 = st.columns(2)
            if c1.button("✓", key=f"save_{conv_id}", use_container_width=True):
                update_local_conv(conv_id, {"title": new_title})
                st.session_state.editing_chat_id = None
                st.rerun()
            if c2.button("✕", key=f"cancel_{conv_id}", use_container_width=True):
                st.session_state.editing_chat_id = None
                st.rerun()
        return

    # Normal View with Menu
    col1, col2 = st.columns([8, 2])
    
    with col1:
        prefix = "📌 " if is_pinned else ""
        btn_type = "primary" if is_active else "secondary"
        if st.button(f"{prefix}{title}", key=f"btn_{conv_id}", use_container_width=True, type=btn_type):
            st.session_state.current_conversation_id = conv_id
            st.session_state.chat_messages = conv.get('messages', [])
            st.rerun()
            
    with col2:
        with st.popover("⋯", help="Options"):
            if st.button("📌 Pin" if not is_pinned else "📍 Unpin", key=f"pin_{conv_id}", use_container_width=True):
                update_local_conv(conv_id, {"pinned": not is_pinned})
                st.rerun()
            if st.button("✏️ Rename", key=f"ren_{conv_id}", use_container_width=True):
                st.session_state.editing_chat_id = conv_id
                st.rerun()
            if st.button("📁 Archive", key=f"arc_{conv_id}", use_container_width=True):
                update_local_conv(conv_id, {"archived": True})
                st.rerun()
            st.divider()
            if st.button("🗑️ Delete", key=f"del_{conv_id}", use_container_width=True):
                delete_local_conv(conv_id)
                st.rerun()

def update_local_conv(conv_id, updates):
    for i, conv in enumerate(st.session_state.local_conversations):
        if conv['conversation_id'] == conv_id:
            st.session_state.local_conversations[i].update(updates)
            st.session_state.local_conversations[i]['updated_at'] = datetime.now().isoformat()
            IndexedDBBridge.save_conversation(st.session_state.local_conversations[i])
            break

def delete_local_conv(conv_id):
    st.session_state.local_conversations = [c for c in st.session_state.local_conversations if c['conversation_id'] != conv_id]
    if st.session_state.current_conversation_id == conv_id:
        st.session_state.current_conversation_id = None
        st.session_state.chat_messages = []
    # Sync with IndexedDB
    js = f"""
    (function() {{
        const request = indexedDB.open("{IndexedDBBridge.DB_NAME}");
        request.onsuccess = (event) => {{
            const db = event.target.result;
            const tx = db.transaction("conversations", "readwrite");
            tx.objectStore("conversations").delete("{conv_id}");
        }};
    }})();
    """
    IndexedDBBridge.execute_js(js)
