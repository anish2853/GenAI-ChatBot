import streamlit as st
import json

def execute_js(js_code: str):
    st.components.v1.html(f"<script>{js_code}</script>", height=0, width=0)

class IndexedDBBridge:
    DB_NAME = "SQLChatBotDB"
    VERSION = 1

    @staticmethod
    def init_db():
        js = f"""
        (function() {{
            const request = indexedDB.open("{IndexedDBBridge.DB_NAME}", {IndexedDBBridge.VERSION});
            request.onupgradeneeded = (event) => {{
                const db = event.target.result;
                if (!db.objectStoreNames.contains('users')) db.createObjectStore('users', {{ keyPath: 'username' }});
                if (!db.objectStoreNames.contains('conversations')) db.createObjectStore('conversation_id', {{ keyPath: 'conversation_id' }});
                if (!db.objectStoreNames.contains('messages')) db.createObjectStore('id', {{ autoIncrement: true }});
                if (!db.objectStoreNames.contains('sessions')) db.createObjectStore('key');
                if (!db.objectStoreNames.contains('smart_compose')) db.createObjectStore('prompt', {{ keyPath: 'prompt' }});
            }};
        }})();
        """
        execute_js(js)

    @staticmethod
    def save_conversation(conversation: dict):
        conv_json = json.dumps(conversation)
        js = f"""
        (function() {{
            const request = indexedDB.open("{IndexedDBBridge.DB_NAME}");
            request.onsuccess = (event) => {{
                const db = event.target.result;
                const tx = db.transaction("conversations", "readwrite");
                tx.objectStore("conversations").put({conv_json});
            }};
        }})();
        """
        execute_js(js)

    @staticmethod
    def save_user(user: dict):
        user_json = json.dumps(user)
        js = f"""
        (function() {{
            const request = indexedDB.open("{IndexedDBBridge.DB_NAME}");
            request.onsuccess = (event) => {{
                const db = event.target.result;
                const tx = db.transaction("users", "readwrite");
                tx.objectStore("users").put({user_json});
            }};
        }})();
        """
        execute_js(js)

    @staticmethod
    def save_session(session_data: dict):
        session_json = json.dumps(session_data)
        # Save to LocalStorage for quick retrieval on refresh
        js = f"""
        (function() {{
            localStorage.setItem('sql_chatbot_session', '{session_json}');
            // Also save to IndexedDB for consistency, though localStorage is primary for quick restore
            const request = indexedDB.open("{IndexedDBBridge.DB_NAME}");
            request.onsuccess = (event) => {{
                const db = event.target.result;
                const tx = db.transaction("sessions", "readwrite");
                tx.objectStore("sessions").put({{key: "current_session", data: {session_json}}});
            }};
        }})();
        """
        execute_js(js)

    @staticmethod
    def clear_session():
        js = f"""
        (function() {{
            localStorage.removeItem('sql_chatbot_session');
            const request = indexedDB.open("{IndexedDBBridge.DB_NAME}");
            request.onsuccess = (event) => {{
                const db = event.target.result;
                const tx = db.transaction("sessions", "readwrite");
                tx.objectStore("sessions").delete("current_session");
            }};
        }})();
        """
        execute_js(js)

    @staticmethod
    def execute_js(js_code: str):
        execute_js(js_code)
