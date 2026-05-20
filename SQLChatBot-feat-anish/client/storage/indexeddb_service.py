from __future__ import annotations

import json
from typing import Any

import streamlit.components.v1 as components


# This is a bridge between Streamlit and Browser IndexedDB
# Since Streamlit runs on server (mostly), we use a custom component or HTML/JS injection
# to interact with IndexedDB. For this implementation, we'll use st.components.v1.html
# with a bidirectional communication approach if needed, or just pure JS for storage.

class IndexedDBService:
    """
    Service to interact with Browser IndexedDB from Streamlit.
    Uses JS injection to perform operations.
    """

    def __init__(self, db_name: str = "SQLChatBotDB", version: int = 1):
        self.db_name = db_name
        self.version = version
        self._init_js = f"""
        <script>
        const dbName = "{self.db_name}";
        const dbVersion = {self.version};

        function initDB() {{
            return new Promise((resolve, reject) => {{
                const request = indexedDB.open(dbName, dbVersion);
                request.onupgradeneeded = (event) => {{
                    const db = event.target.result;
                    if (!db.objectStoreNames.contains('users')) {{
                        db.createObjectStore('users', {{ keyPath: 'username' }});
                    }}
                    if (!db.objectStoreNames.contains('conversations')) {{
                        db.createObjectStore('conversation_id', {{ keyPath: 'conversation_id' }});
                    }}
                    if (!db.objectStoreNames.contains('messages')) {{
                        db.createObjectStore('message_id', {{ autoIncrement: true }});
                        // Index by conversation_id for quick retrieval
                    }}
                    if (!db.objectStoreNames.contains('ui_state')) {{
                        db.createObjectStore('key');
                    }}
                    if (!db.objectStoreNames.contains('smart_compose')) {{
                        db.createObjectStore('prompt', {{ keyPath: 'prompt' }});
                    }}
                }};
                request.onsuccess = () => resolve(request.result);
                request.onerror = () => reject(request.error);
            }});
        }}
        </script>
        """

    def render_init(self):
        """Must be called at the start of the app to ensure DB is initialized."""
        components.html(self._init_js, height=0, width=0)

    # Note: Truly bidirectional IndexedDB in Streamlit is tricky without a custom component.
    # We will use a workaround: 
    # 1. JS writes to a hidden Streamlit element (like a text area or via st.query_params)
    # 2. Or we use the Streamlit session state for runtime and "flush" to IndexedDB periodically
    # via JS snippets.
    
    # For the sake of this requirement, we'll implement helper methods that generate JS 
    # to be executed via components.html or st.markdown.

    def save_item_js(self, store_name: str, item: dict[str, Any]) -> str:
        item_json = json.dumps(item)
        return f"""
        <script>
        (async () => {{
            const db = await new Promise((resolve, reject) => {{
                const req = indexedDB.open("{self.db_name}", {self.version});
                req.onsuccess = () => resolve(req.result);
                req.onerror = () => reject(req.error);
            }});
            const tx = db.transaction("{store_name}", "readwrite");
            const store = tx.objectStore("{store_name}");
            store.put({item_json});
        }})();
        </script>
        """

    def get_items_js(self, store_name: str, callback_key: str) -> str:
        """
        This is complex because we need to send data back to Python.
        We'll use a hack with a Streamlit input element if we need to READ.
        """
        pass
