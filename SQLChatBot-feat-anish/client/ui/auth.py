import streamlit as st
import uuid
from client.storage.indexeddb_bridge import IndexedDBBridge

def render_login_page():
    st.markdown("""
        <style>
        .auth-container {
            max-width: 400px;
            margin: auto;
            padding: 2rem;
            border-radius: 10px;
            background-color: #1e1e1e;
        }
        </style>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.title("AI SQL Assistant")
        
        if st.session_state.auth_view == "login":
            st.subheader("Login")
            with st.form("login_form", clear_on_submit=False): # Wrapped login in a form
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login", use_container_width=True)
                
                if submitted:
                    # Temporary local-only check
                    # In real scenario, we'd check IndexedDB or Backend
                    if username and password:
                        user_data = {"username": username, "id": str(uuid.uuid4())}
                        st.session_state.authenticated = True
                        st.session_state.current_user = user_data
                        
                        # Save session to IndexedDB and LocalStorage for persistence
                        IndexedDBBridge.save_session(user_data)
                        st.rerun()
                    else:
                        st.error("Please enter credentials")
            
            st.button("Create an account", on_click=lambda: st.session_state.update({"auth_view": "signup"}), type="secondary")
            
        else:
            st.subheader("Create Account")
            with st.form("signup_form", clear_on_submit=False): # Wrapped signup in a form
                new_username = st.text_input("Username")
                new_password = st.text_input("Password", type="password")
                confirm_password = st.text_input("Confirm Password", type="password")
                signup_submitted = st.form_submit_button("Sign Up", use_container_width=True)
                
                if signup_submitted:
                    if new_password != confirm_password:
                        st.error("Passwords do not match")
                    elif new_username and new_password:
                        # Save to IndexedDB (local auth placeholder)
                        user_data = {"username": new_username, "password": new_password, "id": str(uuid.uuid4())}
                        IndexedDBBridge.save_user(user_data)
                        st.success("Account created! Please login.")
                        st.session_state.auth_view = "login"
                        st.rerun() # Rerun to switch to login view
                    else:
                        st.error("Please fill all fields")
                    
            st.button("Already have an account? Login", on_click=lambda: st.session_state.update({"auth_view": "login"}), type="secondary")

        st.divider()
        st.button("Continue with Google (Demo)", use_container_width=True, disabled=True)