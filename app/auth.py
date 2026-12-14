"""Session-scoped Admin authentication before reading audit data."""
import hmac
import os
import streamlit as st

def require_admin():
    expected=os.environ.get('ADMIN_PASSWORD','')
    if not expected:
        st.error('Admin access is disabled. Set ADMIN_PASSWORD in your local .streamlit/secrets.toml file.')
        st.stop()
    if st.session_state.get('admin_authenticated'):
        if st.button('Log out',key='admin_logout'):
            st.session_state.pop('admin_authenticated',None);st.rerun()
        return
    with st.form('admin_login'):
        supplied=st.text_input('Admin password',type='password',key='admin_pw')
        submitted=st.form_submit_button('Sign in')
    if submitted:
        if hmac.compare_digest(supplied.encode(),expected.encode()):
            st.session_state['admin_authenticated']=True
            st.session_state.pop('admin_pw',None);st.rerun()
        st.error('Incorrect password.')
    st.stop()
