import streamlit as st
from gui.interface import renderizar_interface

# Deve ser o primeiro comando Streamlit do script
st.set_page_config(page_title="Projeto PDI - UFPB", page_icon="🖼️", layout="wide")

if __name__ == "__main__":
    renderizar_interface()