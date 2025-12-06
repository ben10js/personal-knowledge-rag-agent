import streamlit as st, sys
sys.path.append('src')
from query_system import MetaCogQuery

st.set_page_config(page_title="MetaCog MVP", page_icon="🧠")
st.title("🧠 MetaCog-Minimal MVP")

@st.cache_resource
def load_system():
    return MetaCogQuery()

system = load_system()

query = st.text_input("질문:", placeholder="예: 내가 몰입에 대해 어떻게 생각했지?")

if st.button("검색 및 응답") and query:
    with st.spinner("처리 중..."):
        result = system.query(query)
    
    st.subheader("💬 AI 답변")
    st.markdown(result["answer"])
    
    st.subheader("📚 관련 기록")
    for i, r in enumerate(result["results"], 1):
        with st.expander(f"{i}. {r['source']}"):
            st.text(r['text'])
