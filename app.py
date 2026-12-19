"""Web UI:  streamlit run app.py"""
import streamlit as st

from price_agent.agent import PriceAgent, load_config

st.set_page_config(page_title="Price agent", page_icon="🛒")
st.title("Агент за сравнение на цени")
query = st.text_input("Какво търсиш?", "монитор 27 144hz до 200 евро")
use_llm = st.toggle("Използвай локален LLM (Ollama)", value=True)

if st.button("Търси") and query:
    settings, stores = load_config()
    agent = PriceAgent(settings, stores, use_llm=use_llm)
    with st.spinner("Агентът обикаля магазините..."):
        try:
            r = agent.run(query)
        finally:
            agent.close()
    st.success(r.explanation)
    st.dataframe([{"Продукт": g.best.title, "Магазин": g.best.store, "Цена €": g.best.price,
                   "Полезност": round(g.best.utility, 2), "Брой магазини": len(g.offers),
                   "Линк": g.best.url} for g in r.groups],
                 column_config={"Линк": st.column_config.LinkColumn()}, hide_index=True)
    with st.expander("Как мисли агентът (лог)"):
        st.code("\n".join(r.log))
    st.caption(f"{r.seconds} s")
