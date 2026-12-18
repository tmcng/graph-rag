"""Conversation tests without external requests."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from demo_app.adapters import BaselineRAGAdapter, GraphRAGAdapter, PipelineResponse
from demo_app.conversation import history_messages, retrieval_question


def test_shared_chat_history():
    def reply(name):
        def answer(question, **kwargs):
            return PipelineResponse(name, "live", f"{name} · {question}", entities=["Gia Long"])
        return answer

    with patch.object(BaselineRAGAdapter, "query", side_effect=reply("RAG")) as rag, \
         patch.object(GraphRAGAdapter, "query", side_effect=reply("Graph")) as graph:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "demo_app/app.py"),
                                default_timeout=90).run()
        app.radio(key="demo_page").set_value("Hỏi đáp").run()
        assert not app.exception, app.exception

        def send(text):
            app.chat_input(key="qa_question").set_value(text).run()
            assert not app.exception, app.exception

        send("Gia Long là ai?")
        send("Ông lên ngôi năm nào?")
        assert len(app.chat_message) == 2
        assert [msg.text[0].value for msg in app.chat_message] == ["Gia Long là ai?", "Ông lên ngôi năm nào?"]
        assert len(app.get("iframe")) == 1
        assert sum(m.value == "Đồ thị được kích hoạt" for m in app.subheader) == 1
        for name, client in [("RAG", rag), ("Graph", graph)]:
            assert client.call_args.kwargs["history"] == [
                {"role": "user", "content": "Gia Long là ai?"},
                {"role": "assistant", "content": f"{name} · Gia Long là ai?"},
            ]
        assert len([b for b in app.button if (b.key or "").startswith("qa_chat_")]) == 1
        app.button(key="qa_new").click().run()
        assert not app.chat_message
        send("Minh Mạng là ai?")
        assert rag.call_args.kwargs["history"] == graph.call_args.kwargs["history"] == []
        app.text_input(key="qa_history_search").set_value("lên ngôi").run()
        assert [b.key for b in app.button if (b.key or "").startswith("qa_chat_")] == ["qa_chat_0"]
        app.button(key="qa_chat_0").click().run()
        assert len(app.chat_message) == 2
        app.radio(key="demo_page").set_value("Dashboard").run()
        app.radio(key="demo_page").set_value("Hỏi đáp").run()
        assert len(app.chat_message) == 2
        app.toggle(key="graphrag_enabled").set_value(False).run()
        send("Ông có bao nhiêu con?")
        previous = rag.call_args.kwargs["history"]
        assert len(previous) == 4 and "Minh Mạng" not in str(previous)
        assert len(app.chat_message) == 3
        app.button(key="qa_clear").click().run()
        assert not app.exception and not app.chat_message
        assert rag.call_count == 4 and graph.call_count == 3


def test_bounded_history():
    rows = [{"question": "A", "rag": PipelineResponse("RAG", "live", "answer")},
            {"question": "B", "rag": PipelineResponse("RAG", "live", "ok")}]
    assert history_messages(rows, "rag", 3) == [
        {"role": "user", "content": "B"}, {"role": "assistant", "content": "ok"}]
    rows[-1]["rag"].error = "failure"
    assert "ok" not in str(history_messages(rows, "rag"))
    assert retrieval_question("Minh Mạng là ai?", history_messages(rows, "rag")) == "Minh Mạng là ai?"


def test_rag_context_reaches_client():
    from rag_baseline.rag_pipeline import BaselineRAG
    adapter = BaselineRAGAdapter()
    rag = adapter._live_rag = BaselineRAG.__new__(BaselineRAG)
    rag.index_meta = {}
    rag.chunks = []
    rag.config = SimpleNamespace(top_k=10, top_n=5, model_name="test", system_prompt="test",
                                 temperature=0, max_tokens=None)
    rag.retrieve = Mock(return_value=[])
    rag.rerank = Mock(return_value=[])
    rag._get_llm_client = Mock()
    create = rag._get_llm_client.return_value.chat.completions.create
    create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="1802"))])
    history = [{"role": "user", "content": "Gia Long là ai?"},
               {"role": "assistant", "content": "Vua đầu tiên của triều Nguyễn."}]
    result = adapter.query("Ông lên ngôi năm nào?", mode="live", history=history)
    assert result.answer == "1802", result.error
    assert "Gia Long" in rag.retrieve.call_args.kwargs["question"]
    assert rag.rerank.call_args.kwargs["question"] == rag.retrieve.call_args.kwargs["question"]
    messages = create.call_args.kwargs["messages"]
    assert messages[1:-1] == history
    assert "Ông lên ngôi năm nào?" in messages[-1]["content"]


def test_graph_followup_without_live_index():
    from evaluation.graph_metrics import load_graph_file

    graph = load_graph_file(Path("artifacts/graph_rag/graph_chunk_entity_relation.graphml"))
    adapter = GraphRAGAdapter()
    history = [{"role": "user", "content": "Gia Long là ai?"},
               {"role": "assistant", "content": "Vua đầu tiên của triều Nguyễn."}]
    with patch.object(adapter, "_get_batch_cache", side_effect=AssertionError("stale cache")):
        result = adapter.query("Ông lên ngôi năm nào?", graph, mode="batch_cache", history=history)
    assert result.mode == "demo_ppr"
    assert "Gia Long" in result.entities


def test_live_restart_and_independent_failure():
    from rag_baseline.rag_pipeline import BaselineRAG

    def offline_llm(question, contexts, history):
        assert contexts and any("Thực thể" in c["metadata"]["title"] for c in contexts)
        return {"answer": "1802", "model_name": "test", "token_usage": {"total_tokens": 25}}

    with patch.object(BaselineRAGAdapter, "query", side_effect=RuntimeError("test error")), \
         patch.object(BaselineRAG, "call_llm", side_effect=offline_llm) as llm, \
         patch.object(GraphRAGAdapter, "_get_batch_cache", side_effect=AssertionError("cache")):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "demo_app/app.py"),
                                default_timeout=90).run()
        app.radio(key="demo_page").set_value("Hỏi đáp").run()
        app.toggle(key="rag_enabled").set_value(False).run()
        app.toggle(key="graphrag_enabled").set_value(False).run()
        app.button(key="restart_pipelines").click().run()
        assert not app.exception, app.exception
        assert app.toggle(key="rag_enabled").value and app.toggle(key="graphrag_enabled").value
        assert app.selectbox(key="qa_graph_backend").value == "graph_live"
        app.chat_input(key="qa_question").set_value("Vua Gia Long lên ngôi năm nào?").run()
        assert not app.exception, app.exception
        assert app.session_state["pipeline_status"]["rag"]["state"] == "error"
        assert app.session_state["pipeline_status"]["graphrag"]["state"] == "ready"
        assert any(m.value == "1802" for m in app.markdown)
        app.button(key="restart_pipelines").click().run()
        assert len(app.chat_message) == 1
        assert llm.call_count == 1


def test_retry_failed_turn_preserves_conversation():
    def answer(question, history, **kwargs):
        assert len(history) in (0, 2)
        if question == "Hỏi tiếp" and not recovered:
            raise TypeError("unexpected keyword argument 'history'")
        return PipelineResponse("Test", "live", "Trả lời", entities=["Minh Mạng"])

    recovered = False
    with patch.object(BaselineRAGAdapter, "query", side_effect=answer) as rag, \
         patch.object(GraphRAGAdapter, "query", side_effect=answer):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "demo_app/app.py"),
                                default_timeout=90).run()
        app.radio(key="demo_page").set_value("Hỏi đáp").run()
        app.chat_input(key="qa_question").set_value("Minh Mạng").run()
        app.chat_input(key="qa_question").set_value("Hỏi tiếp").run()
        assert len(app.error) == 2
        recovered = True
        app.run()
        app.button(key="qa_retry").click().run()
        assert not app.exception and not app.error, app.exception
        assert len(app.chat_message) == 2
        assert rag.call_count == 3
        assert rag.call_args.kwargs["history"][0]["content"] == "Minh Mạng"
