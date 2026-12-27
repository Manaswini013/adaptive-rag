import pytest
from fastapi.testclient import TestClient

from app.embeddings import reset_embedder
from app.main import create_app
from tests.conftest import make_settings


@pytest.fixture()
def client(tmp_path, monkeypatch):
    reset_embedder()
    with TestClient(create_app(make_settings(tmp_path / "api"))) as c:
        yield c


def test_full_api_flow(client, corpus):
    assert client.get("/api/health").json()["status"] == "ok"
    pdf = (corpus / "helios_project_report.pdf").read_bytes()
    r = client.post("/api/documents", files=[("files", ("../../evil/helios.pdf", pdf, "application/pdf")),
                                             ("files", ("bad.exe", b"MZ", "application/octet-stream"))]).json()
    ok, bad = r["results"]
    assert ok["ok"] and ok["document"]["filename"] == "helios.pdf"
    assert not bad["ok"] and "Unsupported" in bad["error"]
    doc_id = ok["document"]["id"]
    assert client.get("/api/documents").json()["documents"][0]["id"] == doc_id
    chunks = client.get(f"/api/documents/{doc_id}/chunks?limit=3").json()
    assert chunks["total"] >= 3 and len(chunks["chunks"]) == 3
    assert client.get(f"/api/documents/{doc_id}/groups").json()["groups"]
    assert client.get(f"/api/documents/{doc_id}/validate").json()["ok"]
    assert client.get(f"/api/documents/{doc_id}/file").status_code == 200

    chat = client.post("/api/chat", json={"message": "Who leads the Helios Project?"}).json()
    assert not chat["abstained"] and chat["citations"] and "[[1]]" in chat["answer"]
    cid = chat["conversation_id"]
    follow = client.post("/api/chat", json={"message": "What is the boiling point of mercury?", "conversation_id": cid}).json()
    assert follow["abstained"] and follow["conversation_id"] == cid
    msgs = client.get(f"/api/conversations/{cid}").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert client.get("/api/metrics").json()["queries"] == 2
    assert "api_key" not in str(client.get("/api/settings").json()).lower()

    assert client.delete(f"/api/documents/{doc_id}").status_code == 200
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_validation_errors(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/chat", json={"message": "hi", "mode": "hack"}).status_code == 422
    assert client.get("/api/documents/nope").status_code == 404


# ----------------------------------------------------------------------------- upgrade: formats, scope, background indexing
def test_capabilities_lists_formats_and_ocr_state(client):
    c = client.get("/api/capabilities").json()
    assert {".docx", ".pptx", ".xlsx", ".xls", ".csv", ".png", ".jpg", ".tiff", ".md", ".txt", ".pdf"} <= set(c["extensions"])
    assert c["formats"]["csv"] and c["ocr"]["engine"] == "rapidocr" and c["reranker"]["mode"] == "lexical"


def test_upload_many_formats_in_the_background_then_ask_with_scope(client):
    from tests import make_files as mf
    files = [("files", ("projects.xlsx", mf.xlsx_bytes(), "application/octet-stream")),
             ("files", ("people.csv", mf.csv_bytes(), "text/csv")),
             ("files", ("deck.pptx", mf.pptx_bytes(), "application/octet-stream")),
             ("files", ("memo.docx", mf.docx_bytes(), "application/octet-stream"))]
    res = client.post("/api/documents?wait=false", files=files).json()["results"]
    assert all(r["ok"] for r in res) and all(r["document"]["status"] in ("pending", "indexed") for r in res)
    docs = {d["filename"]: d for d in client.get("/api/documents").json()["documents"]}
    assert all(d["status"] == "indexed" for d in docs.values())               # background tasks finished
    assert docs["deck.pptx"]["page_unit"] == "slide" and docs["projects.xlsx"]["page_unit"] == "sheet"
    assert docs["memo.docx"]["page_count"] == 2
    # scope: only the deck
    chat = client.post("/api/chat", json={"message": "When does the product launch?", "document_ids": [docs["deck.pptx"]["id"]]}).json()
    assert not chat["abstained"] and chat["question_type"] == "factual"
    assert {c["filename"] for c in chat["citations"]} == {"deck.pptx"} and chat["citations"][0]["page_label"] == "Slide 1"
    assert chat["missing_information"] == []
    # files can be opened again with the right media type
    f = client.get(f"/api/documents/{docs['projects.xlsx']['id']}/file")
    assert f.status_code == 200 and "spreadsheetml" in f.headers["content-type"]


def test_chat_response_exposes_gaps_and_question_type(client, corpus):
    pdf = (corpus / "helios_project_report.pdf").read_bytes()
    client.post("/api/documents", files=[("files", ("helios.pdf", pdf, "application/pdf"))])
    chat = client.post("/api/chat", json={"message": "Who leads the Helios Project, and what is the capital of Mars?"}).json()
    assert "Okafor" in chat["answer"] and chat["missing_information"] and chat["details"]["question_type"] == "factual"
    msgs = client.get(f"/api/conversations/{chat['conversation_id']}").json()["messages"]
    assert msgs[-1]["payload"]["missing_information"] == chat["missing_information"]      # persisted with the message


def test_duplicate_and_bad_uploads_in_background_mode(client):
    from tests import make_files as mf
    one = [("files", ("people.csv", mf.csv_bytes(), "text/csv"))]
    first = client.post("/api/documents?wait=false", files=one).json()["results"][0]
    again = client.post("/api/documents?wait=false", files=one).json()["results"][0]
    assert first["ok"] and again["ok"] and again["duplicate"]
    bad = client.post("/api/documents?wait=false", files=[("files", ("x.docx", b"not a zip", "application/octet-stream"))]).json()["results"][0]
    assert not bad["ok"] and "not a valid Office" in bad["error"]


def test_reopened_conversation_retains_scope_and_question(client):
    res = client.post("/api/documents", files=[("files", ("note.txt", b"Doors open at 09:00.", "text/plain"))])
    did = res.json()["results"][0]["document"]["id"]
    q = "When do doors open?"
    chat = client.post("/api/chat", json={"message": q, "document_ids": [did]}).json()
    thread = client.get("/api/conversations/" + chat["conversation_id"]).json()["messages"]
    assert thread[-1]["payload"]["question"] == q and thread[-1]["payload"]["document_ids"] == [did]
    assert client.post("/api/chat", json={"message": "   "}).status_code == 422
