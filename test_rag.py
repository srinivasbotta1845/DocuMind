"""Offline pipeline test: fake embeddings and LLM, so no downloads are needed."""
from io import BytesIO
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from reportlab.pdfgen import canvas
import app as web
from rag import DocuMind

buf = BytesIO()
c = canvas.Canvas(buf)
for text in ["SentinelNet detects network intrusions.", "NETHRA detects objects."]:
    c.drawString(72, 700, text)
    c.showPage()
c.save()

web.bot = DocuMind(DeterministicFakeEmbedding(size=64), FakeListChatModel(responses=["ok [p. 1]"]))
client = web.app.test_client()
assert client.get("/").status_code == 200
assert client.post("/ask", json={"question": "hi"}).status_code == 400
r = client.post("/upload", data={"pdf": (BytesIO(buf.getvalue()), "a.pdf")})
assert r.status_code == 200 and r.json["chunks"] == 2, r.json
r = client.post("/ask", json={"question": "What is NETHRA?"})
assert r.json["answer"] == "ok [p. 1]" and {s["page"] for s in r.json["sources"]} == {1, 2}
print("All tests passed")
