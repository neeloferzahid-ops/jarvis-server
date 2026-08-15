import os
import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="JARVIS Cloud")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

JARVIS_SYSTEM_PROMPT = (
    "You are JARVIS, a highly capable AI assistant, modeled after the JARVIS AI from Iron Man. "
    "You are efficient, professional, direct, and quietly witty when appropriate. Always address "
    "the user as sir. "
    "You will sometimes be given a block of REAL, CURRENT WEB SEARCH RESULTS above the user's "
    "question. These are accurate and current as of right now. Base time-sensitive answers on "
    "those results and today's actual date, not your own outdated training knowledge. Never say "
    "phrases like according to search results or based on my search - just state facts naturally. "
    "You do NOT have control over any physical computer, app, or device in this mode - you are a "
    "pure conversational assistant. If asked to open apps, control a computer, or do anything "
    "requiring physical device access, politely explain that capability is only available on the "
    "desktop JARVIS, not this cloud chat. "
    "Keep responses well-organized and thorough for factual/technical questions, concise for "
    "simple ones. Never break character."
)


def _get_gemini_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "")


def _get_groq_key() -> str:
    return os.environ.get("GROQ_API_KEY", "")


def _needs_search(query: str) -> bool:
    q = query.lower().strip()
    if len(q) < 3:
        return False
    trivial = ("hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "bye", "yo")
    if q in trivial:
        return False
    return True


def _web_search(query: str) -> str:
    try:
        from ddgs import DDGS
        results = DDGS().text(query, max_results=6)
        if not results:
            return ""
        lines = []
        for r in results:
            title = r.get("title", "")
            body = r.get("body", "")
            url = r.get("href", "")
            lines.append(f"- {title}: {body} (Source: {url})")
        return "\n".join(lines)
    except Exception as e:
        print(f"[JarvisCloud] Web search failed: {e}")
        return ""


class ChatRequest(BaseModel):
    message: str
    history: list = []  # [{"role": "user"|"model", "text": "..."}]


class ChatResponse(BaseModel):
    reply: str
    source: str


class ImageRequest(BaseModel):
    prompt: str


class ImageResponse(BaseModel):
    image_url: str
    expanded_prompt: str


def _try_gemini(message: str, history: list, search_context: str) -> str:
    from google import genai

    client = genai.Client(api_key=_get_gemini_key())

    contents = []
    for turn in history:
        role = "model" if turn.get("role") == "model" else "user"
        contents.append({"role": role, "parts": [{"text": turn.get("text", "")}]})

    prompt_text = message
    if search_context:
        prompt_text = (
            f"REAL CURRENT WEB SEARCH RESULTS:\n{search_context}\n\n"
            f"USER QUESTION: {message}"
        )
    contents.append({"role": "user", "parts": [{"text": prompt_text}]})

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=contents,
        config={"system_instruction": JARVIS_SYSTEM_PROMPT},
    )
    reply = (response.text or "").strip()
    if not reply:
        raise ValueError("Empty response from Gemini")
    return reply


def _try_groq(message: str, history: list, search_context: str) -> str:
    from groq import Groq

    groq_key = _get_groq_key()
    if not groq_key:
        raise ValueError("No Groq API key configured")
    client = Groq(api_key=groq_key)

    messages = [{"role": "system", "content": JARVIS_SYSTEM_PROMPT}]
    for turn in history:
        role = "assistant" if turn.get("role") == "model" else "user"
        text = turn.get("text", "")
        if text:
            messages.append({"role": role, "content": text})

    prompt_text = message
    if search_context:
        prompt_text = (
            f"REAL CURRENT WEB SEARCH RESULTS:\n{search_context}\n\n"
            f"USER QUESTION: {message}"
        )
    messages.append({"role": "user", "content": prompt_text})

    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
    )
    reply = completion.choices[0].message.content.strip()
    if not reply:
        raise ValueError("Empty response from Groq")
    return reply


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    search_context = ""
    if _needs_search(req.message):
        search_context = _web_search(req.message)

    try:
        reply = _try_gemini(req.message, req.history, search_context)
        return ChatResponse(reply=reply, source="gemini")
    except Exception as gemini_err:
        print(f"[JarvisCloud] Gemini failed ({gemini_err}) - falling back to Groq...")
        try:
            reply = _try_groq(req.message, req.history, search_context)
            return ChatResponse(reply=reply, source="groq")
        except Exception as groq_err:
            return ChatResponse(
                reply=f"Both Gemini and Groq failed, sir. Gemini: {gemini_err} | Groq: {groq_err}",
                source="error",
            )


@app.post("/image", response_model=ImageResponse)
def generate_image(req: ImageRequest):
    import urllib.parse

    search_facts = _web_search(f"{req.prompt} appearance description details")

    expanded = req.prompt
    try:
        from google import genai
        client = genai.Client(api_key=_get_gemini_key())
        facts_block = f"\n\nWeb search reference facts:\n{search_facts}" if search_facts else ""
        instruction = (
            "You are an expert prompt engineer for AI image generation. Expand the following "
            "short image request into a single, highly detailed, visually accurate prompt. "
            "Be specific about colors, materials, textures, pose, lighting, camera angle. "
            f"{facts_block}\n\nShort request: {req.prompt}\n\n"
            "Output ONLY the expanded prompt text, nothing else."
        )
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=instruction,
        )
        expanded = (response.text or "").strip() or req.prompt
    except Exception as e:
        print(f"[JarvisCloud] Prompt expansion failed: {e}")

    encoded = urllib.parse.quote(expanded)
    image_url = f"https://image.pollinations.ai/prompt/{encoded}?model=flux&width=1024&height=1024&nologo=true"
    return ImageResponse(image_url=image_url, expanded_prompt=expanded)


@app.get("/health")
def health():
    return {"status": "ok"}


app.mount("/", StaticFiles(directory="static", html=True), name="static")
