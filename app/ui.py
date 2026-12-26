"""FormBuddy basic web UI (Gradio): speak or type, share a form photo, tap a box; hear the gist, see the details.

Run on the laptop:   python app/ui.py            -> http://127.0.0.1:7860
Run in Colab:        notebook section 6 (Colab's own link; GRADIO_ROOT_PATH set to it so images and audio load)
"Fast mode" (laptop CPU only): a FUNSD form is described from its ground-truth answer key instead of running the
VLM (about 3-5 min per form on CPU); any other photo always goes through the real pipeline. It is ticked by default
only when there is no GPU: on a GPU (Colab T4) every photo goes through the real VLM.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from functools import lru_cache
from pathlib import Path

import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
# .env (HF_HOME=D:/hf-cache) must be loaded BEFORE gradio: gradio imports huggingface_hub, which fixes its
# cache folder at import time; loading it later silently sent model downloads to C:\Users\...\.cache.
load_dotenv(ROOT / ".env")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage pings to outside services (forms hold personal data)
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

from formbuddy.agent.llm import OllamaLLM  # noqa: E402
from formbuddy.dialogue.manager import Session  # noqa: E402
from formbuddy.pipeline import PerceptionResult, perceive_turn  # noqa: E402
from formbuddy.response import gist  # noqa: E402
from formbuddy.response.reply import compose, speak  # noqa: E402


def pixel_hash(path) -> str:
    """md5 of the decoded RGB pixels: the same for a FUNSD PNG and gradio's re-saved copy of it (file bytes differ)."""
    with Image.open(path) as im:
        return hashlib.md5(np.asarray(im.convert("RGB")).tobytes()).hexdigest()


@lru_cache(maxsize=1)
def funsd_index() -> dict[str, str]:
    """Pixel hash of every FUNSD image -> doc id (to recognise a FUNSD form in fast mode)."""
    from formbuddy.data.funsd import iter_forms

    return {pixel_hash(f.image_path): f.doc_id for f in iter_forms()}


def has_gpu() -> bool:
    """True when a CUDA GPU is present: then the UI runs the real VLM on every photo by default (fast mode off)."""
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def new_session() -> dict:
    """Fresh conversation state for one browser tab."""
    return {"session": Session(OllamaLLM(), session_id="ui", run_id="ui"), "tap": None, "images": {}, "chat": [], "hashes": {}}


def _audio(reply) -> tuple[int, np.ndarray] | None:
    """Gradio audio value from a synthesised reply."""
    if reply.audio is None or len(reply.audio.audio) < 10:
        return None
    return reply.audio.sample_rate, (np.clip(reply.audio.audio, -1, 1) * 32767).astype(np.int16)


def _details(reply) -> str:
    """Markdown for the details panel: numbered steps + the evidence table + which views were chosen."""
    parts = []
    if reply.steps:
        parts.append("\n".join(f"{i}. {s}" for i, s in enumerate(reply.steps, 1)))
    if reply.table_md:
        parts.append(reply.table_md)
    parts.append(f"<sub>view: {', '.join(reply.modes)} · evidence: {', '.join(reply.evidence) or '-'}</sub>")
    return "\n\n".join(parts)


def _render(st: dict, turn, user_label: str):
    """Compose + speak the reply and return all output component values."""
    sess: Session = st["session"]
    reply = speak(compose(turn, sess.store, st["images"], mask=sess._out))
    st["chat"] += [{"role": "user", "content": user_label}, {"role": "assistant", "content": reply.display_text}]
    marked = reply.image if reply.image is not None else (st["images"].get(sess.state.active_form) if sess.state.active_form else None)
    return (st["chat"], marked, _audio(reply), _details(reply), gr.update(choices=reply.options, value=None, visible=bool(reply.options)),
            turn.trace.get("stages", {}).get("react", {}), st)


def on_image(img_path, fast: bool, st: dict):
    """New form photo: acknowledge at once (spoken), then perceive and reply."""
    from formbuddy.response.tts import synthesize

    sess: Session = st["session"]
    lang = sess.state.language
    h = pixel_hash(img_path)
    if h in st["hashes"]:  # the same photo again (e.g. a click on the photo re-opened the file picker): keep one copy
        n = st["hashes"][h]
        msg = sess._say(f"This is the same photo as form {n}; I already have it. Tap a box on the right-hand image and ask.",
                        f"यह वही फ़ोटो है (फ़ॉर्म {n}), मेरे पास पहले से है। दाईं ओर की तस्वीर में बॉक्स पर टैप करके पूछिए।")
        st["chat"] += [{"role": "assistant", "content": msg}]
        yield st["chat"], st["images"].get(n), None, "", gr.update(visible=False), {}, st
        return
    ack = gist.ack("image", lang)
    a = synthesize(ack, lang)
    yield (st["chat"] + [{"role": "assistant", "content": ack}], None, (a.sample_rate, (a.audio * 32767).astype(np.int16)),
           "", gr.update(visible=False), {}, st)
    img = Image.open(img_path).convert("RGB")
    doc = funsd_index().get(h) if fast else None
    if doc:
        from formbuddy.data.funsd import load_form
        from formbuddy.data.oracle import oracle_visual

        p = PerceptionResult(visual=oracle_visual(load_form(doc), "unknown", img))
    else:
        p = perceive_turn(image=img, write_trace=False, run_id="ui")
    st["images"][len(sess.state.forms) + 1] = img
    st["tap"] = None
    turn = sess.handle_turn(p, image_name=Path(img_path).name, image=img)
    if sess.state.forms and st["images"].get(len(sess.state.forms)) is img:
        st["hashes"][h] = len(sess.state.forms)
    yield _render(st, turn, "📷 " + Path(img_path).name)


def on_tap(evt: gr.SelectData, st: dict):
    """Remember where the user tapped on the form (pixel coordinates of the original photo) and name the box."""
    st["tap"] = tuple(evt.index)
    sess: Session = st["session"]
    form = sess.state.form(sess.state.active_form) if sess.state.forms else None
    hit = None
    if form and form.description:
        x, y = st["tap"]
        for f in form.description.fields:  # the label or the value box under the finger
            for b in (f.bbox, getattr(f, "value_bbox", None)):
                if b and b[0] - 8 <= x <= b[2] + 8 and b[1] - 8 <= y <= b[3] + 8:
                    hit = f.label
    where = f"the **{hit}** box" if hit else f"point {st['tap']}"
    return f"👆 Tapped {where}: now ask about it (e.g. 'इस बॉक्स में क्या लिखना है?').", st


def on_send(text: str, audio_path, lang: str, st: dict):
    """A spoken or typed turn (plus the last tap, if any)."""
    sess: Session = st["session"]
    language = None if lang == "auto" else lang
    tap, st["tap"] = st["tap"], None
    if audio_path:
        p = perceive_turn(audio=audio_path, language=language, write_trace=False, run_id="ui")
        label = "🎤 " + (p.voice.asr.text if p.voice and p.voice.asr else "(no speech)")
        turn = sess.handle_turn(p, tap=tap, language=language)
    else:
        label = text or "(tap)"
        turn = sess.handle_turn(text=text or "What goes in this box?", tap=tap, language=language)
    return (*_render(st, turn, label), "", None)


def on_option(choice: str, lang: str, st: dict):
    """A button/option was picked: send it as the user's answer ('1. DATE:' -> '1')."""
    if not choice:
        return (gr.update(),) * 7 + ("", None)
    answer = choice.split(".", 1)[0] if choice[:1].isdigit() and "." in choice[:3] else choice.split(" / ")[-1]
    return on_send(answer, None, lang, st)


def build_ui() -> gr.Blocks:
    """Assemble the Gradio page."""
    with gr.Blocks(title="FormBuddy: form help in Hindi & English", analytics_enabled=False) as demo:
        st = gr.State(new_session)
        gr.Markdown("## 📝 FormBuddy: फ़ॉर्म भरने में मदद (Hindi · English)\nShare a photo of your form, tap a box, and ask by voice or text.")
        with gr.Row():
            with gr.Column(scale=1):
                photo = gr.Image(label="1 · Upload the form photo", type="filepath", sources=["upload", "clipboard"],
                                 format="png")  # lossless: gradio's default webp would change the pixels
                fast = gr.Checkbox(value=not has_gpu(), label="Fast mode on CPU (FUNSD answer key instead of the VLM for FUNSD forms)")
                tap_note = gr.Markdown("")
                mic = gr.Audio(label="2 · Speak (sent when you stop recording)", sources=["microphone", "upload"], type="filepath")
                text = gr.Textbox(label="…or type", placeholder="इस बॉक्स में क्या लिखना है? / What goes in this box?")
                with gr.Row():
                    lang = gr.Radio(["auto", "hi", "en"], value="auto", label="Language")
                    send = gr.Button("Send ▶", variant="primary")
            with gr.Column(scale=1):
                chat = gr.Chatbot(label="Conversation", height=280)
                voice_out = gr.Audio(label="Spoken reply", autoplay=True, interactive=False)
                options = gr.Radio([], label="Choose", visible=False)
                marked = gr.Image(label="The form: tap a box here, then ask", interactive=False)
                details = gr.Markdown()
                with gr.Accordion("Tool calls (ReAct trace)", open=False):
                    trace = gr.JSON()
        outs = [chat, marked, voice_out, details, options, trace, st]
        # one turn at a time: a question sent while the photo is still being read waits for it (same queue)
        one = dict(concurrency_id="turn", concurrency_limit=1)
        photo.upload(on_image, [photo, fast, st], outs, **one)
        photo.select(on_tap, [st], [tap_note, st])
        marked.select(on_tap, [st], [tap_note, st])  # tapping the right-hand image never opens the file picker
        send.click(on_send, [text, mic, lang, st], outs + [text, mic], **one)
        # a voice note goes as soon as the recording stops (before, it waited for "Send" and was easy to lose);
        # an uploaded audio file still goes with "Send" (avoids a double send if a browser also fires upload)
        mic.stop_recording(on_send, [text, mic, lang, st], outs + [text, mic], **one)
        text.submit(on_send, [text, mic, lang, st], outs + [text, mic], **one)
        options.change(on_option, [options, lang, st], outs + [text, mic], **one)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="public link (Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build_ui().launch(server_name="127.0.0.1", server_port=args.port, share=args.share)
