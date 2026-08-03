import os
# Suppress Hugging Face symlink warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import gradio as gr
import ollama
import sqlite3
import json
import pandas as pd
import numpy as np
from faster_whisper import WhisperModel

# ---------------------------------------------------------------------------
# CONFIG & INIT DB
# ---------------------------------------------------------------------------
STT_MODEL_SIZE = os.environ.get("STT_MODEL_SIZE", "base")
OLLAMA_MODEL = "batiai/gemma4-e2b:q4"
OLLAMA_KEEP_ALIVE = "30m"
WHISPER_TARGET_SR = 16000

def init_db():
    conn = sqlite3.connect("sabiledger.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            description TEXT,
            amount INTEGER,
            transaction_type TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ---------------------------------------------------------------------------
# INIT MODELS
# ---------------------------------------------------------------------------
print(f"[SYSTEM] Loading local Whisper Speech Engine ({STT_MODEL_SIZE})...")
stt_model = WhisperModel(
    STT_MODEL_SIZE,
    device="cpu",
    compute_type="int8",
    cpu_threads=os.cpu_count(),
)
print("[SYSTEM] Speech-to-Text ready.")

print("[SYSTEM] Warming up LLM (Ollama)...")
try:
    ollama.generate(model=OLLAMA_MODEL, prompt="warmup", keep_alive=OLLAMA_KEEP_ALIVE)
    print("[SYSTEM] LLM warm and ready.")
except Exception as e:
    print(f"[WARNING] LLM warmup failed: {e}")

SYSTEM_PROMPT = """
You are SabiLedger AI, a strict offline financial assistant for informal market traders. 
Your job is to parse transaction requests into structured JSON data.
Extract: 
- 'description': clear transaction title
- 'amount': integer value only
- 'type': 'credit' for income/sales/money received, or 'debit' for expenses/purchases/payouts

Respond ONLY with a valid JSON object. Do not include markdown code blocks, explanations, or extra text.
Example input: "I sell fish for 15000 naira"
Example output: {"description": "Sold fish", "amount": 15000, "type": "credit"}
"""

# ---------------------------------------------------------------------------
# AUDIO HELPERS
# ---------------------------------------------------------------------------
def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = WHISPER_TARGET_SR) -> np.ndarray:
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32)
    duration = len(audio) / orig_sr
    target_length = max(1, int(duration * target_sr))
    original_indices = np.linspace(0, len(audio) - 1, num=len(audio))
    target_indices = np.linspace(0, len(audio) - 1, num=target_length)
    resampled = np.interp(target_indices, original_indices, audio)
    return resampled.astype(np.float32)

def prepare_audio(sr: int, data: np.ndarray) -> np.ndarray:
    audio = data.astype(np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    peak = np.max(np.abs(audio)) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / 32768.0
    return resample_audio(audio, sr)

def is_silent(audio: np.ndarray, threshold: float = 0.002) -> bool:
    if audio.size == 0:
        return True
    rms = np.sqrt(np.mean(np.square(audio)))
    return rms < threshold

# ---------------------------------------------------------------------------
# RECORDING HANDLERS
# ---------------------------------------------------------------------------
def on_start_recording():
    return None, "🔴 Recording... 0.0s captured"

def on_stream_chunk(chunk, buffer):
    if chunk is None:
        return buffer, "🔴 Recording... 0.0s captured"
    sr, data = chunk
    piece = prepare_audio(sr, data)
    buffer = piece if buffer is None or buffer.size == 0 else np.concatenate([buffer, piece])
    duration = len(buffer) / WHISPER_TARGET_SR
    return buffer, f"🔴 Recording... {duration:.1f}s captured"

def on_stop_recording(buffer):
    if buffer is None or buffer.size == 0:
        return "⚠️ Nothing captured — try recording again."
    duration = len(buffer) / WHISPER_TARGET_SR
    return f"✅ Captured {duration:.1f}s — ready to process."

# ---------------------------------------------------------------------------
# DASHBOARD METRICS & TABLE FETCHING
# ---------------------------------------------------------------------------
def get_ledger_data():
    conn = sqlite3.connect("sabiledger.db")
    df = pd.read_sql_query("SELECT id, timestamp, description, amount, transaction_type FROM transactions ORDER BY id DESC", conn)
    conn.close()

    if df.empty:
        return "₦0", "₦0", "₦0", "0", pd.DataFrame(columns=["ID", "Time", "Description", "Amount (₦)", "Type"])

    credits = df[df['transaction_type'] == 'credit']['amount'].sum()
    debits = df[df['transaction_type'] == 'debit']['amount'].sum()
    balance = credits - debits
    count = len(df)

    # Format table for display
    df.columns = ["ID", "Time", "Description", "Amount (₦)", "Type"]
    df['Type'] = df['Type'].str.upper()
    df['Amount (₦)'] = df['Amount (₦)'].apply(lambda x: f"₦{x:,}")
    
    return f"₦{credits:,}", f"₦{debits:,}", f"₦{balance:,}", str(count), df

# ---------------------------------------------------------------------------
# MAIN PROCESSOR
# ---------------------------------------------------------------------------
def transcribe_and_record(mic_buffer, uploaded_audio, text_fallback=""):
    raw_transcript = ""
    timing_note = ""
    audio = None

    if mic_buffer is not None and mic_buffer.size > 0:
        audio = mic_buffer
    elif uploaded_audio is not None:
        sr, data = uploaded_audio
        audio = prepare_audio(sr, data)

    if audio is not None:
        if is_silent(audio):
            c, d, b, cnt, table = get_ledger_data()
            return "⚠️ No sound detected in recording. Check your microphone settings.", "", "", c, d, b, cnt, table

        try:
            t0 = time.time()
            segments, info = stt_model.transcribe(
                audio, beam_size=1, vad_filter=True, language="en", condition_on_previous_text=False
            )
            raw_transcript = " ".join(seg.text for seg in segments).strip()
            t1 = time.time()
            timing_note += f"STT: {t1 - t0:.1f}s"
        except Exception as e:
            c, d, b, cnt, table = get_ledger_data()
            return f"Audio transcription failed: {str(e)}", "", "", c, d, b, cnt, table

        if not raw_transcript:
            c, d, b, cnt, table = get_ledger_data()
            return "⚠️ Audio captured but no speech detected.", "", "", c, d, b, cnt, table

    elif text_fallback and text_fallback.strip():
        raw_transcript = text_fallback.strip()
    else:
        c, d, b, cnt, table = get_ledger_data()
        return "Please provide either voice audio or type a transaction.", "", "", c, d, b, cnt, table

    # LLM Processing
    try:
        t2 = time.time()
        response = ollama.generate(
            model=OLLAMA_MODEL,
            system=SYSTEM_PROMPT,
            prompt=raw_transcript,
            format="json",
            keep_alive=OLLAMA_KEEP_ALIVE,
            options={"temperature": 0, "num_predict": 150},
        )
        t3 = time.time()
        timing_note += f" | LLM: {t3 - t2:.1f}s"

        raw_output = response["response"].strip()
        data_parsed = json.loads(raw_output)

        conn = sqlite3.connect("sabiledger.db")
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO transactions (description, amount, transaction_type) VALUES (?, ?, ?)",
            (data_parsed["description"], data_parsed["amount"], data_parsed["type"]),
        )
        conn.commit()
        conn.close()

        status_msg = f"✅ Saved '{data_parsed['description']}' (₦{data_parsed['amount']:,}) [{data_parsed['type'].upper()}] — {timing_note}"
        
        # Fetch fresh metrics
        c, d, b, cnt, table = get_ledger_data()
        
        return status_msg, raw_transcript, raw_output, c, d, b, cnt, table

    except Exception as e:
        c, d, b, cnt, table = get_ledger_data()
        return f"Error processing transaction: {str(e)}", raw_transcript, "", c, d, b, cnt, table

# ---------------------------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------------------------
custom_css = """
.metric-card {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}
.metric-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    margin-top: 4px;
}
.val-credit { color: #10b981; }
.val-debit { color: #f43f5e; }
.val-balance { color: #38bdf8; }
.val-count { color: #a855f7; }

.header-box {
    background: linear-gradient(90deg, #064e3b 0%, #022c22 100%);
    padding: 24px;
    border-radius: 12px;
    color: white;
    margin-bottom: 15px;
    border-bottom: 3px solid #10b981;
}
"""

# ---------------------------------------------------------------------------
# UI BUILD
# ---------------------------------------------------------------------------
theme = gr.themes.Soft(
    primary_hue="emerald",
    neutral_hue="slate",
    radius_size="md"
)

with gr.Blocks(theme=theme, css=custom_css, title="SabiLedger AI") as demo:
    
    # Header Section
    with gr.Row(elem_classes=["header-box"]):
        gr.Markdown(
            """
            # 🇳🇬 SabiLedger AI
            ### *Offline Multimodal Financial Assistant for Market Traders*
            """
        )

    # KPI Metrics Row
    with gr.Row():
        with gr.Column(scale=1, min_width=150):
            val_balance = gr.Markdown("<div class='metric-card'><div class='metric-title'>Net Balance</div><div class='metric-value val-balance'>₦0</div></div>")
        with gr.Column(scale=1, min_width=150):
            val_credit = gr.Markdown("<div class='metric-card'><div class='metric-title'>Total Income</div><div class='metric-value val-credit'>₦0</div></div>")
        with gr.Column(scale=1, min_width=150):
            val_debit = gr.Markdown("<div class='metric-card'><div class='metric-title'>Total Expenses</div><div class='metric-value val-debit'>₦0</div></div>")
        with gr.Column(scale=1, min_width=150):
            val_count = gr.Markdown("<div class='metric-card'><div class='metric-title'>Transactions</div><div class='metric-value val-count'>0</div></div>")

    mic_buffer_state = gr.State(None)

    # Main Workbench Tabs
    with gr.Tabs():
        with gr.TabItem("🎙️ Record & Entry"):
            with gr.Row():
                # Input Controls
                with gr.Column(scale=1):
                    gr.Markdown("### 1. Speak or Type Transaction")
                    audio_mic = gr.Audio(
                        sources=["microphone"],
                        type="numpy",
                        streaming=True,
                        label="🎤 Record Voice Note (Pidgin/English)",
                    )
                    recording_status = gr.Markdown("**Status:** Ready to record")

                    with gr.Accordion("📁 Upload Audio File instead", open=False):
                        audio_upload = gr.Audio(
                            sources=["upload"],
                            type="numpy",
                            label="Select WAV/MP3",
                        )

                    text_input = gr.Textbox(
                        label="⌨️ Manual Text Fallback",
                        placeholder="e.g. I sell 3 bags of rice for 45000 naira",
                        lines=2
                    )

                    btn_submit = gr.Button("🚀 Process Transaction", variant="primary", size="lg")

                # Process Output
                with gr.Column(scale=1):
                    gr.Markdown("### 2. Processing Output")
                    status_output = gr.Textbox(label="Database Status", interactive=False)
                    stt_output = gr.Textbox(label="Transcribed Voice Text", interactive=False, lines=2)
                    
                    with gr.Accordion("🔍 Gemma 4 JSON Debug Output", open=False):
                        json_output = gr.Code(language="json", label="Structured Response")

        with gr.TabItem("📊 Live Ledger Database"):
            gr.Markdown("### Saved Transactions Register")
            btn_refresh = gr.Button("🔄 Refresh Ledger Data", size="sm")
            ledger_table = gr.Dataframe(
                headers=["ID", "Time", "Description", "Amount (₦)", "Type"],
                interactive=False,
                wrap=True
            )

    # Helper function to format metrics markdown
    def render_metrics(credit, debit, balance, count, table):
        m_bal = f"<div class='metric-card'><div class='metric-title'>Net Balance</div><div class='metric-value val-balance'>{balance}</div></div>"
        m_cred = f"<div class='metric-card'><div class='metric-title'>Total Income</div><div class='metric-value val-credit'>{credit}</div></div>"
        m_deb = f"<div class='metric-card'><div class='metric-title'>Total Expenses</div><div class='metric-value val-debit'>{debit}</div></div>"
        m_cnt = f"<div class='metric-card'><div class='metric-title'>Transactions</div><div class='metric-value val-count'>{count}</div></div>"
        return m_cred, m_deb, m_bal, m_cnt, table

    def wrapper_process(mic_buf, upload, text_in):
        status, stt, json_out, c, d, b, cnt, tbl = transcribe_and_record(mic_buf, upload, text_in)
        m_cred, m_deb, m_bal, m_cnt, tbl = render_metrics(c, d, b, cnt, tbl)
        return status, stt, json_out, m_bal, m_cred, m_deb, m_cnt, tbl

    def wrapper_refresh():
        c, d, b, cnt, tbl = get_ledger_data()
        return render_metrics(c, d, b, cnt, tbl)

    # Streaming mic wireup
    audio_mic.start_recording(fn=on_start_recording, outputs=[mic_buffer_state, recording_status])
    audio_mic.stream(fn=on_stream_chunk, inputs=[audio_mic, mic_buffer_state], outputs=[mic_buffer_state, recording_status])
    audio_mic.stop_recording(fn=on_stop_recording, inputs=[mic_buffer_state], outputs=[recording_status])

    # Event Handlers
    btn_submit.click(
        fn=wrapper_process,
        inputs=[mic_buffer_state, audio_upload, text_input],
        outputs=[status_output, stt_output, json_output, val_balance, val_credit, val_debit, val_count, ledger_table],
    )
    
    btn_refresh.click(
        fn=wrapper_refresh,
        outputs=[val_credit, val_debit, val_balance, val_count, ledger_table]
    )

    # Initial load of metrics on startup
    demo.load(
        fn=wrapper_refresh,
        outputs=[val_credit, val_debit, val_balance, val_count, ledger_table]
    )

if __name__ == "__main__":
    demo.queue()
    demo.launch(theme=theme)