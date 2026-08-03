import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import gradio as gr
import ollama
import sqlite3
import json
import pandas as pd
import numpy as np
import pyttsx3
from faster_whisper import WhisperModel

# ---------------------------------------------------------------------------
# CONFIG & INIT DB
# ---------------------------------------------------------------------------
STT_MODEL_SIZE = os.environ.get("STT_MODEL_SIZE", "base")
OLLAMA_MODEL = "batiai/gemma4-e2b:q4"
OLLAMA_KEEP_ALIVE = "30m"
WHISPER_TARGET_SR = 16000
TTS_OUTPUT_PATH = "response.wav"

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
# INIT MODELS & TTS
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
You are SabiLedger AI, a strict offline financial assistant for Nigerian market traders.
Your job is to parse transaction text (in English or Nigerian Pidgin) into structured JSON.

Currency & Slang Rules:
- "k-pa", "k", "card", or "thousand" = multiply by 1,000 (e.g., "5 k-pa" -> 5000, "15k" -> 15000).
- "m", "meter", or "million" = multiply by 1,000,000 (e.g., "2 meter" -> 2000000).
- "naira", "bar", "pepper", "ego" = currency indicator.
- Transaction Types:
  * 'credit': income, sales, money received, "I sell", "dem pay me", "customer give me".
  * 'debit': expenses, purchases, payouts, "I buy", "I spend", "I pay for", "transport", "freight".

Extract:
- 'description': concise transaction title
- 'amount': integer value only
- 'type': 'credit' or 'debit'

Respond ONLY with a valid JSON object.
"""

def generate_tts_audio(text: str) -> str:
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 160)
        engine.save_to_file(text, TTS_OUTPUT_PATH)
        engine.runAndWait()
        return TTS_OUTPUT_PATH
    except Exception as e:
        print(f"[WARNING] TTS Generation Error: {e}")
        return None

# ---------------------------------------------------------------------------
# AUDIO HELPERS & RECORDING HANDLERS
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
    return float(np.sqrt(np.mean(np.square(audio)))) < threshold

def on_start_recording():
    return None, "🔴 **Recording active...** Speak clearly"

def on_stream_chunk(chunk, buffer):
    if chunk is None:
        return buffer, "🔴 **Recording active...** 0.0s captured"
    sr, data = chunk
    piece = prepare_audio(sr, data)
    buffer = piece if buffer is None or buffer.size == 0 else np.concatenate([buffer, piece])
    duration = len(buffer) / WHISPER_TARGET_SR
    return buffer, f"🔴 **Recording active...** {duration:.1f}s captured"

def on_stop_recording(buffer):
    if buffer is None or buffer.size == 0:
        return "⚠️ Nothing captured — try recording again."
    duration = len(buffer) / WHISPER_TARGET_SR
    return f"✅ **Captured {duration:.1f}s** — ready to process."

# ---------------------------------------------------------------------------
# LEDGER DATA, MONTHLY & RESET HELPERS
# ---------------------------------------------------------------------------
def get_ledger_data():
    conn = sqlite3.connect("sabiledger.db")
    df = pd.read_sql_query("SELECT id, timestamp, description, amount, transaction_type FROM transactions ORDER BY id DESC", conn)
    conn.close()

    if df.empty:
        return "₦0", "₦0", "₦0", "0", pd.DataFrame(columns=["ID", "Time", "Description", "Amount (₦)", "Type"])

    credits = int(df[df['transaction_type'] == 'credit']['amount'].sum())
    debits = int(df[df['transaction_type'] == 'debit']['amount'].sum())
    balance = credits - debits
    count = len(df)

    df.columns = ["ID", "Time", "Description", "Amount (₦)", "Type"]
    df['Type'] = df['Type'].str.upper()
    df['Amount (₦)'] = df['Amount (₦)'].apply(lambda x: f"₦{x:,}")

    return f"₦{credits:,}", f"₦{debits:,}", f"₦{balance:,}", str(count), df

def get_available_months():
    conn = sqlite3.connect("sabiledger.db")
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT strftime('%Y-%m', timestamp) FROM transactions ORDER BY timestamp DESC")
    months = [row[0] for row in cursor.fetchall() if row[0] is not None]
    conn.close()
    return months if months else ["No records"]

def get_monthly_ledger(selected_month):
    if not selected_month or selected_month == "No records":
        return "₦0", "₦0", "₦0", pd.DataFrame(columns=["ID", "Time", "Description", "Amount (₦)", "Type"]), None

    conn = sqlite3.connect("sabiledger.db")
    query = f"SELECT id, timestamp, description, amount, transaction_type FROM transactions WHERE strftime('%Y-%m', timestamp) = '{selected_month}' ORDER BY id DESC"
    df = pd.read_sql_query(query, conn)
    conn.close()

    if df.empty:
        return "₦0", "₦0", "₦0", pd.DataFrame(columns=["ID", "Time", "Description", "Amount (₦)", "Type"]), None

    credits = int(df[df['transaction_type'] == 'credit']['amount'].sum())
    debits = int(df[df['transaction_type'] == 'debit']['amount'].sum())
    profit = credits - debits

    csv_filename = f"ledger_{selected_month}.csv"
    df.to_csv(csv_filename, index=False)

    df_display = df.copy()
    df_display.columns = ["ID", "Time", "Description", "Amount (₦)", "Type"]
    df_display['Type'] = df_display['Type'].str.upper()
    df_display['Amount (₦)'] = df_display['Amount (₦)'].apply(lambda x: f"₦{x:,}")

    return f"₦{credits:,}", f"₦{debits:,}", f"₦{profit:,}", df_display, csv_filename

def reset_database():
    conn = sqlite3.connect("sabiledger.db")
    cursor = conn.cursor()
    cursor.execute("DELETE FROM transactions")
    conn.commit()
    conn.close()
    return "🗑️ Database cleared successfully! Everything has been reset to zero."

def set_initial_balance(amount):
    if amount is None or amount < 0:
        return "⚠️ Please enter a valid non-negative number for the balance."

    conn = sqlite3.connect("sabiledger.db")
    cursor = conn.cursor()
    cursor.execute("DELETE FROM transactions WHERE description = 'Opening Balance'")
    cursor.execute(
        "INSERT INTO transactions (description, amount, transaction_type) VALUES (?, ?, ?)",
        ("Opening Balance", int(amount), "credit")
    )
    conn.commit()
    conn.close()
    return f"✅ Initial Balance set to ₦{int(amount):,}!"

def upload_csv_ledger(file_obj):
    if file_obj is None:
        return "⚠️ No file uploaded."
    try:
        df = pd.read_csv(file_obj.name)
        conn = sqlite3.connect("sabiledger.db")
        cursor = conn.cursor()
        for _, row in df.iterrows():
            cursor.execute(
                "INSERT INTO transactions (description, amount, transaction_type) VALUES (?, ?, ?)",
                (str(row['description']), int(row['amount']), str(row['type']).lower())
            )
        conn.commit()
        conn.close()
        return f"✅ Imported {len(df)} transactions from CSV!"
    except Exception as e:
        return f"Error importing CSV: {str(e)}"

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
            return "⚠️ No sound detected in recording.", "", "", None, c, d, b, cnt, table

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
            return f"Error: transcription failed ({str(e)})", "", "", None, c, d, b, cnt, table

        if not raw_transcript:
            c, d, b, cnt, table = get_ledger_data()
            return "⚠️ Audio captured but no speech detected.", "", "", None, c, d, b, cnt, table

    elif text_fallback and text_fallback.strip():
        raw_transcript = text_fallback.strip()
    else:
        c, d, b, cnt, table = get_ledger_data()
        return "Please provide either voice audio or type a transaction.", "", "", None, c, d, b, cnt, table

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

        status_msg = f"✅ Saved '{data_parsed['description']}' (₦{data_parsed['amount']:,}) [{data_parsed['type'].upper()}]"

        spoken_text = f"Recorded. {data_parsed['description']} for {data_parsed['amount']} Naira {data_parsed['type']}."
        tts_audio_path = generate_tts_audio(spoken_text)

        c, d, b, cnt, table = get_ledger_data()
        return status_msg, raw_transcript, raw_output, tts_audio_path, c, d, b, cnt, table

    except Exception as e:
        c, d, b, cnt, table = get_ledger_data()
        return f"Error processing transaction: {str(e)}", raw_transcript, "", None, c, d, b, cnt, table

def make_stamp_html(success: bool) -> str:
    """The one bold signature move: a rotated rubber-stamp mark on the receipt,
    mirroring how a physical ledger entry gets marked RECORDED or VOID."""
    if success:
        return '<div class="stamp-wrap"><div class="ledger-stamp stamp-success">Recorded</div></div>'
    return '<div class="stamp-wrap"><div class="ledger-stamp stamp-error">Void</div></div>'

# ---------------------------------------------------------------------------
# DESIGN TOKENS
# ---------------------------------------------------------------------------
# Concept: a leather-bound trader's account book. Dark espresso "cover" for
# the app shell; the result panel is rendered as an actual torn-off paper
# receipt, since that's the object a Nigerian market transaction produces.
#
# Color   bg base #1a1614 · panel #26201d · hairline #3b2e26 · border #5c4738
#         gold foil #c9a227 · leather #8b5a2b · rosybrown #bc8f8f
#         cream #fdfbf7 · receipt paper #f6efe0 · ink #2b2118 · wax seal #a13d2b
# Type    Fraunces (ledger-cover display) · Inter (body/UI) · JetBrains Mono (money)
# Signature  torn-receipt result panel + rotated RECORDED/VOID stamp
# ---------------------------------------------------------------------------
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

body, .gradio-container {
    background-color: #1a1614 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #fdfbf7;
}

/* ---------- Header: embossed ledger cover plate ---------- */
.header-banner {
    background: linear-gradient(180deg, #33241a 0%, #241811 100%);
    padding: 30px 36px;
    border-radius: 6px;
    color: #fdfbf7;
    margin-bottom: 22px;
    position: relative;
    border: 1px solid #5c4738;
    box-shadow: inset 0 0 0 1px rgba(201,162,39,0.12), 0 14px 30px -8px rgba(0,0,0,0.5);
}
.header-banner::before {
    content: "";
    position: absolute;
    inset: 7px;
    border: 1px solid rgba(201,162,39,0.32);
    border-radius: 3px;
    pointer-events: none;
}
.header-banner h1 {
    font-family: 'Fraunces', serif !important;
    color: #f6efe0 !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em;
}
.header-banner h4 {
    color: #c9a227 !important;
    font-weight: 500 !important;
    font-style: italic;
    opacity: 1;
}

/* ---------- KPI ledger tiles ---------- */
.metric-card {
    background: #26201d;
    border: 1px solid #3b2e26;
    border-top: 3px solid #c9a227;
    border-radius: 6px;
    padding: 18px 14px;
    text-align: center;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.3);
    transition: transform 0.15s ease, border-color 0.15s ease;
}
.metric-card:hover {
    border-color: #c9a227;
    transform: translateY(-2px);
}
.metric-title {
    font-size: 0.72rem;
    font-weight: 700;
    color: #a99a86;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 6px;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.7rem;
    font-weight: 700;
    line-height: 1.2;
}
.val-balance { color: #fff8dc; }
.val-credit { color: #d4af37; }
.val-debit { color: #cd5c5c; }
.val-count { color: #bc8f8f; }

/* ---------- Generic section panels ---------- */
.section-box {
    background: #1f1a17;
    border: 1px solid #3b2e26;
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 16px;
}
.ledger-note {
    border: 1px dashed #5c4738 !important;
    border-radius: 8px !important;
    background: #211b18 !important;
}

/* ---------- Ledger tab dividers ---------- */
#ledger-tabs button {
    font-weight: 600;
    color: #c3b091 !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    padding: 10px 18px !important;
}
#ledger-tabs button.selected {
    color: #fff8dc !important;
    border-bottom: 2px solid #c9a227 !important;
}

/* ---------- The receipt: signature element ---------- */
.receipt-panel {
    background: #f6efe0 !important;
    border: 1px solid #d8cbb0 !important;
    border-radius: 4px !important;
    padding: 24px 22px 28px !important;
    position: relative;
    color: #2b2118 !important;
    box-shadow: 0 14px 30px rgba(0,0,0,0.35);
    background-image: repeating-linear-gradient(
        0deg, rgba(43,33,24,0.035) 0px, rgba(43,33,24,0.035) 1px,
        transparent 1px, transparent 27px
    );
}
.receipt-panel::before {
    content: "";
    position: absolute;
    top: -1px; left: 12px; right: 12px; height: 10px;
    background-image: radial-gradient(circle at 6px 5px, #1a1614 4px, transparent 4.5px);
    background-size: 16px 10px;
    background-repeat: repeat-x;
    transform: translateY(-50%);
}
.receipt-heading {
    border-bottom: 1px dashed #b8a888;
    padding-bottom: 8px;
    margin-bottom: 10px !important;
}
.receipt-heading h3 {
    font-family: 'Fraunces', serif !important;
    color: #2b2118 !important;
}
.receipt-field textarea, .receipt-field input {
    font-family: 'JetBrains Mono', monospace !important;
    background: #fffcf5 !important;
    color: #2b2118 !important;
    border: 1px solid #d8cbb0 !important;
}
.receipt-field label span {
    color: #6b5a44 !important;
    font-weight: 600 !important;
}

.stamp-wrap {
    display: flex;
    justify-content: flex-end;
    min-height: 44px;
}
.ledger-stamp {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 0.9rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    padding: 7px 18px;
    border: 3px solid currentColor;
    border-radius: 3px;
    display: inline-block;
    opacity: 0.88;
    animation: stamp-in 0.22s ease-out;
}
.stamp-success { color: #2f6b3a; transform: rotate(-5deg); }
.stamp-error { color: #a13d2b; transform: rotate(-5deg); }
@keyframes stamp-in {
    0% { transform: rotate(-5deg) scale(1.7); opacity: 0; }
    100% { transform: rotate(-5deg) scale(1); opacity: 0.88; }
}

/* ---------- Live recording status ---------- */
.rec-status p { margin: 4px 0 0 0 !important; color: #c3b091; }

/* ---------- Ledger register table ---------- */
#ledger-table table { font-family: 'JetBrains Mono', monospace; border-collapse: collapse; }
#ledger-table thead th {
    background: #26201d !important;
    color: #c9a227 !important;
    text-transform: uppercase;
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    border-bottom: 2px solid #5c4738 !important;
}
#ledger-table td {
    border-bottom: 1px solid #3b2e26 !important;
    color: #e9e1d3 !important;
}
#ledger-table tr:hover td { background: rgba(201,162,39,0.06) !important; }

/* ---------- Buttons ---------- */
button.primary-btn {
    background: linear-gradient(180deg, #c9a227 0%, #8b5a2b 100%) !important;
    border: none !important;
    color: #1a1614 !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em;
    box-shadow: 0 4px 12px rgba(139, 90, 43, 0.4) !important;
    transition: filter 0.1s ease, transform 0.1s ease;
}
button.primary-btn:hover { filter: brightness(1.08); }
button.primary-btn:active { transform: translateY(1px) scale(0.99); }

button.btn-secondary {
    background: transparent !important;
    border: 1.5px solid #5c4738 !important;
    color: #c3b091 !important;
    font-weight: 600 !important;
}
button.btn-secondary:hover {
    border-color: #c9a227 !important;
    color: #fff8dc !important;
    background: rgba(201, 162, 39, 0.08) !important;
}

button.danger-btn {
    background: transparent !important;
    border: 1.5px solid #a13d2b !important;
    color: #e08069 !important;
    font-weight: 600 !important;
}
button.danger-btn:hover { background: rgba(161, 61, 43, 0.12) !important; }

/* ---------- Footer ---------- */
.ledger-footer {
    text-align: center;
    margin-top: 6px;
    padding-top: 14px;
    border-top: 1px solid #3b2e26;
    color: #7a6b58;
    font-size: 0.8rem;
    font-style: italic;
}

/* ---------- Accessibility ---------- */
button:focus-visible, input:focus-visible, textarea:focus-visible, [tabindex]:focus-visible {
    outline: 2px solid #c9a227 !important;
    outline-offset: 2px;
}
@media (prefers-reduced-motion: reduce) {
    * { animation-duration: 0.001ms !important; transition-duration: 0.001ms !important; }
}

/* ---------- Responsive ---------- */
@media (max-width: 640px) {
    .header-banner { padding: 20px 18px; }
    .metric-value { font-size: 1.3rem; }
    .metric-card { padding: 14px 8px; }
    .receipt-panel { padding: 18px 16px !important; }
}
"""

theme = gr.themes.Soft(
    primary_hue="amber",
    neutral_hue="stone",
    radius_size="lg",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
)

with gr.Blocks(theme=theme, css=custom_css, title="SabiLedger AI") as demo:

    with gr.Row(elem_classes=["header-banner"]):
        gr.Markdown(
            """
            # 🇳🇬 SabiLedger AI
            #### *Offline Multimodal Financial Ledger for Nigerian Enterprise & Traders*
            """
        )

    with gr.Row():
        with gr.Column(scale=1, min_width=140):
            val_balance = gr.Markdown("<div class='metric-card'><div class='metric-title'>Net Balance</div><div class='metric-value val-balance'>₦0</div></div>")
        with gr.Column(scale=1, min_width=140):
            val_credit = gr.Markdown("<div class='metric-card'><div class='metric-title'>Total Income</div><div class='metric-value val-credit'>₦0</div></div>")
        with gr.Column(scale=1, min_width=140):
            val_debit = gr.Markdown("<div class='metric-card'><div class='metric-title'>Total Expenses</div><div class='metric-value val-debit'>₦0</div></div>")
        with gr.Column(scale=1, min_width=140):
            val_count = gr.Markdown("<div class='metric-card'><div class='metric-title'>Transactions</div><div class='metric-value val-count'>0</div></div>")

    mic_buffer_state = gr.State(None)

    with gr.Tabs(elem_id="ledger-tabs"):
        # TAB 1: RECORD & ENTRY
        with gr.TabItem("🎙️ Record Transaction"):
            with gr.Row():
                with gr.Column(scale=1, elem_classes=["section-box"]):
                    gr.Markdown("### 1. Voice Note or Text Input")
                    audio_mic = gr.Audio(
                        sources=["microphone"],
                        type="numpy",
                        streaming=True,
                        label="🎤 Record Voice Note (Pidgin & Slang Supported)",
                    )
                    recording_status = gr.Markdown("**Status:** Ready", elem_classes=["rec-status"])

                    with gr.Accordion("📁 Upload Existing Audio File", open=False, elem_classes=["ledger-note"]):
                        audio_upload = gr.Audio(sources=["upload"], type="numpy", label="Select Audio File")

                    text_input = gr.Textbox(
                        label="⌨️ Manual Entry Fallback",
                        placeholder="e.g. Customer pay 15 k-pa for fish",
                        lines=2
                    )

                    btn_submit = gr.Button("🚀 Process Transaction", variant="primary", size="lg", elem_classes=["primary-btn"])

                with gr.Column(scale=1, elem_classes=["receipt-panel"]):
                    with gr.Row(elem_classes=["receipt-heading"]):
                        gr.Markdown("### 2. Live Feedback & Audit")
                    stamp_html = gr.HTML("")
                    status_output = gr.Textbox(label="Ledger Entry Status", interactive=False, elem_classes=["receipt-field"])
                    tts_player = gr.Audio(label="🔊 Audio Confirmation", autoplay=True)
                    stt_output = gr.Textbox(label="Transcribed Voice Speech", interactive=False, lines=2, elem_classes=["receipt-field"])

                    with gr.Accordion("🔍 Structured JSON Debug", open=False):
                        json_output = gr.Code(language="json", label="Ollama Parse Output")

        # TAB 2: LIVE LEDGER TABLE
        with gr.TabItem("📊 Live Ledger Register"):
            with gr.Column(elem_classes=["section-box"]):
                with gr.Row():
                    gr.Markdown("### 📋 Real-Time Financial Register")
                    btn_refresh = gr.Button("🔄 Refresh Table", size="sm", elem_classes=["btn-secondary"])
                ledger_table = gr.Dataframe(
                    headers=["ID", "Time", "Description", "Amount (₦)", "Type"],
                    interactive=False,
                    wrap=True,
                    elem_id="ledger-table",
                )

        # TAB 3: MONTHLY BREAKDOWN
        with gr.TabItem("📅 Monthly Breakdown"):
            with gr.Column(elem_classes=["section-box"]):
                gr.Markdown("### 🗓️ Monthly Ledger Summary & Export")
                with gr.Row():
                    month_dropdown = gr.Dropdown(choices=get_available_months(), label="Select Month (YYYY-MM)", value=get_available_months()[0])
                    btn_load_month = gr.Button("🔍 Load Month Ledger", variant="primary", elem_classes=["primary-btn"])

                with gr.Row():
                    m_income = gr.Textbox(label="Monthly Total Income", interactive=False)
                    m_expense = gr.Textbox(label="Monthly Total Expenses", interactive=False)
                    m_profit = gr.Textbox(label="Monthly Net Profit", interactive=False)

                monthly_table = gr.Dataframe(interactive=False, wrap=True)
                monthly_csv_download = gr.File(label="📥 Download Exportable CSV Report")

        # TAB 4: SETTINGS & SETUP
        with gr.TabItem("⚙️ Settings & Management"):
            with gr.Row():
                with gr.Column(elem_classes=["section-box"]):
                    gr.Markdown("#### 💵 Set Opening Balance")
                    init_balance_input = gr.Number(label="Enter Opening Capital (₦)", value=0, precision=0)
                    btn_save_balance = gr.Button("💾 Set Capital", variant="primary", elem_classes=["primary-btn"])
                    balance_status = gr.Markdown("")

                with gr.Column(elem_classes=["section-box"]):
                    gr.Markdown("#### 📄 Bulk Import CSV Ledger")
                    csv_file_input = gr.File(label="Upload CSV File (columns: description, amount, type)", file_types=[".csv"])
                    btn_upload_csv = gr.Button("📤 Import CSV", elem_classes=["btn-secondary"])
                    csv_status = gr.Markdown("")

            with gr.Column(elem_classes=["section-box"]):
                gr.Markdown("#### ⚠️ Danger Zone")
                with gr.Row():
                    btn_reset_db = gr.Button("🗑️ Clear All Data & Reset Database", variant="stop", elem_classes=["danger-btn"])
                    reset_status = gr.Markdown("")

    gr.Markdown("📖 *Every sale, every spend — SabiLedger sabi am.*", elem_classes=["ledger-footer"])

    # Helpers
    def render_metrics(credit, debit, balance, count, table):
        m_bal = f"<div class='metric-card'><div class='metric-title'>Net Balance</div><div class='metric-value val-balance'>{balance}</div></div>"
        m_cred = f"<div class='metric-card'><div class='metric-title'>Total Income</div><div class='metric-value val-credit'>{credit}</div></div>"
        m_deb = f"<div class='metric-card'><div class='metric-title'>Total Expenses</div><div class='metric-value val-debit'>{debit}</div></div>"
        m_cnt = f"<div class='metric-card'><div class='metric-title'>Transactions</div><div class='metric-value val-count'>{count}</div></div>"
        return m_cred, m_deb, m_bal, m_cnt, table

    def wrapper_process(mic_buf, upload, text_in):
        status, stt, json_out, tts_path, c, d, b, cnt, tbl = transcribe_and_record(mic_buf, upload, text_in)
        stamp = make_stamp_html(status.startswith("✅"))
        m_cred, m_deb, m_bal, m_cnt, tbl = render_metrics(c, d, b, cnt, tbl)
        return status, stt, json_out, tts_path, stamp, m_bal, m_cred, m_deb, m_cnt, tbl, gr.update(choices=get_available_months())

    def wrapper_refresh():
        c, d, b, cnt, tbl = get_ledger_data()
        return render_metrics(c, d, b, cnt, tbl)

    def wrapper_set_balance(amt):
        status = set_initial_balance(amt)
        c, d, b, cnt, tbl = get_ledger_data()
        m_cred, m_deb, m_bal, m_cnt, tbl = render_metrics(c, d, b, cnt, tbl)
        return status, m_bal, m_cred, m_deb, m_cnt, tbl, gr.update(choices=get_available_months())

    def wrapper_upload_csv(file):
        status = upload_csv_ledger(file)
        c, d, b, cnt, tbl = get_ledger_data()
        m_cred, m_deb, m_bal, m_cnt, tbl = render_metrics(c, d, b, cnt, tbl)
        return status, m_bal, m_cred, m_deb, m_cnt, tbl, gr.update(choices=get_available_months())

    def wrapper_reset():
        status = reset_database()
        c, d, b, cnt, tbl = get_ledger_data()
        m_cred, m_deb, m_bal, m_cnt, tbl = render_metrics(c, d, b, cnt, tbl)
        return status, m_bal, m_cred, m_deb, m_cnt, tbl, gr.update(choices=get_available_months())

    # Event Wiring
    audio_mic.start_recording(fn=on_start_recording, outputs=[mic_buffer_state, recording_status])
    audio_mic.stream(fn=on_stream_chunk, inputs=[audio_mic, mic_buffer_state], outputs=[mic_buffer_state, recording_status])
    audio_mic.stop_recording(fn=on_stop_recording, inputs=[mic_buffer_state], outputs=[recording_status])

    btn_submit.click(
        fn=wrapper_process,
        inputs=[mic_buffer_state, audio_upload, text_input],
        outputs=[status_output, stt_output, json_output, tts_player, stamp_html, val_balance, val_credit, val_debit, val_count, ledger_table, month_dropdown],
    )

    btn_refresh.click(
        fn=wrapper_refresh,
        outputs=[val_credit, val_debit, val_balance, val_count, ledger_table]
    )

    btn_load_month.click(
        fn=get_monthly_ledger,
        inputs=[month_dropdown],
        outputs=[m_income, m_expense, m_profit, monthly_table, monthly_csv_download]
    )

    btn_save_balance.click(
        fn=wrapper_set_balance,
        inputs=[init_balance_input],
        outputs=[balance_status, val_balance, val_credit, val_debit, val_count, ledger_table, month_dropdown]
    )

    btn_upload_csv.click(
        fn=wrapper_upload_csv,
        inputs=[csv_file_input],
        outputs=[csv_status, val_balance, val_credit, val_debit, val_count, ledger_table, month_dropdown]
    )

    btn_reset_db.click(
        fn=wrapper_reset,
        outputs=[reset_status, val_balance, val_credit, val_debit, val_count, ledger_table, month_dropdown]
    )

    demo.load(
        fn=wrapper_refresh,
        outputs=[val_credit, val_debit, val_balance, val_count, ledger_table]
    )

if __name__ == "__main__":
    demo.queue()
    demo.launch(theme=theme)