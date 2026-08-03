import gradio as gr
import ollama
import sqlite3
import json

SYSTEM_PROMPT = """
You are SabiLedger AI, a strict offline financial assistant for informal market traders. 
Your job is to parse transaction requests (often written in regional dialects or Pidgin) into structured JSON data.
Extract: 'description', 'amount' (as a number), and 'type' ('credit' for income, 'debit' for expenses).

Respond ONLY with a valid JSON object. Do not include markdown code blocks, conversational filler, or explanations.
Example input: "I sell fish for 15000 naira"
Example output: {"description": "Sold fish", "amount": 15000, "type": "credit"}
"""

def log_transaction(user_input):
    try:
        response = ollama.generate(
            model='batiai/gemma4-e2b:q4',
            system=SYSTEM_PROMPT,
            prompt=user_input,
            format="json"  # Enforces clean JSON output natively from Ollama
        )
        
        # 1. Capture the exact string from Gemma 4
        raw_output = response['response'].strip()
        
        # 2. Print to Terminal for deep checking
        print("\n[DEBUG] --- RAW JSON OUTPUT FROM GEMMA 4 ---")
        print(raw_output)
        print("-------------------------------------------\n")
        
        data = json.loads(raw_output)
        
        # Save to database
        conn = sqlite3.connect("sabiledger.db")
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO transactions (description, amount, transaction_type) VALUES (?, ?, ?)",
            (data['description'], data['amount'], data['type'])
        )
        conn.commit()
        conn.close()
        
        status_msg = f"Successfully recorded: {data['description']} | ₦{data['amount']} ({data['type'].upper()})"
        return status_msg, raw_output # Return both messages
    
    except Exception as e:
        error_raw = response['response'] if 'response' in locals() else "No response generated."
        return f"Error parsing transaction: {str(e)}", error_raw

# Build updated Gradio UI with two output fields
with gr.Blocks() as demo:
    gr.Markdown("# SabiLedger AI — Offline Market Bookkeeping")
    
    with gr.Row():
        txt_input = gr.Textbox(label="Enter transaction (e.g., 'Customer buy shoes 40k')")
        btn_submit = gr.Button("Record Transaction")
    
    with gr.Row():
        output_msg = gr.Textbox(label="System Status / Database Action Log")
        # New UI Element to review the raw JSON layout
        raw_json_box = gr.Textbox(label="Raw Model Output (Before JSON Validation)")
    
    btn_submit.click(
        fn=log_transaction, 
        inputs=txt_input, 
        outputs=[output_msg, raw_json_box] # Map to both UI boxes
    )

if __name__ == "__main__":
    demo.launch()