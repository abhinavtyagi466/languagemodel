import requests
import json
import sys

# --- CONFIGURATION ---
URL = "http://localhost:8080/v1/chat/completions"
History = []

# --- IDENTITY: YEAHI WO JADU HAI ---
SYSTEM_PROMPT = """You are Synapse.
You are a highly advanced, intelligent, and helpful AI assistant.
Your goal is to assist with coding, creative writing, and analysis.
You are NOT a human. You are Synapse.
Answer briefly and precisely."""

def chat(user_input):
    global History
    
    # Prepare messages list
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    
    # Add history
    messages.extend(History)
    
    # Add current user message
    messages.append({"role": "user", "content": user_input})

    # Send to local server (OpenAI Compatible)
    payload = {
        "model": "Synapse",
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 512,
        "frequency_penalty": 0.5, # Helps prevent repetition
        "presence_penalty": 0.5   # Helps prevent looping
    }

    try:
        response = requests.post(URL, json=payload, stream=True)
        response.raise_for_status()
        
        print("\nSynapse: ", end="", flush=True)
        
        collected_text = ""
        
        # Handle streaming response
        for line in response.iter_lines():
            if line:
                decoded_line = line.decode('utf-8').replace('data: ', '')
                if decoded_line.strip() == '[DONE]':
                    break
                    
                try:
                    json_line = json.loads(decoded_line)
                    # Extract content from delta (standard stream format)
                    choices = json_line.get('choices', [])
                    if choices:
                        delta = choices[0].get('delta', {})
                        text_chunk = delta.get('content', '')
                        
                        if text_chunk:
                            print(text_chunk, end="", flush=True)
                            collected_text += text_chunk
                except:
                    pass
        
        print("\n")
        
        # Add to history
        History.append({"role": "user", "content": user_input})
        History.append({"role": "assistant", "content": collected_text})
        
    except requests.exceptions.ConnectionError:
        print("\n[Error] Synapse Engine (Server) is not running!")
        print("Please run 'start_server.bat' first.\n")

# --- MAIN LOOP ---
if __name__ == "__main__":
    print("--- SYNAPSE TERMINAL v1.0 ---")
    print("Type 'exit' or 'quit' to stop.\n")
    
    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ["exit", "quit"]:
                break
            
            chat(user_input)
            
        except KeyboardInterrupt:
            break
