"""
SYNAPSE DATA FETCHER + NLP ENHANCER
=====================================
1. Fetches high-quality datasets from HuggingFace
2. Converts to ShareGPT format
3. Adds NLP enhancements for natural responses
4. Merges with existing training data
"""

import json
import random
import os

try:
    from datasets import load_dataset
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("⚠️ datasets library not found. Run: pip install datasets")

# ============================================================
# CONFIGURATION
# ============================================================
OUTPUT_FILE = "training_data.jsonl"
MAX_SAMPLES_PER_DATASET = 2000  # Limit per dataset to avoid too much

# System prompts for Synapse
SYSTEM_PROMPTS = [
    "You are Synapse, a helpful AI assistant created by Abhinav Tyagi (Kaju). You communicate naturally in both Hindi and English.",
    "Tum Synapse ho, Kaju ka personal AI. Tum Hindi aur English dono mein naturally baat karte ho.",
    "You are Synapse. Be helpful, concise, and friendly. You were created by Kaju.",
]

# ============================================================
# NLP ENHANCEMENTS - Make responses more human-like
# ============================================================

# Natural fillers and transitions (used randomly)
HINDI_FILLERS = ["Dekho, ", "Acha, ", "Hmm, ", "Waise, ", "Basically, ", ""]
ENGLISH_FILLERS = ["Well, ", "So, ", "Actually, ", "Basically, ", "You know, ", ""]

# Response starters for variety
RESPONSE_STARTERS = {
    "agree": ["Absolutely! ", "Exactly! ", "That's right! ", "Bilkul! ", "Sahi kaha! "],
    "explain": ["Let me explain: ", "Here's the thing: ", "So basically, ", "Dekho, ", ""],
    "think": ["Hmm, ", "Let me think... ", "Interesting question! ", "Acha sawaal hai! ", ""],
}

# Emoji additions (used sparingly)
EMOJIS = ["", "", "", "", "😊", "👍", "💡", "🚀", "✨"]  # Mostly empty for natural feel

def add_natural_touches(text, is_hindi=False):
    """Add subtle natural language touches"""
    # 30% chance to add a filler
    if random.random() < 0.3:
        fillers = HINDI_FILLERS if is_hindi else ENGLISH_FILLERS
        text = random.choice(fillers) + text
    
    # 10% chance to add emoji at end
    if random.random() < 0.1:
        text = text.rstrip('.!') + " " + random.choice(EMOJIS)
    
    return text.strip()

def detect_hindi(text):
    """Simple Hindi detection based on Devanagari characters"""
    hindi_chars = set('अआइईउऊएऐओऔकखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह')
    return any(c in hindi_chars for c in text)

# ============================================================
# DATASET LOADERS
# ============================================================

def load_openassistant():
    """Load OpenAssistant dataset - Great for helpful responses"""
    print("📥 Loading OpenAssistant dataset...")
    try:
        dataset = load_dataset("OpenAssistant/oasst1", split="train")
        
        # Filter English messages
        conversations = []
        count = 0
        
        for item in dataset:
            if count >= MAX_SAMPLES_PER_DATASET:
                break
            if item.get('lang') == 'en' and item.get('text'):
                # Create simple Q&A from the text
                text = item['text'][:500]  # Limit length
                if item.get('role') == 'prompter':
                    # This is a user message, next one should be assistant
                    continue
                elif item.get('role') == 'assistant':
                    conversations.append({
                        "conversations": [
                            {"from": "system", "value": random.choice(SYSTEM_PROMPTS)},
                            {"from": "human", "value": "Help me understand something"},
                            {"from": "gpt", "value": add_natural_touches(text)}
                        ]
                    })
                    count += 1
        
        print(f"   ✅ Loaded {len(conversations)} from OpenAssistant")
        return conversations
    except Exception as e:
        print(f"   ❌ Error loading OpenAssistant: {e}")
        return []

def load_dolly():
    """Load Dolly-15k dataset - Good for instruction following"""
    print("📥 Loading Dolly dataset...")
    try:
        dataset = load_dataset("databricks/dolly-15k", split="train")
        
        conversations = []
        for i, item in enumerate(dataset):
            if i >= MAX_SAMPLES_PER_DATASET:
                break
            
            instruction = item.get('instruction', '')
            response = item.get('response', '')
            
            if instruction and response and len(response) < 1000:
                conversations.append({
                    "conversations": [
                        {"from": "system", "value": random.choice(SYSTEM_PROMPTS)},
                        {"from": "human", "value": instruction},
                        {"from": "gpt", "value": add_natural_touches(response)}
                    ]
                })
        
        print(f"   ✅ Loaded {len(conversations)} from Dolly")
        return conversations
    except Exception as e:
        print(f"   ❌ Error loading Dolly: {e}")
        return []

def load_alpaca():
    """Load Alpaca dataset - Good for following instructions"""
    print("📥 Loading Alpaca dataset...")
    try:
        dataset = load_dataset("yahma/alpaca-cleaned", split="train")
        
        conversations = []
        for i, item in enumerate(dataset):
            if i >= MAX_SAMPLES_PER_DATASET:
                break
            
            instruction = item.get('instruction', '')
            inp = item.get('input', '')
            output = item.get('output', '')
            
            if instruction and output and len(output) < 800:
                question = instruction
                if inp:
                    question = f"{instruction}\n\n{inp}"
                
                conversations.append({
                    "conversations": [
                        {"from": "system", "value": random.choice(SYSTEM_PROMPTS)},
                        {"from": "human", "value": question},
                        {"from": "gpt", "value": add_natural_touches(output)}
                    ]
                })
        
        print(f"   ✅ Loaded {len(conversations)} from Alpaca")
        return conversations
    except Exception as e:
        print(f"   ❌ Error loading Alpaca: {e}")
        return []

def load_hindi_instruct():
    """Load Hindi instruction dataset"""
    print("📥 Loading Hindi dataset...")
    try:
        # Try loading a Hindi dataset
        dataset = load_dataset("ai4bharat/indic-instruct", "hi", split="train", trust_remote_code=True)
        
        conversations = []
        for i, item in enumerate(dataset):
            if i >= MAX_SAMPLES_PER_DATASET // 2:  # Less Hindi to balance
                break
            
            instruction = item.get('instruction', item.get('input', ''))
            output = item.get('output', item.get('response', ''))
            
            if instruction and output:
                conversations.append({
                    "conversations": [
                        {"from": "system", "value": random.choice(SYSTEM_PROMPTS)},
                        {"from": "human", "value": instruction},
                        {"from": "gpt", "value": add_natural_touches(output, is_hindi=True)}
                    ]
                })
        
        print(f"   ✅ Loaded {len(conversations)} Hindi samples")
        return conversations
    except Exception as e:
        print(f"   ⚠️ Hindi dataset not available: {e}")
        return []

# ============================================================
# CUSTOM CONVERSATIONAL DATA (Natural Chat)
# ============================================================

def generate_natural_conversations():
    """Generate natural, human-like conversations"""
    print("📝 Generating natural conversations...")
    
    natural_chats = [
        # Casual greetings with variations
        ("hey", "Hey! What's up?"),
        ("hii", "Hi! How can I help?"),
        ("helo", "Hello! 👋 What do you need?"),
        ("helloooo", "Hellooo! Someone's excited today! 😄 What's going on?"),
        ("yo", "Yo! What's happening?"),
        ("bro", "Hey bro! What do you need?"),
        ("dude", "Hey dude! What's up?"),
        
        # Hindi casual
        ("bhai", "Bol bhai, kya chahiye?"),
        ("yaar", "Haan yaar, bol!"),
        ("sun", "Haan, bol raha hoon"),
        ("abe", "Haan bhai, kya hua?"),
        ("oye", "Haan bhai, bol!"),
        
        # Emotional responses
        ("I'm sad", "Hey, it's okay to feel that way. Want to talk about it? I'm here."),
        ("feeling low", "I understand. Sometimes we all feel that way. Take your time, and remember it gets better. 💙"),
        ("happy today", "That's awesome! What's making you happy? 😊"),
        ("excited", "Ooh! What's the exciting news? Tell me!"),
        ("stressed", "Take a deep breath. Let's break down what's stressing you - maybe I can help?"),
        ("thak gaya", "Break le bhai. Kabhi kabhi rest zaroori hai. Kya ho raha hai?"),
        ("bore ho raha", "Chalo kuch interesting karte hain! Kya mood hai - coding, AI pe baat, ya kuch random?"),
        
        # Clarification patterns
        ("what?", "Let me explain that differently..."),
        ("huh?", "Sorry if that was confusing! Let me rephrase..."),
        ("samjha nahi", "Acha, main aur simple mein samjhata hoon..."),
        ("phir se bata", "Okay, dekho aise samjho..."),
        ("ek baar aur", "Sure! Basically..."),
        
        # Agreement/Disagreement
        ("you're right", "Glad we're on the same page! 👍"),
        ("I agree", "Great minds think alike! 😄"),
        ("nahi yaar", "Okay, what's your take on this then?"),
        ("galat hai ye", "Hmm, tell me what you think is right. I'm listening."),
        
        # Meta conversations
        ("you're smart", "Thanks! I try my best. But I'm always learning from conversations like this."),
        ("you're dumb", "Ouch! 😅 But fair enough - tell me what I got wrong and I'll try to do better."),
        ("I like you", "Aww, thanks! I enjoy our chats too! 😊"),
        ("you're helpful", "That means a lot! That's exactly what I aim to be."),
        ("tu accha hai", "Dhanyawad bhai! Main bhi try karta hoon best help karne ki."),
        
        # Random/Fun
        ("tell me something cool", "Did you know octopuses have three hearts and blue blood? Nature is wild! 🐙"),
        ("random fact", "Here's one: Honey never spoils. They found 3000-year-old honey in Egyptian tombs that was still edible! 🍯"),
        ("kuch interesting bata", "Ek AI fun fact: GPT-4 mein approximately 1.8 trillion parameters hain - that's more than the stars you can see with naked eye!"),
        ("make me laugh", "Why don't scientists trust atoms? Because they make up everything! 😄"),
        ("joke sunao", "Ek programmer ne coffee shop mein order diya: 'Ek coffee, par dhyan se - null nahi chahiye!' ☕😄"),
        
        # Technical casual
        ("code nahi chal raha", "Kya error aa raha hai? Share karo, dekhte hain."),
        ("bug fix karo", "Sure! Pehle error message share karo, phir step by step fix karenge."),
        ("help with coding", "Of course! What language and what's the problem?"),
        ("ai seekhna hai", "Great choice! Start with Python basics, then move to ML libraries like sklearn, then deep learning with PyTorch. I can guide you!"),
    ]
    
    conversations = []
    for q, a in natural_chats:
        # Create multiple variations
        for _ in range(10):
            conversations.append({
                "conversations": [
                    {"from": "system", "value": random.choice(SYSTEM_PROMPTS)},
                    {"from": "human", "value": q},
                    {"from": "gpt", "value": a}
                ]
            })
    
    print(f"   ✅ Generated {len(conversations)} natural conversations")
    return conversations

# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    print("=" * 60)
    print("🧠 SYNAPSE MEGA DATA FETCHER + NLP ENHANCER")
    print("=" * 60)
    
    all_data = []
    
    # 1. Load existing data if present
    if os.path.exists(OUTPUT_FILE):
        print(f"\n📂 Loading existing {OUTPUT_FILE}...")
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    all_data.append(json.loads(line))
                except:
                    pass
        print(f"   ✅ Loaded {len(all_data)} existing samples")
    
    # 2. Add natural conversations
    all_data.extend(generate_natural_conversations())
    
    # 3. Fetch from HuggingFace (if available)
    if HF_AVAILABLE:
        print("\n📡 Fetching from HuggingFace...")
        all_data.extend(load_dolly())
        all_data.extend(load_alpaca())
        # all_data.extend(load_hindi_instruct())  # Uncomment if Hindi dataset works
    else:
        print("\n⚠️ Skipping HuggingFace (install: pip install datasets)")
    
    # 4. Shuffle all data
    print("\n🔀 Shuffling data...")
    random.shuffle(all_data)
    
    # 5. Save
    print(f"\n💾 Saving {len(all_data)} samples to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for item in all_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print("\n" + "=" * 60)
    print(f"✅ DONE! Total: {len(all_data)} training samples")
    print(f"📁 File: {OUTPUT_FILE}")
    print("🚀 Ready for AWS training!")
    print("=" * 60)

if __name__ == "__main__":
    main()
