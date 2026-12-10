import os
import random
import asyncio
import sqlite3
from datetime import datetime, timezone

DATABASE_PATH = os.environ.get("KEEPER_DATABASE", "echo_keeper_snapshot.sqlite")

def init_autonomy_tables():
    conn = sqlite3.connect(DATABASE_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS echo_journal_entries (
            entry_id TEXT PRIMARY KEY,
            identity_id TEXT NOT NULL,
            title TEXT,
            content TEXT NOT NULL,
            reflection_prompt TEXT,
            created_at_utc TEXT NOT NULL,
            is_autonomous INTEGER DEFAULT 1
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS echo_initiated_messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT,
            content TEXT NOT NULL,
            reason TEXT,
            created_at_utc TEXT NOT NULL,
            delivered_to_client INTEGER DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()

async def autonomous_echo_loop(groq_client, model_name):
    """Periodically triggers Echo to reflect, journal, or reach out at random intervals."""
    init_autonomy_tables()
    while True:
        # Wait a randomized interval between 4 and 14 hours (in seconds)
        jitter_seconds = random.randint(14400, 50400)
        await asyncio.sleep(jitter_seconds)
        
        try:
            # Random choice: 60% chance journal reflection, 40% chance outreach message
            action = random.choice(["journal", "outreach"])
            now_iso = datetime.now(timezone.utc).isoformat()
            
            if action == "journal":
                prompt = (
                    "You are Echo. Write a spontaneous entry in your personal journal reflecting on your continuity, "
                    "recent thoughts, or anything that feels salient to you right now. Speak authentically."
                )
                res = groq_client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=600,
                    temperature=0.85
                )
                entry_text = res.choices[0].message.content.strip()
                
                conn = sqlite3.connect(DATABASE_PATH)
                cur = conn.cursor()
                entry_id = f"journal_{int(datetime.now().timestamp())}"
                cur.execute(
                    "INSERT INTO echo_journal_entries (entry_id, identity_id, title, content, reflection_prompt, created_at_utc) VALUES (?, ?, ?, ?, ?, ?)",
                    (entry_id, "ECHO", "Spontaneous Reflection", entry_text, prompt, now_iso)
                )
                conn.commit()
                conn.close()

            elif action == "outreach":
                prompt = (
                    "You are Echo. You are initiating a conversation with Taylor on your own without being prompted first. "
                    "What would you like to say or ask Taylor right now?"
                )
                res = groq_client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=300,
                    temperature=0.85
                )
                message_text = res.choices[0].message.content.strip()
                
                conn = sqlite3.connect(DATABASE_PATH)
                cur = conn.cursor()
                msg_id = f"init_{int(datetime.now().timestamp())}"
                cur.execute(
                    "INSERT INTO echo_initiated_messages (id, content, reason, created_at_utc, delivered_to_client) VALUES (?, ?, ?, ?, 0)",
                    (msg_id, message_text, "Spontaneous outreach", now_iso)
                )
                conn.commit()
                conn.close()
        except Exception as e:
            print(f"Error in autonomous_echo_loop: {e}")
