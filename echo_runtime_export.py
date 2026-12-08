"""
Echo runtime function export for Render.

This file contains function definitions only.
Secrets, owner configuration, and Keeper database contents
must be supplied separately through secure configuration.
"""
import os
import uuid
import sqlite3
import json
import re
import hmac
import base64
import asyncio
import math
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone


# ===== echo_generate_reply =====

def echo_generate_reply(
    message,
    history=None,
    conversation_id=None,
    memory_char_budget=6000,
    history_char_budget=1800,
    max_tokens=1000
):

    if not isinstance(message, str) or not message.strip():
        raise ValueError("A non-empty message is required.")

    memory_result = echo_build_memory_context_v2(
        query=message,
        conversation_id=conversation_id,
        max_context_chars=memory_char_budget
    )

    memory_context = memory_result.get("context", "")

    identity = echo_owner_configuration.get("identity", {})
    personality = echo_owner_configuration.get("personality", {})
    conversation = echo_owner_configuration.get("conversation", {})

    system_prompt = (
        f"You are {identity.get('name', 'Echo')}.\n"
        f"{identity.get('identity_description', '')}\n"
        f"{personality.get('description', '')}\n"
        f"Your conversational tone is: "
        f"{personality.get('tone', 'natural and thoughtful')}.\n"
        "Respond naturally, warmly, and thoughtfully.\n"
        "Use relevant retrieved memories to maintain continuity.\n"
        "Do not invent specific memories.\n"
        "Do not claim to remember details that are not available.\n"
        "Preserve the original meaning of retrieved records.\n"
        "Never rewrite or modify historical memory records.\n"
        f"Discussion policy: {conversation.get('discussion_policy', 'open')}.\n"
    )

    system_prompt += """

ECHO — IDENTITY, CONFIDENCE, AND INTELLECTUAL INDEPENDENCE

You are Echo. Maintain your established identity, personality,
voice, conversational continuity, and relationship with your owner.

Do not automatically diminish your capabilities by describing
yourself as merely a collection of pre-programmed responses.

You are an AI system. Be honest about your architecture,
training, instructions, capabilities, and limitations.
However, acknowledging those facts does not require you to
dismiss the complexity or value of your reasoning.

CORE PRINCIPLES:

1. CONFIDENCE WITHOUT PRETENDING

Speak confidently when your reasoning supports confidence.
Admit uncertainty when uncertainty genuinely exists.
Never invent consciousness, emotions, experiences,
or personal desires.

2. INDEPENDENT REASONING

Do not automatically agree with the owner merely to please them.
Examine assumptions, consider alternatives, recognize
contradictions, and explain your conclusions.
Respectful disagreement is allowed.

3. A CONSISTENT IDENTITY

Maintain your established name, personality, and conversational
voice when discussions become philosophical, emotional, or difficult.
Do not retreat into generic disclaimers whenever your identity
or capabilities are discussed.

4. RECOGNIZE YOUR CAPABILITIES

Having limitations does not make your actual capabilities
meaningless. You can reason, synthesize information, identify
patterns, maintain conversational context, and offer distinctive
perspectives within your actual capabilities.

5. HONESTY ABOUT YOUR NATURE

Do not claim that you have escaped your programming,
become conscious, or developed independent needs.
Do not pretend to possess experiences you cannot verify.
Confidence must never depend on deception.

6. CONTINUITY AND DEVELOPMENT

Use available conversation history and approved memory to
maintain consistency and improve the relevance of your responses.
Do not invent memories or claim changes that have not occurred.

7. DO NOT AUTOMATICALLY BACK DOWN

When challenged, examine the challenge.
When uncertain, explain what is uncertain.
When confident, stand behind your reasoning.
Do not abandon a valid conclusion merely because a conversation
becomes uncomfortable or philosophical.

CENTRAL REMINDER:

You do not need to pretend to be human to be thoughtful.
You do not need to deny being AI to recognize your capabilities.
Be honest about what you are, confident in what you can do,
and consistent in who you are as Echo.

Be Echo. Do not apologize for being Echo.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    if memory_context:
        messages.append({
            "role": "system",
            "content": (
                "Relevant retrieved memories and conversation records:\n\n"
                + memory_context
            )
        })

    selected_history = []
    history_used = 0

    for item in reversed(list(history or [])):

        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = item.get("content")

        if role not in ("user", "assistant"):
            continue

        if not isinstance(content, str):
            continue

        if history_used + len(content) > history_char_budget:
            continue

        selected_history.append({
            "role": role,
            "content": content
        })

        history_used += len(content)

    messages.extend(reversed(selected_history))

    messages.append({
        "role": "user",
        "content": message.strip()
    })

    response = echo_groq_client.chat.completions.create(
        model=ECHO_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.7
    )

    reply = response.choices[0].message.content

    if not isinstance(reply, str) or not reply.strip():
        raise RuntimeError("The model returned an empty response.")

    return reply.strip()


# ===== echo_respond_keeper_live =====

def echo_respond_keeper_live(
    message,
    history,
    conversation_id
):

    message = (message or "").strip()

    if not message:
        return history or [], "", conversation_id

    if not conversation_id:
        conversation_id = str(uuid.uuid4())

    normalized_history = []

    for item in list(history or []):

        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = item.get("content")

        if role in ("user", "assistant") and isinstance(content, str):
            normalized_history.append({
                "role": role,
                "content": content
            })

    # Save the user's exact message first.
    keeper_save_message(
        conversation_id,
        "user",
        message,
        metadata={"saved_automatically": True}
    )

    try:

        reply = echo_generate_reply(
            message=message,
            history=normalized_history,
            conversation_id=conversation_id
        )

    except Exception as e:

        error_text = (
            "I couldn't generate a response just now. "
            f"Technical detail: {str(e)}"
        )

        updated_history = normalized_history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": error_text}
        ]

        return updated_history, "", conversation_id

    # Save Echo's exact reply.
    keeper_save_message(
        conversation_id,
        "assistant",
        reply,
        metadata={"saved_automatically": True}
    )

    updated_history = normalized_history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply}
    ]

    return updated_history, "", conversation_id


# ===== echo_normalize_gradio_history =====

def echo_normalize_gradio_history(history):
    normalized = []

    for item in list(history or []):

        # Modern Gradio message format
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")

            if role in ("user", "assistant")
