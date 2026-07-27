"""
chat.py — Interfaz de chat con Sanctus + RAG

Usage:
  python chat.py                          # Chat nuevo
  python chat.py --rebuild-index          # Reconstruye índice FAISS
"""

import argparse
import json
import os
import sys
from typing import List, Dict

import torch

from config import (
    CHAT_MODEL_ID, MAX_SEQ_LEN, CHAT_OUTPUT_DIR, CHARACTER_NAME, CHARACTER_SYSTEM_PROMPT,
)
from rag import ConversationMemory


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model():
    DEVICE = get_device()
    print(f"[INFO] Dispositivo: {DEVICE}")

    if not os.path.exists(os.path.join(CHAT_OUTPUT_DIR, "adapter_config.json")):
        print(f"[ERROR] No se encontraron adaptadores en {CHAT_OUTPUT_DIR}")
        print("[INFO] Ejecutá primero train.py para entrenar el modelo")
        sys.exit(1)

    try:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=CHAT_OUTPUT_DIR,
            max_seq_length=MAX_SEQ_LEN,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)
    except ImportError:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(CHAT_OUTPUT_DIR)

        if DEVICE == "mps":
            try:
                base = AutoModelForCausalLM.from_pretrained(
                    CHAT_MODEL_ID, torch_dtype=torch.float16, device_map="mps",
                )
            except Exception:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                )
                base = AutoModelForCausalLM.from_pretrained(
                    CHAT_MODEL_ID, quantization_config=bnb_config, device_map="mps",
                )
        else:
            base = AutoModelForCausalLM.from_pretrained(
                CHAT_MODEL_ID,
                torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
                device_map="auto",
            )
        model = PeftModel.from_pretrained(base, CHAT_OUTPUT_DIR)
        model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer, DEVICE


def build_prompt(
    messages: List[Dict],
    memories_text: str = "",
    system_prompt: str = None,
) -> str:
    sys_prompt = system_prompt or CHARACTER_SYSTEM_PROMPT

    if memories_text:
        sys_prompt = sys_prompt + "\n\n" + memories_text

    chat = [{"role": "system", "content": sys_prompt}] + messages
    return chat


def generate_response(model, tokenizer, messages, device, max_new_tokens=256):
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if hasattr(inputs, "input_ids"):
        input_ids = inputs["input_ids"].to(device)
    else:
        input_ids = inputs

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    response = tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()


def chat_loop():
    DEVICE = get_device()
    print(f"\n  ⚔️  {CHARACTER_NAME} — Un guerrero legendario olvidado")
    print("  " + "─" * 50)
    print("  Escribí 'salir' para terminar, 'guardar' para exportar la conversación.\n")

    model, tokenizer, _ = load_model()
    memory = ConversationMemory()

    history: List[Dict] = []
    conversation_for_memory: List[Dict] = [
        {"role": "system", "content": CHARACTER_SYSTEM_PROMPT},
    ]

    while True:
        try:
            user_input = input("Tú > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_input.lower() in ("salir", "exit", "quit"):
            break

        if user_input.lower() == "guardar":
            if len(conversation_for_memory) > 1:
                memory.add_conversation(conversation_for_memory)
                print(f"[✓] Conversación guardada en memoria ({memory.count()} total)\n")
                conversation_for_memory = [
                    {"role": "system", "content": CHARACTER_SYSTEM_PROMPT},
                ]
            else:
                print("[!] No hay conversación que guardar\n")
            continue

        history.append({"role": "user", "content": user_input})
        conversation_for_memory.append({"role": "user", "content": user_input})

        memories_text = memory.build_memories_prompt(history[-6:], max_memories=2)
        chat_msgs = build_prompt(history[-10:], memories_text)

        response = generate_response(model, tokenizer, chat_msgs, DEVICE)
        print(f"\n{CHARACTER_NAME} > {response}\n")

        history.append({"role": "assistant", "content": response})
        conversation_for_memory.append({"role": "assistant", "content": response})

    if len(conversation_for_memory) > 1:
        memory.add_conversation(conversation_for_memory)
        print(f"[✓] Conversación guardada en memoria ({memory.count()} total)")

    print(f"\n  ⊘ El viento lleva tus palabras a algún rincón de Elaria...")


def rebuild_index():
    print("[INFO] Reconstruyendo índice FAISS...")
    memory = ConversationMemory()
    print(f"[OK] Índice reconstruido: {memory.count()} conversaciones indexadas")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-index", action="store_true", help="Reconstruir índice FAISS")
    args = parser.parse_args()

    if args.rebuild_index:
        rebuild_index()
    else:
        chat_loop()
