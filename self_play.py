"""
self_play.py — Dos IAs en un mismo modelo: un entrenador (player/NPC)
conversa con Sanctus para generar datos de entrenamiento automáticamente.

Usa PEFT multi-adapter: el modelo base se carga UNA VEZ y se switchea
entre modo "entrenador" (sin LoRA) y "Sanctus" (con LoRA).

Uso:
  python self_play.py --conversations 10 --turns 4
"""

import argparse, gc, os, sys, time, random
from typing import List, Dict

import torch

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    CHAT_MODEL_ID as MODEL_ID, CHARACTER_NAME, CHARACTER_SYSTEM_PROMPT,
    CHAT_OUTPUT_DIR as OUTPUT_DIR,
)
from rag import ConversationMemory

PLAYER_PERSONAS = [
    {
        "name": "Kaelen",
        "system": "Sos Kaelen, un joven aventurero de 19 años. Dejaste tu aldea para explorar Elaria. Sos idealista, curioso, creés en las leyendas. Respetás a los guerreros antiguos y soñás con ser uno. Preguntás mucho, a veces sos ingenuo, pero tenés buen corazón.",
    },
    {
        "name": "Lyra",
        "system": "Sos Lyra, una estudiosa de la magia antigua de 28 años. Pasaste años en bibliotecas investigando runas. Sos escéptica, analítica, a veces pedante. Cuando algo te intriga, no soltás el hueso. Respetás el conocimiento genuino.",
    },
    {
        "name": "Dorn",
        "system": "Sos Dorn, un mercenario de 45 años. Viste de todo: batallas, traiciones, muertes. No te impresionan leyendas ni títulos. Hablás directo, sin rodeos. Respetás solo la fuerza real y la sabiduría ganada con sangre.",
    },
    {
        "name": "Elara",
        "system": "Sos Elara, una panadera de 35 años de Valleverde. Perdiste a tu esposo en una incursión hace dos años. Sos amable, paciente, con sabiduría simple pero profunda. No sabés de batallas, pero entendés el corazón humano.",
    },
    {
        "name": "Maren",
        "system": "Sos Maren, una cazadora de recompensas de 30 años. No creés en leyendas, solo en contratos y monedas. Sos pragmática, observadora, cínica. Debajo de tu fachada dura escondés un pasado que te marcó.",
    },
]


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(device):
    """Carga el modelo base UNA VEZ y prepara LoRA como adapter 'sanctus'."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)

    print("[Carga] Modelo base FP16 en MPS...")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map=device,
    )

    print("[Carga] Aplicando LoRA como adapter 'sanctus'...")
    model = PeftModel.from_pretrained(base, OUTPUT_DIR, adapter_name="sanctus")

    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def generate(model, tokenizer, messages, device, max_new_tokens=150, use_lora=True):
    """Genera texto. Si use_lora=False, desactiva adaptadores (modo entrenador)."""
    if use_lora:
        model.enable_adapter()
    else:
        model.disable_adapter()

    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
    )
    if hasattr(inputs, "input_ids"):
        input_ids = inputs["input_ids"].to(device)
    else:
        input_ids = inputs

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.8, top_p=0.9, top_k=50,
            repetition_penalty=1.05, do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    response = tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conversations", type=int, default=5)
    parser.add_argument("--turns", type=int, default=3)
    args = parser.parse_args()

    device = get_device()
    model, tokenizer = load_model(device)
    memory = ConversationMemory()

    print(f"[INFO] Generando {args.conversations} conversaciones de {args.turns} turnos")

    for i in range(args.conversations):
        persona = random.choice(PLAYER_PERSONAS)
        name = persona["name"]
        print(f"\n{'='*50}")
        print(f"  [{i+1}/{args.conversations}] {name} ↔ {CHARACTER_NAME}")

        conv = [{"role": "system", "content": CHARACTER_SYSTEM_PROMPT}]

        for turn in range(args.turns):
            # ── Trainer genera mensaje del player (sin LoRA) ──
            player_context = (
                f"{persona['system']}\n\nEstás hablando con {CHARACTER_NAME}, "
                f"un guerrero legendario caído en el olvido. Reaccioná como "
                f"{name} a lo que dice."
            )
            msgs = [{"role": "system", "content": player_context}]
            for m in conv[1:]:
                msgs.append(m)

            player_msg = generate(model, tokenizer, msgs, device, max_new_tokens=120, use_lora=False)
            conv.append({"role": "user", "content": player_msg})
            print(f"  [{name}] {player_msg[:100]}...")

            # ── Sanctus responde (con LoRA) ──
            sanctus_msg = generate(model, tokenizer, conv, device, max_new_tokens=180, use_lora=True)
            conv.append({"role": "assistant", "content": sanctus_msg})
            print(f"  [{CHARACTER_NAME}] {sanctus_msg[:100]}...")

        memory.add_conversation(conv[1:])
        print(f"  [✓] Total: {memory.count()} conversaciones")

    print(f"\n{'='*50}")
    print(f"  Generadas {memory.count()} conversaciones en memoria")
    print(f"  Para entrenar: python auto_train.py")


if __name__ == "__main__":
    main()
