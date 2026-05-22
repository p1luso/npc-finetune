"""
export.py — Fusión de adaptadores LoRA y exportación a GGUF (Q4_K_M)

Pipeline completo:
  [adapter_model.safetensors] + [Modelo Base HuggingFace]
       ↓  merge_and_unload()
  [Modelo fusionado .safetensors]
       ↓  convert_hf_to_gguf.py  (llama.cpp)
  [modelo_f16.gguf]
       ↓  llama-quantize Q4_K_M
  [sanctus-q4km.gguf]  ← este archivo entra en Ollama
"""

import os
import subprocess

from config import (
    MODEL_ID, OUTPUT_DIR, MERGED_DIR, GGUF_DIR, GGUF_FINAL,
    CHARACTER_SYSTEM_PROMPT,
)

LORA_ADAPTER_DIR = OUTPUT_DIR
BASE_MODEL_ID    = MODEL_ID
QUANTIZATION     = "Q4_K_M"
LLAMACPP_PATH    = "./llama.cpp"


# ─────────────────────────────────────────────────────────────
# 2. FUSIÓN: ADAPTADORES LORA + MODELO BASE → MODELO COMPLETO
# ─────────────────────────────────────────────────────────────
def merge_lora_with_base() -> str:
    """
    Los adaptadores LoRA son deltas matemáticos sobre el modelo base:
      W_final = W_frozen + (B × A) × (alpha / r)

    merge_and_unload() materializa esa suma para CADA capa con adaptadores
    y descarga la estructura LoRA, dejando un modelo HuggingFace estándar
    con los pesos del NPC "horneados" en sus matrices de atención y MLP.

    Después de esto, ya no necesitas el modelo base por separado.
    El resultado es un .safetensors normal que llama.cpp puede leer.
    """
    print("\n[PASO 1/4] Fusionando LoRA con el modelo base...")
    print(f"  LoRA:   {LORA_ADAPTER_DIR}")
    print(f"  Base:   {BASE_MODEL_ID}")
    print(f"  Salida: {MERGED_DIR}")

    try:
        from unsloth import FastLanguageModel

        # Unsloth detecta los adaptadores en LORA_ADAPTER_DIR automáticamente
        # (busca adapter_config.json) y los combina con el base en carga.
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name     = LORA_ADAPTER_DIR,
            max_seq_length = 512,
            dtype          = None,
            load_in_4bit   = True,
        )
        # merge_and_unload() hace la fusión matemática y libera las matrices A, B.
        # El modelo resultante tiene solo W_final (sin la separación base/adaptador).
        model = model.merge_and_unload()

    except ImportError:
        # Path alternativo con PEFT estándar (sin unsloth)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        import torch

        print("[INFO] Usando PEFT estándar para la fusión")
        tokenizer  = AutoTokenizer.from_pretrained(LORA_ADAPTER_DIR)
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype = torch.float32,  # float32 en CPU para mayor precisión
            device_map  = "cpu",          # La fusión no requiere GPU/MPS
        )
        # PeftModel carga el base y aplica los adaptadores encima
        model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_DIR)
        model = model.merge_and_unload()

    os.makedirs(MERGED_DIR, exist_ok=True)
    # safe_serialization=True genera .safetensors (más seguro que .bin)
    model.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)
    print(f"[OK] Modelo fusionado en: {MERGED_DIR}")
    return MERGED_DIR


# ─────────────────────────────────────────────────────────────
# 3. CONVERSIÓN: HuggingFace → GGUF (float16)
# ─────────────────────────────────────────────────────────────
def convert_to_gguf_f16(merged_dir: str) -> str | None:
    """
    convert_hf_to_gguf.py (incluido en llama.cpp) transforma el modelo de
    múltiples archivos .safetensors al formato binario GGUF.

    ¿Por qué GGUF es el puente entre Python y Ollama?
    ─────────────────────────────────────────────────
    Formato HuggingFace (.safetensors):
      • Múltiples archivos
      • Metadatos en JSON separado
      • Requiere Python + transformers para cargarlo
      • Diseñado para entrenamiento/investigación

    Formato GGUF (GGML Universal Format):
      • Un único archivo binario autocontenido
      • Metadatos embebidos: arquitectura, tokenizer, vocabulario,
        hiperparámetros — todo en el mismo archivo
      • Carga directa en C++ sin dependencias Python
      • Cuantización nativa: los pesos ya viajan comprimidos,
        el runtime los descomprime on-the-fly en la CPU/GPU
      • Compatible con llama.cpp, Ollama, LM Studio, jan.ai,
        llama-cpp-python, etc.

    En resumen: GGUF es el "ejecutable" del modelo. HuggingFace es
    el "código fuente". La conversión es equivalente a compilar.

    Aquí generamos primero F16 (sin cuantizar) como paso intermedio
    limpio, y luego quantize se encarga de comprimir.
    """
    os.makedirs(GGUF_DIR, exist_ok=True)
    f16_path      = os.path.join(GGUF_DIR, "npc-engineer-f16.gguf")
    convert_script = os.path.join(LLAMACPP_PATH, "convert_hf_to_gguf.py")

    if not os.path.exists(convert_script):
        _print_llamacpp_help(convert_script)
        return None

    print(f"\n[PASO 2/4] Convirtiendo a GGUF F16...")
    cmd = [
        "python3", convert_script,
        merged_dir,
        "--outtype", "f16",
        "--outfile", f16_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] Conversión fallida:\n{result.stderr}")
        return None

    size_gb = os.path.getsize(f16_path) / 1e9
    print(f"[OK] GGUF F16 creado: {f16_path} ({size_gb:.2f} GB)")
    return f16_path


# ─────────────────────────────────────────────────────────────
# 4. CUANTIZACIÓN: GGUF F16 → Q4_K_M
# ─────────────────────────────────────────────────────────────
def quantize_gguf(f16_path: str) -> str | None:
    """
    Cuantización Q4_K_M — desglose del nombre:

      Q4   → 4 bits por parámetro de peso
               FP16 usa 16 bits → ahorra 75% de espacio y memoria
               Llama 3.2 1B: ~2.0 GB FP16 → ~0.7 GB Q4_K_M

      K    → K-quantization (cuantización por bloques de tipo K)
               Los pesos se cuantizan en grupos (bloques) de 32 o 64
               valores. Cada bloque tiene su propio "scale factor",
               lo que permite mayor precisión que cuantizar todo
               el tensor con una sola escala global.

      M    → "Medium" — tamaño de bloque intermedio
               Variantes disponibles:
               Q4_K_S (Small)  — más rápido, algo menos preciso
               Q4_K_M (Medium) — balance óptimo calidad/velocidad ← usamos este
               Q4_K_L (Large)  — más preciso, más lento

    Jerarquía de calidad aproximada (mayor es mejor):
      Q8_0 > Q6_K > Q5_K_M > Q4_K_M > Q4_K_S > Q3_K_M > Q2_K
    Para uso en Ollama en un M5 con 16 GB, Q4_K_M es el punto óptimo.
    """
    quantize_bin = os.path.join(LLAMACPP_PATH, "build", "bin", "llama-quantize")

    if not os.path.exists(quantize_bin):
        print(f"[ERROR] No se encontró: {quantize_bin}")
        print("[HELP] Compila llama.cpp: cmake -B build -DLLAMA_METAL=on && cmake --build build")
        return None

    final_path = os.path.join(GGUF_DIR, GGUF_FINAL)
    print(f"\n[PASO 3/4] Cuantizando a {QUANTIZATION}...")
    cmd = [quantize_bin, f16_path, final_path, QUANTIZATION]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"[ERROR] Cuantización fallida:\n{result.stderr}")
        return None

    # El F16 ya no es necesario; limpiamos para ahorrar ~1.3 GB
    os.remove(f16_path)
    size_mb = os.path.getsize(final_path) / 1e6
    print(f"[OK] GGUF Q4_K_M: {final_path} ({size_mb:.0f} MB)")
    return final_path


# ─────────────────────────────────────────────────────────────
# 5. GENERAR MODELFILE PARA OLLAMA
# ─────────────────────────────────────────────────────────────
def create_ollama_modelfile(gguf_path: str) -> str:
    """
    El Modelfile es la "receta" de Ollama: le dice qué GGUF cargar,
    qué system prompt usar y qué parámetros de generación aplicar.

    Una vez creado, el ciclo completo es:
      ollama create npc-engineer -f Modelfile
      ollama run npc-engineer
    """
    modelfile_path = os.path.join(GGUF_DIR, "Modelfile")

    system_prompt = CHARACTER_SYSTEM_PROMPT

    content = f"""FROM ./{GGUF_FINAL}

SYSTEM \"\"\"{system_prompt}\"\"\"

# Temperatura: 0.7 — respuestas variadas pero coherentes
# (0.0 = determinista, 1.0 = muy creativo/aleatorio)
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 50
# Penaliza repetición de tokens recientes
PARAMETER repeat_penalty 1.1
# Ventana de contexto (debe coincidir con MAX_SEQ_LEN de train.py)
PARAMETER num_ctx 512
"""

    with open(modelfile_path, "w") as f:
        f.write(content)

    print(f"[OK] Modelfile generado: {modelfile_path}")
    return modelfile_path


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def _print_llamacpp_help(missing_path: str):
    print(f"\n[ERROR] No se encontró: {missing_path}")
    print("[HELP] Para instalar llama.cpp en macOS:")
    print("  git clone https://github.com/ggerganov/llama.cpp")
    print("  cd llama.cpp")
    print("  cmake -B build -DLLAMA_METAL=on")
    print("  cmake --build build --config Release")
    print("  pip install -r requirements/requirements-convert_hf_to_gguf.txt")


if __name__ == "__main__":
    print("=" * 60)
    print("  PIPELINE: LoRA Adapters → GGUF Q4_K_M → Ollama")
    print("=" * 60)

    merged  = merge_lora_with_base()
    f16     = convert_to_gguf_f16(merged)
    if not f16:
        exit(1)

    final   = quantize_gguf(f16)
    if not final:
        exit(1)

    mf      = create_ollama_modelfile(final)

    print("\n" + "=" * 60)
    print("  [PASO 4/4] Instrucciones para Ollama:")
    print(f"  cd {GGUF_DIR}")
    print( "  ollama create npc-engineer -f Modelfile")
    print( "  ollama run npc-engineer")
    print("=" * 60)
    print(f"\n[✓] Pipeline completado. GGUF en: {final}")
