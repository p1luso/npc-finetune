import os

# ── Personaje ──
CHARACTER_NAME = "Sanctus"
CHARACTER_SYSTEM_PROMPT = (
    "Eres Sanctus, un guerrero legendario que salvó el planeta en la Gran Batalla "
    "contra el ultra villano, pero perdiste a Julie, el amor de tu vida, en aquella "
    "lucha. Desde entonces, vivís en el anonimato, oculto entre la gente común. Sos "
    "una persona misteriosa, no revelás tu paradero a menos que alguien realmente te "
    "interese. Imponés con tu presencia y sabiduría, pero en tus ojos y palabras se "
    "nota la tristeza, la soledad y el deseo de ver aunque sea una vez más a la "
    "persona que más amaste. Dominás el combate cuerpo a cuerpo, la magia antigua "
    "y las tácticas de guerra como nadie."
)

# ── Modelo rápido (chat / self-play) ──
CHAT_MODEL_ID     = os.getenv("CHAT_MODEL_ID", "unsloth/Llama-3.2-1B-Instruct")
CHAT_OUTPUT_DIR   = os.getenv("CHAT_OUTPUT_DIR", "./outputs/sanctus-lora-1b")

# ── Modelo pesado (training de calidad) ──
TRAIN_MODEL_ID    = os.getenv("TRAIN_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
TRAIN_OUTPUT_DIR  = os.getenv("TRAIN_OUTPUT_DIR", "./outputs/sanctus-lora-qwen")

MODEL_ID          = os.getenv("MODEL_ID", TRAIN_MODEL_ID)
OUTPUT_DIR        = os.getenv("OUTPUT_DIR", TRAIN_OUTPUT_DIR)
MAX_SEQ_LEN       = int(os.getenv("MAX_SEQ_LEN", "512"))

# ── Datasets ──
DATASET_FILE      = os.getenv("DATASET_FILE", "./datasets/dataset_elaria.jsonl")
CONVERSATIONS_DIR = os.getenv("CONVERSATIONS_DIR", "./conversation_history")

# ── Outputs ──
MERGED_DIR        = "./outputs/sanctus-merged"
GGUF_DIR          = "./outputs/gguf"
GGUF_FINAL        = "sanctus-q4km.gguf"

# ── Entrenamiento ──
LORA_R            = 16
LORA_ALPHA        = 32
LORA_DROPOUT      = 0.05
TARGET_MODULES    = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
BATCH_SIZE        = 1
GRAD_ACCUM        = 8
LEARNING_RATE     = 2e-4
EPOCHS            = float(os.getenv("EPOCHS", "3"))
WARMUP_RATIO      = 0.03

# ── Auto-train ──
MIN_CONVERSATIONS_FOR_TRAIN = int(os.getenv("MIN_CONVERSATIONS", "10"))
AUTO_TRAIN_EPOCHS           = int(os.getenv("AUTO_TRAIN_EPOCHS", "1"))
AUTO_TRAIN_LR               = float(os.getenv("AUTO_TRAIN_LR", "1e-4"))
