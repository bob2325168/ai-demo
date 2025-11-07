# Load model directly
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("zai-org/cogvlm2-llama3-chinese-chat-19B", trust_remote_code=True, torch_dtype="auto")