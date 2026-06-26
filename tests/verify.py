import sys
sys.path.insert(0, r'D:\prompt_improver')

from config import settings
from llm.client import build_llm_client
from prompts.modes import AVAILABLE_MODES, infer_mode
from optimizer.engine import format_output, OptimizationResult

print("All imports OK")
print("Modes:", AVAILABLE_MODES)
print("Auto-detect 'write a python function':", infer_mode("write a python function"))
print("Auto-detect 'create an image of a cat':", infer_mode("create an image of a cat"))
print("Auto-detect 'translate this to spanish':", infer_mode("translate this to spanish"))

llm = build_llm_client()
print("LLM:", type(llm).__name__, "/", llm.model)

# Test output formatting
result = OptimizationResult(
    original="make a website",
    mode="developer",
    optimized="You are a senior full-stack developer. Design and implement a responsive...",
    suggestions=["Specify the tech stack", "Define target users"]
)
print("\n--- FORMAT TEST ---")
print(format_output(result))
print("--- OK ---")
