import asyncio
from src.utils.llm_frases import constructor_frases

async def test_llm():
    print("Testing LLM Pro...")
    client = constructor_frases.client
    if client:
        print("Available models:")
        for model in client.models.list():
            if "generateContent" in model.supported_actions:
                print(f" - {model.name}")
    
    glosas = ["hola", "mi", "nombre", "juan"]
    resultado = await constructor_frases.construir_frase_async(glosas)
    print(f"Glosas: {glosas}")
    print(f"Resultado: {resultado}")

if __name__ == "__main__":
    asyncio.run(test_llm())
