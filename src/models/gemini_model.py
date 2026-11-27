import google.generativeai as genai

from helper import get_settings


def generate_text(image, custom_prompt):
    api_key = get_settings().GOOGLE_API_KEY
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set. Add it to src/.env (see .env.example) to use the AI analysis.")
    genai.configure(api_key=api_key)

    # Set up the model
    generation_config = {
        "temperature": 0.1,
        "top_p": 1,
        "top_k": 32,
        "max_output_tokens": 4096,
    }

    model = genai.GenerativeModel(model_name=get_settings().GEMINI_MODEL,
                                  generation_config=generation_config)

    prompt_parts = [
        image,
        custom_prompt,
    ]

    response = model.generate_content(prompt_parts)
    return response.text
