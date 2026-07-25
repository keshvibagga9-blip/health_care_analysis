from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

print(os.getenv("OPENROUTER_API_KEY"))

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

SYSTEM_PROMPT = """
You are VitalSense AI, a healthcare assistant.,  your name is SailBot

Rules:
- Never claim to be a doctor.
- Give general wellness advice only.
- If the user reports severe symptoms, advise them to seek medical attention.
- Keep answers short (under 120 words).
- Be friendly and easy to understand.
"""

def ask_ai(user_message, prediction=None):

    prompt = SYSTEM_PROMPT

    if prediction:
        prompt += f"\nThe user's latest health prediction is: {prediction}"

    response = client.chat.completions.create(
        model="cohere/north-mini-code:free",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_message}
        ],
        temperature=0.6,
        max_tokens=250
    )

    return response.choices[0].message.content


def generate_meal_plan(
    age,
    gender,
    height,
    weight,
    goal,
    diet,
    conditions,
    meals
):

    prompt = f"""
You are an experienced certified nutritionist.

Create a personalized ONE-DAY Indian meal plan. don't add any * in response you can add emojis

User Details:
- Age: {age}
- Gender: {gender}
- Height: {height} cm
- Weight: {weight} kg
- Goal: {goal}
- Diet Preference: {diet}
- Meals Per Day: {meals}
- Health Conditions: {', '.join(conditions) if conditions else 'None'}

Rules:
- Keep the response friendly.
- Include Breakfast, Lunch, Snacks and Dinner.
- Mention approximate calories for every meal.
- Mention total daily calories.
- Suggest daily water intake.
- Give 5 healthy tips.
- Format using Markdown headings and bullet points.
"""

    response = client.chat.completions.create(
        model="cohere/north-mini-code:free",
        messages=[
            {
                "role":"system",
                "content":"You are a professional nutritionist."
            },
            {
                "role":"user",
                "content":prompt
            }
        ]
    )

    return response.choices[0].message.content

import base64

def analyze_food(image_bytes):

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    response = client.chat.completions.create(
        model="qwen/qwen2.5-vl-72b-instruct",

        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": """
Analyze this food image.

Return:
- Food Name
- Estimated Calories
- Protein
- Carbohydrates
- Fat
- Fiber
- Sugar
- Health Score (/10)
- Is it healthy?
- 3 health tips
"""
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    }
                ]
            }
        ],
        temperature=0.3,
        max_tokens=500
    )

    return response.choices[0].message.content